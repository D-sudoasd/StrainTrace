"""Default-on discrete GPU acceleration for StrainTrace (ezDIC) 1D & 2D DIC.

Provides portable IEEE-754 float64 kernels compiled for both NVIDIA CUDA (CuPy)
and discrete OpenCL 3.0 (PyOpenCL cl_khr_fp64), with 16 GB VRAM dynamic batching
and 100% graceful fallback to CPU so scientific contracts, NaN handling, valid
vs strain_valid semantics, and run provenance remain exact.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
import threading
from typing import Any
import warnings

import numpy as np

_DEVICE_OVERRIDE: ContextVar[str | None] = ContextVar("ezdic_device_override", default=None)

_CPU_TOKENS = frozenset({"0", "false", "no", "off", "cpu", "none", "disable", "disabled"})
_AUTO_TOKENS = frozenset({"1", "true", "yes", "on", "auto", "gpu"})
_VALIDATION_ERRORS = (ValueError, TypeError, KeyError, IndexError, FileNotFoundError)
_OPENCL_CACHE_MAX = 8
_CUPY_CACHE_LOCK = threading.RLock()
_OPENCL_CACHE_LOCK = threading.RLock()


def _as_1d_f64(values: Any, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}")
    return arr


def _as_2d_f64(values: Any, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}")
    return arr


@dataclass(frozen=True)
class GPUBackendInfo:
    backend: str  # "cupy", "opencl", or "cpu"
    device_name: str
    platform_name: str = ""
    platform_index: int | None = None
    device_index: int | None = None
    vendor_id: int = 0
    compute_units: int = 0
    vram_total_bytes: int = 0
    vram_free_bytes: int = 0
    host_unified_memory: bool = False
    supports_fp64: bool = True


@contextmanager
def device_context(device: str | None):
    """Override compute backend within the current execution context."""
    if device is not None:
        resolve_device_preference(device)
    token = _DEVICE_OVERRIDE.set(device)
    try:
        yield
    finally:
        _DEVICE_OVERRIDE.reset(token)


def auto_cpu_workers(max_workers: int = 8) -> int:
    cores = os.cpu_count() or 4
    return max(2, min(int(max_workers), cores // 2))


def resolve_device_preference(device: str | None = None) -> str:
    raw = device
    if raw is None:
        raw = _DEVICE_OVERRIDE.get()
    if raw is None:
        for env_name in ("STRAINTRACE_DEVICE", "EZDIC_DEVICE", "SYNRAD_GPU"):
            val = os.environ.get(env_name)
            if val is not None and val.strip():
                raw = val
                break
    if raw is None:
        return "auto"
    if not isinstance(raw, str):
        raise TypeError(f"device must be a string or None, got {type(raw).__name__}")
    token = raw.strip().lower()
    if token in _CPU_TOKENS:
        return "cpu"
    if token in _AUTO_TOKENS:
        return "auto"
    if token in {"cuda", "cupy"}:
        return "cupy"
    if token in {"opencl", "cl"}:
        return "opencl"
    raise ValueError(
        f"Unsupported compute device {raw!r}; expected 'auto', 'gpu', 'cupy', 'cuda', 'opencl', or 'cpu'."
    )


def _is_cupy_oom_error(exc: BaseException, cp_mod: Any) -> bool:
    oom_cls = getattr(getattr(getattr(cp_mod, "cuda", None), "memory", None), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, MemoryError)


def _is_cupy_expected_error(exc: BaseException, cp_mod: Any) -> bool:
    if _is_cupy_oom_error(exc, cp_mod) or isinstance(exc, OSError):
        return True
    runtime_err = getattr(getattr(getattr(cp_mod, "cuda", None), "runtime", None), "CUDARuntimeError", None)
    if runtime_err is not None and isinstance(exc, runtime_err):
        return True
    compile_err = getattr(getattr(getattr(cp_mod, "cuda", None), "compiler", None), "CompileException", None)
    if compile_err is not None and isinstance(exc, compile_err):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc)
        if any(tok in msg for tok in ("CUDA headers", "CUDA_PATH", "NVRTC", "nvrtc")):
            return True
    return False


def _is_opencl_oom_error(exc: BaseException, cl_mod: Any) -> bool:
    cl_mem_err = getattr(cl_mod, "MemoryError", None)
    if cl_mem_err is not None and isinstance(exc, cl_mem_err):
        return True
    if isinstance(exc, MemoryError):
        return True
    cl_rt_err = getattr(cl_mod, "RuntimeError", None)
    if cl_rt_err is not None and isinstance(exc, cl_rt_err):
        msg = str(exc).upper()
        if any(tok in msg for tok in ("MEM_OBJECT_ALLOCATION_FAILURE", "OUT_OF_RESOURCES", "OUT_OF_HOST_MEMORY")):
            return True
    return False


def _is_opencl_expected_error(exc: BaseException, cl_mod: Any) -> bool:
    if _is_opencl_oom_error(exc, cl_mod):
        return True
    cl_err = getattr(cl_mod, "Error", None)
    return bool(cl_err is not None and isinstance(exc, cl_err))


def score_opencl_device(platform: Any, device: Any) -> tuple[int, int, int, int, int]:
    """Rank discrete NVIDIA GPUs first; never prefer unified-memory iGPUs."""
    plat_name = str(getattr(platform, "name", "") or "").upper()
    dev_name = str(getattr(device, "name", "") or "").upper()
    vendor_id = int(getattr(device, "vendor_id", 0) or 0)
    unified = bool(getattr(device, "host_unified_memory", False))
    cu = int(getattr(device, "max_compute_units", 0) or 0)
    mem = int(getattr(device, "global_mem_size", 0) or 0)

    is_nvidia = (
        vendor_id == 0x10DE
        or "NVIDIA" in plat_name
        or "NVIDIA" in dev_name
        or "RTX" in dev_name
        or "GEFORCE" in dev_name
        or "TESLA" in dev_name
        or "QUADRO" in dev_name
    )
    is_igpu_name = (
        "GFX1036" in dev_name
        or "RADEON(TM) GRAPHICS" in dev_name
        or "UHD GRAPHICS" in dev_name
        or "IRIS" in dev_name
    )
    is_discrete = (not unified) and (not is_igpu_name) and (cu > 2 or is_nvidia)
    return (
        1 if (is_nvidia and is_discrete) else 0,
        1 if is_discrete else 0,
        1 if is_nvidia else 0,
        cu,
        mem if is_discrete else min(mem, 4 * 1024**3),
    )


def _device_supports_fp64(device: Any) -> bool:
    if int(getattr(device, "double_fp_config", 0) or 0) != 0:
        return True
    exts = str(getattr(device, "extensions", "") or "")
    return "cl_khr_fp64" in exts or "cl_amd_fp64" in exts


def select_opencl_device(
    *,
    require_fp64: bool = True,
    platforms: list[Any] | None = None,
    raise_on_error: bool = False,
) -> tuple[int, int, GPUBackendInfo] | None:
    cl_mod: Any = None
    if platforms is None:
        try:
            import pyopencl as cl
            cl_mod = cl
        except ImportError as exc:
            if raise_on_error:
                raise RuntimeError("Requested OpenCL backend is unavailable (pyopencl not installed).") from exc
            return None
        try:
            platforms = list(cl.get_platforms())
            gpu_type = cl.device_type.GPU
        except tuple(
            cls for cls in (getattr(cl, "LogicError", None), getattr(cl, "RuntimeError", None)) if cls is not None
        ) as exc:
            if raise_on_error:
                # Backend discovery callers handle RuntimeError uniformly,
                # including when the loader exists but the host has no ICD.
                raise RuntimeError(f"Requested OpenCL platform unavailable: {exc}") from exc
            return None
    else:
        gpu_type = None

    cl_err = getattr(cl_mod, "Error", None) if cl_mod is not None else None
    candidates: list[tuple[tuple[int, int, int, int, int], int, int, GPUBackendInfo]] = []
    for p_idx, plat in enumerate(platforms):
        try:
            devs = plat.get_devices(device_type=gpu_type) if gpu_type is not None else plat.get_devices()
        except Exception as exc:
            if (cl_err is not None and isinstance(exc, cl_err)) or (
                isinstance(exc, RuntimeError) and "DEVICE_NOT_FOUND" in str(exc)
            ):
                continue
            raise
        for d_idx, dev in enumerate(devs):
            fp64 = _device_supports_fp64(dev)
            if require_fp64 and not fp64:
                continue
            rank = score_opencl_device(plat, dev)
            mem = int(getattr(dev, "global_mem_size", 0) or 0)
            info = GPUBackendInfo(
                backend="opencl",
                device_name=str(getattr(dev, "name", "OpenCL GPU")).strip(),
                platform_name=str(getattr(plat, "name", "")).strip(),
                platform_index=p_idx,
                device_index=d_idx,
                vendor_id=int(getattr(dev, "vendor_id", 0) or 0),
                compute_units=int(getattr(dev, "max_compute_units", 0) or 0),
                vram_total_bytes=mem,
                vram_free_bytes=int(mem * 0.8),
                host_unified_memory=bool(getattr(dev, "host_unified_memory", False)),
                supports_fp64=fp64,
            )
            candidates.append((rank, -p_idx, -d_idx, info))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best = candidates[0][3]
    assert best.platform_index is not None and best.device_index is not None
    return best.platform_index, best.device_index, best


def _probe_cupy(*, raise_on_error: bool = False) -> GPUBackendInfo | None:
    try:
        import cupy as cp
    except (ImportError, OSError) as exc:
        if raise_on_error:
            raise RuntimeError("Requested CUDA/CuPy backend is unavailable.") from exc
        return None
    try:
        if cp.cuda.runtime.getDeviceCount() <= 0:
            if raise_on_error:
                raise RuntimeError("No CUDA devices detected (getDeviceCount() <= 0).")
            return None
        dev_id = int(cp.cuda.runtime.getDevice())
        props = cp.cuda.runtime.getDeviceProperties(dev_id)
        raw_name = props.get("name", b"CUDA GPU")
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        return GPUBackendInfo(
            backend="cupy",
            device_name=name,
            platform_name="NVIDIA CUDA",
            platform_index=0,
            device_index=dev_id,
            vendor_id=0x10DE,
            compute_units=int(props.get("multiProcessorCount", 0) or 0),
            vram_total_bytes=int(total_b),
            vram_free_bytes=int(free_b),
            host_unified_memory=bool(props.get("integrated", 0)),
            supports_fp64=True,
        )
    except (OSError, cp.cuda.runtime.CUDARuntimeError):
        if raise_on_error:
            raise
        return None


def get_gpu_backend(device: str | None = None, *, require_fp64: bool = True) -> GPUBackendInfo:
    pref = resolve_device_preference(device)
    if pref == "cpu":
        return GPUBackendInfo(backend="cpu", device_name="CPU (NumPy/SciPy float64)")
    explicit_cupy = pref == "cupy"
    if pref in {"auto", "cupy"}:
        cu = _probe_cupy(raise_on_error=explicit_cupy)
        if cu is not None:
            return cu
        if explicit_cupy:
            raise RuntimeError("Requested CUDA/CuPy backend is unavailable.")
    explicit_opencl = pref == "opencl"
    if pref in {"auto", "opencl"}:
        cl_sel = select_opencl_device(require_fp64=require_fp64, raise_on_error=explicit_opencl)
        if cl_sel is not None:
            return cl_sel[2]
        if explicit_opencl:
            raise RuntimeError("Requested OpenCL discrete fp64 GPU backend is unavailable.")
    return GPUBackendInfo(backend="cpu", device_name="CPU fallback")


def estimate_poi_batch_size(
    bytes_per_poi: int,
    *,
    device: str | None = None,
    vram_fraction: float = 0.65,
    min_batch: int = 64,
    max_batch: int = 131072,
) -> int:
    item_b = max(64, int(bytes_per_poi))
    info = get_gpu_backend(device, require_fp64=True)
    if info.backend == "cpu" or info.vram_free_bytes <= 0:
        budget = 512 * 1024 * 1024
    else:
        budget = int(min(info.vram_free_bytes, 16 * 1024**3) * float(vram_fraction))
    return max(int(min_batch), min(int(max_batch), budget // item_b))


# ---------------------------------------------------------------------------
# Barrier-free portable CUDA / OpenCL C float64 kernels (sub-second compile!)
# ---------------------------------------------------------------------------

_PORTABLE_DIC_KERNELS_SRC = r"""
#ifdef __OPENCL_VERSION__
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define GLOBAL_MEM __global
#define DEVICE_FN inline
#define NOINLINE_FN
#define KERNEL_FN __kernel
#define GLOBAL_ID_X get_global_id(0)
#define UNROLL_NONE
DEVICE_FN double nan_f64() { return NAN; }
DEVICE_FN double inf_f64() { return INFINITY; }
DEVICE_FN int is_fin_f64(double v) { return isfinite(v); }
#else
extern "C" {
#define GLOBAL_MEM
#define DEVICE_FN __device__ __forceinline__
#define NOINLINE_FN __device__ __noinline__
#define KERNEL_FN __global__
#define GLOBAL_ID_X (blockIdx.x * blockDim.x + threadIdx.x)
#define UNROLL_NONE #pragma unroll 1
DEVICE_FN double nan_f64() { return __longlong_as_double(0x7ff8000000000000ULL); }
DEVICE_FN double inf_f64() { return __longlong_as_double(0x7ff0000000000000ULL); }
DEVICE_FN int is_fin_f64(double v) { return (v == v) && ((v - v) == 0.0); }
#endif

DEVICE_FN int mirror_idx(int idx, int n) {
    if (n <= 1) return 0;
    int p = 2 * (n - 1);
    int r = idx % p;
    if (r < 0) r += p;
    return (r >= n) ? (p - r) : r;
}

NOINLINE_FN double bspline5_eval_2d(
    GLOBAL_MEM const double* coeffs,
    int H,
    int W,
    double y,
    double x
) {
    int iy = (int)floor(y);
    int ix = (int)floor(x);
    double ty = y - (double)iy;
    double tx = x - (double)ix;

    double omt_y = 1.0 - ty;
    double ty2 = ty * ty;
    double ty3 = ty2 * ty;
    double ty4 = ty2 * ty2;
    double ty5 = ty4 * ty;
    double wy[6];
    wy[0] = (omt_y * omt_y * omt_y * omt_y * omt_y) * (1.0 / 120.0);
    wy[1] = (26.0 - 50.0 * ty + 20.0 * ty2 + 20.0 * ty3 - 20.0 * ty4 + 5.0 * ty5) * (1.0 / 120.0);
    wy[2] = (66.0 - 60.0 * ty2 + 30.0 * ty4 - 10.0 * ty5) * (1.0 / 120.0);
    wy[3] = (26.0 + 50.0 * ty + 20.0 * ty2 - 20.0 * ty3 - 20.0 * ty4 + 10.0 * ty5) * (1.0 / 120.0);
    wy[4] = (1.0 + 5.0 * ty + 10.0 * ty2 + 10.0 * ty3 + 5.0 * ty4 - 5.0 * ty5) * (1.0 / 120.0);
    wy[5] = ty5 * (1.0 / 120.0);

    double omt_x = 1.0 - tx;
    double tx2 = tx * tx;
    double tx3 = tx2 * tx;
    double tx4 = tx2 * tx2;
    double tx5 = tx4 * tx;
    double wx[6];
    wx[0] = (omt_x * omt_x * omt_x * omt_x * omt_x) * (1.0 / 120.0);
    wx[1] = (26.0 - 50.0 * tx + 20.0 * tx2 + 20.0 * tx3 - 20.0 * tx4 + 5.0 * tx5) * (1.0 / 120.0);
    wx[2] = (66.0 - 60.0 * tx2 + 30.0 * tx4 - 10.0 * tx5) * (1.0 / 120.0);
    wx[3] = (26.0 + 50.0 * tx + 20.0 * tx2 - 20.0 * tx3 - 20.0 * tx4 + 10.0 * tx5) * (1.0 / 120.0);
    wx[4] = (1.0 + 5.0 * tx + 10.0 * tx2 + 10.0 * tx3 + 5.0 * tx4 - 5.0 * tx5) * (1.0 / 120.0);
    wx[5] = tx5 * (1.0 / 120.0);

    double acc = 0.0;
    for (int dy = 0; dy < 6; ++dy) {
        int ry = mirror_idx(iy - 2 + dy, H);
        GLOBAL_MEM const double* row_ptr = coeffs + ((long)ry * (long)W);
        double row_acc = 0.0;
        for (int dx = 0; dx < 6; ++dx) {
            int rx = mirror_idx(ix - 2 + dx, W);
            row_acc += wx[dx] * row_ptr[rx];
        }
        acc += wy[dy] * row_acc;
    }
    return acc;
}

NOINLINE_FN void sym6_cond_and_rank(
    const double H[36],
    double* out_cond,
    int* out_rank
) {
    double A[36];
    for (int i = 0; i < 36; ++i) A[i] = H[i];
    for (int sweep = 0; sweep < 18; ++sweep) {
        for (int p = 0; p < 5; ++p) {
            for (int q = p + 1; q < 6; ++q) {
                double apq = A[p * 6 + q];
                if (fabs(apq) <= 1e-30) continue;
                double app = A[p * 6 + p];
                double aqq = A[q * 6 + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[p * 6 + p] = app - t * apq;
                A[q * 6 + q] = aqq + t * apq;
                A[p * 6 + q] = 0.0;
                A[q * 6 + p] = 0.0;
                for (int r = 0; r < 6; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * 6 + p];
                    double arq = A[r * 6 + q];
                    A[r * 6 + p] = c * arp - s * arq;
                    A[p * 6 + r] = A[r * 6 + p];
                    A[r * 6 + q] = s * arp + c * arq;
                    A[q * 6 + r] = A[r * 6 + q];
                }
            }
        }
    }
    double emax = 0.0;
    double emin = inf_f64();
    for (int i = 0; i < 6; ++i) {
        double ev = fabs(A[i * 6 + i]);
        if (!is_fin_f64(ev)) {
            *out_cond = nan_f64();
            *out_rank = 0;
            return;
        }
        if (ev > emax) emax = ev;
        if (ev < emin) emin = ev;
    }
    double rtol = 6.0 * 2.220446049250313e-16 * emax;
    int rk = 0;
    for (int i = 0; i < 6; ++i) {
        if (A[i * 6 + i] > rtol) rk += 1;
    }
    *out_rank = rk;
    *out_cond = (emin > 0.0) ? (emax / emin) : inf_f64();
}

NOINLINE_FN int solve_linear6(const double M[36], const double b[6], double x[6]) {
    double A[42];
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) A[r * 7 + c] = M[r * 6 + c];
        A[r * 7 + 6] = b[r];
    }
    for (int k = 0; k < 6; ++k) {
        int piv = k;
        double max_v = fabs(A[k * 7 + k]);
        for (int r = k + 1; r < 6; ++r) {
            double v = fabs(A[r * 7 + k]);
            if (v > max_v) {
                max_v = v;
                piv = r;
            }
        }
        if (!is_fin_f64(max_v) || max_v <= 1e-30) return 0;
        if (piv != k) {
            for (int c = k; c < 7; ++c) {
                double tmp = A[k * 7 + c];
                A[k * 7 + c] = A[piv * 7 + c];
                A[piv * 7 + c] = tmp;
            }
        }
        double diag = A[k * 7 + k];
        for (int r = k + 1; r < 6; ++r) {
            double f = A[r * 7 + k] / diag;
            for (int c = k + 1; c < 7; ++c) {
                A[r * 7 + c] -= f * A[k * 7 + c];
            }
        }
    }
    for (int r = 5; r >= 0; --r) {
        double acc = A[r * 7 + 6];
        for (int c = r + 1; c < 6; ++c) acc -= A[r * 7 + c] * x[c];
        x[r] = acc / A[r * 7 + r];
        if (!is_fin_f64(x[r])) return 0;
    }
    return 1;
}

NOINLINE_FN int compose_warp_inv6(const double p[6], const double dp[6], double out_p[6]) {
    double a = 1.0 + dp[1];
    double b = dp[2];
    double tx = dp[0];
    double c = dp[4];
    double d = 1.0 + dp[5];
    double ty = dp[3];
    double det = a * d - b * c;
    if (!is_fin_f64(det) || fabs(det) <= 1e-30) return 0;
    double inv_det = 1.0 / det;
    double ia = d * inv_det;
    double ib = -b * inv_det;
    double ic = -c * inv_det;
    double id = a * inv_det;
    double itx = -(ia * tx + ib * ty);
    double ity = -(ic * tx + id * ty);

    double ca = 1.0 + p[1];
    double cb = p[2];
    double ctx = p[0];
    double cc = p[4];
    double cd = 1.0 + p[5];
    double cty = p[3];

    double m00 = ca * ia + cb * ic;
    double m01 = ca * ib + cb * id;
    double m02 = ca * itx + cb * ity + ctx;
    double m10 = cc * ia + cd * ic;
    double m11 = cc * ib + cd * id;
    double m12 = cc * itx + cd * ity + cty;

    out_p[0] = m02;
    out_p[1] = m00 - 1.0;
    out_p[2] = m01;
    out_p[3] = m12;
    out_p[4] = m10;
    out_p[5] = m11 - 1.0;
    return 1;
}

// 1a) Precompute template mean, template SS, and search-window status (1 thread per POI)
KERNEL_FN void zncc_pois_prep_f64(
    GLOBAL_MEM const double* ref_img,
    GLOBAL_MEM const double* def_img,
    const int H,
    const int W,
    const int subset_size,
    GLOBAL_MEM const int* poi_ix,
    GLOBAL_MEM const int* poi_iy,
    GLOBAL_MEM const int* poi_sx1,
    GLOBAL_MEM const int* poi_sy1,
    GLOBAL_MEM const int* poi_sx2,
    GLOBAL_MEM const int* poi_sy2,
    const int n_pois,
    GLOBAL_MEM int* out_status,
    GLOBAL_MEM double* out_tmean,
    GLOBAL_MEM double* out_tss
) {
    const int pid = GLOBAL_ID_X;
    if (pid >= n_pois) return;
    const int h_rad = subset_size >> 1;
    const int ix = poi_ix[pid];
    const int iy = poi_iy[pid];
    const int sx1 = poi_sx1[pid];
    const int sy1 = poi_sy1[pid];
    const int sx2 = poi_sx2[pid];
    const int sy2 = poi_sy2[pid];
    const int sh = sy2 - sy1;
    const int sw = sx2 - sx1;
    const int ch = sh - subset_size + 1;
    const int cw = sw - subset_size + 1;

    if (ix - h_rad < 0 || iy - h_rad < 0 || ix + h_rad >= W || iy + h_rad >= H) {
        out_status[pid] = 1;
        out_tmean[pid] = 0.0;
        out_tss[pid] = 0.0;
        return;
    }
    if (sh < subset_size || sw < subset_size || ch <= 0 || cw <= 0) {
        out_status[pid] = 2;
        out_tmean[pid] = 0.0;
        out_tss[pid] = 0.0;
        return;
    }

    const int n_tpl = subset_size * subset_size;
    double tsum = 0.0;
    for (int dy = 0; dy < subset_size; ++dy) {
        GLOBAL_MEM const double* r_row = ref_img + (long)(iy - h_rad + dy) * W + (ix - h_rad);
        for (int dx = 0; dx < subset_size; ++dx) tsum += r_row[dx];
    }
    double tmean = tsum / (double)n_tpl;
    double tss = 0.0;
    for (int dy = 0; dy < subset_size; ++dy) {
        GLOBAL_MEM const double* r_row = ref_img + (long)(iy - h_rad + dy) * W + (ix - h_rad);
        for (int dx = 0; dx < subset_size; ++dx) {
            double d = r_row[dx] - tmean;
            tss += d * d;
        }
    }
    double s_sum = 0.0;
    double s_sq = 0.0;
    const int n_search = sh * sw;
    for (int dy = 0; dy < sh; ++dy) {
        GLOBAL_MEM const double* d_row = def_img + (long)(sy1 + dy) * W + sx1;
        for (int dx = 0; dx < sw; ++dx) {
            double v = d_row[dx];
            s_sum += v;
            s_sq += v * v;
        }
    }
    double sm = s_sum / (double)n_search;
    double svar = fmax(0.0, (s_sq / (double)n_search) - sm * sm);
    double tpl_std = sqrt(fmax(0.0, tss / (double)n_tpl));
    double s_std = sqrt(svar);
    out_tmean[pid] = tmean;
    out_tss[pid] = tss;
    out_status[pid] = (!is_fin_f64(tpl_std) || !is_fin_f64(s_std) || tpl_std <= 1e-8 || s_std <= 1e-8) ? 3 : 0;
}

// 1b) Evaluate all (pid, py, px) ZNCC cells in massively parallel 1D grid (zero barriers!)
KERNEL_FN void zncc_pois_cells_f64(
    GLOBAL_MEM const double* ref_img,
    GLOBAL_MEM const double* def_img,
    const int W,
    const int subset_size,
    GLOBAL_MEM const int* poi_ix,
    GLOBAL_MEM const int* poi_iy,
    GLOBAL_MEM const int* poi_sx1,
    GLOBAL_MEM const int* poi_sy1,
    GLOBAL_MEM const int* poi_sx2,
    GLOBAL_MEM const int* poi_sy2,
    GLOBAL_MEM const int* poi_status,
    GLOBAL_MEM const double* poi_tmean,
    GLOBAL_MEM const double* poi_tss,
    const int n_pois,
    const int max_corr_h,
    const int max_corr_w,
    GLOBAL_MEM float* out_corr
) {
    const int max_cells = max_corr_h * max_corr_w;
    const int gid = GLOBAL_ID_X;
    if (gid >= n_pois * max_cells) return;
    const int pid = gid / max_cells;
    const int cell = gid - pid * max_cells;
    const int py = cell / max_corr_w;
    const int px = cell - py * max_corr_w;

    if (poi_status[pid] != 0) {
        out_corr[gid] = -2.0f;
        return;
    }
    const int sx1 = poi_sx1[pid];
    const int sy1 = poi_sy1[pid];
    const int ch = (poi_sy2[pid] - sy1) - subset_size + 1;
    const int cw = (poi_sx2[pid] - sx1) - subset_size + 1;
    if (py >= ch || px >= cw) {
        out_corr[gid] = -2.0f;
        return;
    }

    const int h_rad = subset_size >> 1;
    const int ix = poi_ix[pid];
    const int iy = poi_iy[pid];
    const int n_tpl = subset_size * subset_size;
    const double tmean = poi_tmean[pid];
    const double tss = poi_tss[pid];

    double p_sum = 0.0;
    for (int dy = 0; dy < subset_size; ++dy) {
        GLOBAL_MEM const double* d_row = def_img + (long)(sy1 + py + dy) * W + (sx1 + px);
        for (int dx = 0; dx < subset_size; ++dx) p_sum += d_row[dx];
    }
    const double p_mean = p_sum / (double)n_tpl;
    double num = 0.0;
    double p_ss = 0.0;
    for (int dy = 0; dy < subset_size; ++dy) {
        GLOBAL_MEM const double* r_row = ref_img + (long)(iy - h_rad + dy) * W + (ix - h_rad);
        GLOBAL_MEM const double* d_row = def_img + (long)(sy1 + py + dy) * W + (sx1 + px);
        for (int dx = 0; dx < subset_size; ++dx) {
            double dt = r_row[dx] - tmean;
            double dp_v = d_row[dx] - p_mean;
            num += dt * dp_v;
            p_ss += dp_v * dp_v;
        }
    }
    double den = sqrt(tss) * sqrt(p_ss);
    out_corr[gid] = (is_fin_f64(den) && is_fin_f64(num) && den > 1e-15) ? (float)(num / den) : 0.0f;
}

// Helper: evaluate warped subset residual & cost for 1 POI thread
NOINLINE_FN int eval_subset_residual_f64(
    GLOBAL_MEM const double* def_coeffs,
    int H,
    int W,
    int subset_size,
    double x,
    double y,
    const double p[6],
    GLOBAL_MEM const double* w_fn,
    GLOBAL_MEM double* w_res,
    double* out_cost
) {
    const int h_rad = subset_size >> 1;
    const int M = subset_size * subset_size;
    for (int cy = -1; cy <= 1; cy += 2) {
        for (int cx = -1; cx <= 1; cx += 2) {
            double xx = (double)(cx * h_rad);
            double yy = (double)(cy * h_rad);
            double mx = x + p[0] + (1.0 + p[1]) * xx + p[2] * yy;
            double my = y + p[3] + p[4] * xx + (1.0 + p[5]) * yy;
            if (!is_fin_f64(mx) || !is_fin_f64(my) ||
                mx < 0.0 || my < 0.0 || mx > (double)(W - 1) || my > (double)(H - 1)) {
                return 0;
            }
        }
    }
    double gsum = 0.0;
    for (int row = 0; row < subset_size; ++row) {
        double yy = (double)(row - h_rad);
        for (int col = 0; col < subset_size; ++col) {
            double xx = (double)(col - h_rad);
            double mx = x + p[0] + (1.0 + p[1]) * xx + p[2] * yy;
            double my = y + p[3] + p[4] * xx + (1.0 + p[5]) * yy;
            double gv = bspline5_eval_2d(def_coeffs, H, W, my, mx);
            w_res[row * subset_size + col] = gv;
            gsum += gv;
        }
    }
    double gmean = gsum / (double)M;
    double gss = 0.0;
    for (int k = 0; k < M; ++k) {
        double dg = w_res[k] - gmean;
        w_res[k] = dg;
        gss += dg * dg;
    }
    double gnorm = sqrt(gss);
    if (!is_fin_f64(gnorm) || gnorm < 1e-8) return 0;
    double inv_gn = 1.0 / gnorm;
    double cost = 0.0;
    for (int k = 0; k < M; ++k) {
        double rv = w_fn[k] - w_res[k] * inv_gn;
        w_res[k] = rv;
        cost += rv * rv;
    }
    *out_cost = cost;
    return 1;
}

// 2) Batched IC-GN / IC-LM affine subset solver (1 thread per POI, zero barriers!)
// Workspace per POI: fn (M), sd (6*M), res (M), cand_res (M) -> 9 * M doubles.
KERNEL_FN void batched_ic_refine_f64(
    GLOBAL_MEM const double* f_img,
    GLOBAL_MEM const double* fx_img,
    GLOBAL_MEM const double* fy_img,
    GLOBAL_MEM const double* ref_coeffs,
    GLOBAL_MEM const double* def_coeffs,
    const int H,
    const int W,
    const int subset_size,
    const int method_is_lm,
    const int max_iter,
    const double tol,
    GLOBAL_MEM const double* poi_x,
    GLOBAL_MEM const double* poi_y,
    GLOBAL_MEM const double* poi_p0,
    const int n_pois,
    GLOBAL_MEM double* workspace,      // (n_pois, 9 * M)
    GLOBAL_MEM int* out_valid,
    GLOBAL_MEM double* out_p,          // (n_pois, 6)
    GLOBAL_MEM double* out_metrics,    // (n_pois, 4): zncc, residual_rms, condition, increment
    GLOBAL_MEM int* out_ints           // (n_pois, 3): iterations, converged, stop_code
) {
    const int pid = GLOBAL_ID_X;
    if (pid >= n_pois) return;

    const int h_rad = subset_size >> 1;
    const int M = subset_size * subset_size;
    const double x = poi_x[pid];
    const double y = poi_y[pid];

    if (!is_fin_f64(x) || !is_fin_f64(y) ||
        (x - h_rad) < 0.0 || (y - h_rad) < 0.0 ||
        (x + h_rad) > (double)(W - 1) || (y + h_rad) > (double)(H - 1)) {
        out_valid[pid] = 0;
        return;
    }
    const int ix = (int)rint(x);
    const int iy = (int)rint(y);
    const int is_int = (x == (double)ix) && (y == (double)iy);
    if (!is_int) {
        if ((x - h_rad) < 0.01 || (y - h_rad) < 0.01 ||
            (x + h_rad) > ((double)W - 1.01) || (y + h_rad) > ((double)H - 1.01)) {
            out_valid[pid] = 0;
            return;
        }
    }

    GLOBAL_MEM double* w_fn = workspace + ((long)pid * (long)(9 * M));
    GLOBAL_MEM double* w_sd = w_fn + M;
    GLOBAL_MEM double* w_res = w_sd + (6 * M);
    GLOBAL_MEM double* w_cand_res = w_res + M;

    double fsum = 0.0;
    for (int row = 0; row < subset_size; ++row) {
        double yf = (double)(row - h_rad);
        for (int col = 0; col < subset_size; ++col) {
            double xf = (double)(col - h_rad);
            int k = row * subset_size + col;
            double fv, fxv, fyv;
            if (is_int) {
                long off = (long)(iy - h_rad + row) * W + (ix - h_rad + col);
                fv = f_img[off];
                fxv = fx_img[off];
                fyv = fy_img[off];
            } else {
                double qy = y + yf;
                double qx = x + xf;
                fv = bspline5_eval_2d(ref_coeffs, H, W, qy, qx);
                fxv = (bspline5_eval_2d(ref_coeffs, H, W, qy, qx + 0.01) -
                       bspline5_eval_2d(ref_coeffs, H, W, qy, qx - 0.01)) * 50.0;
                fyv = (bspline5_eval_2d(ref_coeffs, H, W, qy + 0.01, qx) -
                       bspline5_eval_2d(ref_coeffs, H, W, qy - 0.01, qx)) * 50.0;
            }
            w_fn[k] = fv;
            w_sd[k * 6 + 0] = fxv;
            w_sd[k * 6 + 1] = fxv * xf;
            w_sd[k * 6 + 2] = fxv * yf;
            w_sd[k * 6 + 3] = fyv;
            w_sd[k * 6 + 4] = fyv * xf;
            w_sd[k * 6 + 5] = fyv * yf;
            fsum += fv;
        }
    }
    double fmean = fsum / (double)M;
    double fss = 0.0;
    for (int k = 0; k < M; ++k) {
        double d = w_fn[k] - fmean;
        w_fn[k] = d;
        fss += d * d;
    }
    double fnorm = sqrt(fss);
    if (!is_fin_f64(fnorm) || fnorm < 1e-8) {
        out_valid[pid] = 0;
        return;
    }
    double inv_fn = 1.0 / fnorm;
    double sd_mean[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < M; ++k) {
        w_fn[k] *= inv_fn;
        for (int c = 0; c < 6; ++c) {
            double v = w_sd[k * 6 + c] * inv_fn;
            w_sd[k * 6 + c] = v;
            sd_mean[c] += v;
        }
    }
    for (int c = 0; c < 6; ++c) sd_mean[c] /= (double)M;

    double fn_dot_sd[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < M; ++k) {
        double fnk = w_fn[k];
        for (int c = 0; c < 6; ++c) {
            double v = w_sd[k * 6 + c] - sd_mean[c];
            w_sd[k * 6 + c] = v;
            fn_dot_sd[c] += fnk * v;
        }
    }
    double hess[36];
    for (int i = 0; i < 36; ++i) hess[i] = 0.0;
    for (int k = 0; k < M; ++k) {
        double fnk = w_fn[k];
        double row_s[6];
        for (int c = 0; c < 6; ++c) {
            double v = w_sd[k * 6 + c] - fnk * fn_dot_sd[c];
            w_sd[k * 6 + c] = v;
            row_s[c] = v;
        }
        for (int r = 0; r < 6; ++r) {
            for (int c = r; c < 6; ++c) hess[r * 6 + c] += row_s[r] * row_s[c];
        }
    }
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < r; ++c) hess[r * 6 + c] = hess[c * 6 + r];
    }

    double condition = nan_f64();
    int rk0 = 0;
    sym6_cond_and_rank(hess, &condition, &rk0);
    if (!is_fin_f64(condition) || rk0 < 6) {
        out_valid[pid] = 0;
        return;
    }

    double p[6];
    for (int c = 0; c < 6; ++c) p[c] = poi_p0[pid * 6 + c];
    double cost = 0.0;
    if (!eval_subset_residual_f64(def_coeffs, H, W, subset_size, x, y, p, w_fn, w_res, &cost)) {
        out_valid[pid] = 0;
        return;
    }

    double mu = 1e-3;
    int converged = 0;
    int stop_code = 1; // max_iterations
    double increment = nan_f64();
    int iteration = 0;
    int use_forward = 0;

    for (int iter = 1; iter <= max_iter; ++iter) {
        iteration = iter;
        if (use_forward) {
            double gsum = 0.0;
            for (int row = 0; row < subset_size; ++row) {
                double yf = (double)(row - h_rad);
                for (int col = 0; col < subset_size; ++col) {
                    double xf = (double)(col - h_rad);
                    int k = row * subset_size + col;
                    double mx = x + p[0] + (1.0 + p[1]) * xf + p[2] * yf;
                    double my = y + p[3] + p[4] * xf + (1.0 + p[5]) * yf;
                    double gv = bspline5_eval_2d(def_coeffs, H, W, my, mx);
                    double gx = (bspline5_eval_2d(def_coeffs, H, W, my, mx + 0.01) -
                                 bspline5_eval_2d(def_coeffs, H, W, my, mx - 0.01)) * 50.0;
                    double gy = (bspline5_eval_2d(def_coeffs, H, W, my + 0.01, mx) -
                                 bspline5_eval_2d(def_coeffs, H, W, my - 0.01, mx)) * 50.0;
                    w_cand_res[k] = gv;
                    w_sd[k * 6 + 0] = gx;
                    w_sd[k * 6 + 1] = gx * xf;
                    w_sd[k * 6 + 2] = gx * yf;
                    w_sd[k * 6 + 3] = gy;
                    w_sd[k * 6 + 4] = gy * xf;
                    w_sd[k * 6 + 5] = gy * yf;
                    gsum += gv;
                }
            }
            double gm = gsum / (double)M;
            double gss = 0.0;
            for (int k = 0; k < M; ++k) {
                double dg = w_cand_res[k] - gm;
                w_cand_res[k] = dg;
                gss += dg * dg;
            }
            double gn = sqrt(gss);
            if (!is_fin_f64(gn) || gn < 1e-8) {
                stop_code = 4; // ill_conditioned_forward_hessian
                break;
            }
            double inv_gn = 1.0 / gn;
            double fsm[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int k = 0; k < M; ++k) {
                w_cand_res[k] *= inv_gn;
                for (int c = 0; c < 6; ++c) {
                    double v = w_sd[k * 6 + c] * inv_gn;
                    w_sd[k * 6 + c] = v;
                    fsm[c] += v;
                }
            }
            for (int c = 0; c < 6; ++c) fsm[c] /= (double)M;
            double fdot[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int k = 0; k < M; ++k) {
                double ngk = w_cand_res[k];
                for (int c = 0; c < 6; ++c) {
                    double v = w_sd[k * 6 + c] - fsm[c];
                    w_sd[k * 6 + c] = v;
                    fdot[c] += ngk * v;
                }
            }
            for (int i = 0; i < 36; ++i) hess[i] = 0.0;
            for (int k = 0; k < M; ++k) {
                double ngk = w_cand_res[k];
                double rs[6];
                for (int c = 0; c < 6; ++c) {
                    double v = w_sd[k * 6 + c] - ngk * fdot[c];
                    w_sd[k * 6 + c] = v;
                    rs[c] = v;
                }
                for (int r = 0; r < 6; ++r) {
                    for (int c = r; c < 6; ++c) hess[r * 6 + c] += rs[r] * rs[c];
                }
            }
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < r; ++c) hess[r * 6 + c] = hess[c * 6 + r];
            }
            double cur_cond = nan_f64();
            int cur_rk = 0;
            sym6_cond_and_rank(hess, &cur_cond, &cur_rk);
            if (!is_fin_f64(cur_cond) || cur_cond > condition) condition = cur_cond;
            if (!is_fin_f64(cur_cond) || cur_rk < 6) {
                stop_code = 4; // ill_conditioned_forward_hessian
                break;
            }
        }

        double neg_rhs[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (int k = 0; k < M; ++k) {
            double rv = w_res[k];
            for (int c = 0; c < 6; ++c) neg_rhs[c] -= w_sd[k * 6 + c] * rv;
        }

        double undamped[6];
        if (!solve_linear6(hess, neg_rhs, undamped)) {
            stop_code = 5; // hessian_solve_failure
            break;
        }
        double sw0 = undamped[0];
        double sw1 = undamped[1] * (double)h_rad;
        double sw2 = undamped[2] * (double)h_rad;
        double sw3 = undamped[3];
        double sw4 = undamped[4] * (double)h_rad;
        double sw5 = undamped[5] * (double)h_rad;
        double unorm = sqrt(sw0*sw0 + sw1*sw1 + sw2*sw2 + sw3*sw3 + sw4*sw4 + sw5*sw5);
        if (unorm <= tol) {
            stop_code = use_forward ? 3 : 2;
            converged = 1;
            increment = unorm;
            break;
        }

        int accepted = 0;
        int last_trial = 0;
        int fatal_trial = 0;
        for (int trial = 0; trial < 12; ++trial) {
            last_trial = trial;
            double dp[6];
            if (method_is_lm) {
                double H_lm[36];
                for (int r = 0; r < 6; ++r) {
                    for (int c = 0; c < 6; ++c) H_lm[r * 6 + c] = hess[r * 6 + c];
                    H_lm[r * 6 + r] += mu * hess[r * 6 + r];
                }
                if (!solve_linear6(H_lm, neg_rhs, dp)) {
                    stop_code = 5;
                    fatal_trial = 1;
                    break;
                }
            } else {
                double sc = ldexp(1.0, -trial);
                for (int c = 0; c < 6; ++c) dp[c] = undamped[c] * sc;
            }
            double dw0 = dp[0];
            double dw1 = dp[1] * (double)h_rad;
            double dw2 = dp[2] * (double)h_rad;
            double dw3 = dp[3];
            double dw4 = dp[4] * (double)h_rad;
            double dw5 = dp[5] * (double)h_rad;
            increment = sqrt(dw0*dw0 + dw1*dw1 + dw2*dw2 + dw3*dw3 + dw4*dw4 + dw5*dw5);
            if (!is_fin_f64(increment)) {
                stop_code = 6;
                fatal_trial = 1;
                break;
            }
            double cand[6];
            int cand_ok = 1;
            if (use_forward) {
                for (int c = 0; c < 6; ++c) cand[c] = p[c] - dp[c];
            } else {
                cand_ok = compose_warp_inv6(p, dp, cand);
            }
            if (cand_ok) {
                double next_cost = 0.0;
                if (eval_subset_residual_f64(def_coeffs, H, W, subset_size, x, y, cand, w_fn, w_cand_res, &next_cost)) {
                    if (next_cost <= cost + 1e-14) {
                        for (int c = 0; c < 6; ++c) p[c] = cand[c];
                        for (int k = 0; k < M; ++k) w_res[k] = w_cand_res[k];
                        cost = next_cost;
                        accepted = 1;
                        mu = fmax(mu / 3.0, 1e-10);
                        break;
                    }
                }
            }
            if (method_is_lm) mu *= 10.0;
        }
        if (!use_forward && (!accepted || last_trial >= 3)) {
            use_forward = 1;
            mu = 1e-3;
            stop_code = 1;
            continue;
        }
        if (fatal_trial) break;
        if (!accepted) {
            stop_code = 7; // no_descent_step
            break;
        }
    }

    out_valid[pid] = 1;
    for (int c = 0; c < 6; ++c) out_p[pid * 6 + c] = p[c];
    out_metrics[pid * 4 + 0] = 1.0 - 0.5 * cost;
    out_metrics[pid * 4 + 1] = sqrt(cost / (double)M);
    out_metrics[pid * 4 + 2] = condition;
    out_metrics[pid * 4 + 3] = increment;
    out_ints[pid * 3 + 0] = iteration;
    out_ints[pid * 3 + 1] = converged;
    out_ints[pid * 3 + 2] = stop_code;
}

#ifdef __OPENCL_VERSION__
// One-sided Jacobi SVD for m x k matrix (m <= 49, k <= 6)
NOINLINE_FN void svd_lstsq_2rhs(
    const double* A_in,
    const double* y_u,
    const double* y_v,
    int m,
    int k,
    double* out_coef_u,
    double* out_coef_v,
    double* out_cond,
    int* out_rank,
    double* out_cov_11_22
) {
    double U[49 * 6];
    double V[36];
    for (int i = 0; i < m * k; ++i) U[i] = A_in[i];
    for (int r = 0; r < k; ++r) {
        for (int c = 0; c < k; ++c) V[r * k + c] = (r == c) ? 1.0 : 0.0;
    }

    for (int sweep = 0; sweep < 18; ++sweep) {
        int changed = 0;
        for (int p = 0; p < k - 1; ++p) {
            for (int q = p + 1; q < k; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int r = 0; r < m; ++r) {
                    double up = U[r * k + p];
                    double uq = U[r * k + q];
                    app += up * up;
                    aqq += uq * uq;
                    apq += up * uq;
                }
                if (fabs(apq) <= 1e-15 * sqrt(app * aqq)) continue;
                changed = 1;
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                for (int r = 0; r < m; ++r) {
                    double up = U[r * k + p];
                    double uq = U[r * k + q];
                    U[r * k + p] = c * up - s * uq;
                    U[r * k + q] = s * up + c * uq;
                }
                for (int r = 0; r < k; ++r) {
                    double vp = V[r * k + p];
                    double vq = V[r * k + q];
                    V[r * k + p] = c * vp - s * vq;
                    V[r * k + q] = s * vp + c * vq;
                }
            }
        }
        if (!changed) break;
    }

    double sigma[6];
    double smax = 0.0;
    double smin = inf_f64();
    for (int j = 0; j < k; ++j) {
        double ss = 0.0;
        for (int r = 0; r < m; ++r) {
            double v = U[r * k + j];
            ss += v * v;
        }
        double sj = sqrt(ss);
        sigma[j] = sj;
        if (!is_fin_f64(sj)) {
            *out_cond = nan_f64();
            *out_rank = 0;
            return;
        }
        if (sj > smax) smax = sj;
        if (sj < smin) smin = sj;
    }
    double rtol = (double)((m > k) ? m : k) * 2.220446049250313e-16 * smax;
    int rk = 0;
    for (int j = 0; j < k; ++j) {
        if (sigma[j] > rtol) rk += 1;
    }
    *out_rank = rk;
    *out_cond = (smin > 0.0) ? (smax / smin) : inf_f64();

    for (int c = 0; c < k; ++c) {
        out_coef_u[c] = 0.0;
        out_coef_v[c] = 0.0;
    }
    double c11 = 0.0;
    double c22 = 0.0;
    for (int j = 0; j < k; ++j) {
        if (sigma[j] <= rtol) continue;
        double inv_s2 = 1.0 / (sigma[j] * sigma[j]);
        double dot_u = 0.0;
        double dot_v = 0.0;
        for (int r = 0; r < m; ++r) {
            double uj = U[r * k + j];
            dot_u += uj * y_u[r];
            dot_v += uj * y_v[r];
        }
        double su = dot_u * inv_s2;
        double sv = dot_v * inv_s2;
        for (int c = 0; c < k; ++c) {
            double vcj = V[c * k + j];
            out_coef_u[c] += vcj * su;
            out_coef_v[c] += vcj * sv;
        }
        if (k >= 3) {
            c11 += V[1 * k + j] * V[1 * k + j] * inv_s2;
            c22 += V[2 * k + j] * V[2 * k + j] * inv_s2;
        }
    }
    out_cov_11_22[0] = c11;
    out_cov_11_22[1] = c22;
}

NOINLINE_FN double median_small(double* buf, int n) {
    for (int i = 1; i < n; ++i) {
        double key = buf[i];
        int j = i - 1;
        while (j >= 0 && buf[j] > key) {
            buf[j + 1] = buf[j];
            j -= 1;
        }
        buf[j + 1] = key;
    }
    if (n & 1) return buf[n >> 1];
    return 0.5 * (buf[(n >> 1) - 1] + buf[n >> 1]);
}

// 3) Batched local polynomial Tukey-IRLS strain gauge (1 thread per POI, win <= 7)
KERNEL_FN void batched_local_strain_f64(
    GLOBAL_MEM const double* X,
    GLOBAL_MEM const double* Y,
    GLOBAL_MEM const double* U,
    GLOBAL_MEM const double* V,
    const int ny,
    const int nx,
    const int h_rad,
    const int degree,
    const int robust,
    const double max_cond,
    GLOBAL_MEM double* out_fields,
    GLOBAL_MEM int* out_ints
) {
    const int idx = GLOBAL_ID_X;
    const int total = ny * nx;
    if (idx >= total) return;

    const int i = idx / nx;
    const int j = idx - i * nx;
    const double nan_v = nan_f64();

    GLOBAL_MEM double* fdst = out_fields + ((long)idx * 17);
    for (int c = 0; c < 17; ++c) fdst[c] = (c == 12) ? 0.0 : nan_v;
    out_ints[idx * 4 + 0] = 0;
    out_ints[idx * 4 + 1] = 0;
    out_ints[idx * 4 + 2] = 0;
    out_ints[idx * 4 + 3] = 1;

    const double u_c = U[idx];
    const double v_c = V[idx];
    const double x_c = X[idx];
    const double y_c = Y[idx];
    if (!is_fin_f64(u_c) || !is_fin_f64(v_c)) return;

    const int i0 = (i - h_rad > 0) ? (i - h_rad) : 0;
    const int i1 = (i + h_rad + 1 < ny) ? (i + h_rad + 1) : ny;
    const int j0 = (j - h_rad > 0) ? (j - h_rad) : 0;
    const int j1 = (j + h_rad + 1 < nx) ? (j + h_rad + 1) : nx;
    const int wh = i1 - i0;
    const int ww = j1 - j0;
    const int wtot = wh * ww;

    unsigned char ok_grid[49];
    unsigned char vis_grid[49];
    int queue_arr[49];
    for (int r = 0; r < wh; ++r) {
        for (int c = 0; c < ww; ++c) {
            int gidx = (i0 + r) * nx + (j0 + c);
            int is_ok = is_fin_f64(U[gidx]) && is_fin_f64(V[gidx]) && is_fin_f64(X[gidx]) && is_fin_f64(Y[gidx]);
            ok_grid[r * ww + c] = (unsigned char)is_ok;
            vis_grid[r * ww + c] = 0;
        }
    }

    int cpos = (i - i0) * ww + (j - j0);
    if (ok_grid[cpos]) {
        int qh = 0, qt = 0;
        queue_arr[qt++] = cpos;
        vis_grid[cpos] = 1;
        while (qh < qt) {
            int cur = queue_arr[qh++];
            int rr = cur / ww;
            int rc = cur - rr * ww;
            if (rr > 0 && ok_grid[(rr - 1) * ww + rc] && !vis_grid[(rr - 1) * ww + rc]) {
                vis_grid[(rr - 1) * ww + rc] = 1;
                queue_arr[qt++] = (rr - 1) * ww + rc;
            }
            if (rr + 1 < wh && ok_grid[(rr + 1) * ww + rc] && !vis_grid[(rr + 1) * ww + rc]) {
                vis_grid[(rr + 1) * ww + rc] = 1;
                queue_arr[qt++] = (rr + 1) * ww + rc;
            }
            if (rc > 0 && ok_grid[rr * ww + (rc - 1)] && !vis_grid[rr * ww + (rc - 1)]) {
                vis_grid[rr * ww + (rc - 1)] = 1;
                queue_arr[qt++] = rr * ww + (rc - 1);
            }
            if (rc + 1 < ww && ok_grid[rr * ww + (rc + 1)] && !vis_grid[rr * ww + (rc + 1)]) {
                vis_grid[rr * ww + (rc + 1)] = 1;
                queue_arr[qt++] = rr * ww + (rc + 1);
            }
        }
    }

    double dx_arr[49];
    double dy_arr[49];
    double us_arr[49];
    double vs_arr[49];
    int count = 0;
    double scale = 1.0;
    for (int pos = 0; pos < wtot; ++pos) {
        if (!vis_grid[pos]) continue;
        int rr = pos / ww;
        int rc = pos - rr * ww;
        int gidx = (i0 + rr) * nx + (j0 + rc);
        double rx = X[gidx] - x_c;
        double ry = Y[gidx] - y_c;
        if (fabs(rx) > scale) scale = fabs(rx);
        if (fabs(ry) > scale) scale = fabs(ry);
        dx_arr[count] = rx;
        dy_arr[count] = ry;
        us_arr[count] = U[gidx];
        vs_arr[count] = V[gidx];
        count += 1;
    }
    out_ints[idx * 4 + 1] = count;
    if (count < 6) {
        out_ints[idx * 4 + 3] = 2;
        return;
    }

    double inv_scale = 1.0 / scale;
    for (int p = 0; p < count; ++p) {
        dx_arr[p] *= inv_scale;
        dy_arr[p] *= inv_scale;
    }

    double A3[49 * 3];
    for (int p = 0; p < count; ++p) {
        A3[p * 3 + 0] = 1.0;
        A3[p * 3 + 1] = dx_arr[p];
        A3[p * 3 + 2] = dy_arr[p];
    }

    int eff_deg = 1;
    int ncol = 3;
    double A[49 * 6];
    for (int p = 0; p < count * 3; ++p) A[p] = A3[p];

    if (degree == 2 && count >= 9) {
        double A6[49 * 6];
        for (int p = 0; p < count; ++p) {
            double x1 = dx_arr[p];
            double y1 = dy_arr[p];
            A6[p * 6 + 0] = 1.0;
            A6[p * 6 + 1] = x1;
            A6[p * 6 + 2] = y1;
            A6[p * 6 + 3] = x1 * x1;
            A6[p * 6 + 4] = x1 * y1;
            A6[p * 6 + 5] = y1 * y1;
        }
        double cu6[6], cv6[6], cond6 = 0.0, cov6[2];
        int rk6 = 0;
        svd_lstsq_2rhs(A6, us_arr, vs_arr, count, 6, cu6, cv6, &cond6, &rk6, cov6);
        if (rk6 == 6) {
            double cu3[6], cv3[6], cond3 = 0.0, cov3[2];
            int rk3 = 0;
            svd_lstsq_2rhs(A3, us_arr, vs_arr, count, 3, cu3, cv3, &cond3, &rk3, cov3);
            double lin_rss = 0.0;
            double quad_rss = 0.0;
            for (int p = 0; p < count; ++p) {
                double ru3 = us_arr[p] - (A3[p*3+0]*cu3[0] + A3[p*3+1]*cu3[1] + A3[p*3+2]*cu3[2]);
                double rv3 = vs_arr[p] - (A3[p*3+0]*cv3[0] + A3[p*3+1]*cv3[1] + A3[p*3+2]*cv3[2]);
                lin_rss += ru3 * ru3 + rv3 * rv3;
                double pu6 = 0.0, pv6 = 0.0;
                for (int c = 0; c < 6; ++c) {
                    pu6 += A6[p * 6 + c] * cu6[c];
                    pv6 += A6[p * 6 + c] * cv6[c];
                }
                double ru6 = us_arr[p] - pu6;
                double rv6 = vs_arr[p] - pv6;
                quad_rss += ru6 * ru6 + rv6 * rv6;
            }
            double denom_f = fmax(quad_rss / (double)(count - 6), 1e-18);
            double curv_f = (fmax(0.0, lin_rss - quad_rss) / 3.0) / denom_f;
            if (curv_f > 6.0) {
                eff_deg = 2;
                ncol = 6;
                for (int p = 0; p < count * 6; ++p) A[p] = A6[p];
            }
        }
    }

    double au[6], av[6], cond_init = nan_f64(), cov_diag[2];
    int rk_init = 0;
    svd_lstsq_2rhs(A, us_arr, vs_arr, count, ncol, au, av, &cond_init, &rk_init, cov_diag);
    if (rk_init < ncol) {
        out_ints[idx * 4 + 3] = 3;
        return;
    }
    if (!is_fin_f64(cond_init)) {
        out_ints[idx * 4 + 3] = 4;
        return;
    }
    fdst[10] = cond_init;
    if (cond_init > max_cond) {
        out_ints[idx * 4 + 3] = 5;
        return;
    }

    double weights[49];
    for (int p = 0; p < count; ++p) weights[p] = 1.0;

    if (robust) {
        double res_u[49], res_v[49], sort_buf[49];
        double Aw[49 * 6], uw[49], vw[49], prop[49];
        for (int it = 0; it < 5; ++it) {
            for (int p = 0; p < count; ++p) {
                double pu = 0.0, pv = 0.0;
                for (int c = 0; c < ncol; ++c) {
                    pu += A[p * ncol + c] * au[c];
                    pv += A[p * ncol + c] * av[c];
                }
                res_u[p] = us_arr[p] - pu;
                res_v[p] = vs_arr[p] - pv;
            }
            for (int p = 0; p < count; ++p) sort_buf[p] = res_u[p];
            double med_u = median_small(sort_buf, count);
            for (int p = 0; p < count; ++p) sort_buf[p] = fabs(res_u[p] - med_u);
            double mad_u = 1.4826 * median_small(sort_buf, count);

            for (int p = 0; p < count; ++p) sort_buf[p] = res_v[p];
            double med_v = median_small(sort_buf, count);
            for (int p = 0; p < count; ++p) sort_buf[p] = fabs(res_v[p] - med_v);
            double mad_v = 1.4826 * median_small(sort_buf, count);

            double noise = fmax(1e-6, fmax(mad_u, mad_v));
            double inv_8n = 1.0 / (8.0 * noise);
            int n_active = 0;
            for (int p = 0; p < count; ++p) {
                double rad = sqrt(res_u[p] * res_u[p] + res_v[p] * res_v[p]) * inv_8n;
                double t = 1.0 - rad * rad;
                if (t < 0.0) t = 0.0;
                if (t > 1.0) t = 1.0;
                double w_p = t * t;
                prop[p] = w_p;
                if (w_p > 0.05) n_active += 1;
            }
            if (n_active < ncol + 3) break;
            for (int p = 0; p < count; ++p) {
                double rw = sqrt(prop[p]);
                for (int c = 0; c < ncol; ++c) Aw[p * ncol + c] = A[p * ncol + c] * rw;
                uw[p] = us_arr[p] * rw;
                vw[p] = vs_arr[p] * rw;
            }
            double cand_au[6], cand_av[6], cand_cond = nan_f64(), cand_cov[2];
            int cand_rk = 0;
            svd_lstsq_2rhs(Aw, uw, vw, count, ncol, cand_au, cand_av, &cand_cond, &cand_rk, cand_cov);
            if (cand_rk < ncol) break;
            for (int p = 0; p < count; ++p) weights[p] = prop[p];
            for (int c = 0; c < ncol; ++c) {
                au[c] = cand_au[c];
                av[c] = cand_av[c];
            }
        }
    }

    for (int c = 0; c < ncol; ++c) {
        if (!is_fin_f64(au[c]) || !is_fin_f64(av[c])) {
            out_ints[idx * 4 + 3] = 7;
            return;
        }
    }

    double Aw_final[49 * 6], dummy_z[49], dummy_u[6], dummy_v[6];
    double w_sum = 0.0;
    for (int p = 0; p < count; ++p) {
        double rw = sqrt(weights[p]);
        w_sum += weights[p];
        dummy_z[p] = 0.0;
        for (int c = 0; c < ncol; ++c) Aw_final[p * ncol + c] = A[p * ncol + c] * rw;
    }
    double w_cond = nan_f64(), w_cov[2];
    int w_rk = 0;
    svd_lstsq_2rhs(Aw_final, dummy_z, dummy_z, count, ncol, dummy_u, dummy_v, &w_cond, &w_rk, w_cov);
    fdst[10] = w_cond;
    if (!is_fin_f64(w_cond) || w_cond > max_cond) {
        out_ints[idx * 4 + 3] = 5;
        return;
    }

    double sum_r2 = 0.0;
    double var_u = 0.0;
    double var_v = 0.0;
    for (int p = 0; p < count; ++p) {
        double pu = 0.0, pv = 0.0;
        for (int c = 0; c < ncol; ++c) {
            pu += A[p * ncol + c] * au[c];
            pv += A[p * ncol + c] * av[c];
        }
        double ru = pu - us_arr[p];
        double rv = pv - vs_arr[p];
        sum_r2 += ru * ru + rv * rv;
        var_u += weights[p] * ru * ru;
        var_v += weights[p] * rv * rv;
    }
    fdst[11] = sqrt(sum_r2 / (double)(2 * count));

    double du_dx = au[1] * inv_scale;
    double du_dy = au[2] * inv_scale;
    double dv_dx = av[1] * inv_scale;
    double dv_dy = av[2] * inv_scale;
    fdst[6] = du_dx;
    fdst[7] = du_dy;
    fdst[8] = dv_dx;
    fdst[9] = dv_dy;
    fdst[12] = w_sum;
    out_ints[idx * 4 + 2] = eff_deg;

    double dof = fmax(w_sum - (double)ncol, 1.0);
    var_u /= dof;
    var_v /= dof;
    fdst[13] = sqrt(fmax(0.0, w_cov[0] * var_u)) * inv_scale;
    fdst[14] = sqrt(fmax(0.0, w_cov[1] * var_u)) * inv_scale;
    fdst[15] = sqrt(fmax(0.0, w_cov[0] * var_v)) * inv_scale;
    fdst[16] = sqrt(fmax(0.0, w_cov[1] * var_v)) * inv_scale;

    double Fxx = 1.0 + du_dx;
    double Fxy = du_dy;
    double Fyx = dv_dx;
    double Fyy = 1.0 + dv_dy;
    double detF = Fxx * Fyy - Fxy * Fyx;
    double fscale = fmax(1.0, fmax(fmax(fabs(Fxx), fabs(Fxy)), fmax(fabs(Fyx), fabs(Fyy))));
    double entry_error = 16.0 * 2.220446049250313e-16 * fscale;
    double roundoff = entry_error * (fabs(Fxx) + fabs(Fxy) + fabs(Fyx) + fabs(Fyy)) + 2.0 * entry_error * entry_error;
    if (!is_fin_f64(detF) || !(detF > roundoff)) {
        out_ints[idx * 4 + 3] = 8;
        return;
    }

    double Exx = 0.5 * (Fxx * Fxx + Fyx * Fyx - 1.0);
    double Eyy = 0.5 * (Fxy * Fxy + Fyy * Fyy - 1.0);
    double Exy = 0.5 * (Fxx * Fxy + Fyx * Fyy);
    double exx = du_dx;
    double eyy = dv_dy;
    double exy = 0.5 * (du_dy + dv_dx);
    if (!is_fin_f64(Exx) || !is_fin_f64(Eyy) || !is_fin_f64(Exy) ||
        !is_fin_f64(exx) || !is_fin_f64(eyy) || !is_fin_f64(exy)) {
        out_ints[idx * 4 + 3] = 9;
        return;
    }

    fdst[0] = Exx;
    fdst[1] = Eyy;
    fdst[2] = Exy;
    fdst[3] = exx;
    fdst[4] = eyy;
    fdst[5] = exy;
    out_ints[idx * 4 + 0] = 1;
    out_ints[idx * 4 + 3] = 0;
}

KERNEL_FN void batched_displacement_outliers_f64(
    GLOBAL_MEM const double* X,
    GLOBAL_MEM const double* Y,
    GLOBAL_MEM const double* U,
    GLOBAL_MEM const double* V,
    const int ny,
    const int nx,
    const double threshold_px,
    GLOBAL_MEM int* out_rejected
) {
    const int idx = GLOBAL_ID_X;
    if (idx >= ny * nx) return;
    out_rejected[idx] = 0;
    const double uc = U[idx];
    const double vc = V[idx];
    const double xc = X[idx];
    const double yc = Y[idx];
    if (!is_fin_f64(uc) || !is_fin_f64(vc)) return;

    const int i = idx / nx;
    const int j = idx - i * nx;
    const int i0 = (i - 2 > 0) ? (i - 2) : 0;
    const int i1 = (i + 3 < ny) ? (i + 3) : ny;
    const int j0 = (j - 2 > 0) ? (j - 2) : 0;
    const int j1 = (j + 3 < nx) ? (j + 3) : nx;
    const int wh = i1 - i0;
    const int ww = j1 - j0;

    unsigned char ok_g[25];
    unsigned char vis_g[25];
    int q_arr[25];
    for (int r = 0; r < wh; ++r) {
        for (int c = 0; c < ww; ++c) {
            int gidx = (i0 + r) * nx + (j0 + c);
            ok_g[r * ww + c] = (unsigned char)(is_fin_f64(U[gidx]) && is_fin_f64(V[gidx]));
            vis_g[r * ww + c] = 0;
        }
    }
    int cpos = (i - i0) * ww + (j - j0);
    if (ok_g[cpos]) {
        int qh = 0, qt = 0;
        q_arr[qt++] = cpos;
        vis_g[cpos] = 1;
        while (qh < qt) {
            int cur = q_arr[qh++];
            int rr = cur / ww;
            int rc = cur - rr * ww;
            if (rr > 0 && ok_g[(rr - 1) * ww + rc] && !vis_g[(rr - 1) * ww + rc]) { vis_g[(rr - 1) * ww + rc] = 1; q_arr[qt++] = (rr - 1) * ww + rc; }
            if (rr + 1 < wh && ok_g[(rr + 1) * ww + rc] && !vis_g[(rr + 1) * ww + rc]) { vis_g[(rr + 1) * ww + rc] = 1; q_arr[qt++] = (rr + 1) * ww + rc; }
            if (rc > 0 && ok_g[rr * ww + (rc - 1)] && !vis_g[rr * ww + (rc - 1)]) { vis_g[rr * ww + (rc - 1)] = 1; q_arr[qt++] = rr * ww + (rc - 1); }
            if (rc + 1 < ww && ok_g[rr * ww + (rc + 1)] && !vis_g[rr * ww + (rc + 1)]) { vis_g[rr * ww + (rc + 1)] = 1; q_arr[qt++] = rr * ww + (rc + 1); }
        }
    }
    vis_g[cpos] = 0; // leave-one-out

    double dx_a[25], dy_a[25], us_a[25], vs_a[25];
    int count = 0;
    double scale = 1.0;
    for (int pos = 0; pos < wh * ww; ++pos) {
        if (!vis_g[pos]) continue;
        int rr = pos / ww;
        int rc = pos - rr * ww;
        int gidx = (i0 + rr) * nx + (j0 + rc);
        double rx = X[gidx] - xc;
        double ry = Y[gidx] - yc;
        if (fabs(rx) > scale) scale = fabs(rx);
        if (fabs(ry) > scale) scale = fabs(ry);
        dx_a[count] = rx;
        dy_a[count] = ry;
        us_a[count] = U[gidx];
        vs_a[count] = V[gidx];
        count += 1;
    }
    if (count < 12) return;

    double A[25 * 6];
    double inv_s = 1.0 / scale;
    for (int p = 0; p < count; ++p) {
        double x1 = dx_a[p] * inv_s;
        double y1 = dy_a[p] * inv_s;
        A[p * 6 + 0] = 1.0;
        A[p * 6 + 1] = x1;
        A[p * 6 + 2] = y1;
        A[p * 6 + 3] = x1 * x1;
        A[p * 6 + 4] = x1 * y1;
        A[p * 6 + 5] = y1 * y1;
    }
    double fu[6], fv[6], cond = 0.0, cov[2];
    int rk = 0;
    svd_lstsq_2rhs(A, us_a, vs_a, count, 6, fu, fv, &cond, &rk, cov);
    if (rk < 6) return;

    double res_n[25], sbuf[25], Aw[25 * 6], uw[25], vw[25];
    double noise = 0.001;
    double med_r = 0.0;
    for (int it = 0; it < 4; ++it) {
        for (int p = 0; p < count; ++p) {
            double pu = 0.0, pv = 0.0;
            for (int c = 0; c < 6; ++c) { pu += A[p * 6 + c] * fu[c]; pv += A[p * 6 + c] * fv[c]; }
            double du = us_a[p] - pu;
            double dv = vs_a[p] - pv;
            res_n[p] = sqrt(du * du + dv * dv);
            sbuf[p] = res_n[p];
        }
        med_r = median_small(sbuf, count);
        for (int p = 0; p < count; ++p) sbuf[p] = fabs(res_n[p] - med_r);
        noise = fmax(0.001, 1.4826 * median_small(sbuf, count));
        for (int p = 0; p < count; ++p) {
            double w = fmin(1.0, (3.0 * noise) / fmax(res_n[p], 1e-6));
            double rw = sqrt(w);
            for (int c = 0; c < 6; ++c) Aw[p * 6 + c] = A[p * 6 + c] * rw;
            uw[p] = us_a[p] * rw;
            vw[p] = vs_a[p] * rw;
        }
        svd_lstsq_2rhs(Aw, uw, vw, count, 6, fu, fv, &cond, &rk, cov);
    }
    double err_u = uc - fu[0];
    double err_v = vc - fv[0];
    double pred_err = sqrt(err_u * err_u + err_v * err_v);
    double gate = fmax(threshold_px, fmax(6.0 * noise, 3.0 * med_r));
    out_rejected[idx] = (pred_err > gate) ? 1 : 0;
}
#endif

// 4) 1D Virtual Extensometer 2D ZNCC template correlation surface
KERNEL_FN void template_zncc_2d_f64(
    GLOBAL_MEM const double* search_img,
    const int sh,
    const int sw,
    GLOBAL_MEM const double* tpl_zero_mean,
    const int th,
    const int tw,
    const double tpl_ss,
    GLOBAL_MEM float* out_corr
) {
    const int cw = sw - tw + 1;
    const int ch = sh - th + 1;
    const int idx = GLOBAL_ID_X;
    if (idx >= ch * cw) return;
    const int py = idx / cw;
    const int px = idx - py * cw;
    const int n_tpl = th * tw;

    double p_sum = 0.0;
    for (int dy = 0; dy < th; ++dy) {
        GLOBAL_MEM const double* srow = search_img + (long)(py + dy) * sw + px;
        for (int dx = 0; dx < tw; ++dx) p_sum += srow[dx];
    }
    const double p_mean = p_sum / (double)n_tpl;
    double num = 0.0;
    double p_ss = 0.0;
    for (int dy = 0; dy < th; ++dy) {
        GLOBAL_MEM const double* srow = search_img + (long)(py + dy) * sw + px;
        GLOBAL_MEM const double* trow = tpl_zero_mean + (long)dy * tw;
        for (int dx = 0; dx < tw; ++dx) {
            double dp_v = srow[dx] - p_mean;
            num += trow[dx] * dp_v;
            p_ss += dp_v * dp_v;
        }
    }
    double den = sqrt(tpl_ss) * sqrt(p_ss);
    out_corr[idx] = (is_fin_f64(den) && is_fin_f64(num) && den > 1e-15) ? (float)(num / den) : 0.0f;
}

#ifndef __OPENCL_VERSION__
}
#endif
"""

_CUPY_CACHE: dict[str, Any] = {}
_OPENCL_CACHE: dict[tuple[int, int], tuple[Any, Any, dict[str, Any], threading.RLock]] = {}

_STOP_REASON_MAP = {
    0: "refine_failed",
    1: "max_iterations",
    2: "converged_all_affine_increment",
    3: "converged_forward_affine_increment",
    4: "ill_conditioned_forward_hessian",
    5: "hessian_solve_failure",
    6: "nonfinite_increment",
    7: "no_descent_step",
}

_STRAIN_REASON_MAP = {
    0: "",
    1: "INVALID_CENTER",
    2: "INSUFFICIENT_NEIGHBORS",
    3: "RANK_DEFICIENT",
    4: "FIT_CONDITION_FAILURE",
    5: "ILL_CONDITIONED_FIT",
    6: "FIT_FAILURE",
    7: "NONFINITE_FIT",
    8: "NONPOSITIVE_JACOBIAN",
    9: "NONFINITE_STRAIN",
}


def _get_cupy_kernels() -> dict[str, Any]:
    import cupy as cp

    dev_id = int(cp.cuda.runtime.getDevice())
    cache_key = f"kernels:{dev_id}"
    with _CUPY_CACHE_LOCK:
        cached = _CUPY_CACHE.get(cache_key)
        if cached is not None:
            return cached

        mod = cp.RawModule(code=_PORTABLE_DIC_KERNELS_SRC)
        kernels = {
            "zncc_prep": mod.get_function("zncc_pois_prep_f64"),
            "zncc_cells": mod.get_function("zncc_pois_cells_f64"),
            "ic_refine": mod.get_function("batched_ic_refine_f64"),
            "template_zncc": mod.get_function("template_zncc_2d_f64"),
        }
        _CUPY_CACHE[cache_key] = kernels
        return kernels


def _get_opencl_kernels(plat_idx: int, dev_idx: int):
    key = (plat_idx, dev_idx)
    with _OPENCL_CACHE_LOCK:
        cached = _OPENCL_CACHE.get(key)
        if cached is not None:
            return cached
        import pyopencl as cl

        plat = cl.get_platforms()[plat_idx]
        dev = plat.get_devices(device_type=cl.device_type.GPU)[dev_idx]
        ctx = cl.Context([dev])
        queue = cl.CommandQueue(ctx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prg = cl.Program(ctx, _PORTABLE_DIC_KERNELS_SRC).build()
            kernels = {
                "zncc_prep": cl.Kernel(prg, "zncc_pois_prep_f64"),
                "zncc_cells": cl.Kernel(prg, "zncc_pois_cells_f64"),
                "ic_refine": cl.Kernel(prg, "batched_ic_refine_f64"),
                "local_strain": cl.Kernel(prg, "batched_local_strain_f64"),
                "outliers": cl.Kernel(prg, "batched_displacement_outliers_f64"),
                "template_zncc": cl.Kernel(prg, "template_zncc_2d_f64"),
            }
        if len(_OPENCL_CACHE) >= _OPENCL_CACHE_MAX:
            _OPENCL_CACHE.pop(next(iter(_OPENCL_CACHE)))
        entry = (ctx, queue, kernels, threading.RLock())
        _OPENCL_CACHE[key] = entry
        return entry


def gpu_match_template_2d(
    search_img: np.ndarray,
    template: np.ndarray,
    *,
    device: str | None = None,
) -> np.ndarray | None:
    """Compute 2D TM_CCOEFF_NORMED surface on discrete GPU for 1D ROI tracking."""
    pref = resolve_device_preference(device)
    s_f64 = _as_2d_f64(search_img, "search_img")
    t_f64 = _as_2d_f64(template, "template")
    sh, sw = s_f64.shape
    th, tw = t_f64.shape
    if sh == 0 or sw == 0 or th == 0 or tw == 0 or sh < th or sw < tw:
        return None
    if not np.isfinite(s_f64).all() or not np.isfinite(t_f64).all():
        return None

    t_zero = np.ascontiguousarray(t_f64 - np.mean(t_f64), dtype=np.float64)
    t_ss = float(np.sum(t_zero * t_zero))
    if not np.isfinite(t_ss) or t_ss <= 1e-18:
        return None
    info = get_gpu_backend(device, require_fp64=True)
    if info.backend == "cpu":
        return None
    ch = sh - th + 1
    cw = sw - tw + 1
    total = ch * cw

    if info.backend == "cupy":
        import cupy as cp

        try:
            kern = _get_cupy_kernels()["template_zncc"]
            d_s = cp.asarray(s_f64)
            d_t = cp.asarray(t_zero)
            d_out = cp.empty((ch, cw), dtype=cp.float32)
            block = 256
            grid = (total + block - 1) // block
            kern(
                (grid,),
                (block,),
                (d_s, np.int32(sh), np.int32(sw), d_t, np.int32(th), np.int32(tw), np.float64(t_ss), d_out),
            )
            return cp.asnumpy(d_out)
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_cupy_oom_error(exc, cp) or (pref == "auto" and _is_cupy_expected_error(exc, cp)):
                return None
            raise

    if info.backend == "opencl" and info.platform_index is not None and info.device_index is not None:
        import pyopencl as cl

        try:
            ctx, queue, kernels, cl_lock = _get_opencl_kernels(info.platform_index, info.device_index)
            mf = cl.mem_flags
            out = np.empty((ch, cw), dtype=np.float32)
            with cl_lock:
                d_s = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=s_f64)
                d_t = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=t_zero)
                d_out = cl.Buffer(ctx, mf.WRITE_ONLY, out.nbytes)
                block = 128
                gsize = ((total + block - 1) // block) * block
                kernels["template_zncc"](
                    queue,
                    (gsize,),
                    (block,),
                    d_s,
                    np.int32(sh),
                    np.int32(sw),
                    d_t,
                    np.int32(th),
                    np.int32(tw),
                    np.float64(t_ss),
                    d_out,
                )
                cl.enqueue_copy(queue, out, d_out).wait()
            return out
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_opencl_oom_error(exc, cl) or (pref == "auto" and _is_opencl_expected_error(exc, cl)):
                return None
            raise
    return None


def batched_integer_cc_guess_gpu(
    reference: np.ndarray,
    deformed: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    subset_size: int,
    search_radius: int,
    initial_us: np.ndarray,
    initial_vs: np.ndarray,
    *,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute batched ZNCC correlation maps across POIs on GPU (CuPy or OpenCL)."""
    pref = resolve_device_preference(device)
    ref_c = _as_2d_f64(reference, "reference")
    def_c = _as_2d_f64(deformed, "deformed")
    if ref_c.shape != def_c.shape:
        raise ValueError(f"reference {ref_c.shape} and deformed {def_c.shape} shapes differ")
    xs_c = _as_1d_f64(xs, "xs")
    ys_c = _as_1d_f64(ys, "ys")
    iu_c = _as_1d_f64(initial_us, "initial_us")
    iv_c = _as_1d_f64(initial_vs, "initial_vs")
    if not (xs_c.size == ys_c.size == iu_c.size == iv_c.size):
        raise ValueError("xs, ys, initial_us, and initial_vs must have matching lengths")
    subset_i = int(subset_size)
    if subset_i < 3 or (subset_i % 2) == 0:
        raise ValueError(f"subset_size must be an odd integer >= 3, got {subset_size!r}")

    n_pois = int(xs_c.size)
    H, W = ref_c.shape
    if n_pois < 4 or H == 0 or W == 0:
        return None
    info = get_gpu_backend(device, require_fp64=True)
    if info.backend == "cpu":
        return None

    half = subset_i // 2
    radius = max(1, int(search_radius))

    finite_poi = np.isfinite(xs_c) & np.isfinite(ys_c) & np.isfinite(iu_c) & np.isfinite(iv_c)
    safe_x = np.where(finite_poi, xs_c, -float(subset_i))
    safe_y = np.where(finite_poi, ys_c, -float(subset_i))
    safe_iu = np.where(finite_poi, iu_c, 0.0)
    safe_iv = np.where(finite_poi, iv_c, 0.0)

    ix_arr = np.rint(safe_x).astype(np.int32)
    iy_arr = np.rint(safe_y).astype(np.int32)
    sx1_arr = np.where(finite_poi, np.maximum(0, np.floor(ix_arr - half + safe_iu - radius).astype(np.int32)), 0).astype(np.int32)
    sy1_arr = np.where(finite_poi, np.maximum(0, np.floor(iy_arr - half + safe_iv - radius).astype(np.int32)), 0).astype(np.int32)
    sx2_arr = np.where(finite_poi, np.minimum(W, np.ceil(ix_arr + half + 1 + safe_iu + radius).astype(np.int32)), 0).astype(np.int32)
    sy2_arr = np.where(finite_poi, np.minimum(H, np.ceil(iy_arr + half + 1 + safe_iv + radius).astype(np.int32)), 0).astype(np.int32)

    ch_arr = np.maximum(0, (sy2_arr - sy1_arr) - subset_i + 1)
    cw_arr = np.maximum(0, (sx2_arr - sx1_arr) - subset_i + 1)
    max_ch = max(1, int(np.max(ch_arr)))
    max_cw = max(1, int(np.max(cw_arr)))
    max_cells = max_ch * max_cw

    bytes_per_poi = max(256, max_cells * 4 + 128)
    batch_sz = estimate_poi_batch_size(bytes_per_poi, device=device, min_batch=64, max_batch=32768)

    status_all = np.empty(n_pois, dtype=np.int32)
    corr_all = np.empty((n_pois, max_ch, max_cw), dtype=np.float32)

    if info.backend == "cupy":
        import cupy as cp

        try:
            ks = _get_cupy_kernels()
            d_ref = cp.asarray(ref_c)
            d_def = cp.asarray(def_c)
            pos = 0
            cur_batch = batch_sz
            while pos < n_pois:
                end = min(n_pois, pos + cur_batch)
                m = end - pos
                try:
                    d_ix = cp.asarray(ix_arr[pos:end])
                    d_iy = cp.asarray(iy_arr[pos:end])
                    d_sx1 = cp.asarray(sx1_arr[pos:end])
                    d_sy1 = cp.asarray(sy1_arr[pos:end])
                    d_sx2 = cp.asarray(sx2_arr[pos:end])
                    d_sy2 = cp.asarray(sy2_arr[pos:end])
                    d_stat = cp.empty(m, dtype=cp.int32)
                    d_tm = cp.empty(m, dtype=cp.float64)
                    d_ts = cp.empty(m, dtype=cp.float64)
                    d_corr = cp.empty((m, max_ch, max_cw), dtype=cp.float32)
                    b1 = 128
                    ks["zncc_prep"](
                        ((m + b1 - 1) // b1,),
                        (b1,),
                        (
                            d_ref,
                            d_def,
                            np.int32(H),
                            np.int32(W),
                            np.int32(subset_i),
                            d_ix,
                            d_iy,
                            d_sx1,
                            d_sy1,
                            d_sx2,
                            d_sy2,
                            np.int32(m),
                            d_stat,
                            d_tm,
                            d_ts,
                        ),
                    )
                    tot_c = m * max_cells
                    b2 = 256
                    ks["zncc_cells"](
                        ((tot_c + b2 - 1) // b2,),
                        (b2,),
                        (
                            d_ref,
                            d_def,
                            np.int32(W),
                            np.int32(subset_i),
                            d_ix,
                            d_iy,
                            d_sx1,
                            d_sy1,
                            d_sx2,
                            d_sy2,
                            d_stat,
                            d_tm,
                            d_ts,
                            np.int32(m),
                            np.int32(max_ch),
                            np.int32(max_cw),
                            d_corr,
                        ),
                    )
                    status_all[pos:end] = cp.asnumpy(d_stat)
                    corr_all[pos:end] = cp.asnumpy(d_corr)
                    pos = end
                except (cp.cuda.memory.OutOfMemoryError, MemoryError):
                    cp.get_default_memory_pool().free_all_blocks()
                    if cur_batch <= 32:
                        raise
                    cur_batch = max(32, cur_batch // 2)
            shapes = np.column_stack([ch_arr, cw_arr])
            return status_all, corr_all, sx1_arr, sy1_arr, shapes
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_cupy_oom_error(exc, cp) or (pref == "auto" and _is_cupy_expected_error(exc, cp)):
                return None
            raise

    if info.backend == "opencl" and info.platform_index is not None and info.device_index is not None:
        import pyopencl as cl

        try:
            ctx, queue, ks, cl_lock = _get_opencl_kernels(info.platform_index, info.device_index)
            mf = cl.mem_flags
            with cl_lock:
                d_ref = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=ref_c)
                d_def = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=def_c)
                for pos in range(0, n_pois, batch_sz):
                    end = min(n_pois, pos + batch_sz)
                    m = end - pos
                    s_chunk = np.empty(m, dtype=np.int32)
                    c_chunk = np.empty((m, max_ch, max_cw), dtype=np.float32)
                    d_ix = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(ix_arr[pos:end]))
                    d_iy = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(iy_arr[pos:end]))
                    d_sx1 = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(sx1_arr[pos:end]))
                    d_sy1 = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(sy1_arr[pos:end]))
                    d_sx2 = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(sx2_arr[pos:end]))
                    d_sy2 = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(sy2_arr[pos:end]))
                    d_stat = cl.Buffer(ctx, mf.READ_WRITE, s_chunk.nbytes)
                    d_tm = cl.Buffer(ctx, mf.READ_WRITE, m * 8)
                    d_ts = cl.Buffer(ctx, mf.READ_WRITE, m * 8)
                    d_corr = cl.Buffer(ctx, mf.WRITE_ONLY, c_chunk.nbytes)
                    b1 = 64
                    ks["zncc_prep"](
                        queue,
                        (((m + b1 - 1) // b1) * b1,),
                        (b1,),
                        d_ref,
                        d_def,
                        np.int32(H),
                        np.int32(W),
                        np.int32(subset_i),
                        d_ix,
                        d_iy,
                        d_sx1,
                        d_sy1,
                        d_sx2,
                        d_sy2,
                        np.int32(m),
                        d_stat,
                        d_tm,
                        d_ts,
                    )
                    tot_c = m * max_cells
                    b2 = 128
                    ks["zncc_cells"](
                        queue,
                        (((tot_c + b2 - 1) // b2) * b2,),
                        (b2,),
                        d_ref,
                        d_def,
                        np.int32(W),
                        np.int32(subset_i),
                        d_ix,
                        d_iy,
                        d_sx1,
                        d_sy1,
                        d_sx2,
                        d_sy2,
                        d_stat,
                        d_tm,
                        d_ts,
                        np.int32(m),
                        np.int32(max_ch),
                        np.int32(max_cw),
                        d_corr,
                    )
                    cl.enqueue_copy(queue, s_chunk, d_stat)
                    cl.enqueue_copy(queue, c_chunk, d_corr).wait()
                    status_all[pos:end] = s_chunk
                    corr_all[pos:end] = c_chunk
            shapes = np.column_stack([ch_arr, cw_arr])
            return status_all, corr_all, sx1_arr, sy1_arr, shapes
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_opencl_oom_error(exc, cl) or (pref == "auto" and _is_opencl_expected_error(exc, cl)):
                return None
            raise
    return None


def batched_refine_subsets_ic_gpu(
    prepared: dict[str, Any],
    xs: np.ndarray,
    ys: np.ndarray,
    subset_size: int,
    p0_array: np.ndarray,
    *,
    method: str = "GN",
    max_iter: int = 25,
    tol: float = 1e-3,
    device: str | None = None,
) -> list[dict[str, Any] | None] | None:
    """Run batched IC-GN / IC-LM with quintic B-splines across POIs on GPU."""
    pref = resolve_device_preference(device)
    if not isinstance(prepared, dict):
        raise TypeError("prepared must be a dict")
    for req_key in ("reference", "fx", "fy", "coefficients"):
        if req_key not in prepared:
            raise KeyError(f"prepared missing required key {req_key!r}")
    f_img = _as_2d_f64(prepared["reference"], "prepared['reference']")
    fx_img = _as_2d_f64(prepared["fx"], "prepared['fx']")
    fy_img = _as_2d_f64(prepared["fy"], "prepared['fy']")
    def_coeffs = _as_2d_f64(prepared["coefficients"], "prepared['coefficients']")
    if not (f_img.shape == fx_img.shape == fy_img.shape == def_coeffs.shape):
        raise ValueError("prepared image arrays must have identical 2D shapes")
    xs_c = _as_1d_f64(xs, "xs")
    ys_c = _as_1d_f64(ys, "ys")
    if xs_c.size != ys_c.size:
        raise ValueError(f"xs ({xs_c.size}) and ys ({ys_c.size}) lengths differ")
    subset_i = int(subset_size)
    if subset_i < 3 or (subset_i % 2) == 0:
        raise ValueError(f"subset_size must be an odd integer >= 3, got {subset_size!r}")
    max_iter_i = int(max_iter)
    if max_iter_i < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be positive and finite, got {tol!r}")
    method_u = str(method).upper()
    if method_u not in {"GN", "LM"}:
        raise ValueError(f"method must be 'GN' or 'LM', got {method!r}")

    n_pois = int(xs_c.size)
    p0_arr = np.ascontiguousarray(p0_array, dtype=np.float64)
    if p0_arr.shape != (n_pois, 6):
        raise ValueError(f"p0_array must have shape ({n_pois}, 6), got {p0_arr.shape}")
    H, W = def_coeffs.shape
    if n_pois < 4 or H == 0 or W == 0:
        return None
    info = get_gpu_backend(device, require_fp64=True)
    if info.backend == "cpu":
        return None

    p0_c = p0_arr

    need_ref_spline = bool(np.any((xs_c != np.rint(xs_c)) | (ys_c != np.rint(ys_c))))
    if need_ref_spline:
        if "reference_coefficients" not in prepared:
            from scipy import ndimage

            prepared["reference_coefficients"] = ndimage.spline_filter(f_img, order=5, mode="mirror")
        ref_coeffs = np.ascontiguousarray(prepared["reference_coefficients"], dtype=np.float64)
    else:
        ref_coeffs = f_img

    M = subset_i * subset_i
    bytes_per_poi = 9 * M * 8 + 256
    batch_sz = estimate_poi_batch_size(bytes_per_poi, device=device, min_batch=32, max_batch=16384)
    is_lm = 1 if method_u == "LM" else 0

    out_valid = np.zeros(n_pois, dtype=np.int32)
    out_p = np.empty((n_pois, 6), dtype=np.float64)
    out_metrics = np.empty((n_pois, 4), dtype=np.float64)
    out_ints = np.empty((n_pois, 3), dtype=np.int32)

    if info.backend == "cupy":
        import cupy as cp

        try:
            kern = _get_cupy_kernels()["ic_refine"]
            d_f = cp.asarray(f_img)
            d_fx = cp.asarray(fx_img)
            d_fy = cp.asarray(fy_img)
            d_rc = cp.asarray(ref_coeffs) if need_ref_spline else d_f
            d_dc = cp.asarray(def_coeffs)

            pos = 0
            cur_batch = batch_sz
            while pos < n_pois:
                end = min(n_pois, pos + cur_batch)
                m = end - pos
                try:
                    d_x = cp.asarray(xs_c[pos:end])
                    d_y = cp.asarray(ys_c[pos:end])
                    d_p0 = cp.asarray(p0_c[pos:end])
                    d_ws = cp.empty((m, 9 * M), dtype=cp.float64)
                    d_val = cp.zeros(m, dtype=cp.int32)
                    d_p = cp.empty((m, 6), dtype=cp.float64)
                    d_met = cp.empty((m, 4), dtype=cp.float64)
                    d_int = cp.empty((m, 3), dtype=cp.int32)
                    block = 64
                    kern(
                        ((m + block - 1) // block,),
                        (block,),
                        (
                            d_f,
                            d_fx,
                            d_fy,
                            d_rc,
                            d_dc,
                            np.int32(H),
                            np.int32(W),
                            np.int32(subset_i),
                            np.int32(is_lm),
                            np.int32(max_iter_i),
                            np.float64(tol_f),
                            d_x,
                            d_y,
                            d_p0,
                            np.int32(m),
                            d_ws,
                            d_val,
                            d_p,
                            d_met,
                            d_int,
                        ),
                    )
                    out_valid[pos:end] = cp.asnumpy(d_val)
                    out_p[pos:end] = cp.asnumpy(d_p)
                    out_metrics[pos:end] = cp.asnumpy(d_met)
                    out_ints[pos:end] = cp.asnumpy(d_int)
                    pos = end
                except (cp.cuda.memory.OutOfMemoryError, MemoryError):
                    cp.get_default_memory_pool().free_all_blocks()
                    if cur_batch <= 16:
                        raise
                    cur_batch = max(16, cur_batch // 2)
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_cupy_oom_error(exc, cp) or (pref == "auto" and _is_cupy_expected_error(exc, cp)):
                return None
            raise
    elif info.backend == "opencl" and info.platform_index is not None and info.device_index is not None:
        import pyopencl as cl

        try:
            ctx, queue, kernels, cl_lock = _get_opencl_kernels(info.platform_index, info.device_index)
            mf = cl.mem_flags
            with cl_lock:
                d_f = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=f_img)
                d_fx = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=fx_img)
                d_fy = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=fy_img)
                d_rc = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=ref_coeffs) if need_ref_spline else d_f
                d_dc = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=def_coeffs)

                for pos in range(0, n_pois, batch_sz):
                    end = min(n_pois, pos + batch_sz)
                    m = end - pos
                    v_chunk = np.zeros(m, dtype=np.int32)
                    p_chunk = np.empty((m, 6), dtype=np.float64)
                    m_chunk = np.empty((m, 4), dtype=np.float64)
                    i_chunk = np.empty((m, 3), dtype=np.int32)

                    d_x = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(xs_c[pos:end]))
                    d_y = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(ys_c[pos:end]))
                    d_p0 = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(p0_c[pos:end]))
                    d_ws = cl.Buffer(ctx, mf.READ_WRITE, m * 9 * M * 8)
                    d_val = cl.Buffer(ctx, mf.WRITE_ONLY, v_chunk.nbytes)
                    d_p = cl.Buffer(ctx, mf.WRITE_ONLY, p_chunk.nbytes)
                    d_met = cl.Buffer(ctx, mf.WRITE_ONLY, m_chunk.nbytes)
                    d_int = cl.Buffer(ctx, mf.WRITE_ONLY, i_chunk.nbytes)
                    block = 64
                    kernels["ic_refine"](
                        queue,
                        (((m + block - 1) // block) * block,),
                        (block,),
                        d_f,
                        d_fx,
                        d_fy,
                        d_rc,
                        d_dc,
                        np.int32(H),
                        np.int32(W),
                        np.int32(subset_i),
                        np.int32(is_lm),
                        np.int32(max_iter_i),
                        np.float64(tol_f),
                        d_x,
                        d_y,
                        d_p0,
                        np.int32(m),
                        d_ws,
                        d_val,
                        d_p,
                        d_met,
                        d_int,
                    )
                    cl.enqueue_copy(queue, v_chunk, d_val)
                    cl.enqueue_copy(queue, p_chunk, d_p)
                    cl.enqueue_copy(queue, m_chunk, d_met)
                    cl.enqueue_copy(queue, i_chunk, d_int).wait()
                    out_valid[pos:end] = v_chunk
                    out_p[pos:end] = p_chunk
                    out_metrics[pos:end] = m_chunk
                    out_ints[pos:end] = i_chunk
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_opencl_oom_error(exc, cl) or (pref == "auto" and _is_opencl_expected_error(exc, cl)):
                return None
            raise
    else:
        return None

    results: list[dict[str, Any] | None] = []
    for k in range(n_pois):
        if not out_valid[k]:
            results.append(None)
            continue
        pk = out_p[k].copy()
        iters = int(out_ints[k, 0])
        conv = bool(out_ints[k, 1])
        reason = _STOP_REASON_MAP.get(int(out_ints[k, 2]), "max_iterations")
        results.append(
            {
                "u": float(pk[0]),
                "v": float(pk[3]),
                "p": pk,
                "zncc": float(out_metrics[k, 0]),
                "iters": iters,
                "iterations": iters,
                "residual_rms": float(out_metrics[k, 1]),
                "hessian_condition_number": float(out_metrics[k, 2]),
                "converged": conv,
                "stop_reason": reason,
                "increment_norm_px": float(out_metrics[k, 3]),
            }
        )
    return results


def batched_compute_strain_fields_gpu(
    X: np.ndarray,
    Y: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    *,
    win: int,
    max_condition_number: float,
    degree: int,
    robust: bool,
    device: str | None = None,
) -> dict[str, Any] | None:
    """Compute local polynomial virtual strain gauge across POI grid on GPU."""
    pref = resolve_device_preference(device)
    Xc = _as_2d_f64(X, "X")
    Yc = _as_2d_f64(Y, "Y")
    Uc = _as_2d_f64(U, "U")
    Vc = _as_2d_f64(V, "V")
    if not (Xc.shape == Yc.shape == Uc.shape == Vc.shape):
        raise ValueError("X, Y, U, and V must have identical 2D shapes")
    win_i = int(win)
    if win_i < 1 or (win_i % 2) == 0:
        raise ValueError(f"win must be a positive odd integer, got {win!r}")
    deg_i = int(degree)
    if deg_i not in {1, 2}:
        raise ValueError(f"degree must be 1 or 2, got {degree!r}")
    max_cond_f = float(max_condition_number)
    if not np.isfinite(max_cond_f) or max_cond_f <= 0.0:
        raise ValueError(f"max_condition_number must be positive and finite, got {max_condition_number!r}")

    ny, nx = Xc.shape
    total = ny * nx
    if total < 9 or win_i > 7:
        return None
    if pref == "cpu":
        return None

    # Prefer discrete OpenCL fused C kernel for local strain (zero NVRTC stack pressure,
    # runs natively on RTX 5060 Ti in both .venv and py -3.12).
    explicit_opencl = pref == "opencl"
    cl_sel = select_opencl_device(require_fp64=True, raise_on_error=explicit_opencl) if pref in {"auto", "opencl", "cupy"} else None
    if cl_sel is None and explicit_opencl:
        raise RuntimeError("Requested OpenCL discrete fp64 GPU backend is unavailable.")
    half = win_i // 2

    out_f = np.empty((total, 17), dtype=np.float64)
    out_i = np.empty((total, 4), dtype=np.int32)

    if cl_sel is not None:
        p_idx, d_idx, _cl_info = cl_sel
        import pyopencl as cl

        try:
            ctx, queue, kernels, cl_lock = _get_opencl_kernels(p_idx, d_idx)
            mf = cl.mem_flags
            with cl_lock:
                d_X = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=Xc)
                d_Y = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=Yc)
                d_U = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=Uc)
                d_V = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=Vc)
                d_f = cl.Buffer(ctx, mf.WRITE_ONLY, out_f.nbytes)
                d_i = cl.Buffer(ctx, mf.WRITE_ONLY, out_i.nbytes)
                block = 64
                gsize = ((total + block - 1) // block) * block
                kernels["local_strain"](
                    queue,
                    (gsize,),
                    (block,),
                    d_X,
                    d_Y,
                    d_U,
                    d_V,
                    np.int32(ny),
                    np.int32(nx),
                    np.int32(half),
                    np.int32(deg_i),
                    np.int32(1 if robust else 0),
                    np.float64(max_cond_f),
                    d_f,
                    d_i,
                )
                cl.enqueue_copy(queue, out_f, d_f)
                cl.enqueue_copy(queue, out_i, d_i).wait()
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            if _is_opencl_oom_error(exc, cl) or (not explicit_opencl and _is_opencl_expected_error(exc, cl)):
                return None
            raise
    else:
        return None

    f_grid = out_f.reshape(ny, nx, 17)
    i_grid = out_i.reshape(ny, nx, 4)
    reasons = np.empty((ny, nx), dtype=object)
    codes_flat = i_grid[:, :, 3].ravel()
    reasons_flat = [_STRAIN_REASON_MAP.get(int(c), "FIT_FAILURE") for c in codes_flat]
    reasons[:] = np.array(reasons_flat, dtype=object).reshape(ny, nx)

    fit_cond = f_grid[:, :, 10].copy()
    fit_rms = f_grid[:, :, 11].copy()
    return {
        "Exx": f_grid[:, :, 0].copy(),
        "Eyy": f_grid[:, :, 1].copy(),
        "Exy": f_grid[:, :, 2].copy(),
        "exx": f_grid[:, :, 3].copy(),
        "eyy": f_grid[:, :, 4].copy(),
        "exy": f_grid[:, :, 5].copy(),
        "dudx": f_grid[:, :, 6].copy(),
        "dudy": f_grid[:, :, 7].copy(),
        "dvdx": f_grid[:, :, 8].copy(),
        "dvdy": f_grid[:, :, 9].copy(),
        "U": U,
        "V": V,
        "window": win_i,
        "strain_valid": i_grid[:, :, 0].astype(bool),
        "fit_condition_number": fit_cond,
        "strain_fit_condition_number": fit_cond,
        "fit_residual_rms": fit_rms,
        "strain_fit_residual_rms": fit_rms,
        "fit_point_count": i_grid[:, :, 1].copy(),
        "fit_effective_count": f_grid[:, :, 12].copy(),
        "fit_degree": i_grid[:, :, 2].copy(),
        "gradient_standard_error": f_grid[:, :, 13:17].copy(),
        "degree": deg_i,
        "robust": bool(robust),
        "strain_invalid_reason": reasons,
    }


def batched_displacement_outliers_gpu(
    X: np.ndarray,
    Y: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    threshold_px: float,
    *,
    device: str | None = None,
) -> np.ndarray | None:
    """Leave-one-out local quadratic Huber-IRLS outlier filter on GPU."""
    pref = resolve_device_preference(device)
    Xc = _as_2d_f64(X, "X")
    Yc = _as_2d_f64(Y, "Y")
    Uc = _as_2d_f64(U, "U")
    Vc = _as_2d_f64(V, "V")
    if not (Xc.shape == Yc.shape == Uc.shape == Vc.shape):
        raise ValueError("X, Y, U, and V must have identical 2D shapes")
    thr_f = float(threshold_px)
    if np.isnan(thr_f) or thr_f < 0.0:
        raise ValueError(f"threshold_px must be nonnegative and not NaN, got {threshold_px!r}")

    ny, nx = Uc.shape
    total = ny * nx
    if total < 25 or thr_f == 0.0:
        return None
    if pref == "cpu":
        return None
    explicit_opencl = pref == "opencl"
    cl_sel = select_opencl_device(require_fp64=True, raise_on_error=explicit_opencl) if pref in {"auto", "opencl", "cupy"} else None
    if cl_sel is None:
        if explicit_opencl:
            raise RuntimeError("Requested OpenCL discrete fp64 GPU backend is unavailable.")
        return None
    p_idx, d_idx, _info = cl_sel
    import pyopencl as cl

    try:
        ctx, queue, kernels, cl_lock = _get_opencl_kernels(p_idx, d_idx)
        mf = cl.mem_flags
        out = np.zeros(total, dtype=np.int32)
        with cl_lock:
            d_X = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=Xc)
            d_Y = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=Yc)
            d_U = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=Uc)
            d_V = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=Vc)
            d_out = cl.Buffer(ctx, mf.WRITE_ONLY, out.nbytes)
            block = 64
            gsize = ((total + block - 1) // block) * block
            kernels["outliers"](
                queue,
                (gsize,),
                (block,),
                d_X,
                d_Y,
                d_U,
                d_V,
                np.int32(ny),
                np.int32(nx),
                np.float64(thr_f),
                d_out,
            )
            cl.enqueue_copy(queue, out, d_out).wait()
        return out.reshape(ny, nx).astype(bool)
    except _VALIDATION_ERRORS:
        raise
    except Exception as exc:
        if _is_opencl_oom_error(exc, cl) or (not explicit_opencl and _is_opencl_expected_error(exc, cl)):
            return None
        raise
