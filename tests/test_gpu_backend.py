"""Unit tests for StrainTrace (ezDIC) default-on discrete GPU acceleration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage

import ezdic_gpu as gpu

CV2_AVAILABLE = importlib.util.find_spec("cv2") is not None


def _available_backends(*candidates: str) -> list[str]:
    available: list[str] = []
    for name in candidates:
        if name in ("cpu", "auto"):
            available.append(name)
            continue
        try:
            if gpu.get_gpu_backend(name).backend == name:
                available.append(name)
        except RuntimeError:
            pass
    return available


def test_default_preference_and_discrete_nvidia_ranking(monkeypatch):
    monkeypatch.delenv("STRAINTRACE_DEVICE", raising=False)
    monkeypatch.delenv("EZDIC_DEVICE", raising=False)
    monkeypatch.delenv("SYNRAD_GPU", raising=False)
    assert gpu.resolve_device_preference() == "auto"

    info_default = gpu.get_gpu_backend()
    assert info_default.backend in {"cupy", "opencl", "cpu"}
    if info_default.backend in {"cupy", "opencl"}:
        assert not info_default.host_unified_memory
        assert "GFX1036" not in info_default.device_name.upper()

    with gpu.device_context("cpu"):
        assert gpu.resolve_device_preference() == "cpu"
        assert gpu.get_gpu_backend().backend == "cpu"

    monkeypatch.setenv("STRAINTRACE_DEVICE", "cpu")
    assert gpu.resolve_device_preference() == "cpu"
    monkeypatch.delenv("STRAINTRACE_DEVICE", raising=False)
    monkeypatch.setenv("SYNRAD_GPU", "0")
    assert gpu.resolve_device_preference() == "cpu"
    monkeypatch.delenv("SYNRAD_GPU", raising=False)
    monkeypatch.setenv("STRAINTRACE_DEVICE", "   ")
    assert gpu.resolve_device_preference() == "auto"
    monkeypatch.delenv("STRAINTRACE_DEVICE", raising=False)

    # Mock dual-GPU host: AMD gfx1036 (36.03 GiB unified RAM, 1 CU) vs RTX 5060 Ti (15.90 GiB VRAM, 36 CUs)
    amd_igpu = SimpleNamespace(
        name="gfx1036",
        vendor_id=0x1002,
        max_compute_units=1,
        global_mem_size=int(36.03 * 1024**3),
        host_unified_memory=True,
        double_fp_config=63,
        extensions="cl_khr_fp64",
    )
    rtx_gpu = SimpleNamespace(
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor_id=0x10DE,
        max_compute_units=36,
        global_mem_size=int(15.90 * 1024**3),
        host_unified_memory=False,
        double_fp_config=63,
        extensions="cl_khr_fp64",
    )
    platforms = [
        SimpleNamespace(name="AMD Accelerated Parallel Processing", get_devices=lambda **_kw: [amd_igpu]),
        SimpleNamespace(name="NVIDIA CUDA", get_devices=lambda **_kw: [rtx_gpu]),
    ]
    sel = gpu.select_opencl_device(require_fp64=True, platforms=platforms)
    assert sel is not None
    plat_idx, dev_idx, dev_info = sel
    assert (plat_idx, dev_idx) == (1, 0)
    assert "RTX" in dev_info.device_name


def test_gpu_kernels_direct_cupy_and_opencl_equivalence():
    """Verify ZNCC, quintic B-spline IC-GN/IC-LM, and local strain kernels without cv2."""
    rng = np.random.default_rng(1234)
    ref = ndimage.gaussian_filter(rng.normal(128.0, 40.0, size=(192, 192)), sigma=1.8)
    tx, ty = 1.35, -0.85
    defm = ndimage.shift(ref, shift=(ty, tx), order=5, mode="mirror")

    fy, fx = np.gradient(ref)
    fx[:, 2:-2] = (ref[:, :-4] - 8 * ref[:, 1:-3] + 8 * ref[:, 3:-1] - ref[:, 4:]) / 12.0
    fy[2:-2, :] = (ref[:-4, :] - 8 * ref[1:-3, :] + 8 * ref[3:-1] - ref[4:, :]) / 12.0
    prep = {
        "reference": ref,
        "coefficients": ndimage.spline_filter(defm, order=5, mode="mirror"),
        "fx": fx,
        "fy": fy,
        "shape": defm.shape,
    }
    Y, X = np.mgrid[28:164:8, 28:164:8].astype(np.float64)
    xs, ys = X.ravel(), Y.ravel()
    zeros = np.zeros_like(xs)

    zncc_auto = gpu.batched_integer_cc_guess_gpu(ref, defm, xs, ys, 21, 6, zeros, zeros, device="auto")
    if zncc_auto is not None:
        status_a, corr_a, *_ = zncc_auto
        assert np.all(status_a == 0)
        assert corr_a.shape[0] == xs.size
        assert float(np.max(corr_a[0])) > 0.98

    p0 = np.zeros((xs.size, 6), dtype=np.float64)
    p0[:, 0] = 1.0
    p0[:, 3] = -1.0

    for method in ("GN", "LM"):
        res_auto = gpu.batched_refine_subsets_ic_gpu(prep, xs, ys, 21, p0, method=method, device="auto")
        if res_auto is not None:
            us = np.array([r["u"] for r in res_auto])
            vs = np.array([r["v"] for r in res_auto])
            np.testing.assert_allclose(us, tx, atol=2e-3)
            np.testing.assert_allclose(vs, ty, atol=2e-3)

            try:
                res_cl = gpu.batched_refine_subsets_ic_gpu(prep, xs, ys, 21, p0, method=method, device="opencl")
            except RuntimeError:
                res_cl = None
            if res_cl is not None:
                np.testing.assert_allclose(us, [r["u"] for r in res_cl], atol=1e-12)
                np.testing.assert_allclose(vs, [r["v"] for r in res_cl], atol=1e-12)

    # Local strain field check with affine displacement + masked NaN hole
    U_aff = 0.015 * X + 0.002 * Y
    V_aff = -0.001 * X - 0.005 * Y
    U_aff[0, 0] = np.nan
    V_aff[0, 0] = np.nan
    st = gpu.batched_compute_strain_fields_gpu(
        X, Y, U_aff, V_aff, win=5, max_condition_number=1e12, degree=2, robust=True, device="auto"
    )
    if st is not None:
        assert not st["strain_valid"][0, 0]
        assert np.isnan(st["exx"][0, 0])
        valid_m = st["strain_valid"]
        assert np.sum(valid_m) > X.size - 5
        np.testing.assert_allclose(st["exx"][valid_m], 0.015, atol=1e-12)
        np.testing.assert_allclose(st["eyy"][valid_m], -0.005, atol=1e-12)

    # 1D ROI template ZNCC surface check
    tpl = ref[60:91, 60:91]
    search = defm[45:108, 45:108]
    tmap = gpu.gpu_match_template_2d(search, tpl, device="auto")
    if tmap is not None:
        assert tmap.shape == (search.shape[0] - tpl.shape[0] + 1, search.shape[1] - tpl.shape[1] + 1)
        assert float(np.max(tmap)) > 0.98


@pytest.mark.skipif(not CV2_AVAILABLE, reason="opencv-python not installed in this interpreter")
def test_fullfield_and_extensometer_gpu_vs_cpu_contracts():
    import ezdic_core as core

    ref = core.generate_synthetic_speckle(220, 220, seed=42)
    F = np.array([[1.014, 0.0025], [-0.0015, 0.995]], dtype=np.float64)
    defm = core.warp_image_deformation_gradient(ref, F)

    mask = np.ones(ref.shape, dtype=bool)
    mask[:35, :35] = False  # force masked invalid POIs that must stay NaN

    for solver in ("IC-GN", "IC-LM"):
        f_gpu = core.run_2d_dic(
            ref,
            defm,
            (24, 24, 172, 172),
            subset_size=21,
            step=8,
            solver=solver,
            pyramid_levels=2,
            specimen_mask=mask,
            device="auto",
        )
        f_cpu = core.run_2d_dic(
            ref,
            defm,
            (24, 24, 172, 172),
            subset_size=21,
            step=8,
            solver=solver,
            pyramid_levels=2,
            specimen_mask=mask,
            device="cpu",
        )
        np.testing.assert_array_equal(f_gpu["valid"], f_cpu["valid"])
        np.testing.assert_array_equal(f_gpu["strain_valid"], f_cpu["strain_valid"])
        np.testing.assert_array_equal(np.isnan(f_gpu["u"]), np.isnan(f_cpu["u"]))
        np.testing.assert_array_equal(np.isnan(f_gpu["Exx"]), np.isnan(f_cpu["Exx"]))
        assert np.any(~f_gpu["valid"])  # masked POIs stayed invalid & NaN

        for key in ("u", "v", "zncc", "Exx", "Eyy", "Exy", "exx", "eyy", "exy"):
            fin = np.isfinite(f_cpu[key])
            np.testing.assert_allclose(f_gpu[key][fin], f_cpu[key][fin], rtol=1e-5, atol=1e-6)

    # 1D Virtual Extensometer ROI tracking equivalence
    rect = (60, 60, 31, 31)
    tpl = core.extract_patch(ref, rect).astype(np.float32)
    d_gpu = core.match_template_candidate(defm.astype(np.float32), rect, tpl, 20, return_diagnostics=True, device="auto")
    d_cpu = core.match_template_candidate(defm.astype(np.float32), rect, tpl, 20, return_diagnostics=True, device="cpu")
    np.testing.assert_allclose(d_gpu["rect"][:2], d_cpu["rect"][:2], atol=1e-4)
    assert abs(d_gpu["zncc"] - d_cpu["zncc"]) < 1e-5


def test_gpu_adversarial_edge_cases_and_validation_errors():
    """Verify empty, zero-POI, all-NaN, constant, non-contiguous, read-only, and invalid inputs."""
    # Empty / zero-POI / constant / all-NaN
    empty_2d = np.empty((0, 0), dtype=np.float64)
    const_img = np.full((64, 64), 42.0, dtype=np.float64)
    nan_img = np.full((64, 64), np.nan, dtype=np.float64)
    tpl_const = np.full((15, 15), 7.0, dtype=np.float64)
    tpl_nan = np.full((15, 15), np.nan, dtype=np.float64)

    for backend in _available_backends("cpu", "cupy", "opencl", "auto"):
        assert gpu.gpu_match_template_2d(empty_2d, empty_2d, device=backend) is None
        assert gpu.gpu_match_template_2d(const_img, tpl_const, device=backend) is None
        assert gpu.gpu_match_template_2d(nan_img, tpl_nan, device=backend) is None
        assert gpu.gpu_match_template_2d(const_img, tpl_nan, device=backend) is None

        # Zero POIs
        assert gpu.batched_integer_cc_guess_gpu(
            const_img, const_img, np.array([]), np.array([]), 15, 4, np.array([]), np.array([]), device=backend
        ) is None

        # Constant & all-NaN images must mark status == 3 (invalid), never 0
        xs = np.array([20.0, 28.0, 36.0, 44.0])
        ys = np.array([20.0, 28.0, 36.0, 44.0])
        zeros = np.zeros(4)
        for img in (const_img, nan_img):
            res_cc = gpu.batched_integer_cc_guess_gpu(img, img, xs, ys, 15, 4, zeros, zeros, device=backend)
            if res_cc is not None:
                status, *_ = res_cc
                assert np.all(status == 3)

        # NaN POI coordinates must mark status == 1 cleanly without crash
        xs_nan = np.array([20.0, np.nan, 36.0, 44.0])
        res_nan_poi = gpu.batched_integer_cc_guess_gpu(const_img, const_img, xs_nan, ys, 15, 4, zeros, zeros, device=backend)
        if res_nan_poi is not None:
            assert res_nan_poi[0][1] == 1

        # Empty strain/outlier grids
        assert gpu.batched_compute_strain_fields_gpu(
            empty_2d, empty_2d, empty_2d, empty_2d, win=5, max_condition_number=1e8, degree=1, robust=True, device=backend
        ) is None
        assert gpu.batched_displacement_outliers_gpu(
            empty_2d, empty_2d, empty_2d, empty_2d, 1.0, device=backend
        ) is None

        # All-NaN strain grid -> all strain_valid False, all Exx NaN
        Y5, X5 = np.mgrid[0:5, 0:5].astype(np.float64)
        nan5 = np.full((5, 5), np.nan, dtype=np.float64)
        st_nan = gpu.batched_compute_strain_fields_gpu(
            X5, Y5, nan5, nan5, win=5, max_condition_number=1e8, degree=2, robust=True, device=backend
        )
        if st_nan is not None:
            assert not np.any(st_nan["strain_valid"])
            assert np.all(np.isnan(st_nan["Exx"]))

        # Domain / shape validation errors MUST raise ValueError/KeyError, never swallowed!
        with pytest.raises(ValueError):
            gpu.gpu_match_template_2d(np.zeros((10,)), tpl_const, device=backend)
        with pytest.raises(ValueError):
            gpu.batched_integer_cc_guess_gpu(const_img, np.zeros((32, 32)), xs, ys, 15, 4, zeros, zeros, device=backend)
        with pytest.raises(ValueError):
            gpu.batched_integer_cc_guess_gpu(const_img, const_img, xs, ys[:-1], 15, 4, zeros, zeros, device=backend)
        with pytest.raises(ValueError):
            gpu.batched_integer_cc_guess_gpu(const_img, const_img, xs, ys, 14, 4, zeros, zeros, device=backend)
        with pytest.raises(KeyError):
            gpu.batched_refine_subsets_ic_gpu({}, xs, ys, 15, np.zeros((4, 6)), device=backend)
        with pytest.raises(ValueError):
            gpu.batched_compute_strain_fields_gpu(
                X5, Y5, nan5, np.zeros((4, 4)), win=5, max_condition_number=1e8, degree=1, robust=True, device=backend
            )
        with pytest.raises(ValueError):
            gpu.batched_compute_strain_fields_gpu(
                X5, Y5, nan5, nan5, win=4, max_condition_number=1e8, degree=1, robust=True, device=backend
            )
        with pytest.raises(ValueError):
            gpu.batched_displacement_outliers_gpu(X5, Y5, nan5, nan5, -1.0, device=backend)


def test_gpu_non_contiguous_readonly_and_multithreaded_concurrency():
    """Verify non-contiguous/read-only views and multi-threaded OpenCL/CuPy thread safety."""
    rng = np.random.default_rng(2026)
    base_ref = ndimage.gaussian_filter(rng.normal(128.0, 35.0, size=(160, 160)), sigma=1.6)
    ref_view = base_ref[::-1, ::-1]  # negative stride non-contiguous
    defm_view = ndimage.shift(ref_view, shift=(-0.6, 1.1), order=5, mode="mirror")[::1, ::1]
    ref_ro = ref_view.copy()
    ref_ro.flags.writeable = False
    defm_ro = defm_view.copy()
    defm_ro.flags.writeable = False

    fy, fx = np.gradient(ref_ro)
    prep = {
        "reference": ref_ro,
        "coefficients": ndimage.spline_filter(defm_ro, order=5, mode="mirror"),
        "fx": fx,
        "fy": fy,
    }
    Y, X = np.mgrid[28:132:12, 28:132:12].astype(np.float64)
    xs, ys = X.ravel(), Y.ravel()
    zeros = np.zeros_like(xs)
    p0 = np.zeros((xs.size, 6), dtype=np.float64)
    p0[:, 0] = 1.0
    p0[:, 3] = -0.5

    U_aff = 0.012 * X - 0.002 * Y
    V_aff = 0.001 * X - 0.004 * Y
    tpl = ref_view[48:79, 48:79]
    search = defm_view[36:92, 36:92]

    # Reference runs on single thread when OpenCL is available
    has_opencl = "opencl" in _available_backends("opencl")
    ref_ic = gpu.batched_refine_subsets_ic_gpu(prep, xs, ys, 21, p0, method="GN", device="opencl") if has_opencl else None
    ref_st = gpu.batched_compute_strain_fields_gpu(
        X, Y, U_aff, V_aff, win=5, max_condition_number=1e12, degree=2, robust=True, device="opencl"
    ) if has_opencl else None
    ref_tm = gpu.gpu_match_template_2d(search, tpl, device="opencl") if has_opencl else None

    for backend in _available_backends("opencl", "cupy", "auto"):
        def _worker(idx: int, b: str = backend):
            cc = gpu.batched_integer_cc_guess_gpu(ref_view, defm_view, xs, ys, 21, 5, zeros, zeros, device=b)
            ic = gpu.batched_refine_subsets_ic_gpu(prep, xs, ys, 21, p0, method="GN", device=b)
            st = gpu.batched_compute_strain_fields_gpu(
                X, Y, U_aff, V_aff, win=5, max_condition_number=1e12, degree=2, robust=True, device=b
            )
            tm = gpu.gpu_match_template_2d(search, tpl, device=b)
            return idx, cc, ic, st, tm

        with ThreadPoolExecutor(max_workers=6) as pool:
            outs = list(pool.map(_worker, range(12)))

        for _idx, cc, ic, st, tm in outs:
            if cc is not None:
                assert np.all(cc[0] == 0)
            if ic is not None and ref_ic is not None:
                np.testing.assert_allclose([r["u"] for r in ic], [r["u"] for r in ref_ic], atol=1e-11)
            if st is not None and ref_st is not None:
                np.testing.assert_allclose(st["exx"], ref_st["exx"], atol=1e-12, equal_nan=True)
            if tm is not None and ref_tm is not None:
                np.testing.assert_allclose(tm, ref_tm, atol=1e-6)


def test_opencl_rejects_cpu_only_platform():
    cpu_dev = SimpleNamespace(
        name="AMD CPU",
        vendor_id=0x1022,
        max_compute_units=32,
        global_mem_size=64 * 1024**3,
        host_unified_memory=True,
        double_fp_config=63,
        extensions="cl_khr_fp64",
    )

    class _CPUPlatform:
        name = "CPU OpenCL"

        def get_devices(self, device_type=None):
            if device_type is not None:
                raise RuntimeError("DEVICE_NOT_FOUND")
            return [cpu_dev]

    fake_cl = SimpleNamespace(get_platforms=lambda: [_CPUPlatform()], device_type=SimpleNamespace(GPU=4))
    with patch.dict("sys.modules", {"pyopencl": fake_cl}):
        assert gpu.select_opencl_device(require_fp64=True) is None


def test_upfront_device_validation_and_error_propagation(monkeypatch):
    """Invalid devices fail upfront; explicit backend errors propagate; auto falls back only on expected errors."""
    empty_2d = np.empty((0, 0), dtype=np.float64)
    empty_1d = np.empty((0,), dtype=np.float64)
    dummy_2d = np.zeros((8, 8), dtype=np.float64)
    dummy_prep = {
        "reference": dummy_2d,
        "fx": dummy_2d,
        "fy": dummy_2d,
        "coefficients": dummy_2d,
    }
    for bad in ("tpu", "vulkan", "unknown_dev", "cuda:99", "", "   "):
        with pytest.raises(ValueError, match="Unsupported compute device"):
            gpu.resolve_device_preference(bad)
        with pytest.raises(ValueError, match="Unsupported compute device"):
            with gpu.device_context(bad):
                pass
        with pytest.raises(ValueError, match="Unsupported compute device"):
            gpu.get_gpu_backend(bad)
        with pytest.raises(ValueError, match="Unsupported compute device"):
            gpu.gpu_match_template_2d(empty_2d, empty_2d, device=bad)
        with pytest.raises(ValueError, match="Unsupported compute device"):
            gpu.batched_integer_cc_guess_gpu(
                dummy_2d, dummy_2d, empty_1d, empty_1d, 5, 2, empty_1d, empty_1d, device=bad
            )
        with pytest.raises(ValueError, match="Unsupported compute device"):
            gpu.batched_refine_subsets_ic_gpu(
                dummy_prep, empty_1d, empty_1d, 5, np.empty((0, 6), dtype=np.float64), device=bad
            )
        with pytest.raises(ValueError, match="Unsupported compute device"):
            gpu.batched_compute_strain_fields_gpu(
                empty_2d,
                empty_2d,
                empty_2d,
                empty_2d,
                win=5,
                max_condition_number=1e8,
                degree=1,
                robust=True,
                device=bad,
            )
        with pytest.raises(ValueError, match="Unsupported compute device"):
            gpu.batched_displacement_outliers_gpu(
                empty_2d, empty_2d, empty_2d, empty_2d, 1.0, device=bad
            )

    for bad_type in (123, True):
        with pytest.raises(TypeError, match="device must be a string or None"):
            gpu.resolve_device_preference(bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="device must be a string or None"):
            with gpu.device_context(bad_type):  # type: ignore[arg-type]
                pass
        with pytest.raises(TypeError, match="device must be a string or None"):
            gpu.get_gpu_backend(bad_type)  # type: ignore[arg-type]

    if CV2_AVAILABLE:
        import ezdic_core as core

        img = np.zeros((32, 32), dtype=np.float32)
        grid = np.zeros((3, 3), dtype=np.float64)
        short_xy = np.array([10.0, 20.0], dtype=np.float64)
        short_uv = np.zeros(2, dtype=np.float64)
        for bad in ("bad_device", "vulkan", "cuda:99", "", "   "):
            with pytest.raises(ValueError, match="Unsupported compute device"):
                core.run_2d_dic(img, img, (0, 0, 32, 32), device=bad)
            with pytest.raises(ValueError, match="Unsupported compute device"):
                core.compute_strain_fields(grid, grid, grid, grid, device=bad)
            with pytest.raises(ValueError, match="Unsupported compute device"):
                core.match_template_candidate(
                    img, (4, 4, 8, 8), np.zeros((8, 8), dtype=np.float32), 4, device=bad
                )
            with pytest.raises(ValueError, match="Unsupported compute device"):
                core._displacement_outliers(grid, grid, grid, grid, device=bad)
            with pytest.raises(ValueError, match="Unsupported compute device"):
                core._batched_integer_guesses(
                    img, img, short_xy, short_xy, 7, 2, short_uv, short_uv, device=bad
                )
        for bad_type in (123, True):
            with pytest.raises(TypeError, match="device must be a string or None"):
                core._batched_integer_guesses(
                    img, img, short_xy, short_xy, 7, 2, short_uv, short_uv, device=bad_type  # type: ignore[arg-type]
                )

    # Explicit cupy/cuda unavailability or probe error must propagate
    with patch.dict("sys.modules", {"cupy": None}):
        for tok in ("cupy", "cuda"):
            with pytest.raises(RuntimeError, match="CuPy"):
                gpu.get_gpu_backend(tok)
        # Meanwhile "auto" and "gpu" still fall back cleanly
        for tok in ("auto", "gpu"):
            info = gpu.get_gpu_backend(tok)
            assert info.backend in {"opencl", "cpu"}

    # Unexpected probe RuntimeError must propagate even in "auto" mode
    fake_cupy_broken = SimpleNamespace(
        cuda=SimpleNamespace(
            runtime=SimpleNamespace(
                getDeviceCount=lambda: (_ for _ in ()).throw(RuntimeError("unexpected probe failure")),
                CUDARuntimeError=type("FakeCUDARuntimeError", (RuntimeError,), {}),
            )
        )
    )
    with patch.dict("sys.modules", {"cupy": fake_cupy_broken}):
        with pytest.raises(RuntimeError, match="unexpected probe failure"):
            gpu.get_gpu_backend("auto")
        with pytest.raises(RuntimeError, match="unexpected probe failure"):
            gpu.get_gpu_backend("cupy")

    # Explicit opencl unavailability must propagate
    with patch.dict("sys.modules", {"pyopencl": None}):
        with pytest.raises(RuntimeError, match="OpenCL"):
            gpu.get_gpu_backend("opencl")

    # Explicit non-OOM kernel error propagates, whereas OOM falls back to CPU
    class _FakeCUDART(Exception):
        pass

    class _FakeOOM(MemoryError):
        pass

    def _make_fake_cupy(kernel_exc):
        return SimpleNamespace(
            asarray=lambda x: np.asarray(x),
            empty=lambda shape, dtype=None: np.empty(shape, dtype=dtype),
            asnumpy=lambda x: np.asarray(x),
            float32=np.float32,
            float64=np.float64,
            int32=np.int32,
            get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=lambda: None),
            cuda=SimpleNamespace(
                memory=SimpleNamespace(OutOfMemoryError=_FakeOOM),
                runtime=SimpleNamespace(
                    CUDARuntimeError=_FakeCUDART,
                    getDeviceCount=lambda: 1,
                    getDevice=lambda: 0,
                    getDeviceProperties=lambda _i: {"name": b"FakeRTX", "multiProcessorCount": 10, "integrated": 0},
                    memGetInfo=lambda: (8 * 1024**3, 16 * 1024**3),
                ),
            ),
            RawModule=lambda **_kw: SimpleNamespace(
                get_function=lambda _n: (lambda *_a, **_k: (_ for _ in ()).throw(kernel_exc))
            ),
        )

    rng = np.random.default_rng(7)
    s_img = rng.normal(100.0, 20.0, size=(32, 32))
    t_img = s_img[8:16, 8:16].copy()

    monkeypatch.setattr(gpu, "_CUPY_CACHE", {})
    with patch.dict("sys.modules", {"cupy": _make_fake_cupy(_FakeCUDART("driver failure"))}):
        with pytest.raises(_FakeCUDART):
            gpu.gpu_match_template_2d(s_img, t_img, device="cupy")
        assert gpu.gpu_match_template_2d(s_img, t_img, device="auto") is None

    monkeypatch.setattr(gpu, "_CUPY_CACHE", {})
    with patch.dict("sys.modules", {"cupy": _make_fake_cupy(_FakeOOM("out of memory"))}):
        assert gpu.gpu_match_template_2d(s_img, t_img, device="cupy") is None

    monkeypatch.setattr(gpu, "_CUPY_CACHE", {})
    with patch.dict("sys.modules", {"cupy": _make_fake_cupy(RuntimeError("unexpected kernel bug"))}):
        with pytest.raises(RuntimeError, match="unexpected kernel bug"):
            gpu.gpu_match_template_2d(s_img, t_img, device="auto")
    monkeypatch.setattr(gpu, "_CUPY_CACHE", {})


@pytest.mark.skipif(not CV2_AVAILABLE, reason="opencv-python not installed in this interpreter")
def test_e2e_dic_benchmark_smoke():
    from benchmarks import bench_dic_e2e

    report = bench_dic_e2e.run_e2e_benchmark(
        devices=("auto", "cpu"),
        repeats=1,
        size=160,
        subset_size=21,
        step=24,
        warmup=0,
    )
    assert report["workload"]["poi_count"] > 0
    assert report["results"]["cpu"]["available"] is True
    auto_rec = report["results"]["auto"]
    assert auto_rec["available"] is True
    assert auto_rec["parity_vs_cpu"]["valid_mismatch_count"] == 0
    assert auto_rec["parity_vs_cpu"]["max_abs_err_u_px"] < 1e-4


@pytest.mark.skipif(not CV2_AVAILABLE, reason="OpenCV is required")
def test_compact_single_gauge_avoids_transfers_but_honors_explicit_devices(monkeypatch):
    import ezdic_core as core

    image = np.random.default_rng(43).integers(0, 255, size=(100, 100), dtype=np.uint8)
    template = image[25:66, 25:66].astype(np.float32)
    rect = (25, 25, 41, 41)
    calls = []

    def observe(*args, device=None):
        calls.append(gpu.resolve_device_preference(device))
        return None

    monkeypatch.setattr(gpu, "gpu_match_template_2d", observe)
    for policy in ("auto", "cpu"):
        core.match_template_candidate(image, rect, template, 24, device=policy)
    assert not calls
    for policy in ("opencl", "cupy"):
        with core.device_context(policy):
            core.match_template_candidate_diagnostic(image, rect, template, 24)
    assert calls == ["opencl", "cupy"]


def test_no_opencl_platform_preserves_automatic_cpu_and_explicit_error(monkeypatch):
    """The OpenCL Python module can be present on a driverless Windows host."""
    import sys

    class DriverError(Exception):
        pass

    def missing_platform():
        raise DriverError("clGetPlatformIDs failed: PLATFORM_NOT_FOUND_KHR")

    fake = SimpleNamespace(LogicError=DriverError, get_platforms=missing_platform)
    monkeypatch.setitem(sys.modules, "pyopencl", fake)
    monkeypatch.setattr(gpu, "_probe_cupy", lambda **kwargs: None)
    assert gpu.get_gpu_backend("auto").backend == "cpu"
    with pytest.raises(RuntimeError, match="PLATFORM_NOT_FOUND_KHR") as caught:
        gpu.get_gpu_backend("opencl")
    assert isinstance(caught.value.__cause__, DriverError)
    assert _available_backends("cpu", "opencl") == ["cpu"]
