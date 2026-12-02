"""Unit tests for StrainTrace (ezDIC) default-on discrete GPU acceleration."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

import ezdic_gpu as gpu

CV2_AVAILABLE = importlib.util.find_spec("cv2") is not None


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

            res_cl = gpu.batched_refine_subsets_ic_gpu(prep, xs, ys, 21, p0, method=method, device="opencl")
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
