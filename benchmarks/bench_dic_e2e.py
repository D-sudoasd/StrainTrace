"""End-to-end 2D DIC GPU-vs-CPU timing and numerical parity benchmark.

Measures full ``ezdic_core.run_2d_dic`` wall time (image prep, host<->device
transfer, batched ZNCC search, IC-GN/IC-LM subset refinement, spatial outlier
filtering, local polynomial strain computation, and output dict assembly) across
``cupy``, ``opencl``, and ``cpu`` on a synthetic 1024x1024 (~4000 POI) field.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import ezdic_core as core  # noqa: E402
import ezdic_gpu as gpu  # noqa: E402


def _build_synthetic_workload(
    *,
    size: int = 1024,
    subset_size: int = 21,
    step: int = 14,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    ref = core.generate_synthetic_speckle(size, size, seed=seed)
    F = np.array([[1.014, 0.0025], [-0.0015, 0.995]], dtype=np.float64)
    defm = core.warp_image_deformation_gradient(ref, F)
    margin = max(32, subset_size + 16)
    roi = (margin, margin, size - 2 * margin, size - 2 * margin)
    return ref, defm, roi


def _max_abs_err(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return float("nan")
    return float(np.max(np.abs(a[mask] - b[mask])))


def run_e2e_benchmark(
    *,
    devices: Sequence[str] = ("cupy", "opencl", "cpu"),
    repeats: int = 5,
    size: int = 1024,
    subset_size: int = 21,
    step: int = 14,
    solver: str = core.DIC_SOLVER_ICGN,
    pyramid_levels: int = 1,
    warmup: int = 1,
) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    ref, defm, roi = _build_synthetic_workload(size=size, subset_size=subset_size, step=step)
    grid_x, _ = core.build_poi_grid(roi, subset_size, step, ref.shape)
    poi_count = int(grid_x.size)

    records: dict[str, dict[str, Any]] = {}
    outputs: dict[str, dict[str, Any]] = {}

    for dev in devices:
        try:
            info = gpu.get_gpu_backend(dev)
        except Exception as exc:
            records[dev] = {"device": dev, "available": False, "error": str(exc)}
            continue

        for _ in range(max(0, warmup)):
            core.run_2d_dic(
                ref,
                defm,
                roi,
                subset_size=subset_size,
                step=step,
                solver=solver,
                pyramid_levels=pyramid_levels,
                device=dev,
            )

        timings: list[float] = []
        last_field: dict[str, Any] | None = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            last_field = core.run_2d_dic(
                ref,
                defm,
                roi,
                subset_size=subset_size,
                step=step,
                solver=solver,
                pyramid_levels=pyramid_levels,
                device=dev,
            )
            t1 = time.perf_counter()
            timings.append(t1 - t0)

        assert last_field is not None
        outputs[dev] = last_field
        median_s = statistics.median(timings)
        records[dev] = {
            "device": dev,
            "available": True,
            "resolved_backend": info.backend,
            "device_name": info.device_name,
            "repeats": int(repeats),
            "times_s": [round(t, 6) for t in timings],
            "median_s": median_s,
            "mean_s": statistics.mean(timings),
            "min_s": min(timings),
            "max_s": max(timings),
            "pois_per_s_median": poi_count / median_s if median_s > 0 else float("inf"),
            "valid_fraction": float(np.mean(last_field["valid"])),
            "strain_valid_fraction": float(np.mean(last_field["strain_valid"])),
        }

    cpu_rec = records.get("cpu")
    cpu_out = outputs.get("cpu")
    cpu_median = cpu_rec["median_s"] if cpu_rec and cpu_rec.get("available") else None

    for dev, rec in records.items():
        if not rec.get("available"):
            continue
        rec["speedup_vs_cpu"] = (cpu_median / rec["median_s"]) if (cpu_median and rec["median_s"] > 0) else None
        if cpu_out is not None and dev in outputs:
            out = outputs[dev]
            rec["parity_vs_cpu"] = {
                "valid_mismatch_count": int(np.sum(out["valid"] != cpu_out["valid"])),
                "strain_valid_mismatch_count": int(np.sum(out["strain_valid"] != cpu_out["strain_valid"])),
                "max_abs_err_u_px": _max_abs_err(out["u"], cpu_out["u"]),
                "max_abs_err_v_px": _max_abs_err(out["v"], cpu_out["v"]),
                "max_abs_err_Exx": _max_abs_err(out["Exx"], cpu_out["Exx"]),
                "max_abs_err_Eyy": _max_abs_err(out["Eyy"], cpu_out["Eyy"]),
                "max_abs_err_Exy": _max_abs_err(out["Exy"], cpu_out["Exy"]),
            }

    return {
        "workload": {
            "image_shape": [int(size), int(size)],
            "roi": list(roi),
            "subset_size": int(subset_size),
            "step": int(step),
            "poi_count": poi_count,
            "solver": solver,
            "pyramid_levels": int(pyramid_levels),
            "repeats": int(repeats),
            "warmup": int(warmup),
        },
        "results": records,
    }


def _format_table(report: dict[str, Any]) -> str:
    wl = report["workload"]
    lines = [
        f"E2E 2D DIC Benchmark ({wl['image_shape'][0]}x{wl['image_shape'][1]}, "
        f"POIs={wl['poi_count']}, subset={wl['subset_size']}, step={wl['step']}, "
        f"solver={wl['solver']}, repeats={wl['repeats']})",
        f"{'Device':<8} {'Backend':<8} {'Device Name':<28} {'Median(s)':>10} {'Mean(s)':>10} {'Speedup':>9} {'MaxErrU(px)':>12} {'MaxErrExx':>12}",
        "-" * 105,
    ]
    for dev, rec in report["results"].items():
        if not rec.get("available"):
            lines.append(f"{dev:<8} {'N/A':<8} {rec.get('error', 'unavailable')[:28]:<28}")
            continue
        sp = f"{rec['speedup_vs_cpu']:.2f}x" if rec.get("speedup_vs_cpu") else "N/A"
        par = rec.get("parity_vs_cpu") or {}
        eu = f"{par['max_abs_err_u_px']:.3e}" if "max_abs_err_u_px" in par else "N/A"
        ex = f"{par['max_abs_err_Exx']:.3e}" if "max_abs_err_Exx" in par else "N/A"
        lines.append(
            f"{dev:<8} {rec['resolved_backend']:<8} {rec['device_name'][:28]:<28} "
            f"{rec['median_s']:>10.4f} {rec['mean_s']:>10.4f} {sp:>9} {eu:>12} {ex:>12}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E2E 2D DIC GPU-vs-CPU timing and parity benchmark")
    parser.add_argument(
        "--devices",
        nargs="+",
        default=["cupy", "opencl", "cpu"],
        help="Backends to benchmark (default: cupy opencl cpu)",
    )
    parser.add_argument("--device", default=None, help="Single backend override (e.g. cupy, opencl, cpu, auto)")
    parser.add_argument("--repeats", type=int, default=5, help="Timed repeats per device (default: 5)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per device (default: 1)")
    parser.add_argument("--size", type=int, default=1024, help="Synthetic image width/height (default: 1024)")
    parser.add_argument("--subset-size", type=int, default=21, help="Subset size (default: 21)")
    parser.add_argument("--step", type=int, default=14, help="POI grid step (default: 14)")
    parser.add_argument("--solver", default=core.DIC_SOLVER_ICGN, choices=(core.DIC_SOLVER_ICGN, core.DIC_SOLVER_ICLM))
    parser.add_argument("--pyramid-levels", type=int, default=1)
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    devices = [args.device] if args.device else list(args.devices)
    report = run_e2e_benchmark(
        devices=devices,
        repeats=args.repeats,
        size=args.size,
        subset_size=args.subset_size,
        step=args.step,
        solver=args.solver,
        pyramid_levels=args.pyramid_levels,
        warmup=args.warmup,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_table(report))
        print("\nJSON_SUMMARY=" + json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
