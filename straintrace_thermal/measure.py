"""Run StrainTrace virtual gauges from an agreed first-frame geometry and alignment."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .thermal_checks import OUTPUTS, read_alignment, sha


def read_gray(path):
    with Image.open(path) as image:
        if image.mode != "L":
            raise ValueError(f"Expected 8-bit grayscale: {path}")
        return np.asarray(image)


def track(core, ref, image, point, settings):
    x, y = point
    side, radius = settings["subset_px"], settings["radius_px"]
    border = radius + 2
    half = side // 2
    x0, y0 = x - half - border, y - half - border
    extent = side + 2 * border
    slices = np.s_[y0 : y0 + extent, x0 : x0 + extent]
    rect = (border, border, side, side)
    template = ref[y - half : y + half + 1, x - half : x + half + 1].astype(np.float32)
    forward = core.match_template_candidate_diagnostic(
        image[slices], rect, template, radius
    )
    candidate = forward["candidate_rect"]
    delta = np.subtract(candidate[:2], rect[:2])
    score = forward["score"]
    valid = (
        score >= settings["min_corr"]
        and not forward["peak_is_ambiguous"]
        and max(abs(delta)) < radius - 1
    )
    error = np.nan
    if valid:
        patch = core.extract_patch_subpixel(image[slices], candidate)
        reverse = core.match_template_candidate_diagnostic(
            ref[slices], rect, patch, radius
        )
        error = np.linalg.norm(np.subtract(reverse["candidate_rect"][:2], rect[:2]))
        valid = (
            reverse["score"] >= settings["min_corr"]
            and not reverse["peak_is_ambiguous"]
            and error <= settings["max_fb_px"]
        )
    return np.asarray(point) + delta, score, error, valid


def fit_windows(means, windows):
    rows = []
    if not all(isinstance(w.get("name"), str) and w["name"].strip() for w in windows):
        raise ValueError("Use nonempty window names")
    if not windows or len({w["name"] for w in windows}) != len(windows):
        raise ValueError("Require unique named fit windows")
    for key, series in means.groupby("id", sort=False):
        for win in windows:
            if "ids" in win and key not in win["ids"]:
                continue
            data = series.sort_values("frame")
            if (
                data.frame.duplicated().any()
                or not np.isfinite(data.temperature_C).all()
            ):
                raise ValueError(f"Invalid observations for {key}")
            if "first_frame" in win:
                data = data[data.frame >= win["first_frame"]]
            if "last_frame" in win:
                data = data[data.frame <= win["last_frame"]]
            dt = np.diff(data.temperature_C.to_numpy(float))
            if (dt > 0).any() and (dt < 0).any():
                raise ValueError(
                    f"Separate heating and cooling by frame for {key} {win['name']}"
                )
            data = data.dropna(subset=["microstrain"])
            t = data.temperature_C
            keep = t.notna()
            if "low" in win:
                keep &= t.gt(win["low"]) if win.get("open_low") else t.ge(win["low"])
            if "high" in win:
                keep &= t.le(win["high"])
            t = t[keep].to_numpy()
            e = data.loc[keep, "microstrain"].to_numpy()
            if len(t) < 3 or not np.isfinite(e).all() or np.ptp(t) == 0:
                raise ValueError(f"Insufficient observations for {key} {win['name']}")
            slope, intercept = np.polyfit(t, e, 1)
            residual = e - (slope * t + intercept)
            total = np.sum((e - e.mean()) ** 2)
            rows.append(
                dict(
                    id=key,
                    sample=series["sample"].iloc[0],
                    direction=series.direction.iloc[0],
                    first_frame=int(data.loc[keep, "frame"].min()),
                    last_frame=int(data.loc[keep, "frame"].max()),
                    window=win["name"],
                    n=len(t),
                    Tmin_C=min(t),
                    Tmax_C=max(t),
                    CTE_micro_per_K=slope,
                    intercept_microstrain=intercept,
                    R2=1 - np.sum(residual**2) / total if total > 0 else np.nan,
                    residual_rms_microstrain=np.sqrt(np.mean(residual**2)),
                )
            )
    if not rows:
        raise ValueError("No fit window matches a direction")
    return pd.DataFrame(rows)


def run(cfgfile, aligned, out):
    import ezdic_core as core

    frozen = getattr(sys, "frozen", False)
    source = (
        Path(sys._MEIPASS) / "sources" / "ezdic_core.py"
        if frozen
        else Path(core.__file__).resolve()
    )
    config_hash, alignment_hash = sha(cfgfile), sha(aligned)
    cfg = json.loads(cfgfile.read_text(encoding="utf-8-sig"))
    root = (cfgfile.parent / cfg["images"]).resolve()
    if cfg.get("regions_confirmed") is not True:
        raise ValueError("Review gauge regions before measurement")
    al, paths = read_alignment(root, aligned, cfg)
    fingerprints = {p.name: sha(p) for p in paths}
    settings = cfg["tracking"]
    side = settings["subset_px"]
    if not (
        np.isfinite(settings["max_fb_px"])
        and settings["max_fb_px"] >= 0
        and 0 <= settings["min_corr"] <= 1
    ):
        raise ValueError("Invalid tracking quality thresholds")
    if side <= 0 or side % 2 != 1 or settings["radius_px"] < 2:
        raise ValueError("Check subset size and search radius")
    margin = side // 2 + settings["radius_px"] + 2
    ref = read_gray(paths[0])
    gauges = []
    directions = cfg["directions"]
    if not all(isinstance(v.get("id"), str) and v["id"].strip() for v in directions):
        raise ValueError("Direction identifiers must be nonempty strings")
    if len({v["id"] for v in directions}) != len(directions) or not directions:
        raise ValueError("Each measured direction needs a unique id")
    for v in directions:
        if not 1 <= v["min_valid"] <= len(v["gauges"]):
            raise ValueError(f"Invalid min_valid for {v['id']}")
        unique_pairs = set()
        for number, ends in enumerate(v["gauges"], 1):
            if np.asarray(ends).shape != (2, 2) or not np.issubdtype(
                np.asarray(ends).dtype, np.integer
            ):
                raise ValueError(
                    "Expected two integral first-frame (x,y) coordinates per gauge"
                )
            a, b = map(tuple, ends)
            pair = frozenset((a, b))
            if pair in unique_pairs:
                raise ValueError("Duplicated or reversed gauge")
            unique_pairs.add(pair)
            for x, y in (a, b):
                if min(x, y, ref.shape[1] - 1 - x, ref.shape[0] - 1 - y) < margin:
                    raise ValueError(f"Incomplete search window: {v['id']} {number}")
            l0 = np.linalg.norm(np.subtract(b, a))
            if l0 == 0:
                raise ValueError("Coincident gauge endpoints")
            gauges.append((v["id"], number, a, b, l0))
    points = sorted({p for _, _, a, b, _ in gauges for p in (a, b)})
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(cfgfile, out / "config.json")
    shutil.copyfile(aligned, out / "alignment.csv")
    rows = []
    for frame, path in enumerate(paths):
        image = read_gray(path) if frame else ref
        if image.shape != ref.shape:
            raise ValueError(f"Frame size changed: {path}")
        result = {
            p: track(core, ref, image, p, settings)
            if frame
            else (np.asarray(p), 1.0, 0.0, True)
            for p in points
        }
        for key, k, a, b, l0 in gauges:
            pa, sa, ea, va = result[a]
            pb, sb, eb, vb = result[b]
            good = va and vb
            length = np.linalg.norm(pb - pa) if good else np.nan
            rows.append(
                (
                    key,
                    frame,
                    k,
                    *pa,
                    *pb,
                    sa,
                    sb,
                    ea,
                    eb,
                    good,
                    l0,
                    length,
                    length - l0,
                    (length / l0 - 1) * 1e6,
                )
            )
        if frame % 100 == 0:
            print(f"{out.name}: {frame + 1}/{len(paths)}", flush=True)
    data = pd.DataFrame(
        rows,
        columns="id frame gauge x1 y1 x2 y2 corr1 corr2 fb1_px fb2_px valid L0_px L_px delta_L_px microstrain".split(),
    )
    means = (
        data.groupby(["id", "frame"], sort=False)
        .agg(
            valid_gauges=("valid", "sum"),
            microstrain=("microstrain", "mean"),
            L_px=("L_px", "mean"),
            delta_L_px=("delta_L_px", "mean"),
        )
        .reset_index()
    )
    info = pd.DataFrame(
        [
            {k: v[k] for k in ("id", "sample", "direction", "min_valid")}
            for v in directions
        ]
    )
    means = means.merge(info, validate="many_to_one").merge(
        al[["frame", "filename", "temperature_C"]], validate="many_to_one"
    )
    means.loc[
        means.valid_gauges < means.min_valid, ["microstrain", "L_px", "delta_L_px"]
    ] = np.nan
    summary = fit_windows(means, cfg["windows"])
    for df, filename in [
        (data, "gauges.csv"),
        (means, "frames.csv"),
        (summary, "fits.csv"),
    ]:
        df.to_csv(out / filename, index=False, encoding="utf-8-sig")
    commit = None
    if not frozen and (source.parent / ".git").exists() and shutil.which("git"):
        rev = subprocess.run(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            errors="replace",
        )
        if rev.returncode == 0:
            commit = rev.stdout.strip()
    if sha(cfgfile) != config_hash or sha(aligned) != alignment_hash:
        raise ValueError("Configuration or frame alignment changed during measurement")
    if (
        any(sha(p) != fingerprints[p.name] for p in paths)
        or sha(cfgfile) != sha(out / "config.json")
        or sha(aligned) != sha(out / "alignment.csv")
    ):
        raise ValueError("Source changed during measurement")
    read_alignment(root, aligned, cfg)
    provenance = dict(
        image_sha256=fingerprints,
        output_sha256={n: sha(out / n) for n in OUTPUTS},
        images=str(root),
        core_file=str(source),
        core_sha256=sha(source),
        core_commit=commit,
        alignment_sha256=sha(aligned),
        config_sha256=sha(cfgfile),
        first_image_sha256=sha(paths[0]),
        frames=len(paths),
    )
    (out / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf8"
    )
