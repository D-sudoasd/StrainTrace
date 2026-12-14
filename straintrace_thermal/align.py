"""Align a camera index and TA612 workbook according to an explicit acquisition profile."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def align(raw, config):
    if config.get("clock_confirmed") is not True:
        raise ValueError("Confirm the camera and thermometer clock relationship first")
    index = pd.read_csv(raw / config["index"])
    log = pd.read_excel(raw / config["thermometer"], header=1)
    zone = timezone(timedelta(hours=config["utc_offset_hours"]))
    stamps = np.array(
        [
            datetime.strptime(value, "%H:%M:%S %Y-%m-%d")
            .replace(tzinfo=zone)
            .timestamp()
            for value in log["日期"]
        ]
    )
    if not len(index) or len(stamps) < 2:
        raise ValueError("Empty sequence or insufficient temperature records")
    channels = config["channels"]
    reserved = {
        "frame",
        "filename",
        "temperature_C",
        "image_time_s",
        "left_time_s",
        "right_time_s",
        "left_delta_s",
        "right_weight",
        "left_rows",
        "right_rows",
    }
    if not isinstance(channels, list) or reserved.intersection(channels):
        raise ValueError("Use distinct, non-reserved channel names")
    temperatures = log[channels].apply(pd.to_numeric, errors="raise")
    if (
        not channels
        or len(set(channels)) != len(channels)
        or not np.isfinite(temperatures).all().all()
    ):
        raise ValueError("Check the selected thermocouple channels")
    if set(log.Unit) != {"℃"} or np.any(np.diff(stamps) <= 0):
        raise ValueError("Expected unique, increasing °C records")
    paths = [
        raw / Path(str(name).replace("\\", "/")).name for name in index.Filename_1_0
    ]
    if set(paths) != set(raw.glob("*.tif")) or len(set(paths)) != len(paths):
        raise ValueError("TIFF files and camera index disagree")
    rel = index.Time_1_0.to_numpy() - index.Time_1_0.iloc[0]
    if (
        not np.array_equal(index.Count, np.arange(len(paths)))
        or not np.isfinite(rel).all()
        or np.any(np.diff(rel) <= 0)
    ):
        raise ValueError("Check camera frame IDs and times before alignment")
    mtime = np.array([path.stat().st_mtime for path in paths])
    clock = config["clock"]
    if clock == "mtime_each":
        times = mtime
    elif clock == "mtime_median_anchor":
        times = np.median(mtime - rel) + rel
    else:
        raise ValueError(f"Unknown clock: {clock}")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Image timestamps must increase")
    unique = stamps
    policy = config["method"]
    if policy not in ("nearest", "linear"):
        raise ValueError("Expected nearest or linear")
    values = temperatures.to_numpy()
    limit = config["max_gap_s" if policy == "linear" else "max_nearest_s"]
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("An explicit finite time tolerance is required")
    rows = []
    for frame, (path, t) in enumerate(zip(paths, times)):
        if not unique[0] <= t <= unique[-1]:
            raise ValueError(f"Frame {frame} outside logger coverage")
        j = int(np.searchsorted(unique, t))
        lo, hi = max(0, j - 1), min(len(unique) - 1, j)
        if j < len(unique) and unique[j] == t:
            lo = hi = j
        if policy == "nearest":
            if lo != hi and t - unique[lo] == unique[hi] - t:
                raise ValueError(f"Ambiguous nearest logger record for frame {frame}")
            k = min((lo, hi), key=lambda n: abs(unique[n] - t))
            lo = hi = k
        if lo == hi:
            if policy == "nearest" and abs(t - unique[lo]) > limit:
                raise ValueError(f"Frame {frame} exceeds allowed distance to logger")
            weight = 0.0
        else:
            if unique[hi] - unique[lo] > config["max_gap_s"]:
                raise ValueError(f"Frame {frame} crosses unsupported temperature gap")
            weight = (t - unique[lo]) / (unique[hi] - unique[lo])
        readings = (1 - weight) * values[lo] + weight * values[hi]
        rows.append(
            dict(
                frame=frame,
                filename=path.name,
                temperature_C=readings.mean(),
                image_time_s=t,
                left_time_s=unique[lo],
                right_time_s=unique[hi],
                left_delta_s=t - unique[lo],
                right_weight=weight,
                left_rows=lo + 3,
                right_rows=hi + 3,
                **dict(zip(channels, readings)),
            )
        )
    return pd.DataFrame(rows)
