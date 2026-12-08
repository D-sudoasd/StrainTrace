"""Align a camera index and TA612 workbook according to an explicit acquisition profile."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def align(raw, config):
    index = pd.read_csv(raw / config["index"])
    log = pd.read_excel(raw / config["thermometer"], header=1)
    zone = timezone(timedelta(hours=config["utc_offset_hours"]))
    stamps = np.array([datetime.strptime(value, "%H:%M:%S %Y-%m-%d").replace(tzinfo=zone).timestamp()
                       for value in log["日期"]])
    channels = config["channels"]
    temperatures = log[channels].apply(pd.to_numeric, errors="raise")
    if not channels or len(set(channels)) != len(channels) or not np.isfinite(temperatures).all().all():
        raise ValueError("Check the selected thermocouple channels")
    if set(log.Unit) != {"℃"} or np.any(np.diff(stamps) < 0):
        raise ValueError("Expected chronological °C records")
    paths = [raw / Path(str(name).replace("\\", "/")).name for name in index.Filename_1_0]
    if set(paths) != set(raw.glob("*.tif")) or len(set(paths)) != len(paths):
        raise ValueError("TIFF files and camera index disagree")
    rel = index.Time_1_0.to_numpy() - index.Time_1_0.iloc[0]
    if not np.array_equal(index.Count, np.arange(len(paths))) or np.any(np.diff(rel) <= 0):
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
    unique, start, counts = np.unique(stamps, return_index=True, return_counts=True)
    policy = config["method"]
    if policy not in ("nearest", "linear"):
        raise ValueError("Expected nearest or linear")
    values = temperatures.to_numpy()
    grouped = np.array([values[a:a+n].mean(axis=0) for a,n in zip(start,counts)])
    rows = []
    for frame, (path,t) in enumerate(zip(paths,times)):
        j = int(np.searchsorted(unique,t))
        lo,hi = max(0,j-1),min(len(unique)-1,j)
        if j < len(unique) and unique[j] == t:
            lo = hi = j
        if policy == "nearest":
            k = min((lo,hi),key=lambda n: abs(unique[n]-t))
            lo = hi = k
        if lo == hi:
            if abs(t-unique[lo]) > config["max_nearest_s"]:
                raise ValueError(f"Frame {frame} exceeds allowed distance to logger")
            weight = 0.
        else:
            if unique[hi]-unique[lo] > config["max_gap_s"]:
                raise ValueError(f"Frame {frame} crosses unsupported temperature gap")
            weight = (t-unique[lo])/(unique[hi]-unique[lo])
        # For a nearest-record profile, select the first logged row at a duplicated time.
        # The interpolation profile pools simultaneous logger readings channel by channel.
        if policy == "nearest":
            readings = values[start[lo]]
        else:
            readings = (1-weight)*grouped[lo] + weight*grouped[hi]
        def source_rows(k):
            n = 1 if policy == "nearest" else counts[k]
            return "|".join(str(i+3) for i in range(start[k],start[k]+n))
        rows.append(dict(frame=frame,filename=path.name,temperature_C=readings.mean(),
                         image_time_s=t,left_time_s=unique[lo],right_time_s=unique[hi],
                         left_delta_s=t-unique[lo],right_weight=weight,
                         left_rows=source_rows(lo),right_rows=source_rows(hi),
                         **dict(zip(channels,readings))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text(encoding="utf-8-sig"))
    data=align((args.config.parent / cfg["images"]).resolve(),cfg["alignment"])
    data.to_csv(args.output,index=False,encoding="utf-8-sig")
