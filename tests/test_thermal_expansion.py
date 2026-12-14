"""Frame and temperature controls for the optional thermal workflow."""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from straintrace_thermal.align import align
from straintrace_thermal.cli import main
from straintrace_thermal.measure import fit_windows
from straintrace_thermal.thermal_checks import publish_new, read_alignment, verify_run


@pytest.fixture
def records(tmp_path, monkeypatch):
    epoch = 1750000000
    names = ["a.tif", "b.tif", "c.tif"]
    data = np.random.default_rng(77).integers(0, 255, (96, 144), dtype=np.uint8)
    for i, name in enumerate(names):
        path = tmp_path / name
        Image.fromarray(data).save(path)
        os.utime(path, (epoch + i, epoch + i))
    pd.DataFrame({"Count": [0, 1, 2], "Filename_1_0": names, "Time_1_0": [0, 1, 2]}).to_csv(
        tmp_path / "camera.csv", index=False
    )
    log = pd.DataFrame({
        "日期": [datetime.fromtimestamp(epoch + i, timezone.utc).strftime("%H:%M:%S %Y-%m-%d") for i in (0, 2)],
        "Unit": ["℃", "℃"], "T": [10., 30.],
    })
    monkeypatch.setattr(pd, "read_excel", lambda *args, **kwargs: log)
    settings = dict(index="camera.csv", thermometer="temperature.xlsx", utc_offset_hours=0,
                    channels=["T"], clock="mtime_each", method="linear", max_gap_s=2,
                    max_nearest_s=1, clock_confirmed=True)
    return settings, log


@pytest.mark.parametrize("change", ["clock", "duplicate", "outside", "gap", "tie", "bad_limit"])
def test_no_implicit_time_assumptions(tmp_path, records, change):
    settings, log = records
    if change == "clock":
        settings["clock_confirmed"] = False
    elif change == "duplicate":
        log.loc[1, "日期"] = log.loc[0, "日期"]
    elif change == "outside":
        os.utime(tmp_path / "a.tif", (1749999999, 1749999999))
    elif change == "gap":
        settings["max_gap_s"] = 1
    elif change == "tie":
        settings["method"] = "nearest"
    else:
        settings["max_gap_s"] = np.inf
    with pytest.raises(ValueError):
        align(tmp_path, settings)


def test_alignment_retains_support_and_detects_swapped_frames(tmp_path, records):
    settings, _ = records
    data = align(tmp_path, settings)
    assert data.temperature_C.tolist() == [10., 20., 30.]
    assert data.left_rows.tolist() == [3, 3, 4]
    assert data.right_rows.tolist() == [3, 4, 4]
    aligned = tmp_path / "aligned.csv"
    data.filename = data.filename[::-1].to_numpy()
    data.to_csv(aligned, index=False)
    with pytest.raises(ValueError, match="Alignment does not match"):
        read_alignment(tmp_path, aligned, {"alignment": settings})


def test_thermal_branch_selection_precedes_fitting():
    data = pd.DataFrame(dict(id="RD", sample="A", direction="rolling", frame=range(6),
                             temperature_C=[10, 20, 30, 30, 20, 10],
                             microstrain=[0, 200, 400, 300, 200, 100]))
    with pytest.raises(ValueError, match="heating and cooling"):
        fit_windows(data, [{"name": "all"}])
    fit = fit_windows(data, [{"name": "heat", "last_frame": 2}, {"name": "cool", "first_frame": 3}])
    np.testing.assert_allclose(fit.CTE_micro_per_K, [20, 10])
    assert fit.n.tolist() == [3, 3]


def test_cli_rejects_unreviewed_regions_and_stale_summary(tmp_path, records):
    settings, _ = records
    cfg = dict(images=".", alignment=settings, regions_confirmed=False,
               tracking=dict(subset_px=21, radius_px=8, min_corr=.8, max_fb_px=.6),
               directions=[dict(id="A", sample="control", direction="x", min_valid=1,
                                gauges=[[[34, 45], [106, 45]]])], windows=[dict(name="all")])
    path, csv, run = (tmp_path / f for f in ("config.json", "aligned.csv", "new"))
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert main(["align", str(path), str(csv)]) == 0
    assert main(["align", str(path), str(csv)]) != 0
    args = ["measure", str(path), str(csv), str(run)]
    assert main(args) != 0 and not run.exists()
    cfg["regions_confirmed"] = True
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert main(args) == 0
    verify_run(run)
    (run / "fits.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="fits.csv"):
        verify_run(run)


def test_pair_publication_preserves_existing_detail(tmp_path):
    stage, first, second = (tmp_path / f for f in ("stage", "summary", "detail"))
    stage.write_bytes(b"new")
    second.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        publish_new([(stage, first), (stage, second)])
    assert not first.exists() and second.read_bytes() == b"original"
