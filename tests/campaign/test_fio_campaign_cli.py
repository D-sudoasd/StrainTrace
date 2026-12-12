"""Campaign scan CLI and on-disk DESY clock provenance."""

import json
from pathlib import Path

import pytest

from straintrace_campaign import cli, workflow


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "raw"
    batch = root / "camera_scans" / "test_scan"
    batch.mkdir(parents=True)
    (batch / "cbf_000007.cbf").write_bytes(b"synthetic filename counter")
    (root / "unrelated").mkdir()
    (root / "unrelated" / "dic_1.tif").write_bytes(b"other stream")
    fio = batch / "eh3scan_901.fio"
    fio.write_text("%d\n Col 1 frame_no DOUBLE\n Col 2 recorded DOUBLE\n 7 1700000001\n", encoding="utf-8")
    project = tmp_path / "campaign"
    workflow.init_project(project, "synthetic", {"raw": root})
    return project, fio


def test_scan_forwards_explicit_fio_columns_without_broadening_image_glob(tmp_path: Path, capsys) -> None:
    project, fio = _setup(tmp_path)
    content = fio.read_bytes()
    args = [
        "scan", str(project), "raw", "--adapter", "desy", "--pattern", "**/*.cbf",
        "--fio-counter-column", "frame_no", "--fio-timestamp-column", "recorded",
    ]
    assert cli.main(args) == cli.EXIT_OK
    (batch,) = json.loads(capsys.readouterr().out)["acquisitions"]
    (measurement,) = batch["measurement_frames"]
    assert measurement["timestamp_source"] == "FIO_LOG"
    assert measurement["timestamp_source_line"] == 4
    assert measurement["timestamp_unix_s"] == 1_700_000_001
    assert measurement["scan_id"] == 901 and measurement["native_cbf_frame"] == 7
    assert cli.main(args) == cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)["acquisitions"] == []
    assert fio.read_bytes() == content


@pytest.mark.parametrize(
    ("adapter", "options"),
    [
        ("generic", ["--fio-counter-column", "frame_no"]),
        ("desy", ["--fio-timestamp-column", "recorded"]),
        ("desy_camera", ["--fio-counter-column", "timestamp"]),
        ("desy", ["--fio-counter-column", "  "]),
        ("desy", ["--fio-counter-column", "frame_no", "--fio-timestamp-column", " "]),
    ],
)
def test_cli_refuses_ambiguous_fio_options_before_project_write(
    tmp_path: Path, capsys, adapter: str, options: list[str],
) -> None:
    project, _ = _setup(tmp_path)
    initial = (project / "project.json").read_bytes()
    assert cli.main(["scan", str(project), "raw", "--adapter", adapter, *options]) == cli.EXIT_ARGUMENT
    assert json.loads(capsys.readouterr().err)["error"]["error_code"] == "ADAPTER_FIO_COLUMNS_INVALID"
    assert (project / "project.json").read_bytes() == initial


def test_rescan_refreshes_diagnostics_even_when_frame_values_stay_missing(tmp_path: Path) -> None:
    project, fio = _setup(tmp_path)
    pattern = {"image_pattern": "**/*.cbf", "fio_counter_column": "frame_no", "fio_timestamp_column": "recorded"}

    def scan() -> list[dict]:
        return workflow.scan(project, "raw", adapter="desy", pattern=pattern)

    (old,) = scan()
    assert old["metadata"]["fio_clock_mapping"]["matched_measurement_frames"] == 1
    name = old["acquisition_id"]
    # Keep the native row but invalidate its timestamp in the synthetic source.
    fio.write_text(fio.read_text(encoding="utf-8").replace("1700000001", "<no-data>"), encoding="utf-8")
    (current,) = scan()
    assert current["acquisition_id"] == name
    assert current["metadata"]["fio_clock_mapping"]["matched_measurement_frames"] == 0
    (missing,) = current["measurement_frames"]
    assert missing.get("timestamp_unix_s") is None
    issues = current["metadata"]["adapter_source_fields"]["discovery_issues"]
    assert "FIO_CLOCK_VALUE_INVALID" in {issue["code"] for issue in issues}
    assert scan() == []

    # The measurement is still unavailable, but now the requested column is absent.
    fio.write_text(fio.read_text(encoding="utf-8").replace("recorded", "other"), encoding="utf-8")
    (revised,) = scan()
    assert revised["measurement_frames"] == current["measurement_frames"]
    assert "fio_clock_mapping" not in revised["metadata"]
    stored = workflow.load_project(project)["acquisitions"][0]
    issues = stored["metadata"]["adapter_source_fields"]["discovery_issues"]
    assert {issue["code"] for issue in issues} == {"FIO_CLOCK_COLUMNS_MISSING"}
    assert scan() == []


def test_default_scan_keeps_counter_and_timestamp_separate(tmp_path: Path, capsys) -> None:
    project, _ = _setup(tmp_path)
    assert cli.main(["scan", str(project), "raw", "--adapter", "desy", "--pattern", "**/*.cbf"]) == cli.EXIT_OK
    (batch,) = json.loads(capsys.readouterr().out)["acquisitions"]
    assert "fio_clock_mapping" not in batch["metadata"]
    assert batch["measurement_frames"][0].get("timestamp_unix_s") is None
