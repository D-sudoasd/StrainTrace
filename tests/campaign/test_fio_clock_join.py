"""DESY counter-to-clock joins must preserve independent observation identities."""

from pathlib import Path

import pytest

from straintrace_campaign import alignment
from straintrace_campaign.adapters.desy import discover, parse_fio_text
from straintrace_campaign.adapters.generic import read_explicit_frame_mapping
from straintrace_campaign.storage import read_jsonl, relative_artifact, write_jsonl_atomic

T0 = 1_700_000_000
BIG = 2**53
HEADER = "%d\n Col 1 Varex_1 DOUBLE\n Col 2 timestamp DOUBLE\n"


def _batch(
    root: Path, lines: str, *, columns: str = HEADER, mapping: str = "", metadata: str = "",
    filename: str = "eh3scan_901.fio", counter: str = "Varex_1", timestamp: str = "timestamp",
) -> dict:
    directory = root / "camera_scans" / "scan_x"
    directory.mkdir(parents=True)
    (directory / "cbf_000007.cbf").write_bytes(b"synthetic-counter-only")
    (directory / filename).write_text(columns + lines, encoding="utf-8")
    if mapping:
        (directory / "measurement_frames.csv").write_text(mapping, encoding="utf-8")
    if metadata:
        (directory / "frame_metadata.csv").write_text(metadata, encoding="utf-8")
    pattern = {"fio_counter_column": counter, "fio_timestamp_column": timestamp}
    (batch,) = discover(root, pattern=pattern)
    return batch


def _codes(batch: dict) -> set[str]:
    return {issue["code"] for issue in batch["discovery_issues"]}


def _unmatched(batch: dict) -> None:
    (frame,) = batch["measurement_frames"]
    assert frame.get("timestamp_source") != "FIO_LOG"
    assert frame.get("timestamp_unix_s") is None
    assert frame.get("time_s") is None
    assert batch["metadata"].get("fio_clock_mapping", {}).get("matched_measurement_frames", 0) == 0


@pytest.mark.parametrize("filename", ["eh3scan_901.fio", "local.fio"])
def test_duplicate_counter_in_another_or_unidentified_global_scan(tmp_path: Path, filename: str) -> None:
    batch = _batch(
        tmp_path, "7 1700000010\n", filename=filename,
        mapping="frame,native_cbf_frame,scan_id,scan_id_is_global_fio\n85,7,902,true\n",
    )
    _unmatched(batch)
    assert "FIO_SCAN_IDENTITY_CONFLICT" in _codes(batch)
    assert batch["measurement_frames"][0]["scan_id"] == 902


def test_frame_metadata_global_scan_is_not_relabelled_from_directory(tmp_path: Path) -> None:
    batch = _batch(
        tmp_path, "7 1700000010\n",
        metadata="native_frame,scan_id,scan_id_is_global_fio,scan_id_namespace\n7,902,true,global_fio_scan_id\n",
    )
    assert batch["measurement_frames"][0]["scan_id"] == 902
    _unmatched(batch)
    assert "FIO_SCAN_IDENTITY_CONFLICT" in _codes(batch)


@pytest.mark.parametrize("token", ["<no-data>", "not_a_time", "2026-10-15T10:00:00", "None", "NaN"])
def test_invalid_clock_never_counts_as_a_counter_match(tmp_path: Path, token: str) -> None:
    batch = _batch(tmp_path, f"7 {token}\n")
    _unmatched(batch)
    assert "FIO_CLOCK_VALUE_INVALID" in _codes(batch)


@pytest.mark.parametrize("token", ["<no-data>", "1700000030", "0.0", "2026-10-15T10:00:00"])
def test_explicit_time_and_source_survive_conflicting_fio(tmp_path: Path, token: str) -> None:
    mapping = (
        "frame,native_cbf_frame,scan_id,scan_id_is_global_fio,timestamp_unix_s,timestamp_source,clock_id\n"
        "85,7,901,true,1700000011,CBF_HEADER,camera\n"
    )
    batch = _batch(tmp_path, f"7 {token}\n", mapping=mapping)
    (frame,) = batch["measurement_frames"]
    assert frame["timestamp_unix_s"] == T0 + 11
    assert frame["timestamp_source"] == "CBF_HEADER" and frame["clock_id"] == "camera"
    assert frame.get("time_s") is None
    assert _codes(batch) & {"FIO_CLOCK_CONFLICT", "FIO_CLOCK_VALUE_INVALID"}


def test_preserve_accepted_relative_clock_even_if_the_fio_is_absolute(tmp_path: Path) -> None:
    batch = _batch(
        tmp_path, "7 1700000010\n",
        mapping="frame,native_cbf_frame,time_s,timestamp_source,clock_id\n85,7,0.0,hardware,cam\n",
    )
    (frame,) = batch["measurement_frames"]
    assert frame["time_s"] == 0 and frame["timestamp_source"] == "hardware" and frame["clock_id"] == "cam"
    assert frame.get("timestamp_unix_s") is None
    assert "FIO_CLOCK_CONFLICT" in _codes(batch)


def test_named_local_scan_label_does_not_masquerade_as_global(tmp_path: Path) -> None:
    batch = _batch(
        tmp_path, "7 0\n",
        mapping="frame,native_cbf_frame,scan_id,scan_id_is_global_fio,scan_id_namespace\n85,7,119,false,folder\n",
    )
    (frame,) = batch["measurement_frames"]
    assert frame["scan_id"] == 119 and frame["scan_id_is_global_fio"] is False
    assert frame["time_s"] == 0 and frame["timestamp_unix_s"] is None
    assert frame["clock_id"] == "desy.fio.901.timestamp" and frame["timestamp_source_line"] == 4


@pytest.mark.parametrize("token", ["7.000000001", "7.00000000000000001", "6.9999999999", "-7"])
def test_native_counter_is_not_rounded_to_nearest_frame(tmp_path: Path, token: str) -> None:
    batch = _batch(tmp_path, f"{token} 1700000010\n")
    _unmatched(batch)
    assert "FIO_NATIVE_COUNTER_INVALID" in _codes(batch)


@pytest.mark.parametrize(
    ("columns", "line", "clock"),
    [
        (HEADER, "7 1700000010\n", "Varex_1"),
        (HEADER.replace("Col 2", "Col 3"), "7 1700000010\n", "timestamp"),
        (HEADER + " Col 3 Varex_1 DOUBLE\n", "7 1700000010 8\n", "timestamp"),
        (HEADER + " Col 3 timestamp DOUBLE\n", "7 1700000010 1700000011\n", "timestamp"),
    ],
)
def test_ambiguous_column_contract_is_quarantined(tmp_path: Path, columns: str, line: str, clock: str) -> None:
    batch = _batch(tmp_path, line, columns=columns, timestamp=clock)
    _unmatched(batch)
    assert "FIO_CLOCK_COLUMNS_AMBIGUOUS" in _codes(batch)


def test_selecting_unique_renamed_column_keeps_line_numbers(tmp_path: Path) -> None:
    batch = _batch(
        tmp_path, "! acquisition start\n8 1700000010 7\n", columns=HEADER + " Col 3 Varex_1 DOUBLE\n",
        counter="Varex_1__col3",
    )
    (frame,) = batch["measurement_frames"]
    assert frame["timestamp_unix_s"] == T0 + 10 and frame["timestamp_source_line"] == 6
    assert frame["timestamp_basis_namespace"] == "Varex_1__col3"


def test_generated_column_cannot_overwrite_literal_header_or_provenance() -> None:
    parsed = parse_fio_text(
        "%d\n Col 1 i INT\n Col 2 i INT\n Col 3 i__col2 INT\n Col 4 source_line INT\n"
        "1 2 3 999\n"
    )
    (row,) = parsed["rows"]
    assert row["source_line"] == 6
    assert len(set(parsed["columns"])) == 4
    assert [row[key] for key in parsed["columns"]] == [1, 2, 3, 999]
    assert row["i__col2"] == 3


def test_duplicate_counter_with_bad_timestamp_remains_disputed(tmp_path: Path) -> None:
    batch = _batch(tmp_path, "7 <no-data>\n7 1700000011\n")
    _unmatched(batch)
    assert "FIO_DUPLICATE_NATIVE_COUNTER" in _codes(batch)


def test_fractional_native_and_frame_cells_are_not_coerced(tmp_path: Path) -> None:
    csv = tmp_path / "frames.csv"
    csv.write_text("frame,native_cbf_frame\n10,7.00000000000000001\n12.00000000000000001,8\n", encoding="utf-8")
    rows, issues = read_explicit_frame_mapping(csv)
    assert rows == []
    assert {issue["code"] for issue in issues} == {"MAPPING_NATIVE_CBF_COUNTER_INVALID", "MAPPING_FRAME_ID_MISSING"}


def test_adjacent_native_counters_survive_discovery_and_load_alignment(tmp_path: Path) -> None:
    # Deliberately shuffle the FIO order so row-by-row joins cannot pass.
    batch = _batch(
        tmp_path, f"{BIG+1}.0 {T0+2}\n{BIG} {T0}\n",
        mapping=(
            "frame,native_cbf_frame,scan_id,scan_id_is_global_fio\n"
            f"{BIG},{BIG},901,true\n{BIG+1},{BIG+1},901,true\n"
        ),
    )
    axis = batch["measurement_frames"]
    assert [(row["native_cbf_frame"], row["timestamp_source_line"]) for row in axis] == [(BIG, 5), (BIG + 1, 4)]
    assert [row["timestamp_unix_s"] for row in axis] == [T0, T0 + 2]
    batch["acquisition_id"] = "synthetic"
    batch["dimensions"] = {"status": "confirmed", "area_mm2": 5.0}
    source = tmp_path / "source.jsonl"
    write_jsonl_atomic(source, [
        {"frame": i, "native_cbf_frame": BIG + i, "quality_status": "PASS",
         "valid_gauge_count": 3, "engineering_strain_mean": i * 0.01} for i in (0, 1)
    ])
    batch["result"] = {
        "status": "COMPLETE", "fingerprint": "synthetic", "rows_path": relative_artifact(tmp_path, source),
    }
    load_path = tmp_path / "load.csv"
    load_path.write_text(f"timestamp_unix_s,force_N\n{T0},100\n{T0+2},300\n", encoding="utf-8")
    result = alignment.align(batch, tmp_path, load_path, max_gap_s=3)
    rows = read_jsonl(tmp_path / result["rows_path"])
    assert [row["frame"] for row in rows] == [BIG, BIG + 1]
    assert [row["force_N"] for row in rows] == [100.0, 300.0]
    assert [row["stress_MPa"] for row in rows] == [20.0, 60.0]
    assert [row["dic_support_status"] for row in rows] == ["DIC_EXACT_NATIVE_FRAME"] * 2


def test_global_scan_id_never_rounds_up_into_a_match(tmp_path: Path) -> None:
    batch = _batch(
        tmp_path, "7 1700000001\n", filename=f"eh3scan_{BIG}.fio",
        mapping=f"frame,native_cbf_frame,scan_id,scan_id_is_global_fio\n85,7,{BIG+1},true\n",
    )
    (frame,) = batch["measurement_frames"]
    assert frame["scan_id"] == BIG + 1
    _unmatched(batch)


def test_local_scan_without_flag_survives_campaign_save_and_rescan(tmp_path: Path) -> None:
    from straintrace_campaign import workflow

    root = tmp_path / "raw"
    _batch(root, "7 1700000001\n", metadata="native_frame,scan_id\n7,detector-A\n")
    project = tmp_path / "project"
    workflow.init_project(project, "fixture", {"raw": root})
    pattern = {"fio_counter_column": "Varex_1"}
    (new,) = workflow.scan(project, "raw", adapter="desy", pattern=pattern)
    (stored,) = workflow.load_project(project)["acquisitions"]
    assert stored["acquisition_id"] == new["acquisition_id"]
    (row,) = stored["measurement_frames"]
    assert row["scan_id"] == "detector-A"
    assert row["scan_id_is_global_fio"] is False
    assert row["timestamp_unix_s"] == T0 + 1
    assert workflow.scan(project, "raw", adapter="desy", pattern=pattern) == []


@pytest.mark.parametrize("from_image", [False, True])
def test_bad_scope_flag_does_not_turn_a_conflicting_scan_into_a_local_label(tmp_path: Path, from_image: bool) -> None:
    batch = _batch(
        tmp_path, "7 1700000001\n",
        mapping="" if from_image else "frame,native_cbf_frame,scan_id,scan_id_is_global_fio\n1,7,902,maybe\n",
        metadata="native_frame,scan_id,scan_id_is_global_fio\n7,902,maybe\n" if from_image else "",
    )
    _unmatched(batch)
    assert "FIO_SCAN_SCOPE_INVALID" in _codes(batch)


def test_duplicate_csv_counter_header_cannot_select_the_last_column(tmp_path: Path) -> None:
    batch = _batch(
        tmp_path, "7 1700000001\n", mapping="frame,native_cbf_frame,native_cbf_frame\n1,32,7\n",
    )
    assert batch["measurement_frames"] == []
    assert "MAPPING_DUPLICATE_HEADERS" in _codes(batch)
