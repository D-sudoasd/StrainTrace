"""A load sample needs finite units and an unambiguous time bracket."""
import numpy as np
import pytest

from straintrace_agent.mechanics import _interpolate_bounded_detail, _load_mechanics, _mechanics_at


def _case(tmp_path, content):
    path = tmp_path / "load.csv"
    path.write_text("t,f,d\n" + content, encoding="utf8")
    return {"loads": dict(path=str(path), time_column="t", time_unit="s", time_offset_s=0,
                          clock_confirmed=True, force_column="f", force_unit="kN", max_gap_s=1,
                          displacement_column="d", displacement_unit="mm", area_mm2=2)}


def test_bad_common_clock_cannot_disappear_after_channel_filter(tmp_path):
    cfg = _case(tmp_path, "0,1,0\n1,2,\n1,,3\n2,3,4\n")
    table, status = _load_mechanics(cfg)
    assert status["status"] == "unavailable"
    assert _mechanics_at(1., table, cfg)["force_N"] is None


def test_conversion_overflow_does_not_claim_aligned(tmp_path):
    cfg = _case(tmp_path, "0,1,0\n1,1e308,1\n")
    table, status = _load_mechanics(cfg)
    assert status["force_status"] == "nonfinite_after_conversion"
    assert status["displacement_status"] == "available"
    assert _mechanics_at(.5, table, cfg)["force_N"] is None


@pytest.mark.parametrize("gap", [np.nan, np.inf, -1])
def test_invalid_gap_cannot_authorize_interpolation(gap):
    assert _interpolate_bounded_detail(1., [0, 2], [1., 3.], gap)["value"] is None


def test_nearby_time_preserves_exact_identity_and_rejects_ties():
    times = [0., 1e-11, 1.]
    assert _interpolate_bounded_detail(1e-11, times, [1, 2, 3], 1.)["value"] == 2.
    assert _interpolate_bounded_detail(5e-12, times, [1, 2, 3], 1.)["value"] is None


def test_lookup_reuses_validation_and_rechecks_replaced_arrays(tmp_path, monkeypatch):
    cfg = _case(tmp_path, "0,1,0\n1,2,1\n2,3,2\n")
    table, status = _load_mechanics(cfg)
    assert status["status"] == "aligned"
    assert not table["force_N"].flags.writeable
    with monkeypatch.context() as patch:
        patch.setattr(np, "diff", lambda *_: pytest.fail("rescanned the full channel"))
        sample = _mechanics_at(.5, table, cfg)
    assert sample["force_N"] == 1500 and sample["stress_MPa"] == 750
    assert (sample["force_bracket_left_source_row"], sample["force_bracket_right_source_row"]) == (1, 2)
    table["force_time_s"] = [0, 0, 1]
    assert _mechanics_at(.5, table, cfg)["force_N"] is None
