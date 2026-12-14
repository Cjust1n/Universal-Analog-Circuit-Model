"""Tests for CORE_Reward.  python tests/test_reward.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402,F401
import CORE_Reward as R  # noqa: E402
import MCTS_Inference_Grammar as M  # noqa: E402

SPEC = {"AV0_dB": {"min": 60}, "GBW": {"min": 1e7}, "PM": {"min": 45}, "P_DISS": {"max": 1e-3}}
GOOD = {"AV0_dB": 75.0, "GBW": 2e7, "PM": 60.0, "P_DISS": 5e-4, "CMRR": 80.0, "PSRR": 70.0, "OFFSET": 1e-3}


def test_levels():
    assert R.reward([], SPEC) == R.R_NOT_WORKING
    assert R.reward([{"AV0_dB": -3.0}], SPEC) == R.R_NOT_WORKING
    assert abs(R.reward([GOOD], SPEC) - 1.0) < 1e-9          # all bounds met: 0.3 + 0.6 + 0.1


def test_monotone_in_metric():
    weak = dict(GOOD, AV0_dB=40.0)
    weaker = dict(GOOD, AV0_dB=20.0)
    assert R.reward([weaker], SPEC) < R.reward([weak], SPEC) < R.reward([GOOD], SPEC)


def test_max_over_points_and_spec_restored():
    before = M.ACTIVE_SPEC
    assert R.reward([dict(GOOD, AV0_dB=20.0), GOOD], SPEC) == R.reward([GOOD], SPEC)
    assert M.ACTIVE_SPEC is before


def test_bounds_to_spec():
    assert R.bounds_to_spec({"AV0_dB": 60.0, "GBW": None, "P_DISS": 1e-3}) == {
        "AV0_dB": {"min": 60.0}, "P_DISS": {"max": 1e-3}}
    cond = {"vdd": 1.8, "cl": 1e-11, "rl": 1e6}
    assert R.bounds_to_spec({"FoM": 100.0, "condition": cond}) == {"FoM": {"min": 100.0}, "condition": cond}


def test_pm_window_added_to_every_opamp_spec():
    assert R.prepare_spec({"AV0_dB": {"min": 60}})["PM"] == {"min": 45.0, "max": 90.0}
    assert R.prepare_spec({"PM": {"min": 60}})["PM"] == {"min": 60, "max": 90.0}
    assert R.reward([dict(GOOD, PM=110.0)], SPEC) < R.reward([GOOD], SPEC)
    assert R.prepare_spec({"PM": {"min": 60, "max": 75}})["PM"] == {"min": 60, "max": 75}
    assert R.prepare_spec({"PM": {"max": 120}})["PM"] == {"min": 45.0, "max": 90.0}
    assert R.bounds_to_spec({"PM": 60.0, "PM_max": 75.0}) == {"PM": {"min": 60.0, "max": 75.0}}
    narrow = dict(SPEC, PM={"min": 45, "max": 55})
    assert R.reward([GOOD], narrow) < R.reward([GOOD], SPEC)  # PM 60 above the spec's max


def test_condition_becomes_load_and_fom_scored():
    spec = R.prepare_spec({"FoM": {"min": 100}, "condition": {"vdd": 1.8, "cl": 1e-11, "rl": 1e6}})
    assert "condition" not in spec and spec["load"] == {"cl": 1e-11, "rl": 1e6}
    fom_spec = {"FoM": {"min": 100}, "condition": {"cl": 1e-11}}
    assert R.reward([dict(GOOD, FoM=50.0)], fom_spec) < R.reward([dict(GOOD, FoM=150.0)], fom_spec)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
