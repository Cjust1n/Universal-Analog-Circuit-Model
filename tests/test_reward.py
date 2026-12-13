"""Tests for CORE_Reward.  python tests/test_reward.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402,F401
import CORE_Reward as R  # noqa: E402
import MCTS_Inference_Grammar as M  # noqa: E402

SPEC = {"AV0_dB": {"min": 60}, "UGB": {"min": 1e7}, "PM": {"min": 45}, "P_DISS": {"max": 1e-3}}
GOOD = {"AV0_dB": 75.0, "UGB": 2e7, "PM": 60.0, "P_DISS": 5e-4, "CMRR": 80.0, "PSRR": 70.0, "OFFSET": 1e-3}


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
    assert R.bounds_to_spec({"AV0_dB": 60.0, "UGB": None, "P_DISS": 1e-3}) == {
        "AV0_dB": {"min": 60.0}, "P_DISS": {"max": 1e-3}}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
