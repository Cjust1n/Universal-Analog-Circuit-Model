"""Tests for CORE_SpecTokens.  python tests/test_spec_tokens.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import random

import ucm_paths  # noqa: F401
import CORE_SpecTokens as st

HELDOUT = ucm_paths.HELDOUT_SPECS
POINT = {"AV0_dB": 72.0, "GBW": 1.2e7, "PM": 61.0, "CMRR": 85.0, "PSRR": 55.0,
         "P_DISS": 4e-4, "OFFSET": -2e-3}


def test_achieved_levels():
    assert st.metrics_to_levels(POINT) == {
        "AV0_dB": 3, "GBW": 3, "PM": 2, "CMRR": 3, "PSRR": 1, "P_DISS": 3, "OFFSET": 2, "SR": 0, "FoM": 0}


def test_missing_and_nan_are_level_zero():
    assert st.achieved_level("GBW", {}) == 0
    assert st.achieved_level("GBW", {"GBW": float("nan")}) == 0


def test_spec_rounds_to_stricter_level():
    spec = {"AV0_dB": {"min": 65}, "GBW": {"min": 1e7}, "P_DISS": {"max": 1.5e-4},
            "OFFSET": {"max": 0.005}}
    levels = st.spec_to_levels(spec)
    assert levels["AV0_dB"] == 4       # 65 -> edge 80
    assert levels["GBW"] == 3          # exactly on edge 1e7
    assert levels["P_DISS"] == 5       # 1.5e-4 -> edge 1e-4
    assert levels["OFFSET"] == 3       # 5 mV -> edge 1 mV
    assert levels["PM"] == 0           # not requested -> ANY


def test_meeting_levels_implies_meeting_spec():
    rng = random.Random(0)
    for path in sorted(HELDOUT.glob("H*.json")):
        spec = json.loads(path.read_text())
        levels = st.spec_to_levels(spec)
        for _ in range(200):
            point = {m: rng.choice(st.EDGES[m]) * rng.uniform(0.5, 2.0) for m in st.EDGES}
            if not st.satisfies(levels, point):
                continue
            for m, k in levels.items():
                bound = spec.get(m)
                top = len(st.EDGES[m])
                if k == 0 or not isinstance(bound, dict) or k == top:
                    continue  # top level is only the closest available, not a guarantee
                v = abs(point[m]) if m == "OFFSET" else point[m]
                assert v >= bound["min"] if "min" in bound else v <= bound["max"]


def test_consistency_is_monotone():
    frontier = [POINT]
    strict = st.metrics_to_levels(POINT)
    assert st.consistent(strict, frontier)
    for m in strict:
        looser = dict(strict, **{m: max(0, strict[m] - 1)})
        assert st.consistent(looser, frontier)
        if strict[m] < len(st.EDGES[m]):
            assert not st.consistent(dict(strict, **{m: strict[m] + 1}), frontier)
    assert st.consistent({m: 0 for m in strict}, [{}])  # all ANY


def test_hindsight_samples_are_consistent():
    rng = random.Random(1)
    frontier = [POINT, {"AV0_dB": 95.0, "GBW": 2e6, "PM": 80.0, "P_DISS": 2e-3}]
    for _ in range(500):
        assert st.consistent(st.sample_hindsight_levels(frontier, rng), frontier)


def test_best_levels_is_per_metric_max():
    frontier = [POINT, {"AV0_dB": 95.0, "GBW": 2e6}]
    best = st.best_levels(frontier)
    assert best["AV0_dB"] == 4 and best["GBW"] == 3


def test_normalize_roundtrip():
    for m in st.EDGES:
        for x in (0.1, 0.5, 0.9):
            assert abs(st.normalize(m, st.denormalize(m, x)) - x) < 1e-9


def test_hindsight_bounds_are_consistent_and_monotone():
    rng = random.Random(2)
    frontier = [POINT, {"AV0_dB": 95.0, "GBW": 2e6, "PM": 80.0, "P_DISS": 2e-3}]
    for _ in range(500):
        b = st.sample_hindsight_bounds(frontier, rng, condition={"vdd": 5.0})
        assert st.consistent_bounds(b, frontier) and b["condition"]["vdd"] == 5.0
        looser = {m: (v if m in st.EXTRA_KEYS else None if v is None else (v * 0.9 if st.DIRECTION[m] == "min" and v > 0 else v * 1.1 if v > 0 else v))
                  for m, v in b.items()}
        assert st.consistent_bounds(looser, frontier)


def test_pm_window_always_applies():
    b = st.spec_to_bounds({"AV0_dB": {"min": 60}})          # PM not requested
    assert st.satisfies_bounds(b, POINT)
    assert not st.satisfies_bounds(b, dict(POINT, PM=95.0))  # PM >= 90
    assert not st.satisfies_bounds(b, dict(POINT, PM=40.0))  # PM < 45
    rng = random.Random(3)
    frontier = [POINT, dict(POINT, PM=120.0)]
    for _ in range(200):
        h = st.sample_hindsight_bounds(frontier, rng, p_any=0.9)
        assert h["PM"] >= st.PM_MIN and st.consistent_bounds(h, frontier)


def test_pm_upper_bound_per_spec():
    b = st.spec_to_bounds({"PM": {"min": 55, "max": 70}})
    assert b["PM"] == 55 and b["PM_max"] == 70
    assert st.spec_to_bounds({"PM": {"min": 55}})["PM_max"] is None
    assert st.satisfies_bounds(b, POINT)                      # PM 61
    assert not st.satisfies_bounds(b, dict(POINT, PM=75.0))
    assert not st.satisfies_bounds(b, {k: v for k, v in POINT.items() if k != "PM"})
    rng = random.Random(4)
    frontier = [POINT, dict(POINT, PM=80.0)]
    tops = [st.sample_hindsight_bounds(frontier, rng)["PM_max"] for _ in range(300)]
    assert any(t is None for t in tops) and any(t is not None for t in tops)
    assert all(t is None or 61.0 <= t < st.PM_MAX for t in tops)


def test_spec_to_bounds():
    b = st.spec_to_bounds({"AV0_dB": {"min": 60}, "OFFSET": {"max": -0.002}})
    assert b["AV0_dB"] == 60 and b["OFFSET"] == 0.002 and b["GBW"] is None
    assert b["condition"] == st.DEFAULT_CONDITION
    b = st.spec_to_bounds({"condition": {"vdd": 1.8, "cl": 1e-10}})
    assert b["condition"] == {"vdd": 1.8, "cl": 1e-10, "rl": 0.0}


def test_condition_features():
    assert st.condition_features({"vdd": 1.8, "cl": 1e-12, "rl": 0}) == [0.0, 0.0, 0.0]
    f = st.condition_features({"vdd": 5.0, "cl": 1e-10, "rl": 1e6})
    assert abs(f[0] - 1) < 1e-9 and abs(f[1] - 1) < 1e-9 and abs(f[2] - 0.25) < 1e-9
    assert len({st.condition_key(c) for c in st.CONDITIONS}) == 18


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
