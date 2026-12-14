"""Tests for the CVT archive (CORE_Archive).  python tests/test_archive.py"""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402,F401
import CORE_SpecTokens as st  # noqa: E402
from CORE_Archive import METRICS, Archive, oriented  # noqa: E402

C33 = {"vdd": 3.3, "cl": 1e-12, "rl": 0.0}
C18 = {"vdd": 1.8, "cl": 1e-12, "rl": 0.0}


def pt(av0=60.0, gbw=1e7, pm=60.0, off=1e-3, p=1e-3, sr=1e6, fom=100.0, cmrr=70.0, psrr=60.0):
    return {"AV0_dB": av0, "GBW": gbw, "PM": pm, "CMRR": cmrr, "PSRR": psrr, "P_DISS": p,
            "OFFSET": off, "SR": sr, "FoM": fom}


def _pool(rng, n=120):
    return [pt(av0=rng.uniform(20, 100), gbw=10 ** rng.uniform(5, 8), off=10 ** rng.uniform(-4, -1),
               p=10 ** rng.uniform(-5, -2), sr=10 ** rng.uniform(5, 7), fom=10 ** rng.uniform(0, 3)) for _ in range(n)]


def _archive(k=8):
    rng = random.Random(0)
    by = {st.condition_key(C33): _pool(rng), st.condition_key(C18): _pool(rng)}
    conds = {st.condition_key(C33): C33, st.condition_key(C18): C18}
    return Archive.from_points(by, conds, k, n_min=2, b_cell=2)


def test_reference_cells_per_condition():
    arc = _archive()
    assert len(arc.cells_of(C33)) == 8 and len(arc.cells_of(C18)) == 8
    assert all(c["kind"] == "reference" and len(c["target"]) == len(METRICS) for c in arc.cells)


def test_orientation_larger_is_better():
    good, bad = oriented(pt(off=1e-4, p=1e-5)), oriented(pt(off=1e-1, p=1e-2))
    i_off, i_p = METRICS.index("OFFSET"), METRICS.index("P_DISS")
    assert good[i_off] > bad[i_off] and good[i_p] > bad[i_p]
    assert oriented({"AV0_dB": 60.0})[METRICS.index("SR")] == -0.5   # unmeasured = worst


def test_membership_needs_every_metric():
    arc = Archive()
    cell = arc._new_cell(C33, oriented(pt(gbw=1e8, off=1e-3)), "reference")
    fast_bad_offset = pt(gbw=1e9, off=5e-2)
    fast_good_offset = pt(gbw=1e9, off=5e-4)
    assert arc.add("A", "seqA", fast_bad_offset, cond=C33, grow=False) == 0
    assert arc.add("B", "seqB", fast_good_offset, cond=C33, grow=False) == 1
    assert set(cell["members"]) == {"B"}
    assert arc.add("C", "seqC", fast_good_offset, cond=C18, grow=False) == 0   # other condition
    assert arc.add("D", "seqD", pt(gbw=1e9, off=5e-4, pm=30.0), cond=C33, grow=False) == 0  # PM < 45
    assert arc.add("E", "seqE", pt(gbw=1e9, off=5e-4, pm=95.0), cond=C33, grow=False) == 0  # PM >= 90


def test_spec_of_cell_is_met_by_its_members():
    arc = _archive()
    rng = random.Random(1)
    for p in _pool(rng, 200):
        arc.add(str(id(p)), "s", p, cond=C33, grow=False)
    for c in arc.cells_of(C33):
        spec = arc.spec_of(c)
        assert spec["condition"] == C33 and spec["PM"]["min"] >= 45 and spec["PM"]["max"] == 90
        for m in c["members"].values():
            assert st.satisfies_bounds(st.spec_to_bounds(spec), m)
        loose = arc.spec_of(c, rng, jitter=0.05)
        for m, b in loose.items():
            if m in st.DIRECTION and m != "PM":
                key = st.DIRECTION[m]
                assert (b[key] <= spec[m][key]) if key == "min" else (b[key] >= spec[m][key])


def test_novelty_and_stretch_grow_the_archive():
    arc = _archive()
    n0 = len(arc.cells)
    arc.add("far", "s", pt(av0=119, gbw=1e9, off=1e-5, p=1e-6, sr=1e9, fom=9000, cmrr=119, psrr=119, pm=89),
            cond=C33)
    assert len(arc.cells) == n0 + 1 and arc.cells[-1]["kind"] == "novelty"
    full = arc.cells_of(C33)[0]
    full["members"] = {"a": pt(), "b": pt()}
    added = arc.grow_stretch(random.Random(0), per_cell=2)
    kids = [c for c in arc.cells if c["parent"] == full["id"]]
    assert added >= 2 and len(kids) == 2
    for k in kids:
        assert np.all(np.array(k["target"]) >= np.array(full["target"]) - 1e-9)
        assert np.any(np.array(k["target"]) > np.array(full["target"]))
    arc.grow_stretch(random.Random(0))                               # a parent spawns once
    assert len([c for c in arc.cells if c["parent"] == full["id"]]) == 2


def test_status_targets_and_frontier_records():
    arc = _archive()
    c = arc.cells_of(C33)[0]
    for _ in range(arc.b_cell):
        arc.record_attempt(c["id"], 100)
    assert arc.status(c) == "unreachable"
    targets = arc.sample_targets(4, random.Random(0))
    assert c not in targets and len(targets) <= 4
    arc.add("T", "seqT", pt(av0=119, gbw=1e9, off=1e-5, p=1e-6, sr=1e9, fom=9000, cmrr=119, psrr=119, pm=89),
            {"M1": {"w": 1e-6}}, 1e-5, "selfplay", cond=C18)
    recs = arc.frontier_records()
    assert recs and all(r["condition"] == C18 for r in recs if r["circuit_id"] == "T")


def test_save_load_roundtrip(tmp=Path("/tmp/ucm_test_archive.json")):
    arc = _archive()
    arc.save(tmp)
    back = Archive.load(tmp)
    assert back.summary() == arc.summary() and back.cells[0]["target"] == arc.cells[0]["target"]
    tmp.unlink()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
