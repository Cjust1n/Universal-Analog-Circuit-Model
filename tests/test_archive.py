"""Tests for CORE_Archive.  python tests/test_archive.py"""
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402,F401
import CORE_SpecTokens as st  # noqa: E402
from CORE_Archive import Archive  # noqa: E402


def _pt(av0, ugb, p, pm=60.0):
    return {"AV0_dB": av0, "UGB": ugb, "P_DISS": p, "PM": pm}


def test_initial_grid_is_6x6x6():
    assert len(Archive().cells) == 6 * 6 * 6


def test_add_dedups_by_topology_and_rejects_unusable():
    arc = Archive()
    c1 = arc.add("k1", "s1", _pt(70, 1.2e7, 5e-4))
    c2 = arc.add("k1", "s1", _pt(71, 1.3e7, 4e-4))
    assert c1 == c2 and len(next(c for c in arc.cells if c["id"] == c1)["members"]) == 1
    assert arc.add("k2", "s2", _pt(-5, 1e7, 1e-3)) is None
    assert arc.add("k3", "s3", _pt(70, 1e7, 1e-3, pm=-10)) is None


def test_split_keeps_every_member_and_grows_cells():
    arc = Archive(n_split=10)
    rng = random.Random(0)
    for i in range(10):
        arc.add(f"k{i}", "s", _pt(rng.uniform(61, 79), rng.uniform(1.1e7, 2.9e7), rng.uniform(3.1e-4, 9e-4)))
    assert len(arc.cells) == 217
    assert sum(len(c["members"]) for c in arc.cells) == 10


def test_status_and_targets():
    arc = Archive(n_min=2, b_cell=2)
    arc.add("a", "s", _pt(70, 1.2e7, 5e-4))
    arc.add("b", "s", _pt(72, 1.5e7, 6e-4))
    assert arc.summary()["full"] == 1
    targets = arc.sample_targets(8, random.Random(1))
    assert targets and all(arc.status(c) == "open" for c in targets)
    spec = arc.spec_of(targets[0])
    assert spec["PM"] == {"min": 45.0}
    empty = next(c for c in arc.cells if not c["members"] and c["lo"]["AV0_dB"] > 0.8)
    arc.record_attempt(empty["id"], 300)
    arc.record_attempt(empty["id"], 300)
    assert arc.status(empty) in ("unreachable", "dominated")


def test_spec_of_cell_is_met_by_its_members():
    arc = Archive()
    m = _pt(70, 1.2e7, 5e-4)
    cid = arc.add("a", "s", m)
    cell = next(c for c in arc.cells if c["id"] == cid)
    spec = arc.spec_of(cell)
    assert st.satisfies_bounds(st.spec_to_bounds(spec), m)


def test_save_load_roundtrip():
    arc = Archive()
    arc.add("a", "s", _pt(70, 1.2e7, 5e-4))
    with tempfile.TemporaryDirectory() as d:
        arc.save(Path(d) / "a.json")
        back = Archive.load(Path(d) / "a.json")
    assert back.summary() == arc.summary()


def test_one_topology_many_cells_and_donors():
    arc = Archive()
    a = arc.add("T", "seq", {"AV0_dB": 30.0, "UGB": 2e6, "PM": 60.0, "P_DISS": 5e-3}, {"M1": {"W": 1}}, 1e-5, "selfplay")
    b = arc.add("T", "seq", {"AV0_dB": 90.0, "UGB": 2e6, "PM": 60.0, "P_DISS": 5e-3}, {"M1": {"W": 2}}, 2e-5, "resize")
    assert a != b and set(arc.members_of("T")) == {a, b}
    assert len(arc.topologies) == 1
    rec = arc.frontier_records()[0]
    assert len(rec["points"]) == 2 and all(not k.startswith("_") for p in rec["points"] for k in p["metrics"])
    target = next(c for c in arc.cells if c["id"] not in (a, b) and arc._neighbours(c))
    d = arc.donors(target, 3)
    assert d and d[0]["key"] == "T" and d[0]["sizing"]["M1"]["W"] in (1, 2)
    assert arc.members_of("T")[a]["_origin"] == "selfplay"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
