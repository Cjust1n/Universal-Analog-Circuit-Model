"""
Adaptive archive of spec cells: the bookkeeping of the AlphaGo Zero-style loop (F1).

A cell is a box in normalized metric space (CORE_SpecTokens.normalize) over a few axes
(default AV0_dB x UGB x P_DISS). Every sized design that works (AV0 > 0 dB, PM > 0) lands
in the cell that holds its metrics; a cell counts unique topologies (WL key), so sizing
variants of one topology fill nothing on their own.

    full          >= n_min unique topologies
    open          fewer, still worth searching
    unreachable   >= b_cell search attempts without a hit, and no stricter neighbour is
                  filled: nothing found pushes into it (material for claim C3)
    dominated     >= b_cell attempts without a hit, but a stricter neighbour is filled:
                  designs overshoot it; it needs no more search

A cell with >= n_split topologies splits at the median of its widest axis, so the number
of cells grows where data is dense. Cells are defined in metric space, not in the model's
latent (which moves every time the model is retrained). The model never sees a cell: it
reads continuous bounds, so splitting needs no new tokens.

Saved as one JSON file, written atomically.
"""
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional

import CORE_SpecTokens as st

LO, HI = -0.5, 1.5            # clip range of normalize(): open ends of the grid
STABILITY_PM = 45.0           # every sampled spec also asks for PM >= 45 deg


def _usable(metrics: Dict) -> bool:
    av0, pm = metrics.get("AV0_dB"), metrics.get("PM")
    return isinstance(av0, (int, float)) and av0 > 0 and isinstance(pm, (int, float)) and pm > 0


class Archive:
    def __init__(self, axes=("AV0_dB", "UGB", "P_DISS"), n_min=10, n_split=40, b_cell=3):
        self.axes = list(axes)
        self.n_min, self.n_split, self.b_cell = n_min, n_split, b_cell
        self.cells: List[Dict] = []
        self.topologies: Dict[str, str] = {}     # key -> sequence
        self.next_id = 0
        self.history: List[Dict] = []
        edges = {m: [LO] + sorted(st.normalize(m, e) for e in st.EDGES[m]) + [HI] for m in self.axes}
        self._grid(edges, 0, {}, {})

    def _grid(self, edges, i, lo, hi):
        if i == len(self.axes):
            self._new_cell(dict(lo), dict(hi))
            return
        m = self.axes[i]
        for a, b in zip(edges[m][:-1], edges[m][1:]):
            lo[m], hi[m] = a, b
            self._grid(edges, i + 1, lo, hi)

    def _new_cell(self, lo, hi, members=None):
        cell = {"id": self.next_id, "lo": lo, "hi": hi, "members": members or {}, "attempts": 0, "sims": 0}
        self.next_id += 1
        self.cells.append(cell)
        return cell

    # ---- membership -----------------------------------------------------------------------
    def coords(self, metrics: Dict) -> Optional[Dict[str, float]]:
        out = {}
        for m in self.axes:
            v = metrics.get(m)
            if not isinstance(v, (int, float)) or v != v or math.isinf(v):
                return None
            out[m] = st.normalize(m, v)
        return out

    def cell_of(self, x: Dict[str, float]) -> Optional[Dict]:
        for cell in self.cells:
            if all(cell["lo"][m] <= x[m] < cell["hi"][m] or (x[m] == HI == cell["hi"][m]) for m in self.axes):
                return cell
        return None

    def add(self, key: str, sequence: str, metrics: Dict, sizing: Optional[Dict] = None,
            ibias: Optional[float] = None, origin: str = "dataset") -> Optional[int]:
        """Add one sized design. Returns the id of its cell, or None if not usable.
        One topology can be a member of many cells (one per sizing that lands there);
        a member keeps its metrics plus _sizing/_ibias (warm start for resize) and _origin
        (dataset | resize | selfplay | search: who filled the cell)."""
        if not _usable(metrics):
            return None
        x = self.coords(metrics)
        if x is None:
            return None
        cell = self.cell_of(x)
        if cell is None:
            return None
        self.topologies.setdefault(key, sequence)
        old = cell["members"].get(key)
        # keep, per topology and cell, the point with the best summed goodness
        if old is None or self._goodness(metrics) > self._goodness(old):
            rec = {m: metrics[m] for m in st.EDGES if isinstance(metrics.get(m), (int, float))}
            rec["_origin"] = old["_origin"] if old is not None else origin
            if sizing is not None:
                rec["_sizing"], rec["_ibias"] = sizing, ibias
            cell["members"][key] = rec
        if len(cell["members"]) >= self.n_split:
            self._split(cell)
        return cell["id"]

    def _goodness(self, metrics):
        x = self.coords(metrics) or {}
        return sum(x[m] if st.DIRECTION[m] == "min" else -x[m] for m in x)

    def _split(self, cell):
        pts = {k: self.coords(v) for k, v in cell["members"].items()}
        pts = {k: v for k, v in pts.items() if v is not None}

        def spread(m):
            vals = sorted(p[m] for p in pts.values())
            return vals[-1] - vals[0] if vals else 0.0
        axis = max(self.axes, key=spread)
        vals = sorted(p[axis] for p in pts.values())
        cut = vals[len(vals) // 2]
        if not cell["lo"][axis] < cut < cell["hi"][axis]:
            return  # all on one value: cannot split
        self.cells.remove(cell)
        for lo_v, hi_v in ((cell["lo"][axis], cut), (cut, cell["hi"][axis])):
            members = {k: cell["members"][k] for k, p in pts.items() if lo_v <= p[axis] < hi_v
                       or (hi_v == cell["hi"][axis] and p[axis] == hi_v)}
            self._new_cell({**cell["lo"], axis: lo_v}, {**cell["hi"], axis: hi_v}, members)

    # ---- status ----------------------------------------------------------------------------
    def _stricter_neighbour_filled(self, cell) -> bool:
        for other in self.cells:
            if other is cell or not other["members"]:
                continue
            touching = 0
            ok = True
            for m in self.axes:
                better_up = st.DIRECTION[m] == "min"
                if math.isclose(other["lo"][m], cell["hi"][m]) and better_up:
                    touching += 1
                elif math.isclose(other["hi"][m], cell["lo"][m]) and not better_up:
                    touching += 1
                elif other["hi"][m] <= cell["lo"][m] or other["lo"][m] >= cell["hi"][m]:
                    ok = False
            if ok and touching == 1:
                return True
        return False

    def status(self, cell) -> str:
        n = len(cell["members"])
        if n >= self.n_min:
            return "full"
        if n == 0 and cell["attempts"] >= self.b_cell:
            return "dominated" if self._stricter_neighbour_filled(cell) else "unreachable"
        return "open"

    def summary(self) -> Dict:
        counts = {"full": 0, "open": 0, "unreachable": 0, "dominated": 0}
        for c in self.cells:
            counts[self.status(c)] += 1
        filled = sum(1 for c in self.cells if c["members"])
        return {"cells": len(self.cells), **counts, "nonempty": filled, "topologies": len(self.topologies)}

    def done(self) -> bool:
        """Every cell that can still be filled is full."""
        return all(self.status(c) != "open" for c in self.cells)

    def members_of(self, key: str) -> Dict[int, Dict]:
        """cell id -> member record, for every cell that topology `key` fills."""
        return {c["id"]: c["members"][key] for c in self.cells if key in c["members"]}

    def frontier_records(self, key2cid: Optional[Dict[str, str]] = None) -> List[Dict]:
        """One training record per topology: its best point in every cell it fills, so
        hindsight is drawn over cells, not raw points. Points of origin "dataset" are left
        out (they are in the frontier pool already); a dataset topology keeps its circuit_id
        (key2cid), so SCM_Train merges the new points into its frontier."""
        key2cid = key2cid or {}
        out = []
        for key, seq in self.topologies.items():
            pts = [{"metrics": {m: v for m, v in r.items() if not m.startswith("_")}}
                   for r in self.members_of(key).values() if r.get("_origin") != "dataset"]
            if pts:
                out.append({"circuit_id": key2cid.get(key, key), "split": "Training", "sequence": seq, "points": pts})
        return out

    def donors(self, cell, k: int) -> List[Dict]:
        """Up to k (key, sequence, sizing, ibias) from filled neighbour cells, for a
        resize attempt in `cell` (topologies not yet in it, nearest cell first), with the
        sizing of their point there (warm start); None only if no sizing was recorded."""
        mid = {m: (cell["lo"][m] + cell["hi"][m]) / 2 for m in self.axes}
        others = sorted((c for c in self.cells if c is not cell and c["members"]),
                        key=lambda c: sum(((c["lo"][m] + c["hi"][m]) / 2 - mid[m]) ** 2 for m in self.axes))
        out, seen = [], set(cell["members"])
        for c in others:
            for key, r in sorted(c["members"].items(), key=lambda kv: -self._goodness(kv[1])):
                if key not in seen:
                    seen.add(key)
                    out.append({"key": key, "sequence": self.topologies[key], "sizing": r.get("_sizing"),
                                "ibias": r.get("_ibias")})
                    if len(out) == k:
                        return out
        return out

    # ---- search targets ---------------------------------------------------------------------
    def _neighbours(self, cell):
        out = []
        for other in self.cells:
            if other is cell:
                continue
            touch = sum(math.isclose(other["lo"][m], cell["hi"][m]) or math.isclose(other["hi"][m], cell["lo"][m])
                        for m in self.axes)
            overlap = all(other["lo"][m] <= cell["hi"][m] and other["hi"][m] >= cell["lo"][m] for m in self.axes)
            if touch == 1 and overlap:
                out.append(other)
        return out

    def spec_of(self, cell) -> Dict:
        """Spec JSON (MCTS_Inference_Grammar.load_spec format) for a cell: the cell's weak
        edge on each axis (lower edge for >= metrics, upper edge for <= metrics), open ends
        left out, plus PM >= 45."""
        spec = {"PM": {"min": STABILITY_PM}}
        for m in self.axes:
            if st.DIRECTION[m] == "min" and cell["lo"][m] > LO:
                spec[m] = {"min": st.denormalize(m, cell["lo"][m])}
            elif st.DIRECTION[m] == "max" and cell["hi"][m] < HI:
                spec[m] = {"max": st.denormalize(m, cell["hi"][m])}
        return spec

    def sample_targets(self, k: int, rng: random.Random) -> List[Dict]:
        """k cells to search: 60 % open empty cells next to a non-empty one (push the
        frontier), 25 % open cells with too few topologies, 15 % any open cell."""
        open_cells = [c for c in self.cells if self.status(c) == "open"]
        if not open_cells:
            return []
        frontier = [c for c in open_cells if not c["members"] and any(n["members"] for n in self._neighbours(c))]
        thin = [c for c in open_cells if c["members"]]
        picks = []
        for pool, share in ((frontier, 0.60), (thin, 0.25), (open_cells, 0.15)):
            n = round(k * share)
            if pool:
                picks += rng.sample(pool, min(n, len(pool)))
        while len(picks) < k:
            picks.append(rng.choice(open_cells))
        seen, out = set(), []
        for c in picks:
            if c["id"] not in seen:
                seen.add(c["id"])
                out.append(c)
        return out[:k]

    def record_attempt(self, cell_id: int, sims: int) -> None:
        for c in self.cells:
            if c["id"] == cell_id:
                c["attempts"] += 1
                c["sims"] += sims

    # ---- persistence -----------------------------------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: getattr(self, k) for k in
                                   ("axes", "n_min", "n_split", "b_cell", "cells", "topologies", "next_id", "history")}))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Archive":
        data = json.loads(Path(path).read_text())
        arc = cls.__new__(cls)
        for k, v in data.items():
            setattr(arc, k, v)
        return arc
