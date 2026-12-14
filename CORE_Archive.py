"""
CVT archive of spec cells: the bookkeeping of the AlphaGo Zero-style loop (spec v2).

The model never sees a cell; it reads continuous bounds (CORE_SpecTokens). The archive
only decides which specs self-play targets and measures coverage.

Space. A sized design is a vector over all spec metrics (CORE_SpecTokens.TYPE_METRICS:
AV0, GBW, PM, CMRR, PSRR, P_DISS, OFFSET, SR, FoM), each normalized to about [0, 1] and
oriented so that larger is better (P_DISS and |OFFSET| flipped). A metric that was not
measured (e.g. SR when the output cannot swing 1 V) counts as the worst value. The
operating condition (VDD, CL, RL) is not a dimension: every condition has its own cells.

Cells. A cell is one full spec: a target vector t (a bound on every metric) plus its
condition. A design is a member of a cell when it meets every bound, i.e. it is at least
as good as t on all metrics (and PM >= 45 deg). So a design better on everything also
fills the weaker cells, and a design that is good on GBW but bad on offset never fills a
cell that asks for both.

    reference  K per condition from k-means (CVT) over the frontier-pool points of that
               condition plus "stretched" copies pushed toward better values. A cell's
               target is the per-metric q-quantile (target_quantile, default 0.25) of the
               real points in its cluster, not the centroid: in 9 dimensions few points
               beat their cluster mean on every metric at once, so centroid targets would
               be met by almost nobody. A cluster of mostly stretched copies (beyond the
               known frontier) keeps its centroid as target: an exploration goal. Frozen:
               every comparison arm is measured on the same reference cells.
    explore    added during the run:
               novelty  a design farther than novelty_dist from every cell target of its
                        condition becomes a cell (its own vector as target); by default
                        novelty_dist is the 95th percentile of the pool points' distance
                        to their nearest target, so only designs farther out than 95 %
                        of the dataset open a cell;
               stretch  a full cell spawns children a bit stricter on one or two metrics
                        (pushes past the frontier; replaces the old split of dense cells).
               At most max_explore per condition.

Status:
    full         >= n_min unique topologies (WL key)
    open         fewer, still worth searching
    unreachable  >= b_cell search attempts and still empty (material for claim C3)
Cells are never removed.

Saved as one JSON file, written atomically.
"""
import json
import math
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

import CORE_SpecTokens as st

METRICS: List[str] = list(st.TYPE_METRICS["CIRCUIT_Opamp"])
STABILITY_PM = 45.0           # every cell also asks for PM >= 45 deg
WORST = -0.5                  # oriented value of an unmeasured metric (normalize clips at -0.5)


def _usable(metrics: Dict) -> bool:
    av0, pm = metrics.get("AV0_dB"), metrics.get("PM")
    return isinstance(av0, (int, float)) and av0 > 0 and isinstance(pm, (int, float)) and pm > 0


def oriented(metrics: Dict) -> np.ndarray:
    """Metric dict -> oriented normalized vector (larger is better), WORST if unmeasured."""
    out = []
    for m in METRICS:
        v = metrics.get(m)
        if not isinstance(v, (int, float)) or v != v or math.isinf(v):
            out.append(WORST)
            continue
        x = st.normalize(m, v)
        out.append(x if st.DIRECTION[m] == "min" else 1.0 - x)
    return np.array(out, dtype=float)


def _bound(m: str, x: float) -> float:
    """Oriented coordinate -> raw bound value of metric m."""
    return st.denormalize(m, x if st.DIRECTION[m] == "min" else 1.0 - x)


def kmeans(X: np.ndarray, k: int, rng: np.random.Generator, iters: int = 60):
    """Plain k-means with k-means++ seeding (numpy only). Returns (centroids, labels)."""
    k = min(k, len(X))
    C = [X[rng.integers(len(X))]]
    d2 = ((X - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(len(X))])
        d2 = np.minimum(d2, ((X - C[-1]) ** 2).sum(1))
    C = np.array(C)
    for _ in range(iters):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        new = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(new, C):
            break
        C = new
    return C, ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)


class Archive:
    def __init__(self, n_min=10, b_cell=3, novelty_dist=None, stretch=0.1, max_explore=192):
        self.n_min, self.b_cell = n_min, b_cell
        self.novelty_dist, self.stretch, self.max_explore = novelty_dist, stretch, max_explore
        self.cells: List[Dict] = []
        self.topologies: Dict[str, str] = {}     # key -> sequence
        self.next_id = 0
        self.history: List[Dict] = []

    # ---- construction ------------------------------------------------------------------------
    @classmethod
    def from_points(cls, points_by_cond: Dict[tuple, Sequence[Dict]], conds: Dict[tuple, Dict], k: int,
                    stretch_share: float = 0.2, target_quantile: float = 0.25, seed: int = 0,
                    **kwargs) -> "Archive":
        """Reference cells: per condition, k clusters of the usable points' oriented vectors
        plus stretch_share of them pushed toward better values (|N(0, 0.15)| on 1-3 metrics);
        target = per-metric target_quantile of the cluster's real points (centroid when
        fewer than 3 real points)."""
        arc = cls(**kwargs)
        rng = np.random.default_rng(seed)
        for ck, pts in points_by_cond.items():
            X = np.array([oriented(p) for p in pts if _usable(p)])
            if len(X) == 0:
                continue
            n_push = int(round(stretch_share / (1 - stretch_share) * len(X)))
            push = X[rng.integers(len(X), size=n_push)].copy()
            for row in push:
                dims = rng.choice(len(METRICS), size=rng.integers(1, 4), replace=False)
                row[dims] += np.abs(rng.normal(0, 0.15, len(dims)))
            C, lab = kmeans(np.vstack([X, push]), k, rng)
            real = lab[: len(X)]
            for j, c in enumerate(C):
                own = X[real == j]
                arc._new_cell(conds[ck], np.quantile(own, target_quantile, axis=0) if len(own) >= 3 else c,
                              "reference")
        if arc.novelty_dist is None:
            d = [min(float(np.linalg.norm(oriented(p) - np.array(c["target"]))) for c in arc.cells_of(conds[ck]))
                 for ck, pts in points_by_cond.items() for p in pts if _usable(p)]
            arc.novelty_dist = float(np.quantile(d, 0.95)) if d else 0.35
        return arc

    def _new_cell(self, cond: Dict, target: np.ndarray, kind: str, parent: Optional[int] = None) -> Dict:
        target = np.clip(np.asarray(target, dtype=float), WORST, 1.5)
        cell = {"id": self.next_id, "kind": kind, "parent": parent, "cond": dict(cond),
                "ckey": list(st.condition_key(cond)), "target": [float(v) for v in target],
                "members": {}, "attempts": 0, "sims": 0}
        self.next_id += 1
        self.cells.append(cell)
        return cell

    def cells_of(self, cond: Dict) -> List[Dict]:
        ck = list(st.condition_key(cond))
        return [c for c in self.cells if c["ckey"] == ck]

    # ---- membership -----------------------------------------------------------------------
    def meets(self, cell: Dict, x: np.ndarray, metrics: Dict) -> bool:
        return bool(np.all(x >= np.array(cell["target"]) - 1e-9)) and (metrics.get("PM") or 0) >= STABILITY_PM

    def add(self, key: str, sequence: str, metrics: Dict, sizing: Optional[Dict] = None,
            ibias: Optional[float] = None, origin: str = "dataset", cond: Optional[Dict] = None,
            grow: bool = True) -> Optional[int]:
        """Add one sized design under its condition. Returns how many cells it is a member
        of (None if not usable). A member keeps its metrics plus _sizing/_ibias (warm start
        for resize) and _origin (dataset | resize | selfplay | search: who filled the cell).
        grow: a design far from every cell target becomes a novelty cell."""
        if not _usable(metrics):
            return None
        cond = {**st.DEFAULT_CONDITION, **(cond or {})}
        x = oriented(metrics)
        self.topologies.setdefault(key, sequence)
        here = self.cells_of(cond)
        hits = 0
        for cell in here:
            if not self.meets(cell, x, metrics):
                continue
            hits += 1
            old = cell["members"].get(key)
            if old is None or x.sum() > oriented(old).sum():
                rec = {m: metrics[m] for m in METRICS if isinstance(metrics.get(m), (int, float))}
                rec["_origin"] = old["_origin"] if old is not None else origin
                if sizing is not None:
                    rec["_sizing"], rec["_ibias"] = sizing, ibias
                cell["members"][key] = rec
        if grow and here and self.novelty_dist is not None and (metrics.get("PM") or 0) >= STABILITY_PM:
            d = min(float(np.linalg.norm(x - np.array(c["target"]))) for c in here)
            n_explore = sum(c["kind"] != "reference" for c in here)
            if d > self.novelty_dist and n_explore < self.max_explore:
                cell = self._new_cell(cond, x, "novelty")
                rec = {m: metrics[m] for m in METRICS if isinstance(metrics.get(m), (int, float))}
                rec["_origin"] = origin
                if sizing is not None:
                    rec["_sizing"], rec["_ibias"] = sizing, ibias
                cell["members"][key] = rec
                hits += 1
        return hits

    def grow_stretch(self, rng: random.Random, per_cell: int = 2) -> int:
        """Every full cell without children spawns per_cell children a bit stricter on one or
        two metrics. Returns how many cells were added."""
        added = 0
        parents = {c["parent"] for c in self.cells if c["parent"] is not None}
        for cell in list(self.cells):
            if self.status(cell) != "full" or cell["id"] in parents:
                continue
            same = self.cells_of(cell["cond"])
            if sum(c["kind"] != "reference" for c in same) >= self.max_explore:
                continue
            for _ in range(per_cell):
                t = np.array(cell["target"])
                for d in rng.sample(range(len(METRICS)), rng.choice([1, 2])):
                    t[d] += self.stretch
                child = self._new_cell(cell["cond"], t, "stretch", parent=cell["id"])
                # designs already in the archive may meet the child
                for key, rec in cell["members"].items():
                    if self.meets(child, oriented(rec), rec):
                        child["members"][key] = dict(rec)
                added += 1
        return added

    # ---- status ----------------------------------------------------------------------------
    def status(self, cell) -> str:
        n = len(cell["members"])
        if n >= self.n_min:
            return "full"
        if n == 0 and cell["attempts"] >= self.b_cell:
            return "unreachable"
        return "open"

    def summary(self, kind: Optional[str] = None) -> Dict:
        """Counts over all cells, or only kind (reference | novelty | stretch)."""
        cells = [c for c in self.cells if kind is None or c["kind"] == kind]
        counts = {"full": 0, "open": 0, "unreachable": 0}
        for c in cells:
            counts[self.status(c)] += 1
        ref = [c for c in self.cells if c["kind"] == "reference"]
        out = {"cells": len(cells), **counts, "nonempty": sum(1 for c in cells if c["members"]),
               "topologies": len(self.topologies)}
        if kind is None:
            out["ref_full"] = sum(self.status(c) == "full" for c in ref)
            out["ref_nonempty"] = sum(1 for c in ref if c["members"])
            out["explore_cells"] = len(self.cells) - len(ref)
        return out

    def done(self) -> bool:
        """Every cell that can still be filled is full."""
        return all(self.status(c) != "open" for c in self.cells)

    def members_of(self, key: str) -> Dict[int, Dict]:
        """cell id -> member record, for every cell that topology `key` fills."""
        return {c["id"]: c["members"][key] for c in self.cells if key in c["members"]}

    def frontier_records(self, key2cid: Optional[Dict[str, str]] = None) -> List[Dict]:
        """Training records, one per (topology, condition): its best point in every cell it
        fills, so hindsight is drawn over cells, not raw points. Points of origin "dataset"
        are left out (they are in the frontier pool already); a dataset topology keeps its
        circuit_id (key2cid), so SCM_Train merges the new points into its frontier."""
        key2cid = key2cid or {}
        by = {}
        for c in self.cells:
            for key, r in c["members"].items():
                if r.get("_origin") == "dataset":
                    continue
                slot = by.setdefault((key, tuple(c["ckey"])), {"cond": c["cond"], "pts": {}})
                slot["pts"][json.dumps({m: r[m] for m in METRICS if m in r}, sort_keys=True)] = r
        out = []
        for (key, _), slot in by.items():
            pts = [{"metrics": {m: v for m, v in r.items() if not m.startswith("_")}} for r in slot["pts"].values()]
            out.append({"circuit_id": key2cid.get(key, key), "split": "Training", "sequence": self.topologies[key],
                        "condition": slot["cond"], "points": pts})
        return out

    # ---- search targets ---------------------------------------------------------------------
    def _dist(self, a: Dict, b: Dict) -> float:
        return float(np.linalg.norm(np.array(a["target"]) - np.array(b["target"])))

    def _neighbours(self, cell, k: int = 6) -> List[Dict]:
        same = [c for c in self.cells_of(cell["cond"]) if c is not cell]
        return sorted(same, key=lambda c: self._dist(c, cell))[:k]

    def donors(self, cell, k: int) -> List[Dict]:
        """Up to k (key, sequence, sizing, ibias) from the nearest filled cells of the same
        condition, for a resize attempt in `cell` (topologies not yet in it), with the
        sizing of their point there (warm start); None only if no sizing was recorded."""
        others = sorted((c for c in self.cells_of(cell["cond"]) if c is not cell and c["members"]),
                        key=lambda c: self._dist(c, cell))
        out, seen = [], set(cell["members"])
        for c in others:
            for key, r in sorted(c["members"].items(), key=lambda kv: -oriented(kv[1]).sum()):
                if key not in seen:
                    seen.add(key)
                    out.append({"key": key, "sequence": self.topologies[key], "sizing": r.get("_sizing"),
                                "ibias": r.get("_ibias")})
                    if len(out) == k:
                        return out
        return out

    def spec_of(self, cell, rng: Optional[random.Random] = None, jitter: float = 0.0) -> Dict:
        """Spec v2 JSON for a cell: a bound on every metric (its target, optionally loosened
        by up to `jitter` in oriented units per metric, so training specs vary around the
        cell) plus PM >= 45 and the condition."""
        spec = {"condition": dict(cell["cond"])}
        for m, x in zip(METRICS, cell["target"]):
            if x <= WORST + 1e-9:
                continue  # no requirement on this metric
            if jitter and rng is not None:
                x -= rng.uniform(0.0, jitter)
            spec[m] = {st.DIRECTION[m]: _bound(m, x)}
        spec["PM"] = {"min": max(STABILITY_PM, spec.get("PM", {}).get("min", 0.0))}
        return spec

    def sample_targets(self, k: int, rng: random.Random) -> List[Dict]:
        """k cells to search: 60 % open empty cells near a filled one (push the frontier),
        25 % open cells with too few topologies, 15 % any open cell."""
        self.grow_stretch(rng)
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
                                   ("n_min", "b_cell", "novelty_dist", "stretch", "max_explore",
                                    "cells", "topologies", "next_id", "history")}))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Archive":
        data = json.loads(Path(path).read_text())
        arc = cls.__new__(cls)
        for k, v in data.items():
            setattr(arc, k, v)
        return arc


def pool_points(files: Iterable[Path]):
    """(points_by_condition_key, condition_by_key, records) from frontier v2 files."""
    by, conds, recs = {}, {}, []
    for f in files:
        for line in Path(f).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            cond = {**st.DEFAULT_CONDITION, **(r.get("condition") or {})}
            ck = st.condition_key(cond)
            conds[ck] = cond
            by.setdefault(ck, []).extend(p.get("metrics") or {} for p in r["points"])
            recs.append(r)
    return by, conds, recs
