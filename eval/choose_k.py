#!/usr/bin/env python3
"""Pick K (CVT reference cells per condition) from the frontier pool v2.

For each K: build the reference cells, file every pool point, and report per K the share
of reference cells that the dataset already fills (non-empty) and makes full (>= n_min
unique topologies), and the simulation cost to settle every open cell
(open cells x b_cell attempts x sims per spec). Aim: about half the cells open at the
start (targets for exploration) and a cost under the run budget.

    python eval/choose_k.py --k 32 64 128
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402
from CORE_Archive import Archive, pool_points  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--n-min", type=int, default=10)
    ap.add_argument("--b-cell", type=int, default=3)
    ap.add_argument("--sims-per-spec", type=int, default=400)
    ap.add_argument("--budget", type=int, default=2_000_000)
    ap.add_argument("--q", type=float, nargs="+", default=[0.25], help="target quantile(s) of a cluster")
    args = ap.parse_args()
    by, conds, recs = pool_points(sorted((ucm_paths.DATA_DIR / "frontier_v2").glob("*.jsonl")))
    print(f"{len(recs)} rekaman pool, {len(conds)} kondisi")
    print(f"{'K':>5} {'q':>5} {'sel':>6} {'berisi':>8} {'penuh':>8} {'terbuka':>8} {'biaya status':>14}")
    for k, q in [(k, q) for k in args.k for q in args.q]:
        arc = Archive.from_points(by, conds, k, target_quantile=q, n_min=args.n_min, b_cell=args.b_cell)
        for r in recs:
            for p in r["points"]:
                arc.add(r["topology_key"], r["sequence"], p.get("metrics") or {}, origin="dataset",
                        cond=r.get("condition"), grow=False)
        s = arc.summary()
        cost = s["open"] * args.b_cell * args.sims_per_spec
        print(f"{k:>5} {q:>5} {s['cells']:>6} {s['nonempty'] / s['cells']:>8.0%} {s['full'] / s['cells']:>8.0%} "
              f"{s['open'] / s['cells']:>8.0%} {cost:>11,d}{' (>anggaran)' if cost > args.budget else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
