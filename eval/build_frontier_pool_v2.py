#!/usr/bin/env python3
"""Frontier pool v2: every op-amp of the dataset pool sized under every condition.

Spec v2 (CORE_Testbench): a condition is (VDD, CL, RL); 3 x 3 x 2 = 18 conditions. A
topology's label under a condition is its frontier there: the dataset sizing simulated
under the condition (objective "pool"), then sized again from that point under each
objective in specs/frontier_v2/*.json (gain, speed = GBW, power, fom). Every point keeps
its metrics (GBW, large-signal SR, FoM, ...), sizing and ibias.

One file per condition, data/frontier_v2/<condition_id>.jsonl, append-only and resumable.
--conditions picks a shard (indices into CORE_Testbench.CONDITIONS), so several processes
can build different conditions at once; each kills only its own stray ngspice.

    python eval/build_frontier_pool_v2.py --conditions 0 --limit 3     # smoke
    python eval/build_frontier_pool_v2.py --conditions 0 1 --max-parallel 3
"""
import argparse
import json
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402
import CORE_Resources as res  # noqa: E402
import CORE_Testbench as tb  # noqa: E402

M, sz, osp = tb.M, tb.sz, tb.osp
SPEC_DIR = ucm_paths.UCM_ROOT / "specs" / "frontier_v2"
OBJECTIVES = sorted(p.stem for p in SPEC_DIR.glob("*.json"))
OUT_DIR = ucm_paths.DATA_DIR / "frontier_v2"


def clip_sizing(sizing):
    """Dataset sizing inside the current condition's L range (5 V devices: L >= 0.6 um)."""
    lo, hi, _ = sz.L_RANGE
    return {dev: {k: (min(max(v, lo), hi) if k == "l" else v) for k, v in p.items()}
            for dev, p in (sizing or {}).items()}


def pool_point(row, inc, ngspice):
    sizing = clip_sizing(row.get("sizing"))
    cfg = replace(tb.sim_config(), ibias=row.get("ibias") or osp.SimConfig().ibias)
    with tempfile.TemporaryDirectory() as d:
        raw, _ = osp.simulate_graph(row["sequence"], Path(d) / "c.cir", inc, cfg, ngspice, 120.0, sizing)
    return {"objective": "pool", "metrics": M._numeric_metrics(raw), "sizing": sizing,
            "ibias": cfg.ibias, "n_sims": 1}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", type=int, nargs="+", default=list(range(len(tb.CONDITIONS))))
    ap.add_argument("--budget", type=int, default=24, help="simulations per objective")
    ap.add_argument("--workers", type=int, default=8, help="ES population")
    ap.add_argument("--max-parallel", type=int, default=3, help="ngspice running at once in this process")
    ap.add_argument("--min-ram-gb", type=float, default=1.5)
    ap.add_argument("--limit", type=int, default=0, help="topologies per condition this session (0 = all)")
    args = ap.parse_args()

    tb.install()
    res.cap_parallel_sims(args.max_parallel)
    inc, ngspice = osp.discover_gf180mcu_model_include(), osp._resolve_ngspice_bin()
    specs = {name: M.load_spec(SPEC_DIR / f"{name}.json") for name in OBJECTIVES}
    pool = [json.loads(line) for line in ucm_paths.DATASET_POOL.read_text().splitlines() if line.strip()]
    pool = [r for r in pool if r.get("metrics") and r.get("sequence")]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for ci in args.conditions:
        cond = tb.CONDITIONS[ci]
        tb.set_condition(cond)
        out = OUT_DIR / f"{tb.condition_id(cond)}.jsonl"
        done = set()
        if out.exists():
            done = {json.loads(l)["circuit_id"] for l in out.read_text().splitlines() if l.strip()}
        todo = [r for r in pool if r["circuit_id"] not in done]
        if args.limit:
            todo = todo[: args.limit]
        print(f"[{tb.condition_id(cond)}] {len(pool)} op-amp; {len(done)} sudah; {len(todo)} sesi ini; "
              f"objektif {OBJECTIVES}", flush=True)
        started, sims = time.time(), 0
        with out.open("a", encoding="utf-8") as fh:
            for i, row in enumerate(todo, 1):
                res.wait_for_ram(args.min_ram_gb)
                try:
                    points = [pool_point(row, inc, ngspice)]
                except Exception as exc:  # noqa: BLE001
                    points = [{"objective": "pool", "error": str(exc)}]
                start = points[0].get("sizing") or clip_sizing(row.get("sizing"))
                for name in OBJECTIVES:
                    M.set_spec(specs[name])
                    try:
                        r = sz.size_topology(
                            row["sequence"], M.objective, budget=args.budget, workers=args.workers,
                            cfg=tb.sim_config(), init_sizing=start, init_ibias=row.get("ibias"),
                            sigma=0.15, log_stage=f"frontier_{name}",
                        )
                        points.append({"objective": name, "metrics": M._numeric_metrics(r["metrics"]),
                                       "sizing": r["sizing"], "ibias": r["ibias"], "n_sims": r["n_sims"]})
                        sims += r["n_sims"]
                    except Exception as exc:  # noqa: BLE001
                        points.append({"objective": name, "error": str(exc)})
                    finally:
                        res.kill_stray_ngspice()
                record = {k: row[k] for k in ("circuit_id", "split", "topology_key", "num_components", "sequence")}
                record["condition"] = cond
                record["points"] = points
                fh.write(json.dumps(record) + "\n")
                fh.flush()
                el = time.time() - started
                if i % 10 == 0 or i == len(todo):
                    print(f"[{tb.condition_id(cond)}] {i}/{len(todo)}  {el / 60:.1f} mnt  {sims / max(el, 1e-9):.2f} sim/dtk  "
                          f"sisa ±{el / i * (len(todo) - i) / 60:.0f} mnt", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
