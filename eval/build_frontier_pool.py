#!/usr/bin/env python3
"""Frontier pool: size every op-amp of the dataset pool under K objectives.

The label of a topology is the set of metric vectors it reaches after sizing (its
frontier), not one sizing point. Each topology of AnalogToBi/eval/dataset_pool.jsonl
is warm-started from its pool sizing and sized again under each objective in
specs/frontier/*.json (gain, speed, power). The pool point itself is kept as one more
frontier point. Every point keeps its sizing (W/L per device, C/R values) and ibias, so
UCM-Zero can warm-start a resize from it.

Safe on the 8 GB laptop: at most --max-parallel ngspice at once (the ES population is
unchanged), waits for free RAM before each topology, kills stray ngspice. Append-only
jsonl, so it can be stopped and resumed; --limit runs a few topologies per session.

    python eval/build_frontier_pool.py --limit 3          # smoke
    python eval/build_frontier_pool.py                    # all, resumable
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402
import CORE_Resources as res  # noqa: E402
import MCTS_Inference_Grammar as m  # noqa: E402
import opamp_sizing as sz  # noqa: E402

OBJECTIVES = sorted(p.stem for p in (ucm_paths.UCM_ROOT / "specs" / "frontier").glob("*.json"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, default=24, help="simulations per objective")
    parser.add_argument("--workers", type=int, default=8, help="ES population (as in the pool run)")
    parser.add_argument("--max-parallel", type=int, default=3, help="ngspice running at once")
    parser.add_argument("--min-ram-gb", type=float, default=1.5)
    parser.add_argument("--limit", type=int, default=0, help="topologies this session (0 = all)")
    parser.add_argument("--output", type=Path, default=ucm_paths.DATA_DIR / "frontier_pool.jsonl")
    args = parser.parse_args()

    res.cap_parallel_sims(args.max_parallel)
    specs = {name: m.load_spec(ucm_paths.UCM_ROOT / "specs" / "frontier" / f"{name}.json") for name in OBJECTIVES}
    pool = [json.loads(line) for line in ucm_paths.DATASET_POOL.read_text().splitlines() if line.strip()]
    pool = [r for r in pool if r.get("metrics") and r.get("sequence")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        done = {json.loads(line)["circuit_id"] for line in args.output.read_text().splitlines() if line.strip()}
    todo = [r for r in pool if r["circuit_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(pool)} op-amp di pool; {len(done)} sudah; {len(todo)} sesi ini; objektif {OBJECTIVES}", flush=True)

    started, sims = time.time(), 0
    with args.output.open("a", encoding="utf-8") as fh:
        for i, row in enumerate(todo, 1):
            res.wait_for_ram(args.min_ram_gb)
            points = [{"objective": "pool", "metrics": row["metrics"], "sizing": row.get("sizing"),
                       "ibias": row.get("ibias"), "n_sims": row.get("n_sims")}]
            for name in OBJECTIVES:
                m.set_spec(specs[name])
                try:
                    r = sz.size_topology(
                        row["sequence"], m.objective, budget=args.budget, workers=args.workers,
                        cfg=m._sim_config(), init_sizing=row["sizing"], init_ibias=row.get("ibias"),
                        sigma=0.15, log_stage=f"frontier_{name}",
                    )
                    points.append({"objective": name, "metrics": m._numeric_metrics(r["metrics"]),
                                   "sizing": r["sizing"], "ibias": r["ibias"], "n_sims": r["n_sims"]})
                    sims += r["n_sims"]
                except Exception as exc:  # noqa: BLE001
                    points.append({"objective": name, "error": str(exc)})
                finally:
                    res.kill_stray_ngspice()
            record = {k: row[k] for k in ("circuit_id", "split", "topology_key", "num_components", "sequence")}
            record["points"] = points
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            elapsed = time.time() - started
            print(f"{i}/{len(todo)}  {elapsed / 60:.1f} mnt  {sims / max(elapsed, 1e-9):.2f} sim/dtk  "
                  f"sisa ±{elapsed / i * (len(todo) - i) / 60:.0f} mnt  RAM bebas {res.available_ram_gb():.1f} GB",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
