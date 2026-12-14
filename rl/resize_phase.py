#!/usr/bin/env python3
"""Resize phase (MAP-Elites style) of one UCM-Zero iteration: fill cells by sizing.

A topology reaches many cells through different sizings. Before self-play searches for
new topologies, each target cell gets its donors (CORE_Archive.donors: topologies of
filled neighbour cells, with their sizing) re-sized under the cell's spec, warm-started
from the donor's sizing. Every simulation goes to sims.jsonl (rl/terminal.py); the
orchestrator files the points in the archive with origin "resize".

<iter-dir>/resize_targets.json: [{spec_id, cell_id, spec, donors: [{key, sequence, sizing, ibias}]}]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ucm_paths  # noqa: E402,F401
import CORE_Resources as res  # noqa: E402
import CORE_Testbench as tb  # noqa: E402
import MCTS_Inference_Grammar as M  # noqa: E402
from terminal import Harvester  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter-dir", type=Path, required=True)
    ap.add_argument("--budget", type=int, default=48)
    ap.add_argument("--max-parallel", type=int, default=3)
    args = ap.parse_args()
    tb.install()
    res.cap_parallel_sims(args.max_parallel)
    targets = json.loads((args.iter_dir / "resize_targets.json").read_text())
    summary_path = args.iter_dir / "resize_summary.jsonl"
    done = set()
    if summary_path.exists():
        done = {json.loads(l)["spec_id"] for l in summary_path.read_text().splitlines() if l.strip()}
    harvester = Harvester(args.iter_dir / "resize_sims.jsonl")
    for t in targets:
        if t["spec_id"] in done:
            continue
        res.wait_for_ram(1.5)
        (args.iter_dir / "specs").mkdir(exist_ok=True)
        spec_path = args.iter_dir / "specs" / f"resize_{t['spec_id']}.json"
        spec_path.write_text(json.dumps(t["spec"]))
        tb.apply_spec(t["spec"])
        harvester.start(t["spec_id"])
        try:
            for d in t["donors"]:
                try:
                    M.opamp_sizing.size_topology(
                        d["sequence"], M.objective, budget=args.budget, cfg=M._sim_config(), timeout_s=120.0,
                        init_sizing=d["sizing"], init_ibias=d["ibias"], sigma=0.1, log_stage="resize")
                except Exception as exc:  # one bad donor must not stop the phase
                    print(f"resize gagal {t['spec_id']} {d['key'][:8]}: {exc}", flush=True)
        finally:
            harvester.stop()
            res.kill_stray_ngspice()
        row = {"spec_id": t["spec_id"], "cell_id": t["cell_id"], "donors": len(t["donors"]),
               "sims": harvester.sims, "first_pass_sim": harvester.first_pass,
               "pass_topologies": len(harvester.pass_keys)}
        with summary_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    harvester.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
