#!/usr/bin/env python3
"""Self-play search phase of one RL iteration (CPU + light GPU inference).

For each target in <iter-dir>/targets.json, runs AnalogLite's MCTS
(MCTS_Inference_Grammar.mcts) with the SCM conditioned on the target spec as the prior
(Models.SCM.ConditionedLM) and sizing in the loop, until --sims-per-spec simulations.
Every simulation is harvested through opamp_sizing.SIM_LOG into <iter-dir>/sims.jsonl, so
every sized point becomes a frontier point of its topology. One summary line per target
goes to <iter-dir>/summary.jsonl; targets already summarised are skipped (resume).

Run as its own process by rl/self_play.py, so its GPU and RAM are freed before training.

    python rl/search_phase.py --iter-dir runs/warm/iter_000 --ckpt checkpoints/rl/warm/current.pt
    python rl/search_phase.py --iter-dir ... --analogtobi       # frozen AnalogLite prior (RL zero point)
"""
import argparse
import json
import random
import shutil
import sys
import threading
import time
import zlib
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402,F401
import CORE_Resources as res  # noqa: E402
import CORE_SpecTokens as st  # noqa: E402
import CORE_Testbench as tb  # noqa: E402
import MCTS_Inference_Grammar as M  # noqa: E402
import SCM_Generate as gen  # noqa: E402
from Models.SCM import TYPE_INDEX, ConditionedLM, bounds_tensor  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--analogtobi", action="store_true", help="AnalogToBi GPT without spec (frozen baseline)")
    ap.add_argument("--sims-per-spec", type=int, default=400)
    ap.add_argument("--screen-budget", type=int, default=24)
    ap.add_argument("--sizing-budget", type=int, default=96)
    ap.add_argument("--max-parallel", type=int, default=3)
    ap.add_argument("--exploration", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tb.install()
    res.limit_torch(threads=1, gpu_fraction=0.5)
    res.cap_parallel_sims(args.max_parallel)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = gen.load_analogtobi(device) if args.analogtobi else gen.load_scm(args.ckpt, device)
    M.SIZING_BUDGET, M.SCREEN_BUDGET = args.sizing_budget, args.screen_budget

    targets = json.loads((args.iter_dir / "targets.json").read_text())
    summary_path = args.iter_dir / "summary.jsonl"
    done = set()
    if summary_path.exists():
        done = {json.loads(l)["spec_id"] for l in summary_path.read_text().splitlines() if l.strip()}
    lock = threading.Lock()
    sims_fh = (args.iter_dir / "sims.jsonl").open("a")

    for t in targets:
        if t["spec_id"] in done:
            continue
        res.wait_for_ram(1.5)
        tb.apply_spec(json.loads((args.iter_dir / "specs" / f"{t['spec_id']}.json").read_text()))
        M._SCREEN_SCORES.clear()
        bounds = st.spec_to_bounds(t["spec"])
        if args.analogtobi:
            lm = model
        else:
            with torch.no_grad():
                vals, is_any, valid, cond = bounds_tensor([bounds], device=device)
                z = model.encode_spec(vals, is_any, valid, torch.tensor([TYPE_INDEX["CIRCUIT_Opamp"]], device=device), cond)
            lm = ConditionedLM(model, z).eval()
        counters = {"sim": 0, "first_pass": None, "rollouts": 0, "complete": 0}
        keys_pass = set()

        def sim_log(graph_str, stage, default_point, raw, t_sim):
            metrics = M._numeric_metrics(raw)
            key = M.sequence_key(graph_str.split("->"))
            ok = bool(metrics) and bool(M.spec_met(metrics))
            with lock:
                counters["sim"] += 1
                if ok:
                    keys_pass.add(key)
                    if counters["first_pass"] is None:
                        counters["first_pass"] = counters["sim"]
                sims_fh.write(json.dumps({"tag": t["spec_id"], "cell_id": t.get("cell_id"), "sim": counters["sim"],
                                          "stage": stage, "key": key, "sequence": graph_str,
                                          "metrics": metrics, "pass": ok}) + "\n")

        def rollout_log(seq, complete, reward, t_lm):
            counters["rollouts"] += 1
            counters["complete"] += bool(complete)

        M.opamp_sizing.SIM_LOG = sim_log
        M.ROLLOUT_LOG = rollout_log
        workdir = args.iter_dir / "work" / t["spec_id"]
        random.seed(args.seed + zlib.crc32(t["spec_id"].encode()))
        t0 = time.time()
        try:
            M.mcts("CIRCUIT_Opamp", 10 ** 6, 256, args.exploration, metrics_cache={}, workdir=workdir,
                   lm_model=lm, device_str=device, p_filter_threshold=0.99, top_k=3,
                   progress_callback=lambda *_: counters["sim"] >= args.sims_per_spec)
        finally:
            M.opamp_sizing.SIM_LOG = None
            M.ROLLOUT_LOG = None
            res.kill_stray_ngspice()
            sims_fh.flush()
            shutil.rmtree(workdir, ignore_errors=True)  # netlists are re-creatable from sims.jsonl
        row = {"spec_id": t["spec_id"], "cell_id": t.get("cell_id"), "kind": t.get("kind", "train"),
               "sims": counters["sim"], "first_pass_sim": counters["first_pass"],
               "pass_topologies": len(keys_pass), "rollouts": counters["rollouts"],
               "complete_rollouts": counters["complete"], "seconds": round(time.time() - t0, 1)}
        with summary_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    sims_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
