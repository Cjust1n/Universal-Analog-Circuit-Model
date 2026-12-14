#!/usr/bin/env python3
"""UCM-Zero self-play for one iteration (own process; GPU for f, ngspice for terminals).

For each target in <iter-dir>/targets.json: set the spec, encode it (z_spec), and play
--episodes AlphaGo Zero episodes with rl/az_mcts.py. Terminal topologies are sized
under the spec (AnalogLite's staged sizing) until --sims-per-spec; every simulation goes
to sims.jsonl with its sizing (rl/terminal.py). Per searched decision one example
(prefix, pi) goes to examples.jsonl with the episode outcome z = terminal reward of the
finished sequence (0 if it never finished). One summary line per target; targets already
summarised are skipped (resume).

--eval: no Dirichlet noise, low temperature, episodes repeated until the budget is spent
(the gate measures passes and simulations to the first pass, like AnalogLite's benchmark).

    python rl/selfplay_phase.py --iter-dir runs/zero/iter_000 --ckpt checkpoints/scm/last.pt
"""
import argparse
import json
import random
import shutil
import sys
import time
import zlib
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ucm_paths  # noqa: E402,F401
import CORE_Resources as res  # noqa: E402
import CORE_SpecTokens as st  # noqa: E402
import CORE_Testbench as tb  # noqa: E402
import MCTS_Inference_Grammar as M  # noqa: E402
import SCM_Generate as gen  # noqa: E402
from Models.SCM import TYPE_INDEX, bounds_tensor  # noqa: E402
from az_mcts import AZMCTS  # noqa: E402
from terminal import Harvester, Terminal  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--n-sim", type=int, default=48, help="MCTS simulations per decision")
    ap.add_argument("--sims-per-spec", type=int, default=400, help="SPICE simulations per spec")
    ap.add_argument("--screen-budget", type=int, default=24)
    ap.add_argument("--sizing-budget", type=int, default=96)
    ap.add_argument("--max-parallel", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tb.install()
    res.limit_torch(threads=1, gpu_fraction=0.5)
    res.cap_parallel_sims(args.max_parallel)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = gen.load_scm(args.ckpt, device)
    M.SIZING_BUDGET, M.SCREEN_BUDGET = args.sizing_budget, args.screen_budget

    targets = json.loads((args.iter_dir / "targets.json").read_text())
    summary_path = args.iter_dir / "summary.jsonl"
    done = set()
    if summary_path.exists():
        done = {json.loads(l)["spec_id"] for l in summary_path.read_text().splitlines() if l.strip()}
    harvester = Harvester(args.iter_dir / "sims.jsonl")
    ex_path = args.iter_dir / "examples.jsonl"

    for t in targets:
        if t["spec_id"] in done:
            continue
        res.wait_for_ram(1.5)
        tb.apply_spec(json.loads((args.iter_dir / "specs" / f"{t['spec_id']}.json").read_text()))
        M._SCREEN_SCORES.clear()
        bounds = st.spec_to_bounds(t["spec"])
        with torch.no_grad():
            vals, is_any, valid, cond = bounds_tensor([bounds], device=device)
            z = model.encode_spec(vals, is_any, valid, torch.tensor([TYPE_INDEX["CIRCUIT_Opamp"]], device=device), cond)
        workdir = args.iter_dir / "work" / t["spec_id"]
        terminal = Terminal(harvester, workdir, args.sims_per_spec)
        rng = random.Random(args.seed * 100_003 + zlib.crc32(t["spec_id"].encode()))
        harvester.start(t["spec_id"])
        t0, outcomes, n_examples, forwards = time.time(), [], 0, 0
        lines = []
        try:
            for ep in range(args.episodes if not args.eval else 64):
                if args.eval and harvester.sims >= args.sims_per_spec:
                    break
                mcts = AZMCTS(model, z, TYPE_INDEX["CIRCUIT_Opamp"], terminal, device, n_sim=args.n_sim,
                              max_len=args.max_len, dirichlet_eps=0.0 if args.eval else 0.25,
                              temp_moves=0 if args.eval else 20)
                seq, examples = mcts.play(rng)
                forwards += mcts.forwards
                finished = seq[-1] == M.TRUNCATE
                z_out = terminal(seq) if finished else 0.0
                outcomes.append(None if z_out is None else round(z_out, 4))
                if z_out is None:   # budget spent before the final topology was sized: no label
                    continue
                for prefix, pi in examples:
                    lines.append(json.dumps({"spec_id": t["spec_id"], "bounds": bounds, "episode": ep,
                                             "prefix": "->".join(prefix), "pi": pi, "z": z_out,
                                             "sequence": "->".join(seq)}))
                n_examples += len(examples)
        finally:
            harvester.stop()
            res.kill_stray_ngspice()
            shutil.rmtree(workdir, ignore_errors=True)  # netlists are re-creatable from sims.jsonl
        if not args.eval and lines:
            with ex_path.open("a") as fh:
                fh.write("\n".join(lines) + "\n")
        row = {"spec_id": t["spec_id"], "cell_id": t.get("cell_id"), "kind": t.get("kind", "train"),
               "sims": harvester.sims, "first_pass_sim": harvester.first_pass,
               "pass_topologies": len(harvester.pass_keys), "episodes": len(outcomes), "z": outcomes,
               "examples": n_examples, "forwards": forwards, "topologies_sized": len(terminal.cache),
               "seconds": round(time.time() - t0, 1)}
        with summary_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    harvester.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
