#!/usr/bin/env python3
"""UCM-Zero: AlphaGo Zero loop with warm setup over the CVT spec-cell archive (spec v2).

One iteration (each phase resumable; state in <run-dir>/state.json):
  resize    target cells get topologies of filled neighbour cells re-sized under their
            spec (rl/resize_phase.py): one topology fills several cells by sizing alone
  selfplay  for the target cells, AlphaGo Zero episodes with the SCM as f(s, spec) = (p, v)
            (rl/selfplay_phase.py); finished topologies are sized under the spec
  ingest    every simulation -> archive under its target's condition (membership, novelty
            cells, status, origin of each fill); full cells spawn stricter stretch cells
  train     SCM_Train.py --init current --az <recent examples> --frontier <pool + archive>:
            AlphaGo Zero loss (pi, z) plus hindsight over the cells each topology reaches
  gate      every --eval-every iterations: the candidate plays the held-out specs; it
            replaces the current model only if it passes no fewer specs and needs at most
            10 % more simulations to the first pass (AlphaGo Zero's evaluator)

Stops when every cell that can still be filled is full, when the number of full cells has
not grown for --patience iterations, or at --max-sims.

--arm search: comparison arm, AnalogLite's MCTS with the SCM (or --analogtobi) as a fixed
prior (rl/search_phase.py), no resize; use with --no-train.

The orchestrator imports no torch; every phase is its own process, one after another, so
GPU work and ngspice never pile up and memory is returned (GTX 1050 Ti 4 GB, 8 GB RAM).

    python rl/self_play.py --run-dir runs/zero_warm --init checkpoints/scm/last.pt
    python rl/self_play.py --run-dir runs/smoke --init checkpoints/scm/last.pt --iterations 1 \\
        --specs-per-iter 2 --episodes 1 --n-sim 16 --sims-per-spec 60 --donors 1 --train-steps 50 --no-eval
"""
import argparse
import fcntl
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402
import CORE_Resources as res  # noqa: E402
from CORE_Archive import Archive, pool_points  # noqa: E402

PY = sys.executable
UCM = ucm_paths.UCM_ROOT
POOL_FILES = sorted((ucm_paths.DATA_DIR / "frontier_v2").glob("*.jsonl"))
HELDOUT_V2 = UCM / "specs" / "heldout_v2"


def load_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def run(cmd, log: Path) -> None:
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    with log.open("a") as fh:
        proc = subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, cwd=UCM)
    if proc.returncode != 0:
        raise SystemExit(f"gagal (kode {proc.returncode}), lihat {log}")


class Loop:
    def __init__(self, args):
        self.a = args
        self.dir = args.run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.arc_path = self.dir / "archive.json"
        self.frontier_path = self.dir / "selfplay_frontier.jsonl"
        by_cond, conds, recs = pool_points(POOL_FILES)
        self.key2cid = {r["topology_key"]: r["circuit_id"] for r in recs}
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
            self.arc = Archive.load(self.arc_path)
        else:
            if not recs:
                raise SystemExit("frontier pool v2 kosong: jalankan eval/build_frontier_pool_v2.py dulu")
            self.state = {"iter": 0, "phase": "eval0", "current": str(args.init) if args.init else None,
                          "best_eval": None, "total_sims": 0, "stale": 0, "full_history": []}
            self.arc = Archive.from_points(by_cond, conds, args.k, n_min=args.n_min, b_cell=args.b_cell,
                                           novelty_dist=args.novelty_dist, max_explore=args.max_explore)
            n = 0
            for r in recs:
                for p in r["points"]:
                    n += self.arc.add(r["topology_key"], r["sequence"], p.get("metrics") or {}, p.get("sizing"),
                                      p.get("ibias"), origin="dataset", cond=r.get("condition"), grow=False) is not None
            print(f"arsip CVT: {len(conds)} kondisi x K={args.k}; {n} titik pool; {self.arc.summary()}", flush=True)
            self.save()

    def save(self):
        self.arc.save(self.arc_path)
        tmp = self.frontier_path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in self.arc.frontier_records(self.key2cid)))
        tmp.replace(self.frontier_path)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_path)

    # ---- phases ------------------------------------------------------------------------------
    def _write_targets(self, idir: Path, targets):
        (idir / "specs").mkdir(parents=True, exist_ok=True)
        if not (idir / "targets.json").exists():
            for t in targets:
                (idir / "specs" / f"{t['spec_id']}.json").write_text(json.dumps(t["spec"]))
            (idir / "targets.json").write_text(json.dumps(targets))

    def _play(self, idir: Path, ckpt, evaluate=False):
        if self.a.arm == "search":
            cmd = [PY, "rl/search_phase.py", "--iter-dir", idir, "--sims-per-spec", self.a.sims_per_spec,
                   "--max-parallel", self.a.max_parallel, "--seed", self.state["iter"]]
            cmd += ["--analogtobi"] if self.a.analogtobi else ["--ckpt", ckpt]
        else:
            cmd = [PY, "rl/selfplay_phase.py", "--iter-dir", idir, "--ckpt", ckpt, "--episodes", self.a.episodes,
                   "--n-sim", self.a.n_sim, "--sims-per-spec", self.a.sims_per_spec,
                   "--max-parallel", self.a.max_parallel, "--seed", self.state["iter"]]
            cmd += ["--eval"] if evaluate else []
        run(cmd, self.dir / "selfplay.log")

    def _eval(self, name: str, ckpt):
        idir = self.dir / name
        targets = [{"spec_id": s, "kind": "eval",
                    "spec": json.loads((self.a.heldout_dir / f"{s}.json").read_text())} for s in self.a.eval_specs]
        self._write_targets(idir, targets)
        self._play(idir, ckpt, evaluate=True)
        rows = load_jsonl(idir / "summary.jsonl")
        cap = self.a.sims_per_spec + 1
        self.state["total_sims"] += sum(r["sims"] for r in rows)
        return {"n_pass": sum(r["first_pass_sim"] is not None for r in rows),
                "mean_first_pass": sum(r["first_pass_sim"] or cap for r in rows) / max(1, len(rows))}

    def plan(self, idir: Path) -> bool:
        if (idir / "targets.json").exists():
            return True
        rng = random.Random(1000 + self.state["iter"])
        cells = self.arc.sample_targets(self.a.specs_per_iter, rng)
        if not cells:
            return False
        targets = [{"spec_id": f"c{c['id']}", "cell_id": c["id"], "kind": "train",
                    "spec": self.arc.spec_of(c, rng, self.a.jitter)} for c in cells]
        if self.a.arm == "zero" and self.a.donors > 0:
            idir.mkdir(parents=True, exist_ok=True)
            resize = [{**t, "donors": self.arc.donors(c, self.a.donors)} for t, c in zip(targets, cells)]
            (idir / "resize_targets.json").write_text(json.dumps([r for r in resize if r["donors"]]))
        self._write_targets(idir, targets)
        return True

    def _ingest_file(self, path: Path, origin: str, cond_of) -> int:
        n = 0
        for s in load_jsonl(path):
            n += self.arc.add(s["key"], s["sequence"], s["metrics"], s.get("sizing"), s.get("ibias"), origin,
                              cond=cond_of.get(s["tag"])) is not None
        return n

    def ingest(self, idir: Path):
        before_top = len(self.arc.topologies)
        before_cells = {c["id"] for c in self.arc.cells if c["members"]}
        before_n = len(self.arc.cells)
        # the condition of a simulation is its target's (sims are tagged with spec_id)
        cond_of = {t["spec_id"]: t["spec"].get("condition") for t in json.loads((idir / "targets.json").read_text())}
        n_resize = self._ingest_file(idir / "resize_sims.jsonl", "resize", cond_of)
        n_play = self._ingest_file(idir / "sims.jsonl", "selfplay" if self.a.arm == "zero" else "search", cond_of)
        rows = load_jsonl(idir / "summary.jsonl")
        rrows = {r["spec_id"]: r for r in load_jsonl(idir / "resize_summary.jsonl")}
        for r in rows:
            if r.get("cell_id") is not None:
                self.arc.record_attempt(r["cell_id"], r["sims"] + rrows.get(r["spec_id"], {}).get("sims", 0))
        sims = sum(r["sims"] for r in rows) + sum(r["sims"] for r in rrows.values())
        self.state["total_sims"] += sims
        z = [x for r in rows for x in r.get("z", []) if x is not None]
        entry = {"iter": self.state["iter"], "sims": sims, "total_sims": self.state["total_sims"],
                 "points_resize": n_resize, "points_selfplay": n_play,
                 "new_topologies": len(self.arc.topologies) - before_top,
                 "new_cells_filled": len({c["id"] for c in self.arc.cells if c["members"]} - before_cells),
                 "new_novelty_cells": sum(c["kind"] == "novelty" for c in self.arc.cells[before_n:]),
                 "specs_passed": sum(r["first_pass_sim"] is not None for r in rows),
                 "resize_specs_passed": sum(r["first_pass_sim"] is not None for r in rrows.values()),
                 "specs": len(rows), "mean_z": round(sum(z) / len(z), 4) if z else None,
                 **self.arc.summary(), "time": time.strftime("%Y-%m-%d %H:%M")}
        self.arc.history.append(entry)
        print("  arsip:", json.dumps(entry), flush=True)

    def train(self, i: int):
        out = self.dir / "ckpt" / f"iter_{i:03d}"
        az = [self.dir / f"iter_{j:03d}" / "examples.jsonl" for j in range(max(0, i - self.a.replay_iters + 1), i + 1)]
        cmd = [PY, "SCM_Train.py", "--init", self.state["current"], "--steps", self.a.train_steps,
               "--eval-every", max(50, self.a.train_steps // 4), "--save-every", max(50, self.a.train_steps // 4),
               "--out", out, "--frontier", *POOL_FILES, self.frontier_path, "--az", *[p for p in az if p.exists()]]
        run(cmd, self.dir / "train.log")
        return str(out / "last.pt")

    # ---- loop ----------------------------------------------------------------------------------
    def step(self) -> bool:
        st_ = self.state
        if st_["phase"] == "eval0":
            if not self.a.no_eval:
                st_["best_eval"] = self._eval("eval_init", st_["current"])
                print("  evaluasi awal:", st_["best_eval"], flush=True)
            st_["phase"] = "resize"
            self.save()
        i = st_["iter"]
        idir = self.dir / f"iter_{i:03d}"
        if st_["phase"] == "resize":
            res.wait_for_ram(1.5)
            if not self.plan(idir):
                print("tidak ada sel terbuka: selesai", flush=True)
                return False
            if (idir / "resize_targets.json").exists():
                run([PY, "rl/resize_phase.py", "--iter-dir", idir, "--budget", self.a.resize_budget,
                     "--max-parallel", self.a.max_parallel], self.dir / "resize.log")
            st_["phase"] = "selfplay"
            self.save()
        if st_["phase"] == "selfplay":
            res.wait_for_ram(1.5)
            self._play(idir, st_["current"])
            st_["phase"] = "ingest"
            self.save()
        if st_["phase"] == "ingest":
            self.ingest(idir)
            st_["phase"] = "train" if not self.a.no_train else "next"
            self.save()
        if st_["phase"] == "train":
            res.wait_for_ram(2.0)
            st_["candidate"] = self.train(i)
            st_["phase"] = "gate"
            self.save()
        if st_["phase"] == "gate":
            if self.a.no_eval or (i + 1) % self.a.eval_every:
                st_["current"] = st_["candidate"]
            else:
                score = self._eval(f"eval_{i:03d}", st_["candidate"])
                best = st_["best_eval"] or {"n_pass": -1, "mean_first_pass": float("inf")}
                accept = score["n_pass"] > best["n_pass"] or (
                    score["n_pass"] == best["n_pass"] and score["mean_first_pass"] <= 1.1 * best["mean_first_pass"])
                print(f"  gate: kandidat {score} vs terbaik {best} -> {'terima' if accept else 'tolak'}", flush=True)
                self.arc.history[-1]["gate"] = {"candidate": score, "best": best, "accepted": accept}
                if accept:
                    st_["current"], st_["best_eval"] = st_["candidate"], score
            st_["phase"] = "next"
            self.save()
        full = self.arc.summary()["full"]
        st_["stale"] = st_["stale"] + 1 if st_["full_history"] and full <= max(st_["full_history"]) else 0
        st_["full_history"].append(full)
        st_["iter"] += 1
        st_["phase"] = "resize"
        self.save()
        shutil.rmtree(idir / "work", ignore_errors=True)
        if self.arc.done():
            print("semua sel yang bisa diisi sudah penuh: selesai", flush=True)
            return False
        if st_["stale"] >= self.a.patience:
            print(f"sel penuh tidak bertambah {self.a.patience} iterasi: selesai", flush=True)
            return False
        if st_["total_sims"] >= self.a.max_sims:
            print("anggaran simulasi habis: selesai", flush=True)
            return False
        return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--init", type=Path, help="warm start: F0 SCM checkpoint")
    ap.add_argument("--arm", choices=["zero", "search"], default="zero")
    ap.add_argument("--analogtobi", action="store_true", help="search arm with AnalogToBi prior (no spec)")
    ap.add_argument("--no-train", action="store_true", help="frozen model (comparison arms)")
    ap.add_argument("--no-eval", action="store_true", help="skip held-out evaluation and gate")
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--specs-per-iter", type=int, default=16)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--n-sim", type=int, default=48, help="MCTS simulations per decision")
    ap.add_argument("--sims-per-spec", type=int, default=400, help="SPICE simulations per spec")
    ap.add_argument("--donors", type=int, default=4, help="resize donors per target cell (0 = no resize)")
    ap.add_argument("--resize-budget", type=int, default=48)
    ap.add_argument("--train-steps", type=int, default=1000)
    ap.add_argument("--replay-iters", type=int, default=5, help="self-play examples of the last k iterations")
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--eval-specs", nargs="+", default=["H01", "H10", "H20", "H25"])
    ap.add_argument("--heldout-dir", type=Path, default=HELDOUT_V2, help="spec v2 held-out set")
    ap.add_argument("--max-sims", type=int, default=2_000_000)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--n-min", type=int, default=10)
    ap.add_argument("--b-cell", type=int, default=3)
    ap.add_argument("--k", type=int, default=64, help="CVT reference cells per condition")
    ap.add_argument("--novelty-dist", type=float, default=None,
                    help="new cell when a design is this far from all (default: 95th pct of the pool)")
    ap.add_argument("--max-explore", type=int, default=192, help="exploration cells per condition")
    ap.add_argument("--jitter", type=float, default=0.05, help="training specs loosened up to this around a cell")
    ap.add_argument("--max-parallel", type=int, default=3)
    args = ap.parse_args()
    if not args.analogtobi and not args.init and not (args.run_dir / "state.json").exists():
        ap.error("--init (checkpoint F0) wajib")
    if args.arm == "zero" and args.analogtobi:
        ap.error("--analogtobi hanya untuk --arm search")
    # one orchestrator per run dir: two would run GPU training and ngspice twice over
    args.run_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.run_dir / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        ap.error(f"{args.run_dir} sedang dipakai orkestrator lain")
    loop = Loop(args)
    for _ in range(args.iterations):
        print(f"== iterasi {loop.state['iter']} ({loop.state['phase']}) ==", flush=True)
        if not loop.step():
            break
    print("ringkasan arsip:", loop.arc.summary(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
