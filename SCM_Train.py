#!/usr/bin/env python3
"""Train the SpecCircuitModel (Models/SCM.py).

Each step draws two groups of circuits:
  * labelled: op-amps with a frontier (data/frontier_v2/*.jsonl, one file per condition);
    each gets a random condition it was sized under and a random hindsight spec
    (continuous bounds + that condition) it is consistent with (one-to-many augmentation);
  * any: circuits of all 15 types, type-balanced (weight ~ sqrt(count), as UBM balances
    devices), which train only the parts that need no spec.

Loss = recon(G | z_ckt)  [all]  + recon(G | z_spec)  [labelled]
     + w_mask * masked-token CE on E_ckt (30 % masked) [all]
     + w_nce * InfoNCE(z_spec, z_ckt) with filter mask [labelled]
     + w_guide * per-metric level CE on z_ckt [labelled] + w_l1 * smoothL1(z_ckt, z_spec) [labelled]
     + w_value * smoothL1(value head, best normalized value per metric) [labelled]
     + w_vtok * MSE(v(s, spec) at every position, r(T, spec)) [labelled]: value warm-up for
       UCM-Zero; spec is half a hindsight spec of T, half one of another topology, so the
       targets span met and missed specs (CORE_Reward.reward on T's frontier points)
     + w_az * [CE(p(prefix | spec), pi) + MSE(v(prefix, spec), z)] [--az: UCM-Zero self-play
       examples from rl/selfplay_phase.py, the AlphaGo Zero loss; replay = last --az-buffer]

--freeze-g keeps G (blocks, lm_head, token/position embeddings) at AnalogToBi's weights:
the ablation arm that shows how much spec skill later comes from RL rather than from F0.

Hardware (GTX 1050 Ti 4 GB, 8 GB RAM): sequences read per file, max_len 512, fp32,
GPU capped at 85 %, num_workers 0, checkpoint every --save-every steps, resumable.

    python SCM_Train.py --probe                 # peak GPU memory for the batch, then exit
    python SCM_Train.py --steps 200 --limit 100 # smoke
    python SCM_Train.py --steps 6000            # full (resumes from the last checkpoint)
"""
import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ucm_paths  # noqa: E402
import CORE_Resources as res  # noqa: E402
import CORE_Reward as R  # noqa: E402
import CORE_SpecTokens as st  # noqa: E402
from CORE_Vocab import stoi, vocab_tokens  # noqa: E402
from Models.SCM import METRICS, N_LEVELS, SCM, TYPE_INDEX, bounds_tensor  # noqa: E402

TRUNC = stoi["TRUNCATE"]
DEV_RE = re.compile(r"^(NPN|PNP|DIO|NM|PM|R|C|L)(\d+)$")
DEV_MAX = {}
for _tok in vocab_tokens:
    _m = DEV_RE.match(_tok)
    if _m:
        DEV_MAX[_m.group(1)] = max(DEV_MAX.get(_m.group(1), 0), int(_m.group(2)))


def rename(seq, rng):
    """Random device renumbering, consistent over the sequence (AnalogToBi augmentation)."""
    mapping, used = {}, {}
    for tok in seq:
        m = DEV_RE.match(tok)
        if m and tok not in mapping:
            kind = m.group(1)
            free = [i for i in range(1, DEV_MAX[kind] + 1) if i not in used.setdefault(kind, set())]
            n = rng.choice(free)
            used[kind].add(n)
            mapping[tok] = f"{kind}{n}"
    return [mapping.get(t, t) for t in seq]


def frontier_points(record):
    """Usable frontier points: measured, amplifying, stable-ish (PM > 0)."""
    pts = []
    for p in record["points"]:
        mt = p.get("metrics") or {}
        if (mt.get("AV0_dB") or -1) > 0 and (mt.get("PM") or -1) > 0:
            pts.append(mt)
    return pts


DEFAULT_FRONTIERS = sorted((ucm_paths.DATA_DIR / "frontier_v2").glob("*.jsonl"))


class Data:
    """Circuits of the index (all types) plus labelled topologies from frontier files.
    A frontier record whose circuit_id is not a dataset circuit (self-play topologies, keyed
    by WL hash) carries its own "sequence" and is training data only. frontier[cid] maps a
    condition key to (condition, usable points); a record without "condition" is the
    default condition."""

    def __init__(self, split, max_len, limit=0, seed=0, frontier_files=None):
        self.rng = random.Random(seed)
        self.max_len = max_len
        index = [json.loads(l) for l in (ucm_paths.DATA_DIR / "circuit_index.jsonl").read_text().splitlines()]
        known = {r["circuit_id"] for r in index}
        index = [r for r in index if r["split"] == split and max(r["lengths"]) + 1 <= max_len]
        self.frontier = {}
        extra = []
        for fpath in frontier_files or DEFAULT_FRONTIERS:
            fpath = Path(fpath)
            if not fpath.exists():
                continue
            for line in fpath.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                pts = frontier_points(rec)
                if not pts:
                    continue
                cond = {**st.DEFAULT_CONDITION, **(rec.get("condition") or {})}
                slot = self.frontier.setdefault(rec["circuit_id"], {}).setdefault(st.condition_key(cond), (cond, []))
                slot[1].extend(pts)
                if rec["circuit_id"] not in known and split == "Training":
                    toks = rec["sequence"].split("->")
                    if len(toks) + 1 <= max_len:
                        known.add(rec["circuit_id"])
                        extra.append({"circuit_id": rec["circuit_id"], "type": toks[0], "split": "Training",
                                      "sequence": rec["sequence"], "lengths": [len(toks)]})
        index += extra
        if limit:
            labelled = [r for r in index if r["circuit_id"] in self.frontier][: limit // 2]
            index = labelled + [r for r in index if r["circuit_id"] not in self.frontier][: limit - len(labelled)]
        self.index = index
        self.labelled = [r for r in index if r["circuit_id"] in self.frontier]
        by_type = defaultdict(list)
        for r in index:
            by_type[r["type"]].append(r)
        self.by_type = by_type
        self.type_weight = {t: math.sqrt(len(v)) for t, v in by_type.items()}

    def _tokens(self, rec):
        if "sequence" in rec:
            toks = [t for t in rec["sequence"].split("->") if t != "TRUNCATE"]
            return [toks[0]] + rename(toks[1:], self.rng) + ["TRUNCATE"]
        cid = rec["circuit_id"]
        arr = np.load(ucm_paths.ANALOGTOBI / "Dataset" / cid / f"Sequence_bipart{cid}.npy", allow_pickle=True)
        row = arr[self.rng.randrange(len(arr))]
        toks = [str(t) for t in row if str(t) != "TRUNCATE"]
        return [toks[0]] + rename(toks[1:], self.rng) + ["TRUNCATE"]

    def sample_any(self, n):
        types = list(self.type_weight)
        weights = [self.type_weight[t] for t in types]
        return [self.rng.choice(self.by_type[t]) for t in self.rng.choices(types, weights, k=n)]

    def sample_labelled(self, n):
        return self.rng.sample(self.labelled, min(n, len(self.labelled)))

    def sample_condition(self, rec):
        """(condition, points) of one random condition the topology was sized under."""
        return self.rng.choice(list(self.frontier[rec["circuit_id"]].values()))

    def points_under(self, rec, cond):
        """The topology's usable points under cond ([] if not sized there or none work)."""
        slot = self.frontier[rec["circuit_id"]].get(st.condition_key(cond))
        return slot[1] if slot else []

    def batch(self, recs, device):
        seqs = [self._tokens(r) for r in recs]
        T = max(len(s) for s in seqs)
        idx = torch.full((len(seqs), T), TRUNC, dtype=torch.long)
        pad = torch.ones((len(seqs), T), dtype=torch.bool)
        for i, s in enumerate(seqs):
            idx[i, : len(s)] = torch.tensor([stoi[t] for t in s])
            pad[i, : len(s)] = False
        types = torch.tensor([TYPE_INDEX[r["type"]] for r in recs])
        return idx.to(device), pad.to(device), types.to(device)


def recon_loss(model, idx, pad, types, z):
    logits = model.decode(idx[:, :-1], types, z)
    target = idx[:, 1:].masked_fill(pad[:, 1:], -100)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100)


def level_targets(frontiers, device):  # frontiers: points of one condition each
    best = [st.best_levels(f) for f in frontiers]
    return torch.tensor([[b.get(m, -100) for m in METRICS] for b in best], device=device)


def value_targets(frontiers, device):
    best = [st.best_normalized(f) for f in frontiers]
    target = torch.tensor([[b.get(m) if b.get(m) is not None else 0.0 for m in METRICS] for b in best], device=device)
    known = torch.tensor([[b.get(m) is not None for m in METRICS] for b in best], device=device)
    return target, known


def level_mask(device):
    """(M, N_LEVELS) True where the level exists for the metric."""
    return torch.tensor([[k < st.n_levels(m) for k in range(N_LEVELS)] for m in METRICS], device=device)


def step_losses(model, data, args, device, lvl_mask):
    out = {}
    recs_l = data.sample_labelled(args.n_labelled)
    recs_a = data.sample_any(args.n_any)
    recs = recs_l + recs_a
    idx, pad, types = data.batch(recs, device)
    nl = len(recs_l)
    # E_ckt on a masked view (UBM): masked-token loss and z_ckt from the same pass
    maskable = ~pad
    maskable[:, 0] = False  # keep the type token
    mask = (torch.rand(idx.shape, device=device) < args.mask_ratio) & maskable
    h, z_ckt = model.encode_circuit(idx, types, pad, mask if not args.no_mask else None)
    loss = torch.zeros((), device=device)
    if not args.no_mask and mask.any():
        out["mask"] = F.cross_entropy(model.mask_head(h[mask]), idx[mask])
        loss = loss + args.w_mask * out["mask"]
    out["recon_ckt"] = recon_loss(model, idx, pad, types, z_ckt)
    loss = loss + out["recon_ckt"]
    if nl >= 2:
        picked = [data.sample_condition(r) for r in recs_l]
        conds, fronts = [c for c, _ in picked], [f for _, f in picked]
        specs = [st.sample_hindsight_bounds(f, data.rng, p_any=args.p_any, condition=c) for c, f in picked]
        vals, is_any, valid, cond = bounds_tensor(specs, device=device)
        z_spec = model.encode_spec(vals, is_any, valid, types[:nl], cond)
        zc = z_ckt[:nl]
        out["recon_spec"] = recon_loss(model, idx[:nl], pad[:nl], types[:nl], z_spec)
        loss = loss + out["recon_spec"]
        logits_bin = model.bin_logits(zc, cond).masked_fill(~lvl_mask, -1e4)
        tgt = level_targets(fronts, device)
        out["guide"] = F.cross_entropy(logits_bin.reshape(-1, N_LEVELS), tgt.reshape(-1), ignore_index=-100)
        loss = loss + args.w_guide * out["guide"]
        vt, known = value_targets(fronts, device)
        out["value"] = F.smooth_l1_loss(model.value(zc, cond)[known], vt[known])
        loss = loss + args.w_value * out["value"]
        if args.w_vtok > 0:
            others = [data.rng.randrange(nl) for _ in range(nl)]
            vspecs = [specs[i] if data.rng.random() < 0.5 else
                      st.sample_hindsight_bounds(fronts[j], data.rng, p_any=args.p_any, condition=conds[j])
                      for i, j in zip(range(nl), others)]
            vt = torch.tensor([R.reward(data.points_under(recs_l[i], vspecs[i]["condition"]), R.bounds_to_spec(vspecs[i]))
                               for i in range(nl)], device=device)
            vv, va, vm, vc = bounds_tensor(vspecs, device=device)
            zv = model.encode_spec(vv, va, vm, types[:nl], vc)
            _, v = model.decode(idx[:nl], types[:nl], zv, return_value=True)
            keep = ~pad[:nl]
            out["vtok"] = F.mse_loss(v[keep], vt[:, None].expand_as(v)[keep])
            loss = loss + args.w_vtok * out["vtok"]
        if not args.no_align:
            sim = F.normalize(z_spec, dim=-1) @ F.normalize(zc, dim=-1).T / args.tau
            # filter mask (CktGen): other circuits also consistent with spec i (under its
            # condition) are not negatives
            same = torch.tensor([[i != j and st.consistent_bounds(specs[i], data.points_under(recs_l[j], conds[i]))
                                  for j in range(nl)] for i in range(nl)], device=device)
            sim = sim.masked_fill(same, -1e4)
            labels = torch.arange(nl, device=device)
            out["nce"] = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T.masked_fill(same.T, -1e4), labels))
            out["l1"] = F.smooth_l1_loss(zc, z_spec)
            loss = loss + args.w_nce * out["nce"] + args.w_l1 * out["l1"]
    if getattr(data, "az", None):
        ex = [data.az[data.rng.randrange(len(data.az))] for _ in range(args.n_az)]
        seqs = [e["prefix"].split("->") for e in ex]
        T = max(len(q) for q in seqs)
        aidx = torch.full((len(ex), T), TRUNC, dtype=torch.long)
        last = torch.tensor([len(q) - 1 for q in seqs])
        for i, q in enumerate(seqs):
            aidx[i, : len(q)] = torch.tensor([stoi[t] for t in q])
        aidx, last = aidx.to(device), last.to(device)
        atypes = torch.tensor([TYPE_INDEX[q[0]] for q in seqs], device=device)
        pi = torch.zeros((len(ex), len(stoi)), device=device)
        for i, e in enumerate(ex):
            for tok, w in e["pi"].items():
                pi[i, stoi[tok]] = w
        av, aa, am, ac = bounds_tensor([e["bounds"] for e in ex], device=device)
        za = model.encode_spec(av, aa, am, atypes, ac)
        logits, v = model.decode(aidx, atypes, za, return_value=True)
        rows = torch.arange(len(ex), device=device)
        out["az_pi"] = -(pi * F.log_softmax(logits[rows, last], -1)).sum(-1).mean()
        out["az_v"] = F.mse_loss(v[rows, last], torch.tensor([float(e["z"]) for e in ex], device=device))
        loss = loss + args.w_az * (out["az_pi"] + out["az_v"])
    out["total"] = loss
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--n-labelled", type=int, default=8)
    ap.add_argument("--n-any", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=3e-5, help="G and E_ckt blocks copied from AnalogToBi")
    ap.add_argument("--mask-ratio", type=float, default=0.3)
    ap.add_argument("--p-any", type=float, default=0.3)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--w-mask", type=float, default=0.5)
    ap.add_argument("--w-nce", type=float, default=1.0)
    ap.add_argument("--w-guide", type=float, default=1.0)
    ap.add_argument("--w-l1", type=float, default=1.0)
    ap.add_argument("--w-value", type=float, default=1.0)
    ap.add_argument("--w-vtok", type=float, default=1.0, help="value warm-up weight (0 = off)")
    ap.add_argument("--az", type=Path, nargs="*", default=[], help="self-play examples.jsonl files (UCM-Zero)")
    ap.add_argument("--az-buffer", type=int, default=20000, help="replay: most recent examples kept")
    ap.add_argument("--n-az", type=int, default=8)
    ap.add_argument("--w-az", type=float, default=1.0)
    ap.add_argument("--freeze-g", action="store_true", help="keep G at AnalogToBi's weights (ablation)")
    ap.add_argument("--init", type=Path, help="start from this SCM checkpoint (warm start / RL iteration)")
    ap.add_argument("--frontier", type=Path, nargs="+", default=DEFAULT_FRONTIERS,
                    help="frontier jsonl files (dataset pool, self-play topologies)")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--no-mask", action="store_true")
    ap.add_argument("--scratch", action="store_true", help="random init (Zero arm)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--out", type=Path, default=ucm_paths.UCM_ROOT / "checkpoints" / "scm")
    ap.add_argument("--probe", action="store_true", help="measure peak GPU memory and exit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    res.limit_torch(threads=2, gpu_fraction=0.85)
    res.wait_for_ram(1.5)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SCM() if args.scratch else SCM.from_analogtobi()
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["model"])
    model = model.to(device)
    backbone = {id(p) for blk in list(model.gen) + list(model.enc) for p in blk.parameters()}
    backbone |= {id(p) for p in (model.tok_emb.weight, model.pos_emb.weight, model.lm_head.weight, model.lm_head.bias)}
    if args.freeze_g:
        frozen = [p for blk in model.gen for p in blk.parameters()]
        frozen += [model.tok_emb.weight, model.pos_emb.weight, model.lm_head.weight, model.lm_head.bias,
                   model.gen_ln.weight, model.gen_ln.bias, model.type_gate_g]
        for p in frozen:
            p.requires_grad_(False)
    groups = [{"params": [p for p in model.parameters() if id(p) in backbone and p.requires_grad],
               "lr": args.lr if args.scratch else args.lr_backbone},
              {"params": [p for p in model.parameters() if id(p) not in backbone and p.requires_grad], "lr": args.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    lvl_mask = level_mask(device)
    train = Data("Training", args.max_len, args.limit, seed=args.seed, frontier_files=args.frontier)
    val = Data("Validation", args.max_len, args.limit, seed=args.seed + 1, frontier_files=args.frontier)
    train.az = [json.loads(l) for f in args.az if f.exists() for l in f.read_text().splitlines() if l.strip()]
    train.az = train.az[-args.az_buffer:]
    if train.az:
        print(f"replay self-play: {len(train.az)} contoh dari {len(args.az)} file", flush=True)
    print(f"train {len(train.index)} rangkaian ({len(train.labelled)} berlabel frontier); "
          f"val {len(val.index)} ({len(val.labelled)})", flush=True)

    if args.probe:
        torch.cuda.reset_peak_memory_stats()
        model.train()
        for _ in range(3):
            out = step_losses(model, train, args, device, lvl_mask)
            opt.zero_grad(set_to_none=True)
            out["total"].backward()
            opt.step()
        print(f"puncak memori GPU: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB "
              f"(batch {args.n_labelled}+{args.n_any}, max_len {args.max_len})")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / "last.pt"
    start = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start = state["step"]
        print(f"lanjut dari step {start}", flush=True)
    log = (args.out / "train_log.jsonl").open("a")
    t0 = time.time()
    for step in range(start + 1, args.steps + 1):
        model.train()
        out = step_losses(model, train, args, device, lvl_mask)
        opt.zero_grad(set_to_none=True)
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vals = [step_losses(model, val, args, device, lvl_mask) for _ in range(20)]
            row = {"step": step, "time_min": (time.time() - t0) / 60,
                   **{f"train_{k}": float(v) for k, v in out.items()},
                   **{f"val_{k}": float(np.mean([float(v[k]) for v in vals if k in v])) for k in vals[0]}}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(args)},
                       args.out / "tmp.pt")
            (args.out / "tmp.pt").replace(ckpt)
            res.wait_for_ram(1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
