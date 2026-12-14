#!/usr/bin/env python3
"""F0 gate for the SCM: does the model actually use the spec?

  (a) level accuracy: per metric, the bin head on (z_ckt, condition) vs the majority level
      of the training labels, on validation op-amps with a frontier (spec v2: one random
      condition per circuit, fixed by the seed);
  (b) retrieval: for a hindsight spec of each validation circuit, precision@10 of
      circuits consistent with it when ranked by cos(z_spec, z_ckt), vs the base rate;
  (c) validity / novelty of samples, SCM vs AnalogToBi (SCM_Generate.check);
  (d) real conditioning test (--sizing): for each held-out spec, size every valid unique
      sample (budget --budget, <= 3 ngspice) and count those that meet the spec's levels;
      SCM conditioned vs AnalogToBi unconditioned;
  (e) t-SNE of z_ckt (coloured by best AV0 level) and z_spec -> PNG.

GPU work (a-c, e) runs first and the model is freed before sizing (d), so the GPU job and
the ngspice job never overlap.

    python eval/diagnose_scm.py                       # a, b, c, e
    python eval/diagnose_scm.py --sizing              # + d
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402
import CORE_Resources as res  # noqa: E402
import CORE_SpecTokens as st  # noqa: E402
import SCM_Generate as gen  # noqa: E402
from SCM_Train import Data  # noqa: E402
from Models.SCM import METRICS, N_LEVELS, bounds_tensor, cond_tensor  # noqa: E402

DEFAULT_SPECS = ["H01", "H10", "H20"]
HELDOUT_V2 = ucm_paths.UCM_ROOT / "specs" / "heldout_v2"


def pick_conditions(data, seed=0):
    """One (condition, points) per labelled circuit, fixed by the seed."""
    rng = random.Random(seed)
    return [rng.choice(sorted(data.frontier[r["circuit_id"]].values(), key=lambda cp: st.condition_key(cp[0])))
            for r in data.labelled]


@torch.no_grad()
def embed(model, data, recs, device, bs=8):
    zs = []
    for i in range(0, len(recs), bs):
        idx, pad, types = data.batch(recs[i:i + bs], device)
        zs.append(model.encode_circuit(idx, types, pad)[1])
    return torch.cat(zs)


def level_accuracy(model, train, val, z_val, device):
    vpick, tpick = pick_conditions(val), pick_conditions(train)
    tgt = np.array([[st.best_levels(f)[m] for m in METRICS] for _, f in vpick])
    train_tgt = np.array([[st.best_levels(f)[m] for m in METRICS] for _, f in tpick])
    mask = torch.tensor([[k < st.n_levels(m) for k in range(N_LEVELS)] for m in METRICS], device=device)
    cond = cond_tensor([c for c, _ in vpick], device)
    pred = model.bin_logits(z_val, cond).masked_fill(~mask, -1e4).argmax(-1).cpu().numpy()
    rows = {}
    for j, m in enumerate(METRICS):
        majority = Counter(train_tgt[:, j]).most_common(1)[0][0]
        rows[m] = {"acc": float((pred[:, j] == tgt[:, j]).mean()), "majority": float((tgt[:, j] == majority).mean())}
    return rows


@torch.no_grad()
def retrieval(model, val, z_val, device, k=10, seed=0):
    rng = random.Random(seed)
    specs = [st.sample_hindsight_bounds(f, rng, condition=c) for c, f in pick_conditions(val, seed)]
    vals, is_any, valid, cond = bounds_tensor(specs, device=device)
    z_spec = model.encode_spec(vals, is_any, valid, torch.zeros(len(specs), dtype=torch.long, device=device), cond)
    sim = F.normalize(z_spec, dim=-1) @ F.normalize(z_val, dim=-1).T
    prec, base = [], []
    for i, s in enumerate(specs):
        ok = np.array([st.consistent_bounds(s, val.points_under(r, s["condition"])) for r in val.labelled])
        top = sim[i].topk(min(k, len(ok))).indices.cpu().numpy()
        prec.append(ok[top].mean())
        base.append(ok.mean())
    return {"precision_at_k": float(np.mean(prec)), "base_rate": float(np.mean(base)), "k": k}, z_spec


def tsne_plot(z_val, z_spec, val, path):
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = torch.cat([z_val, z_spec]).cpu().numpy()
    xy = TSNE(n_components=2, perplexity=min(30, len(z) // 4), random_state=0).fit_transform(z)
    n = len(z_val)
    level = [st.best_levels(val.points_under(r, st.DEFAULT_CONDITION))["AV0_dB"] for r in val.labelled]
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(xy[:n, 0], xy[:n, 1], c=level, cmap="viridis", s=18, label="z_ckt (warna = level AV0)")
    ax.scatter(xy[n:, 0], xy[n:, 1], marker="x", c="gray", s=14, label="z_spec (hindsight)")
    fig.colorbar(sc, ax=ax, label="level AV0_dB terbaik (3,3 V, 1 pF)")
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Ruang latent SCM (validasi)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def sample_stage(model, base, specs, n, device):
    out = {}
    for name, spec in specs.items():
        out[name] = {"scm": gen.generate(model, spec, n, device),
                     "analogtobi": gen.generate(base, spec, n, device, baseline=True)}
    return out


def sizing_stage(samples, specs, budget, max_parallel):
    import CORE_Testbench as tb
    M, sz = tb.M, tb.sz
    tb.install()
    res.cap_parallel_sims(max_parallel)
    result = {}
    for name, spec in specs.items():
        tb.apply_spec(spec)
        bounds = st.spec_to_bounds(spec)
        result[name] = {}
        for arm, rows in samples[name].items():
            unique = {r["key"]: r["sequence"] for r in rows if r["valid"]}
            hits_bounds = hits_spec = 0
            for seq in unique.values():
                res.wait_for_ram(1.5)
                try:
                    r = sz.size_topology(seq, M.objective, budget=budget, cfg=M._sim_config())
                    metrics = M._numeric_metrics(r["metrics"])
                except Exception:  # noqa: BLE001
                    metrics = {}
                finally:
                    res.kill_stray_ngspice()
                hits_bounds += st.satisfies_bounds(bounds, metrics) and metrics.get("AV0_dB", -1) > 0
                hits_spec += bool(M.spec_met(metrics))
            result[name][arm] = {"samples": len(rows), "valid_unique": len(unique),
                                 "meet_bounds": hits_bounds, "meet_spec": hits_spec}
            print(name, arm, result[name][arm], flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ucm_paths.UCM_ROOT / "checkpoints" / "scm" / "last.pt")
    ap.add_argument("--specs", nargs="+", default=DEFAULT_SPECS)
    ap.add_argument("-n", type=int, default=20, help="samples per spec and arm")
    ap.add_argument("--sizing", action="store_true")
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--max-parallel", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ucm_paths.UCM_ROOT / "results" / "diagnose")
    ap.add_argument("--heldout-dir", type=Path, default=HELDOUT_V2)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res.limit_torch(threads=2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    specs = {n: json.loads((args.heldout_dir / f"{n}.json").read_text()) for n in args.specs}

    model = gen.load_scm(args.ckpt, device)
    train, val = Data("Training", 512), Data("Validation", 512)
    z_val = embed(model, val, val.labelled, device)
    report = {"ckpt": str(args.ckpt), "n_val_labelled": len(val.labelled)}
    report["level_accuracy"] = level_accuracy(model, train, val, z_val, device)
    report["retrieval"], z_spec = retrieval(model, val, z_val, device)
    tsne_plot(z_val, z_spec, val, args.out / "tsne.png")
    base = gen.load_analogtobi(device)
    samples = sample_stage(model, base, specs, args.n, device)
    report["samples"] = {name: {arm: {"valid": sum(r["valid"] for r in rows),
                                      "unique": len({r["key"] for r in rows if r["valid"]}),
                                      "novel": sum(r["novel"] for r in rows if r["valid"]), "n": len(rows)}
                                for arm, rows in d.items()} for name, d in samples.items()}
    (args.out / "samples.json").write_text(json.dumps(samples))
    del model, base
    torch.cuda.empty_cache()
    if args.sizing:
        report["sizing"] = sizing_stage(samples, specs, args.budget, args.max_parallel)
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "ckpt"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
