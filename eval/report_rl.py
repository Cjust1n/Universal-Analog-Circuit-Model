#!/usr/bin/env python3
"""Report of an RL run (rl/self_play.py): one row per iteration and two figures.

  coverage.png  full / non-empty / unreachable cells and unique topologies per iteration
  heatmap.png   unique topologies per AV0_dB x UGB bin (initial grid), from the archive
  text          who filled each cell (dataset / resize / selfplay / search), cells filled
                only by new topologies, and how many cells each topology fills
  --overlap     also: cell-overlap@10 in z_ckt with the run's current checkpoint: mean
                Jaccard between a topology's set of cells and those of its 10 nearest
                neighbours, against random pairs (a topology fills many cells, so a
                single-label NMI does not fit). GPU: run it when no phase runs.

    python eval/report_rl.py --run-dir runs/zero_warm [--overlap]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402,F401
import CORE_SpecTokens as st  # noqa: E402
from CORE_Archive import Archive  # noqa: E402


def figures(arc: Archive, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = arc.history
    if h:
        it = [r["iter"] for r in h]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for key, label in (("full", "sel penuh"), ("nonempty", "sel berisi"), ("unreachable", "tidak tercapai")):
            ax.plot(it, [r[key] for r in h], marker="o", label=label)
        ax.set_xlabel("iterasi")
        ax.set_ylabel("jumlah sel")
        ax2 = ax.twinx()
        ax2.plot(it, [r["topologies"] for r in h], color="gray", ls="--", label="topologi unik")
        ax2.set_ylabel("topologi unik")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "coverage.png", dpi=150)
        plt.close(fig)
    av_edges = [-np.inf] + st.EDGES["AV0_dB"] + [np.inf]
    ugb_edges = [-np.inf] + st.EDGES["UGB"] + [np.inf]
    seen = [[set() for _ in range(len(ugb_edges) - 1)] for _ in range(len(av_edges) - 1)]
    for c in arc.cells:
        for key, m in c["members"].items():
            i = np.searchsorted(av_edges, m["AV0_dB"], side="right") - 1
            j = np.searchsorted(ugb_edges, m["UGB"], side="right") - 1
            seen[i][j].add(key)
    grid = np.array([[len(s) for s in row] for row in seen])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(grid, origin="lower", cmap="viridis")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, grid[i, j], ha="center", va="center", color="white" if grid[i, j] < grid.max() / 2 else "black", fontsize=8)
    ax.set_xticks(range(grid.shape[1]), ["<1M", "1-3M", "3-10M", "10-30M", "30-100M", ">100M"], fontsize=8)
    ax.set_yticks(range(grid.shape[0]), ["<20", "20-40", "40-60", "60-80", "80-100", ">100"], fontsize=8)
    ax.set_xlabel("UGB (Hz)")
    ax.set_ylabel("AV0 (dB)")
    ax.set_title("Topologi unik per sel AV0 x UGB")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / "heatmap.png", dpi=150)
    plt.close(fig)


def origins(arc: Archive):
    from collections import Counter
    first = Counter()       # origin of the topology that first filled a cell (kept per member)
    only_new = 0
    for c in arc.cells:
        o = {r.get("_origin", "dataset") for r in c["members"].values()}
        for x in o:
            first[x] += 1
        if o and "dataset" not in o and "resize" not in o:
            only_new += 1
    per_top = Counter(len(arc.members_of(k)) for k in arc.topologies)
    print("sel berisi anggota dari asal:", dict(first))
    print("sel yang hanya diisi topologi baru (selfplay/search):", only_new)
    print("sel per topologi:", dict(sorted(per_top.items())))


def overlap(arc: Archive, ckpt: Path, k: int = 10):
    import torch
    import SCM_Generate as gen
    from SCM_Train import Data
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = gen.load_scm(ckpt, device)
    data = Data("Training", 512)
    keys = [key for key in arc.topologies if len(arc.topologies[key].split("->")) < 511]
    cells = [set(arc.members_of(key)) for key in keys]
    recs = [{"circuit_id": key, "type": "CIRCUIT_Opamp", "sequence": arc.topologies[key]} for key in keys]
    zs = []
    with torch.no_grad():
        for i in range(0, len(recs), 8):
            idx, pad, types = data.batch(recs[i:i + 8], device)
            zs.append(torch.nn.functional.normalize(model.encode_circuit(idx, types, pad)[1], dim=-1).cpu())
    z = torch.cat(zs)
    nn_idx = (z @ z.T).fill_diagonal_(-2).topk(k, dim=1).indices.numpy()
    jac = lambda a, b: len(a & b) / max(1, len(a | b))  # noqa: E731
    rng = np.random.default_rng(0)
    near = np.mean([jac(cells[i], cells[j]) for i in range(len(keys)) for j in nn_idx[i]])
    rand = np.mean([jac(cells[i], cells[j]) for i in range(len(keys)) for j in rng.integers(0, len(keys), k)])
    return float(near), float(rand)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--overlap", action="store_true")
    args = ap.parse_args()
    arc = Archive.load(args.run_dir / "archive.json")
    state = json.loads((args.run_dir / "state.json").read_text())
    cols = ["iter", "sims", "specs_passed", "resize_specs_passed", "mean_z", "new_topologies", "new_cells_filled",
            "cells", "full", "nonempty", "unreachable", "dominated", "topologies"]
    print(" ".join(f"{c:>13s}" for c in cols))
    for r in arc.history:
        print(" ".join(f"{str(r.get(c, '')):>13s}" for c in cols) + ("  gate:" + str(r["gate"]["accepted"]) if "gate" in r else ""))
    print("ringkasan:", arc.summary(), "| evaluasi terbaik:", state.get("best_eval"))
    out = args.run_dir / "report"
    out.mkdir(exist_ok=True)
    figures(arc, out)
    origins(arc)
    if args.overlap and state.get("current"):
        near, rand = overlap(arc, Path(state["current"]))
        print(f"cell-overlap@10 di z_ckt: tetangga {near:.3f} vs acak {rand:.3f}")
    print("gambar:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
