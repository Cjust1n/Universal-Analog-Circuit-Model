#!/usr/bin/env python3
"""Index of all circuits in AnalogToBi/Dataset: id, type, split, token lengths.

The training loader reads sequences per file on demand (8 GB RAM), so it needs a small
index instead of the full Training.npy. Split is per circuit (all orderings of one
circuit on the same side): op-amps follow the split of dataset_pool.jsonl where they
appear there; the rest is a seeded 90/10 split per type (types with < 5 circuits: all
train), the same rule as AnalogToBi/PREPROCESSING_GPT_dataset.py but per circuit.

Caveat: AnalogToBi.pth was trained with a per-sequence split, so it may have seen our
validation circuits. Validation numbers that start from its weights are optimistic.

    python eval/build_index.py   ->  data/circuit_index.jsonl
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402


def main() -> int:
    pool_split = {json.loads(l)["circuit_id"]: json.loads(l)["split"]
                  for l in ucm_paths.DATASET_POOL.read_text().splitlines() if l.strip()}
    rows = []
    for d in sorted((ucm_paths.ANALOGTOBI / "Dataset").iterdir(), key=lambda p: (len(p.name), p.name)):
        f = d / f"Sequence_bipart{d.name}.npy"
        if not (d.name.isdigit() and f.exists()):
            continue
        arr = np.load(f, allow_pickle=True)
        lengths = [int(sum(str(t) != "TRUNCATE" for t in row)) for row in arr]
        rows.append({"circuit_id": d.name, "type": str(arr[0][0]), "n_orderings": len(arr), "lengths": lengths})
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    rng = random.Random(42)
    for ctype, items in by_type.items():
        free = [r for r in items if r["circuit_id"] not in pool_split]
        rng.shuffle(free)
        n_val = int(len(free) * 0.1) if len(items) >= 5 else 0
        for i, r in enumerate(free):
            r["split"] = "Validation" if i < n_val else "Training"
        for r in items:
            if r["circuit_id"] in pool_split:
                r["split"] = pool_split[r["circuit_id"]]
    ucm_paths.DATA_DIR.mkdir(exist_ok=True)
    out = ucm_paths.DATA_DIR / "circuit_index.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    lengths = np.array([max(r["lengths"]) for r in rows])
    print(f"{len(rows)} rangkaian -> {out}")
    for ctype, items in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        n_val = sum(r["split"] == "Validation" for r in items)
        print(f"  {ctype:28s} {len(items):5d}  val {n_val}")
    print("panjang token maks per rangkaian: kuantil 50/90/99/100 =",
          np.quantile(lengths, [.5, .9, .99, 1]).astype(int).tolist(),
          f"; > 512: {(lengths > 512).sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
