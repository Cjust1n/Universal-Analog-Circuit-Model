#!/usr/bin/env python3
"""Generate op-amp topologies for a spec with the SCM (or AnalogToBi as baseline).

spec JSON -> bounds (CORE_SpecTokens.spec_to_bounds) -> z_spec -> G with AnalogToBi's grammar-masked
decoding (CORE_Grammar.sample_walks, unchanged, through Models.SCM.ConditionedLM).

Each sample is checked: grammar termination, ERC (ERC.run_rule_validation), required
ports and semantic rules (MCTS_Inference_Grammar), and novelty against the WL keys of all
dataset circuits (AnalogToBi/eval/training_keys_untyped.json).

    python SCM_Generate.py --spec ../AnalogToBi/specs/heldout/H01.json -n 20
    python SCM_Generate.py --spec ... -n 20 --baseline        # AnalogToBi, no spec
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ucm_paths  # noqa: E402
import CORE_Resources as res  # noqa: E402
import CORE_SpecTokens as st  # noqa: E402
import CORE_Grammar as G  # noqa: E402
import MCTS_Inference_Grammar as M  # noqa: E402
from CORE_Vocab import itos  # noqa: E402
from ERC import run_rule_validation  # noqa: E402
from Models.GPT import GPTLanguageModel  # noqa: E402
from Models.SCM import SCM, TYPE_INDEX, ConditionedLM, bounds_tensor  # noqa: E402

_TRAIN_KEYS = None


def load_scm(ckpt: Path, device) -> SCM:
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = SCM.from_analogtobi()
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def load_analogtobi(device) -> GPTLanguageModel:
    model = GPTLanguageModel(397, 384, 1024, 6, 6, 0.0)
    model.load_state_dict(torch.load(ucm_paths.CHECKPOINT, map_location="cpu", weights_only=False), strict=False)
    return model.to(device).eval()


def check(tokens):
    """Validity and novelty of one generated sequence (tokens incl. type, without TRUNCATE)."""
    global _TRAIN_KEYS
    if _TRAIN_KEYS is None:
        _TRAIN_KEYS = set(json.loads((ucm_paths.ANALOGTOBI / "eval" / "training_keys_untyped.json").read_text()))
    body = [t for t in tokens if t not in ("TRUNCATE",)]
    erc_clean = bool(run_rule_validation([t for t in body if not t.startswith("CIRCUIT_")])[0])
    ports = M.ports_complete(body, "CIRCUIT_Opamp")
    semantic = M.validate_topology_semantic(body)[0]
    key = M.sequence_key(body, with_type=False)
    return {"erc": erc_clean, "ports": ports, "semantic": semantic,
            "valid": erc_clean and ports and semantic, "novel": key not in _TRAIN_KEYS, "key": key}


@torch.no_grad()
def generate(model, spec: dict, n: int, device, batch_size: int = 8, temperature: float = 0.7, baseline=False):
    if baseline:
        lm = model
    else:
        vals, is_any, valid, cond = bounds_tensor([st.spec_to_bounds(spec)], device=device)
        z = model.encode_spec(vals, is_any, valid, torch.tensor([TYPE_INDEX["CIRCUIT_Opamp"]], device=device), cond)
        lm = ConditionedLM(model, z).eval()
    seqs, reasons = G.sample_walks(lm, "CIRCUIT_Opamp", n, batch_size, device, temperature=temperature)
    out = []
    for seq, reason in zip(seqs, reasons):
        tokens = [itos[i] for i in seq]
        row = {"sequence": "->".join(t for t in tokens if t != "TRUNCATE"), "reason": reason}
        row.update(check(tokens) if reason == G.REASON_VALID else {"valid": False, "novel": False, "key": None})
        out.append(row)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--ckpt", type=Path, default=ucm_paths.UCM_ROOT / "checkpoints" / "scm" / "last.pt")
    ap.add_argument("--baseline", action="store_true", help="AnalogToBi without spec")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    res.limit_torch(threads=2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_analogtobi(device) if args.baseline else load_scm(args.ckpt, device)
    spec = json.loads(args.spec.read_text())
    rows = generate(model, spec, args.n, device, args.batch_size, args.temperature, args.baseline)
    valid = [r for r in rows if r["valid"]]
    print(f"{args.spec.name}: batas {st.spec_to_bounds(spec)}")
    print(f"valid {len(valid)}/{len(rows)}, unik {len({r['key'] for r in valid})}, "
          f"novel {sum(r['novel'] for r in valid)}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
