"""Tests for rl/az_mcts.py on CPU with an untrained small SCM and a fake terminal reward.
python tests/test_az_mcts.py"""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl"))
import ucm_paths  # noqa: E402,F401
import MCTS_Inference_Grammar as M  # noqa: E402
from Models.SCM import SCM, TYPE_INDEX  # noqa: E402
from az_mcts import AZMCTS  # noqa: E402

torch.manual_seed(0)
MODEL = SCM(n_embd=64, n_head=2, n_layer_g=1, n_layer_enc=1, d_z=16).eval()
Z = torch.zeros(1, 16)
M.set_spec(M.load_spec(ucm_paths.HELDOUT_SPECS / "H01.json"))


def make(calls, n_sim=8, max_len=256):
    def terminal(seq):
        key = M.sequence_key(list(seq))
        calls[key] = calls.get(key, 0) + 1
        return 0.5
    return AZMCTS(MODEL, Z, TYPE_INDEX["CIRCUIT_Opamp"], terminal, "cpu", n_sim=n_sim, max_len=max_len)


def test_episode_is_legal_and_finished():
    calls = {}
    mcts = make(calls)
    seq, examples = mcts.play(random.Random(0))
    for i in range(1, len(seq)):
        assert seq[i] in M.allowed_tokens(seq[:i], "CIRCUIT_Opamp", mcts.max_len), (i, seq[i])
    # an untrained model may wander until max_len (reward 0) or stall in the closing phase
    # (play() stops once remaining work stops going down); a trained one closes
    assert seq[-1] == M.TRUNCATE or len(seq) == mcts.max_len or mcts._closing(tuple(seq)), seq[-5:]
    assert examples, "no decision was searched"
    for prefix, pi in examples:
        assert abs(sum(pi.values()) - 1) < 1e-6
        assert set(pi) <= set(mcts.legal(tuple(prefix)))


def test_terminal_value_stored_in_tree():
    import json
    rec = json.loads((ucm_paths.DATA_DIR / "frontier_pool.jsonl").open().readline())
    seq = rec["sequence"].split("->") + [M.TRUNCATE]
    calls = {}
    mcts = make(calls)
    from az_mcts import Node
    node = Node(tuple(seq))
    assert mcts._leaf_value(node) == 0.5 and mcts._leaf_value(node) == 0.5
    assert list(calls.values()) == [1]


def test_kv_cache_matches_full_decode():
    seq = ["CIRCUIT_Opamp"] + [t for t in M.STOI if t.startswith(("NM", "PM", "NET", "M_"))][:40]
    idx = torch.tensor([[M.STOI[t] for t in seq]])
    tid = torch.tensor([TYPE_INDEX["CIRCUIT_Opamp"]])
    z = torch.randn(1, 16)
    with torch.no_grad():
        full, vfull = MODEL.decode(idx, tid, z, return_value=True)
    l1, v1, kv = MODEL.decode_step(idx[:, :25], tid, 0, None, z)           # prefix + 25 tokens
    l2, v2, kv = MODEL.decode_step(idx[:, 25:26], tid, 25, kv)            # one token
    l3, v3, _ = MODEL.decode_step(idx[:, 26:], tid, 26, kv)               # the rest in one go
    inc = torch.cat([l1, l2, l3], 1)
    assert (inc - full).abs().max() < 1e-4, (inc - full).abs().max()
    assert (torch.cat([v1, v2, v3], 1) - vfull).abs().max() < 1e-5


def test_search_forward_uses_cache():
    calls = {}
    mcts = make(calls)
    seq, _ = mcts.play(random.Random(3))
    # every forward with a played prefix in cache: f on the root itself costs nothing
    assert mcts.base == tuple(seq[:len(mcts.base)])


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
