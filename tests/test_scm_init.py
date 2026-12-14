"""SCM.from_analogtobi: G without prefix reproduces AnalogToBi; shapes of every head.
    python tests/test_scm_init.py      (CPU, ~1 GB RAM)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from CORE_Vocab import stoi  # noqa: E402
from Models.GPT import GPTLanguageModel  # noqa: E402  (AnalogToBi)
from Models.SCM import METRICS, N_LEVELS, SCM, TYPE_INDEX, bounds_tensor  # noqa: E402


def _sequence(cid="9"):
    row = np.load(ucm_paths.ANALOGTOBI / "Dataset" / cid / f"Sequence_bipart{cid}.npy", allow_pickle=True)[0]
    toks = [str(t) for t in row if str(t) != "TRUNCATE"]
    return torch.tensor([[stoi[t] for t in toks]])


def test_g_matches_analogtobi():
    torch.manual_seed(0)
    state = torch.load(ucm_paths.CHECKPOINT, map_location="cpu", weights_only=False)
    ref = GPTLanguageModel(397, 384, 1024, 6, 6, 0.0)
    ref.load_state_dict(state, strict=False)  # checkpoint has no tril buffers
    ref.eval()
    scm = SCM.from_analogtobi().eval()
    idx = _sequence()
    with torch.no_grad():
        a, _ = ref(idx)
        b = scm.decode(idx, torch.tensor([TYPE_INDEX["CIRCUIT_Opamp"]]))
    diff = (a - b).abs().max().item()
    assert diff < 1e-4, diff
    print("max |logit diff| =", diff)


def test_shapes():
    scm = SCM.from_analogtobi().eval()
    idx = _sequence().repeat(2, 1)
    t = torch.tensor([0, 0])
    pad = torch.zeros_like(idx, dtype=torch.bool)
    pad[1, -5:] = True
    with torch.no_grad():
        h, zc = scm.encode_circuit(idx, t, pad, mask=torch.rand(idx.shape) < 0.3)
        vals, any_, valid, cond = bounds_tensor([{"AV0_dB": 60.0, "GBW": 1e7, "condition": {"vdd": 5.0}}, {}])
        zs = scm.encode_spec(vals, any_, valid, t, cond)
        zs2 = scm.encode_spec(vals, any_, valid, t, cond.flip(0))
        logits = scm.decode(idx, t, zs)
        pv, pa, pm_, pc = bounds_tensor([{"PM": 60.0, "PM_max": 70.0}, {"PM": 60.0}])
        zp = scm.encode_spec(pv, pa, pm_, t, pc)
    assert h.shape == (2, idx.shape[1], 384) and zc.shape == zs.shape == (2, 64)
    assert cond.shape == (2, 3) and not torch.allclose(zs, zs2)  # the condition reaches z_spec
    assert scm.bin_logits(zc, cond).shape == (2, len(METRICS), N_LEVELS)
    assert scm.value(zc, cond).shape == (2, len(METRICS))
    assert logits.shape == (2, idx.shape[1], 397)
    assert pv.shape == (2, len(METRICS) + 1) and not torch.allclose(zp[0], zp[1])  # PM_max reaches z_spec


if __name__ == "__main__":
    test_g_matches_analogtobi()
    test_shapes()
    print("ok")
