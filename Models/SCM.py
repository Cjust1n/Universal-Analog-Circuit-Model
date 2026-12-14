"""
SpecCircuitModel (SCM): spec-aware circuit generator, UBM pattern + CktGen latent space.

Two axes of the encoding:
  (2) circuit type: a type embedding added to every token (UBM's device embedding);
  (1) spec-circuit cluster: E_spec (spec levels -> z_spec) and E_ckt (sequence -> z_ckt)
      live in one latent space, aligned in training by InfoNCE with a filter mask (CktGen).

    E_spec : [type] + one token per metric (metric id + Fourier MLP of the normalized bound,
             or an ANY embedding) + one token per condition key (VDD, CL, RL; spec v2)
             -> 2 blocks -> z. Bounds are continuous, so the spec cells of the archive
             (CORE_Archive) can split without new tokens.
    E_ckt  : bidirectional blocks over the bipartite sequence, masked-token head (UBM) -> mean-pool -> z
    G      : causal GPT (AnalogToBi layout); z -> n_prefix soft-prompt tokens in front
    bin    : per-metric level head on (z_ckt, condition) (CktGen classifier guidance); what
             a topology reaches depends on supply and load, z_ckt itself does not
    value  : per-metric best normalized value reachable after sizing, from (z_ckt, condition)
    v_tok  : AlphaGo Zero value v(s, spec) in [0, 1] on G's hidden state of a partial
             sequence: the reward the finished topology is expected to get (UCM-Zero)

from_analogtobi() copies AnalogToBi.pth into G (all blocks) and E_ckt (first blocks).
With no prefix and the type gate at its initial 0, G reproduces AnalogToBi's logits.
Attention uses F.scaled_dot_product_attention; it runs on the GTX 1050 Ti (sm_61).
"""
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402,F401
import CORE_SpecTokens as st  # noqa: E402
from CORE_Vocab import circuit_type_tokens, stoi, vocab_size  # noqa: E402  (AnalogToBi)

METRICS: List[str] = list(st.EDGES)          # global metric order (ids for E_spec)
SPEC_KEYS: List[str] = METRICS + [st.PM_MAX_KEY]  # E_spec tokens: metrics + PM upper bound
N_LEVELS = st.MAX_LEVEL + 1                    # levels incl. ANY, padded to the largest metric
N_FOURIER = 6                                  # sin/cos frequencies of a normalized bound
N_COND = len(st.COND_KEYS)                     # condition features (VDD, CL, RL)
TYPE_INDEX: Dict[str, int] = {t: i for i, t in enumerate(circuit_type_tokens)}


class Block(nn.Module):
    def __init__(self, d: int, n_head: int, dropout: float):
        super().__init__()
        self.n_head = n_head
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d)
        self.ffwd = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)
        self.p_attn = dropout

    def forward(self, x: torch.Tensor, causal: bool, key_pad: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_head, C // self.n_head).permute(2, 0, 3, 1, 4)
        mask = None
        if key_pad is not None:  # True = padding (not attended)
            mask = ~key_pad[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None,
                                           dropout_p=self.p_attn if self.training else 0.0)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, T, C)))
        return x + self.ffwd(self.ln2(x))

    def step(self, x: torch.Tensor, past=None):
        """Causal forward of new positions x given cached (k, v) of the earlier ones.
        Returns (x, (k, v) of all positions). Inference only."""
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_head, C // self.n_head).permute(2, 0, 3, 1, 4)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        P = k.shape[2] - T
        mask = None
        if T > 1:  # new position i sees every cached position and new positions <= i
            mask = torch.ones(T, P + T, dtype=torch.bool, device=x.device).tril(P)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.ffwd(self.ln2(x)), (k, v)


class SCM(nn.Module):
    def __init__(self, n_embd=384, n_head=6, n_layer_g=6, n_layer_enc=4, block_size=1024, d_z=64,
                 n_prefix=2, spec_d=128, spec_layers=2, dropout=0.1):
        super().__init__()
        self.n_prefix, self.block_size, self.d_z = n_prefix, block_size, d_z
        # shared token side (UBM: one tokenizer for the circuit modality)
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.type_emb = nn.Embedding(len(circuit_type_tokens), n_embd)
        self.type_gate_g = nn.Parameter(torch.zeros(()))  # 0 at init: G == AnalogToBi
        # E_ckt
        self.enc = nn.ModuleList(Block(n_embd, n_head, dropout) for _ in range(n_layer_enc))
        self.enc_ln = nn.LayerNorm(n_embd)
        self.mask_emb = nn.Parameter(torch.zeros(n_embd))
        self.mask_head = nn.Linear(n_embd, vocab_size)
        self.ckt_to_z = nn.Linear(n_embd, d_z)
        # E_spec
        self.metric_emb = nn.Embedding(len(SPEC_KEYS), spec_d)
        self.any_emb = nn.Parameter(torch.zeros(spec_d))
        self.value_mlp = nn.Sequential(nn.Linear(2 * N_FOURIER + 1, spec_d), nn.GELU(), nn.Linear(spec_d, spec_d))
        self.cond_emb = nn.Embedding(N_COND, spec_d)
        self.cond_mlp = nn.Sequential(nn.Linear(2 * N_FOURIER + 1, spec_d), nn.GELU(), nn.Linear(spec_d, spec_d))
        self.spec_type = nn.Linear(n_embd, spec_d)
        self.spec_cls = nn.Parameter(torch.zeros(spec_d))
        self.spec_blocks = nn.ModuleList(Block(spec_d, 4, dropout) for _ in range(spec_layers))
        self.spec_ln = nn.LayerNorm(spec_d)
        self.spec_to_z = nn.Linear(spec_d, d_z)
        # per-metric level head on z_ckt
        self.bin_head = nn.Linear(d_z + N_COND, len(METRICS) * N_LEVELS)
        self.value_head = nn.Sequential(nn.Linear(d_z + N_COND, 128), nn.GELU(), nn.Linear(128, len(METRICS)))
        # G
        self.z_to_prefix = nn.Linear(d_z, n_prefix * n_embd)
        self.gen = nn.ModuleList(Block(n_embd, n_head, dropout) for _ in range(n_layer_g))
        self.gen_ln = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.value_tok_head = nn.Sequential(nn.Linear(n_embd, 128), nn.GELU(), nn.Linear(128, 1))
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, 0.0, 0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    # ---- inputs -------------------------------------------------------------------------
    def _embed(self, idx: torch.Tensor, type_ids: torch.Tensor, type_scale) -> torch.Tensor:
        T = idx.shape[1]
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        return x + type_scale * self.type_emb(type_ids)[:, None, :]

    # ---- E_ckt ----------------------------------------------------------------------------
    def encode_circuit(self, idx, type_ids, pad, mask=None):
        """idx (B,T) token ids, pad (B,T) True on padding, mask (B,T) True on tokens to hide
        (masked modeling). Returns (hidden (B,T,C), z_ckt (B,d_z))."""
        x = self._embed(idx, type_ids, 1.0)
        if mask is not None:
            x = torch.where(mask[..., None], self.mask_emb + self.pos_emb(torch.arange(idx.shape[1], device=idx.device)), x)
        for block in self.enc:
            x = block(x, causal=False, key_pad=pad)
        h = self.enc_ln(x)
        keep = (~pad).float()[..., None]
        pooled = (h * keep).sum(1) / keep.sum(1).clamp_min(1.0)
        return h, self.ckt_to_z(pooled)

    # ---- E_spec ---------------------------------------------------------------------------
    @staticmethod
    def _fourier(x):
        k = (2.0 ** torch.arange(N_FOURIER, device=x.device)) * math.pi
        ang = x[..., None] * k
        return torch.cat([x[..., None], torch.sin(ang), torch.cos(ang)], -1)

    def encode_spec(self, values, is_any, valid, type_ids, cond):
        """values (B,M) normalized bounds in SPEC_KEYS order (CORE_SpecTokens.normalize),
        is_any (B,M) True where the metric is not requested, valid (B,M) True for metrics
        that belong to the type, cond (B,N_COND) condition features
        (CORE_SpecTokens.condition_features). Returns z_spec (B,d_z)."""
        B, M = values.shape
        metric_ids = torch.arange(M, device=values.device).expand(B, M)
        val = torch.where(is_any[..., None], self.any_emb.expand(B, M, -1), self.value_mlp(self._fourier(values)))
        tok = self.metric_emb(metric_ids) + val
        cond_ids = torch.arange(N_COND, device=values.device).expand(B, N_COND)
        ctok = self.cond_emb(cond_ids) + self.cond_mlp(self._fourier(cond))
        head = torch.stack([self.spec_cls.expand(B, -1), self.spec_type(self.type_emb(type_ids))], 1)
        x = torch.cat([head, tok, ctok], 1)
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=values.device), ~valid,
                         torch.zeros(B, N_COND, dtype=torch.bool, device=values.device)], 1)
        for block in self.spec_blocks:
            x = block(x, causal=False, key_pad=pad)
        return self.spec_to_z(self.spec_ln(x[:, 0]))

    def bin_logits(self, z, cond):
        return self.bin_head(torch.cat([z, cond], -1)).view(-1, len(METRICS), N_LEVELS)

    def value(self, z, cond):
        """Predicted best normalized value per metric (B,M) under condition cond (B,N_COND)."""
        return self.value_head(torch.cat([z, cond], -1))

    # ---- G --------------------------------------------------------------------------------
    def decode(self, idx, type_ids, z=None, return_value=False):
        """Causal logits (B,T,V) for idx, conditioned on z through soft-prompt tokens.
        return_value: also v (B,T), the value of the state ending at each position."""
        x = self._embed(idx, type_ids, self.type_gate_g)
        if z is not None:
            prefix = self.z_to_prefix(z).view(z.shape[0], self.n_prefix, -1)
            x = torch.cat([prefix, x], 1)
        for block in self.gen:
            x = block(x, causal=True)
        x = self.gen_ln(x)
        if z is not None:
            x = x[:, self.n_prefix:]
        if return_value:
            return self.lm_head(x), torch.sigmoid(self.value_tok_head(x)).squeeze(-1)
        return self.lm_head(x)

    @torch.no_grad()
    def decode_step(self, idx_new, type_ids, pos0: int, past=None, z=None):
        """Incremental decode with a KV cache (inference, MCTS). idx_new (B,Tn) are the
        tokens at positions pos0.. of the sequence; past is None on the first call, which
        then also takes z (the soft prompt goes in front). Returns (logits (B,Tn,V),
        v (B,Tn), cache) and matches decode(..., return_value=True) at those positions."""
        T = idx_new.shape[1]
        x = self.tok_emb(idx_new) + self.pos_emb(torch.arange(pos0, pos0 + T, device=idx_new.device))
        x = x + self.type_gate_g * self.type_emb(type_ids)[:, None, :]
        n_pre = 0
        if past is None and z is not None:
            x = torch.cat([self.z_to_prefix(z).view(z.shape[0], self.n_prefix, -1), x], 1)
            n_pre = self.n_prefix
        cache = []
        for i, block in enumerate(self.gen):
            x, kv = block.step(x, None if past is None else past[i])
            cache.append(kv)
        x = self.gen_ln(x)[:, n_pre:]
        return self.lm_head(x), torch.sigmoid(self.value_tok_head(x)).squeeze(-1), cache

    # ---- init from AnalogToBi --------------------------------------------------------------
    @classmethod
    def from_analogtobi(cls, path=ucm_paths.CHECKPOINT, **kwargs) -> "SCM":
        state = torch.load(path, map_location="cpu", weights_only=False)
        block_size, n_embd = state["position_embedding_table.weight"].shape
        n_layer = len({k.split(".")[1] for k in state if k.startswith("blocks.")})
        n_head = len({k.split(".")[4] for k in state if k.startswith("blocks.0.sa.heads.")})
        model = cls(n_embd=n_embd, n_head=n_head, n_layer_g=n_layer, block_size=block_size, **kwargs)
        with torch.no_grad():
            model.tok_emb.weight.copy_(state["token_embedding_table.weight"])
            model.pos_emb.weight.copy_(state["position_embedding_table.weight"])
            for i, t in enumerate(circuit_type_tokens):
                model.type_emb.weight[i] = state["token_embedding_table.weight"][stoi[t]]
            model.gen_ln.weight.copy_(state["ln_f.weight"]); model.gen_ln.bias.copy_(state["ln_f.bias"])
            model.lm_head.weight.copy_(state["lm_head.weight"]); model.lm_head.bias.copy_(state["lm_head.bias"])
            targets = [(model.gen[i], i) for i in range(n_layer)] + [(model.enc[i], i) for i in range(len(model.enc))]
            for block, i in targets:
                p = f"blocks.{i}."
                qkv = [torch.cat([state[f"{p}sa.heads.{h}.{w}.weight"] for h in range(n_head)], 0)
                       for w in ("query", "key", "value")]
                block.qkv.weight.copy_(torch.cat(qkv, 0))
                block.proj.weight.copy_(state[f"{p}sa.proj.weight"]); block.proj.bias.copy_(state[f"{p}sa.proj.bias"])
                for a, b in (("ln1", "ln1"), ("ln2", "ln2")):
                    getattr(block, a).weight.copy_(state[f"{p}{b}.weight"]); getattr(block, a).bias.copy_(state[f"{p}{b}.bias"])
                block.ffwd[0].weight.copy_(state[f"{p}ffwd.net.0.weight"]); block.ffwd[0].bias.copy_(state[f"{p}ffwd.net.0.bias"])
                block.ffwd[2].weight.copy_(state[f"{p}ffwd.net.2.weight"]); block.ffwd[2].bias.copy_(state[f"{p}ffwd.net.2.bias"])
        return model


class ConditionedLM(nn.Module):
    """Adapter with AnalogToBi's GPT interface (forward(idx) -> (logits, None)) for a fixed
    spec, so AnalogToBi/CORE_Grammar's grammar-masked decoding runs unchanged."""

    def __init__(self, scm: SCM, z: Optional[torch.Tensor]):
        super().__init__()
        self.scm, self.z = scm, z
        self.block_size = scm.block_size - scm.n_prefix

    def forward(self, idx, targets=None):
        type_ids = torch.tensor([TYPE_INDEX.get(_type_of(int(i)), 0) for i in idx[:, 0]], device=idx.device)
        z = None if self.z is None else self.z.expand(idx.shape[0], -1)
        return self.scm.decode(idx, type_ids, z), None


_ITOS_TYPE = {stoi[t]: t for t in circuit_type_tokens}


def _type_of(token_id: int) -> str:
    return _ITOS_TYPE.get(token_id, "CIRCUIT_Opamp")


def bounds_tensor(bounds_list: List[Dict[str, Optional[float]]], circuit_type: str = "CIRCUIT_Opamp", device="cpu"):
    """[{metric: raw bound or None, "PM_max": ..., "condition": {...}}] -> (values (B,M) normalized in SPEC_KEYS order,
    is_any (B,M), valid (B,M), cond (B,N_COND)); a missing condition is the default one."""
    allowed = set(st.TYPE_METRICS[circuit_type])
    if "PM" in allowed:
        allowed.add(st.PM_MAX_KEY)
    scale = {k: "PM" if k == st.PM_MAX_KEY else k for k in SPEC_KEYS}  # PM_max on PM's scale
    values = torch.tensor([[st.normalize(scale[m], b[m]) if b.get(m) is not None else 0.0 for m in SPEC_KEYS]
                           for b in bounds_list], dtype=torch.float, device=device)
    is_any = torch.tensor([[b.get(m) is None for m in SPEC_KEYS] for b in bounds_list], dtype=torch.bool, device=device)
    valid = torch.tensor([[m in allowed for m in SPEC_KEYS]] * len(bounds_list), dtype=torch.bool, device=device)
    return values, is_any, valid, cond_tensor([b.get("condition") for b in bounds_list], device)


def cond_tensor(conds: List[Optional[Dict]], device="cpu"):
    return torch.tensor([st.condition_features(c) for c in conds], dtype=torch.float, device=device)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    print(f"{count_parameters(SCM.from_analogtobi()) / 1e6:.1f}M parameter")
