"""
AlphaGo Zero MCTS over bipartite circuit sequences, with the SCM as f(s, spec) = (p, v).

Follows AnalogToBi/AlphaGoZero-Style/SelfPlay.py:AlphaZeroMCTS (PUCT, Dirichlet noise at
the root, value backed up from the leaf, pi from root visit counts), with:
  - f = SCM.decode(s | z_spec, type, return_value=True): one forward gives p and v; the
    moves already played are kept in a KV cache (SCM.decode_step), so a search forward
    only runs the few tokens below the root
  - legal moves = AnalogLite's 6-state grammar (MCTS_Inference_Grammar.allowed_tokens);
    in closing mode (device budget reached or 60 % of max_len) only the moves that leave
    least unfinished work (AnalogLite's closing rule), so episodes terminate
  - p-filtering (EXPLORE): a move with prior >= p_filter, or the only legal move, is
    committed without search and gives no training example
  - leaf value: the real terminal reward when the leaf is a finished topology (sizing,
    rl/terminal.py), else v; once the sizing budget is spent, v for unseen topologies

    mcts = AZMCTS(model, z, type_id, terminal, device)
    seq, examples = mcts.play(rng)     # examples: [(prefix, {token: pi})]
"""
import math
import random
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

import ucm_paths  # noqa: F401
import MCTS_Inference_Grammar as M

TRUNCATE = M.TRUNCATE


class Node:
    __slots__ = ("seq", "prior", "children", "n", "w", "terminal_value")

    def __init__(self, seq: Tuple[str, ...], prior: float = 1.0):
        self.seq, self.prior = seq, prior
        self.children: Dict[str, "Node"] = {}
        self.n, self.w = 0, 0.0
        self.terminal_value: Optional[float] = None

    def q(self) -> float:
        return self.w / self.n if self.n else 0.0


class AZMCTS:
    def __init__(self, model, z, type_id: int, terminal: Callable, device: str,
                 circuit_type: str = "CIRCUIT_Opamp", n_sim: int = 48, c_puct: float = 1.5,
                 p_filter: float = 0.99, dirichlet_alpha: float = 0.3, dirichlet_eps: float = 0.25,
                 max_len: int = 512, temp_moves: int = 20, stall: int = 128):
        self.model, self.z, self.device = model, z, device
        self.type_ids = torch.tensor([type_id], device=device)
        self.terminal, self.ct = terminal, circuit_type
        self.n_sim, self.c_puct, self.p_filter = n_sim, c_puct, p_filter
        self.alpha, self.eps = dirichlet_alpha, dirichlet_eps
        self.max_len, self.temp_moves = max_len, temp_moves
        self._f_cache: Dict[Tuple[str, ...], Tuple[torch.Tensor, float]] = {}  # seq -> (logits, v)
        self.forwards = 0
        self.stall = stall                  # closing mode: give up after this many moves without progress
        self.base: Tuple[str, ...] = ()     # moves played so far, cached in base_kv
        self.base_kv = None
        self.base_out = None                # (logits, v) at the last played move

    # ---- game rules ---------------------------------------------------------------------------
    def legal(self, seq: Tuple[str, ...], lookahead: bool = True) -> List[str]:
        """Grammar moves. Inside the tree lookahead is off (it costs ~10x): an edge with no
        continuation then shows up as a dead-end child, which _simulate prunes."""
        if seq and seq[-1] == TRUNCATE or len(seq) >= self.max_len:
            return []
        opts = M.allowed_tokens(list(seq), self.ct, self.max_len, _lookahead=lookahead)
        if self._closing(seq) and opts:
            if TRUNCATE in opts:
                return [TRUNCATE]
            work = {t: (M._remaining_work([*seq, t]), t != "VSS") for t in opts}
            least = min(work.values())
            opts = [t for t in opts if work[t] == least]
        return opts

    def _closing(self, seq: Tuple[str, ...]) -> bool:
        return self.ct in M.TYPE_RULES and (
            len({t for t in seq if M.is_device(t)}) >= M.device_budget()[1] or len(seq) >= 0.6 * self.max_len)

    # ---- network ------------------------------------------------------------------------------
    def _ids(self, toks) -> torch.Tensor:
        return torch.tensor([[M.STOI[t] for t in toks]], device=self.device)

    def advance(self, seq: Tuple[str, ...]) -> None:
        """Extend the KV cache of played moves to seq (which extends the cached prefix)."""
        n = len(self.base)
        if seq[:n] != self.base:
            self.base, self.base_kv, n = (), None, 0
        if len(seq) == n:
            return
        logits, v, self.base_kv = self.model.decode_step(self._ids(seq[n:]), self.type_ids, n, self.base_kv,
                                                         self.z if n == 0 else None)
        self.forwards += 1
        self.base, self.base_out = tuple(seq), (logits[0, -1], v[0, -1])

    @torch.no_grad()
    def f(self, seq: Tuple[str, ...], legal: List[str]) -> Tuple[Dict[str, float], float]:
        hit = self._f_cache.get(seq)
        if hit is None:
            hit = self._forward(seq)
            if len(self._f_cache) > 20_000:
                self._f_cache.clear()
            self._f_cache[seq] = hit
        last, v = hit
        p = torch.softmax(last[[M.STOI[t] for t in legal]], -1).tolist()
        return dict(zip(legal, p)), v

    def _forward(self, seq: Tuple[str, ...]) -> Tuple[torch.Tensor, float]:
        n = len(self.base)
        if n and seq[:n] == self.base:
            if len(seq) == n:
                last, v = self.base_out
            else:
                logits, vv, _ = self.model.decode_step(self._ids(seq[n:]), self.type_ids, n, self.base_kv)
                last, v = logits[0, -1], vv[0, -1]
                self.forwards += 1
        else:
            logits, vv, _ = self.model.decode_step(self._ids(seq), self.type_ids, 0, None, self.z)
            last, v = logits[0, -1], vv[0, -1]
            self.forwards += 1
        return last.float().cpu(), float(v)

    # ---- search -------------------------------------------------------------------------------
    def _leaf_value(self, node: Node) -> Optional[float]:
        """Value of a leaf, expanding it; None for a dead end (no legal move, no TRUNCATE)."""
        if node.terminal_value is not None:
            return node.terminal_value
        legal = self.legal(node.seq, lookahead=False)
        if not legal and node.seq[-1] != TRUNCATE and len(node.seq) < self.max_len:
            return None
        if not legal:
            if node.seq[-1] == TRUNCATE:
                r = self.terminal(node.seq)
                if r is None:                   # budget spent: value of the parent state
                    return self.f(node.seq[:-1], [TRUNCATE])[1]
                node.terminal_value = r
            else:
                node.terminal_value = 0.0       # too long: not a circuit
            return node.terminal_value
        priors, v = self.f(node.seq, legal)
        node.children = {a: Node((*node.seq, a), p) for a, p in priors.items()}
        return v

    def _simulate(self, root: Node) -> None:
        while True:
            path, node = [root], root
            while node.children:
                sq = math.sqrt(node.n + 1)
                node = max(node.children.values(), key=lambda c: c.q() + self.c_puct * c.prior * sq / (1 + c.n))
                path.append(node)
            value = self._leaf_value(node)
            if value is not None or len(path) == 1:
                break
            # dead end: drop it from its parent (as lookahead would have) and select again
            parent = path[-2]
            del parent.children[node.seq[-1]]
            total = sum(c.prior for c in parent.children.values())
            for c in parent.children.values():
                c.prior /= total or 1.0
        value = value or 0.0
        for x in path:
            x.n += 1
            x.w += value

    def _add_noise(self, root: Node, rng: random.Random) -> None:
        if self.eps <= 0 or len(root.children) < 2:
            return
        noise = np.random.default_rng(rng.randrange(2 ** 32)).dirichlet([self.alpha] * len(root.children))
        for c, e in zip(root.children.values(), noise):
            c.prior = (1 - self.eps) * c.prior + self.eps * float(e)

    def search(self, root: Node, rng: random.Random) -> Dict[str, float]:
        """Run n_sim simulations from root; return visit counts per move."""
        if not root.children:
            self._leaf_value(root)
        self._add_noise(root, rng)
        for _ in range(self.n_sim):
            self._simulate(root)
        return {a: c.n for a, c in root.children.items()}

    def play(self, rng: random.Random, temperature: float = 1.0, late_temperature: float = 0.1):
        """One self-play episode. Returns (finished sequence, [(prefix, pi)])."""
        seq: Tuple[str, ...] = (self.ct,)
        examples, root, decisions = [], None, 0
        best_work, since = None, 0
        while True:
            self.advance(seq)
            legal = self.legal(seq)
            if not legal:
                break
            if self._closing(seq):
                # the grammar can reach states that never close (e.g. a new internal net
                # when every device pin is already used): stop once work stops going down
                work = M._remaining_work(seq)
                if best_work is None or work < best_work:
                    best_work, since = work, len(seq)
                elif len(seq) - since >= self.stall:
                    break
            if len(legal) == 1:
                move = legal[0]
            else:
                priors, _ = self.f(seq, legal)
                priors = {a: priors.get(a, 0.0) for a in legal}  # cache may hold a wider move set
                best = max(priors, key=priors.get)
                if priors[best] >= self.p_filter:
                    move = best
                else:
                    if root is None or root.seq != seq:
                        root = Node(seq)
                    visits = {a: n for a, n in self.search(root, rng).items() if a in legal}
                    total = sum(visits.values())
                    pi = {a: n / total for a, n in visits.items() if n}
                    examples.append((list(seq), pi))
                    t = temperature if decisions < self.temp_moves else late_temperature
                    moves = list(visits)
                    weights = [visits[a] ** (1.0 / t) for a in moves]
                    move = rng.choices(moves, weights=weights, k=1)[0]
                    decisions += 1
            root = root.children.get(move) if root is not None and root.seq == seq else None
            seq = (*seq, move)
        return list(seq), examples
