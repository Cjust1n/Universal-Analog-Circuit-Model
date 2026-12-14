"""
Reward r(T, s) of a topology T for a spec s, from T's sized points (no new simulation).

    0     T fails ERC / semantics (no points; decided by the caller)
    0.05  no point works (op-amp: AV0 <= 0 dB)
    0.3 + 0.6 * S + 0.1 * pass    best working point, where S = AnalogLite's
          MCTS_Inference_Grammar._spice_score and pass = spec_met, both under spec s
          (AnalogLite's final-score formula without its small area bonus)

Because every sized point of T is kept (CORE_Archive), r can be recomputed for any spec:
one sizing run labels T for every cell it reaches (hindsight value targets).
"""
from typing import Dict, Iterable, Optional

import ucm_paths  # noqa: F401
import CORE_SpecTokens as st
import MCTS_Inference_Grammar as M
import CORE_Testbench as tb

tb.register_metrics()  # FoM in AnalogLite's spec scoring

R_INVALID, R_NOT_WORKING = 0.0, 0.05


def prepare_spec(spec: Dict) -> Dict:
    """What MCTS_Inference_Grammar.load_spec does to a parsed spec, without a file. A spec
    v2 "condition" becomes AnalogLite's "load" (VDD is set by CORE_Testbench)."""
    spec = {k: (dict(v) if isinstance(v, dict) else v) for k, v in spec.items()}
    cond = spec.pop("condition", None)
    if cond:
        spec["load"] = {"cl": float(cond.get("cl", M.DEFAULT_LOAD["cl"])), "rl": float(cond.get("rl", 0.0))}
    if "objectives" in spec:
        spec.update(spec.pop("objectives"))
        spec["priority_mode"] = True
    spec.setdefault("num_components", M.TYPE_RULES[M.spec_circuit_type(spec)]["num_components"])
    spec["load"] = {**M.DEFAULT_LOAD, **spec.get("load", {})}
    return spec


def bounds_to_spec(bounds: Dict[str, Optional[float]]) -> Dict:
    spec = {m: {st.DIRECTION[m]: b} for m, b in bounds.items() if b is not None and m != "condition"}
    if bounds.get("condition"):
        spec["condition"] = dict(bounds["condition"])
    return spec


def point_reward(metrics: Dict) -> float:
    """Reward of one point under the spec currently set with M.set_spec."""
    if not metrics or not M.is_working(metrics):
        return R_NOT_WORKING
    return 0.3 + 0.6 * M._spice_score(metrics) + 0.1 * float(M.spec_met(metrics))


def reward(points: Iterable[Dict], spec: Dict) -> float:
    """max over T's points, under spec (a spec JSON dict). Restores the active spec."""
    previous = M.ACTIVE_SPEC
    M.set_spec(prepare_spec(spec))
    try:
        return max((point_reward(p) for p in points), default=R_NOT_WORKING)
    finally:
        M.set_spec(previous)
