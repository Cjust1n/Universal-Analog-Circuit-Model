"""
Spec tokenizer per circuit type: the "spec cluster" axis of the encoding.

A spec is a set of per-metric levels. Level 0 means ANY (metric not requested);
level k >= 1 means the requirement "value passes EDGES[metric][k-1]". Levels are
ordered by strictness, for both directions:

    direction "min" (higher is better): level k means value >= edge[k-1], edges ascending
    direction "max" (lower is better):  level k means value <= edge[k-1], edges descending

A topology is labelled by its frontier: the metric vectors it reached after sizing
under several objectives. It is consistent with a spec if one frontier point reaches
every requested level. This relation is many-to-many, which is the point: the
earlier conditioned-GPT test (eval/finetune_conditioned.py) labelled each topology
with one sizing point and the model ignored the label.

OFFSET is compared in absolute value, as in MCTS_Inference_Grammar.metric_score.
No torch import: the sizing jobs use this module too.
"""
import math
import random
from typing import Dict, List, Optional, Sequence

# Edges from the quantiles of eval/dataset_pool.jsonl (439 sized op-amps).
# Spec v2 (2026-12-14): GBW replaces UGB; SR is the large-signal slew rate (V/s, 1 V step)
# and FoM = GBW*CL/P_DISS (MHz*pF/mW), both from CORE_Testbench. Edges of GBW, SR and FoM
# are provisional until fitted to the v2 frontier pool.
EDGES: Dict[str, List[float]] = {
    "AV0_dB": [20, 40, 60, 80, 100],
    "GBW": [1e6, 3e6, 1e7, 3e7, 1e8],
    "PM": [45, 55, 65, 75],
    "CMRR": [40, 60, 80, 100],
    "PSRR": [40, 60, 80, 100],
    "P_DISS": [1e-2, 3e-3, 1e-3, 3e-4, 1e-4],
    "OFFSET": [1e-1, 1e-2, 1e-3],
    "SR": [1e5, 1e6, 3e6, 1e7, 3e7],
    "FoM": [10, 30, 100, 300, 1000],
}
# Every op-amp spec asks for 45 <= PM < 90 deg (2026-12-14): PM >= 90 is not accepted as a
# stable design. A spec's PM bound is a lower bound >= PM_MIN; a spec may also ask for an
# upper bound (spec {"PM": {"min": 60, "max": 75}}), kept in bounds as "PM_max" (None =
# only the global PM < PM_MAX).
PM_MIN, PM_MAX = 45.0, 90.0
PM_MAX_KEY = "PM_max"
EXTRA_KEYS = ("condition", PM_MAX_KEY)   # bounds keys that are not metrics


def pm_ok(metrics: Dict) -> bool:
    pm = _value("PM", metrics)
    return pm is not None and PM_MIN <= pm < PM_MAX


DIRECTION: Dict[str, str] = {
    "AV0_dB": "min", "GBW": "min", "PM": "min", "CMRR": "min", "PSRR": "min",
    "P_DISS": "max", "OFFSET": "max", "SR": "min", "FoM": "min",
}

# Metrics that are valid for each type, in a fixed order (the order of spec tokens).
TYPE_METRICS: Dict[str, List[str]] = {
    "CIRCUIT_Opamp": ["AV0_dB", "GBW", "PM", "CMRR", "PSRR", "P_DISS", "OFFSET", "SR", "FoM"],
}

# Operating condition of a spec: not a requirement but the testbench it is judged in
# (supply and load). The frontier of a topology is sized per condition (18 of them).
VDDS = (1.8, 3.3, 5.0)
CLS = (1e-12, 10e-12, 100e-12)
RLS = (0.0, 1e6)                       # 0 = no resistive load
CONDITIONS = [{"vdd": v, "cl": c, "rl": r} for v in VDDS for c in CLS for r in RLS]
DEFAULT_CONDITION = {"vdd": 3.3, "cl": 1e-12, "rl": 0.0}
COND_KEYS = ("vdd", "cl", "rl")


def condition_features(cond: Optional[Dict]) -> List[float]:
    """Condition -> about [0, 1] per key, for E_spec and the heads: VDD linear over 1.8-5 V,
    CL log over 1-100 pF, RL as load strength: 0 for none, (7 - log10 RL) / 4 otherwise
    (1 MOhm -> 0.25, 1 kOhm -> 1)."""
    cond = {**DEFAULT_CONDITION, **(cond or {})}
    vdd = (cond["vdd"] - VDDS[0]) / (VDDS[-1] - VDDS[0])
    cl = (math.log10(cond["cl"]) + 12.0) / 2.0
    rl = 0.0 if cond["rl"] <= 0 else min(1.0, max(0.0, (7.0 - math.log10(cond["rl"])) / 4.0))
    return [vdd, cl, rl]


def condition_key(cond: Optional[Dict]) -> tuple:
    cond = {**DEFAULT_CONDITION, **(cond or {})}
    return tuple(round(float(cond[k]), 15) for k in COND_KEYS)

# One id per metric across all types (for the metric-id embedding of E_spec).
METRIC_IDS: Dict[str, int] = {m: i for i, m in enumerate(EDGES)}
MAX_LEVEL = max(len(e) for e in EDGES.values())


def n_levels(metric: str) -> int:
    """Number of levels including ANY."""
    return len(EDGES[metric]) + 1


def _value(metric: str, metrics: Dict) -> Optional[float]:
    value = metrics.get(metric)
    if not isinstance(value, (int, float)) or value != value or math.isinf(value):
        return None
    return abs(value) if metric == "OFFSET" else float(value)


def achieved_level(metric: str, metrics: Dict) -> int:
    """Strictest level this metric vector satisfies (0 if missing)."""
    value = _value(metric, metrics)
    if value is None:
        return 0
    edges = EDGES[metric]
    if DIRECTION[metric] == "min":
        return sum(value >= e for e in edges)
    return sum(value <= e for e in edges)


def metrics_to_levels(metrics: Dict, circuit_type: str = "CIRCUIT_Opamp") -> Dict[str, int]:
    return {m: achieved_level(m, metrics) for m in TYPE_METRICS[circuit_type]}


def spec_to_levels(spec: Dict, circuit_type: str = "CIRCUIT_Opamp") -> Dict[str, int]:
    """Spec JSON (as in specs/*.json) -> levels. A bound between two edges rounds to the
    stricter level, so anything that meets the levels also meets the spec (except above
    the top edge, where the top level is the closest available)."""
    levels = {}
    for metric in TYPE_METRICS[circuit_type]:
        bound = spec.get(metric)
        if not isinstance(bound, dict):
            levels[metric] = 0
            continue
        key = DIRECTION[metric]
        if key not in bound:
            levels[metric] = 0
            continue
        target = abs(bound[key]) if metric == "OFFSET" else bound[key]
        edges = EDGES[metric]
        if key == "min":
            stricter = [k + 1 for k, e in enumerate(edges) if e >= target]
        else:
            stricter = [k + 1 for k, e in enumerate(edges) if e <= target]
        levels[metric] = stricter[0] if stricter else len(edges)
    return levels


def satisfies(levels: Dict[str, int], metrics: Dict) -> bool:
    return all(achieved_level(m, metrics) >= k for m, k in levels.items() if k > 0)


def consistent(levels: Dict[str, int], frontier: Sequence[Dict]) -> bool:
    return any(satisfies(levels, point) for point in frontier)


def best_levels(frontier: Sequence[Dict], circuit_type: str = "CIRCUIT_Opamp") -> Dict[str, int]:
    """Per metric, the strictest level any frontier point reaches (the label for the
    per-metric bin head)."""
    return {m: max((achieved_level(m, p) for p in frontier), default=0) for m in TYPE_METRICS[circuit_type]}


def sample_hindsight_levels(frontier: Sequence[Dict], rng: random.Random, p_any: float = 0.3,
                            circuit_type: str = "CIRCUIT_Opamp") -> Dict[str, int]:
    """A random spec the topology is consistent with: pick one frontier point, then per
    metric a level between 1 and what the point reached, or ANY with probability p_any.
    Consistent by construction."""
    point = rng.choice(list(frontier))
    levels = {}
    for metric in TYPE_METRICS[circuit_type]:
        top = achieved_level(metric, point)
        levels[metric] = 0 if top == 0 or rng.random() < p_any else rng.randint(1, top)
    return levels


def levels_to_tokens(levels: Dict[str, int]) -> List[str]:
    """Readable form, e.g. ['S_AV0_dB_b3', 'S_GBW_ANY', ...] (logs and plots only)."""
    return [f"S_{m}_ANY" if k == 0 else f"S_{m}_b{k}" for m, k in levels.items()]


# ---- continuous bounds (F1): the model reads bound values, cells only do bookkeeping ----
# A spec as bounds: {metric: raw bound value, or None for ANY}. The direction is DIRECTION.
# normalize() maps a value to about [0, 1] over the range seen in the pool (log10 for the
# metrics that span decades), so E_spec reads one scale for every metric and a cell can be
# split anywhere without new tokens.
NORM: Dict[str, tuple] = {           # (scale, lo, hi) in the scale's own units
    "AV0_dB": ("lin", 0.0, 120.0),
    "GBW": ("log", 4.0, 9.0),
    "PM": ("lin", 0.0, 90.0),
    "CMRR": ("lin", 0.0, 120.0),
    "PSRR": ("lin", 0.0, 120.0),
    "P_DISS": ("log", -6.0, -1.0),
    "OFFSET": ("log", -5.0, 0.0),
    "SR": ("log", 4.0, 9.0),
    "FoM": ("log", 0.0, 4.0),
}


def normalize(metric: str, value: float) -> float:
    scale, lo, hi = NORM[metric]
    if metric == "OFFSET":
        value = abs(value)
    x = math.log10(max(value, 1e-30)) if scale == "log" else value
    return min(1.5, max(-0.5, (x - lo) / (hi - lo)))


def denormalize(metric: str, x: float) -> float:
    scale, lo, hi = NORM[metric]
    v = lo + x * (hi - lo)
    return 10 ** v if scale == "log" else v


def spec_to_bounds(spec: Dict, circuit_type: str = "CIRCUIT_Opamp") -> Dict[str, Optional[float]]:
    """Spec JSON -> bounds {metric: value or None, "condition": {vdd, cl, rl}}."""
    bounds = {"condition": {**DEFAULT_CONDITION, **spec.get("condition", {})}}
    for metric in TYPE_METRICS[circuit_type]:
        bound = spec.get(metric)
        key = DIRECTION[metric]
        value = bound.get(key) if isinstance(bound, dict) else None
        bounds[metric] = None if value is None else (abs(value) if metric == "OFFSET" else float(value))
    if "PM" in TYPE_METRICS[circuit_type]:
        pm = spec.get("PM")
        top = pm.get("max") if isinstance(pm, dict) else None
        bounds[PM_MAX_KEY] = None if top is None or top >= PM_MAX else float(top)
    return bounds


def satisfies_bounds(bounds: Dict[str, Optional[float]], metrics: Dict) -> bool:
    if "PM" in bounds and not pm_ok(metrics):
        return False
    if bounds.get(PM_MAX_KEY) is not None and not (_value("PM", metrics) or math.inf) <= bounds[PM_MAX_KEY]:
        return False
    for metric, b in bounds.items():
        if b is None or metric in EXTRA_KEYS:
            continue
        value = _value(metric, metrics)
        if value is None:
            return False
        if (DIRECTION[metric] == "min" and value < b) or (DIRECTION[metric] == "max" and value > b):
            return False
    return True


def consistent_bounds(bounds: Dict[str, Optional[float]], frontier: Sequence[Dict]) -> bool:
    return any(satisfies_bounds(bounds, p) for p in frontier)


def sample_hindsight_bounds(frontier: Sequence[Dict], rng: random.Random, p_any: float = 0.3,
                            max_slack: float = 0.25, circuit_type: str = "CIRCUIT_Opamp",
                            condition: Optional[Dict] = None) -> Dict[str, Optional[float]]:
    """A random spec the topology meets: pick a frontier point, then per metric ANY with
    probability p_any, else a bound looser than the point by a random part (up to
    max_slack) of the normalized range. Consistent by construction. frontier holds the
    points of one condition, which goes into the bounds. Points inside the PM window are
    preferred, and the PM bound is never below PM_MIN (never ANY)."""
    frontier = list(frontier)
    point = rng.choice([p for p in frontier if pm_ok(p)] or frontier)
    bounds = {"condition": {**DEFAULT_CONDITION, **(condition or {})}}
    for metric in TYPE_METRICS[circuit_type]:
        value = _value(metric, point)
        if value is None or rng.random() < p_any:
            bounds[metric] = None
            continue
        x = normalize(metric, value)
        slack = rng.uniform(0.0, max_slack)
        b = denormalize(metric, x - slack if DIRECTION[metric] == "min" else x + slack)
        # guard against rounding at the clip edges: never stricter than the point itself
        bounds[metric] = min(b, value) if DIRECTION[metric] == "min" else max(b, value)
    if "PM" in TYPE_METRICS[circuit_type]:
        bounds["PM"] = max(PM_MIN, bounds["PM"] or PM_MIN)
        # an upper PM bound with probability 1 - p_any, looser than the point's PM
        pm = _value("PM", point)
        bounds[PM_MAX_KEY] = None
        if pm is not None and pm < PM_MAX and rng.random() >= p_any:
            top = pm + rng.uniform(0.0, max_slack) * (PM_MAX - PM_MIN)
            bounds[PM_MAX_KEY] = top if top < PM_MAX else None
    return bounds


def best_normalized(frontier: Sequence[Dict], circuit_type: str = "CIRCUIT_Opamp") -> Dict[str, Optional[float]]:
    """Per metric, the best normalized value over the frontier in the metric's direction
    (target of the value head); None when never measured."""
    out = {}
    for metric in TYPE_METRICS[circuit_type]:
        xs = [normalize(metric, v) for v in (_value(metric, p) for p in frontier) if v is not None]
        out[metric] = (max(xs) if DIRECTION[metric] == "min" else min(xs)) if xs else None
    return out
