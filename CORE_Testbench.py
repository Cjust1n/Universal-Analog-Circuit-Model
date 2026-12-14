"""
Spec v2 testbench: operating condition (VDD, CL, RL), large-signal slew rate and FoM.

A layer over graph-to-netlist/opamp_spice_pipeline.py (that code is not edited):
`install()` wraps its testbench builder and log parser, and `set_condition()` points the
sizing code (MCTS_Inference_Grammar._sim_config, the device models, the L range) at one
condition. The condition is process-wide: set it once per run or per pool shard, never
from several threads at once.

    condition  {"vdd": V, "cl": F, "rl": ohm}   rl = 0 means no resistive load
               VDD 5 V uses the 6 V-oxide devices (nfet/pfet_06v0, as GF180's nfet_05v0
               wrapper does, L >= 0.6 um); 1.8 V and 3.3 V use nfet/pfet_03v3 (L >= 0.28 um).
    SR         a second unity-follower transient after the existing one, with a 1 V input
               step (VCM +- 0.5 V): 10-90 % slope of the output swing, worst of rising and
               falling edge. None when the output swings less than half the step (it cannot
               follow 1 V) or does not finish within the window. The old 20 mV-step value
               is kept as SR_SS (small-signal, not a slew rate).
    FoM        GBW * CL / P_DISS in MHz*pF/mW.
"""
import math
import re
from typing import Dict, Optional

import ucm_paths  # noqa: F401
import MCTS_Inference_Grammar as M
from CORE_SpecTokens import CONDITIONS, DEFAULT_CONDITION  # noqa: F401

sz = M.opamp_sizing
osp = sz.osp

SR_STEP = 1.0          # V, input step of the slew-rate transient
SR_WIDTH = 20e-6       # s, each half of the pulse (SR >= ~0.05 V/us is measurable)
SR_TSTEP = 5e-9        # s, ngspice max time step = min(tstep, tstop/50)
SR_MIN_SWING = 0.5     # fraction of SR_STEP the output must swing for a valid SR

_ORIG_BUILD = osp.build_testbench_blocks
_ORIG_PARSE = osp.parse_ngspice_log
_ORIG_L_RANGE = sz.L_RANGE
_COND: Dict[str, float] = dict(DEFAULT_CONDITION)


def condition_id(cond: Dict) -> str:
    rl = "none" if not cond["rl"] else f"{cond['rl']:.0e}"
    return f"vdd{cond['vdd']:g}_cl{cond['cl'] * 1e12:g}p_rl{rl}"


def devices_for(vdd: float):
    """(NFET model, PFET model, minimum L) for a supply."""
    if vdd > 3.6:
        return "nfet_06v0", "pfet_06v0", 0.6e-6
    return "nfet_03v3", "pfet_03v3", 0.28e-6


def sim_config() -> "osp.SimConfig":
    return osp.SimConfig(vdd=_COND["vdd"], cl=_COND["cl"], rl=_COND["rl"])


def current_condition() -> Dict[str, float]:
    return dict(_COND)


def set_condition(cond: Optional[Dict]) -> None:
    """Point every simulation of this process at one condition."""
    cond = {**DEFAULT_CONDITION, **(cond or {})}
    _COND.clear()
    _COND.update({k: float(cond[k]) for k in ("vdd", "cl", "rl")})
    nfet, pfet, lmin = devices_for(_COND["vdd"])
    osp.NFET_MODEL, osp.PFET_MODEL = nfet, pfet
    sz.L_RANGE = (lmin, _ORIG_L_RANGE[1], max(_ORIG_L_RANGE[2], lmin))
    M._sim_config = sim_config


def _sr_block(cfg) -> str:
    lo, hi = cfg.vcm - SR_STEP / 2.0, cfg.vcm + SR_STEP / 2.0
    td, w = cfg.step_delay, SR_WIDTH
    t_fall = td + cfg.step_rise + w
    return "\n".join([
        "* UCM: large-signal slew rate (unity follower, 1 V input step)",
        f"alter @vinp[pulse] = [ {lo:.6g} {hi:.6g} {td:.6g} {cfg.step_rise:.6g} {cfg.step_fall:.6g} {w:.6g} {2 * w:.6g} ]",
        f"tran {SR_TSTEP:.6g} {t_fall + w:.6g}",
        f"meas tran UCM_VLO find v(vout) at={td * 0.9:.6g}",
        f"meas tran UCM_VHI find v(vout) at={t_fall - 0.02 * w:.6g}",
        "let UCM_DV = UCM_VHI - UCM_VLO",
        "let UCM_L10 = UCM_VLO + 0.1 * UCM_DV",
        "let UCM_L90 = UCM_VLO + 0.9 * UCM_DV",
        f"meas tran UCM_TR10 when v(vout)=UCM_L10 rise=1 td={td:.6g}",
        f"meas tran UCM_TR90 when v(vout)=UCM_L90 rise=1 td={td:.6g}",
        f"meas tran UCM_TF90 when v(vout)=UCM_L90 fall=1 td={t_fall:.6g}",
        f"meas tran UCM_TF10 when v(vout)=UCM_L10 fall=1 td={t_fall:.6g}",
        "print UCM_DV UCM_TR10 UCM_TR90 UCM_TF90 UCM_TF10",
        "",
    ])


def build_testbench_blocks(circuit_name, ports, cfg, graph=None):
    text = _ORIG_BUILD(circuit_name, ports, cfg, graph)
    cfg = cfg.resolved()
    if not cfg.enable_tran or "\nquit\n" not in text:
        return text
    return text.replace("\nquit\n", "\n" + _sr_block(cfg) + "quit\n", 1)


_NUM = r"([-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)"


def _read(text: str, name: str) -> Optional[float]:
    found = re.findall(rf"^\s*{name}\s*=\s*{_NUM}", text, re.IGNORECASE | re.MULTILINE)
    return float(found[-1]) if found else None


def large_signal_sr(text: str) -> Optional[float]:
    dv = _read(text, "ucm_dv")
    t = {k: _read(text, f"ucm_{k}") for k in ("tr10", "tr90", "tf90", "tf10")}
    if dv is None or dv < SR_MIN_SWING * SR_STEP or any(v is None for v in t.values()):
        return None
    rise, fall = t["tr90"] - t["tr10"], t["tf10"] - t["tf90"]
    if rise <= 0 or fall <= 0:
        return None
    return 0.8 * dv / max(rise, fall)


def fom(metrics: Dict, cl: float) -> Optional[float]:
    gbw, p = metrics.get("GBW"), metrics.get("P_DISS")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (gbw, p)) or p <= 0 or gbw <= 0:
        return None
    return (gbw / 1e6) * (cl / 1e-12) / (p / 1e-3)


def parse_ngspice_log(log_path, *args, **kwargs):
    metrics = _ORIG_PARSE(log_path, *args, **kwargs)
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return metrics
    if "SR" in metrics:
        metrics["SR_SS"] = metrics.pop("SR")
    sr = large_signal_sr(text)
    if sr is not None:
        metrics["SR"] = sr
    f = fom(metrics, _COND["cl"])
    if f is not None:
        metrics["FoM"] = f
    return metrics


def register_metrics() -> None:
    """Make AnalogLite's spec scoring know FoM (enough when no simulation runs)."""
    if "FoM" not in M.SPICE_METRIC_NAMES:
        M.SPICE_METRIC_NAMES = tuple(M.SPICE_METRIC_NAMES) + ("FoM", "SR_SS")
    M.METRIC_SCALES.setdefault("FoM", ("log", 2.0))


def install(cond: Optional[Dict] = None) -> None:
    """Wrap the testbench and parser (idempotent) and set the condition."""
    osp.build_testbench_blocks = build_testbench_blocks
    osp.parse_ngspice_log = parse_ngspice_log
    register_metrics()
    set_condition(cond)


def apply_spec(spec: Dict) -> Dict:
    """Spec v2 JSON dict -> set its condition for the simulations and make it AnalogLite's
    active spec (its load comes from the condition). Returns the spec as set."""
    import CORE_Reward as R
    cond = {**DEFAULT_CONDITION, **(spec.get("condition") or {})}
    set_condition(cond)
    body = {k: v for k, v in spec.items() if k != "condition"}
    body["load"] = {"cl": cond["cl"], "rl": cond["rl"]}
    active = R.prepare_spec(body)
    M.set_spec(active)
    return active
