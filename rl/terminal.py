"""
Terminal evaluation for UCM-Zero: harvest every SPICE simulation with its sizing.

`Harvester` installs opamp_sizing.SIM_LOG and wraps opamp_sizing.osp.simulate_graph (the
code in graph-to-netlist/ is not edited): the wrapper keeps the sizing and bias current
of the call in a thread-local, and SIM_LOG, which opamp_sizing calls in the same thread
right after the simulation, writes one line per simulation:

    {tag, sim, stage, key, sequence, metrics, sizing, ibias, pass}

`terminal(seq)` is AnalogLite's graded terminal reward (MCTS_Inference_Grammar.
terminal_reward: ERC, semantics, differential pair, then staged sizing under the active
spec), cached per topology, returning None once the simulation budget is spent (the
caller then falls back on the value head).
"""
import json
import threading
from pathlib import Path
from typing import Optional

import ucm_paths  # noqa: F401
import MCTS_Inference_Grammar as M

osp = M.opamp_sizing.osp
_tls = threading.local()
_original_simulate = osp.simulate_graph


def _recording_simulate(graph_str, netlist_path, model_include, cfg, *args, **kwargs):
    _tls.sizing = kwargs.get("sizing", args[2] if len(args) > 2 else None)
    _tls.ibias = getattr(cfg, "ibias", None)
    return _original_simulate(graph_str, netlist_path, model_include, cfg, *args, **kwargs)


class Harvester:
    def __init__(self, out_path: Path):
        self.fh = Path(out_path).open("a")
        self.lock = threading.Lock()
        self.tag = None
        self.sims = 0                 # simulations of the current tag
        self.first_pass = None        # simulation index of the first spec-meeting point
        self.pass_keys = set()

    def start(self, tag: str):
        self.tag, self.sims, self.first_pass, self.pass_keys = tag, 0, None, set()
        osp.simulate_graph = _recording_simulate
        M.opamp_sizing.SIM_LOG = self._log

    def stop(self):
        M.opamp_sizing.SIM_LOG = None
        osp.simulate_graph = _original_simulate
        self.fh.flush()

    def close(self):
        self.stop()
        self.fh.close()

    def _log(self, graph_str, stage, default_point, raw, t_sim):
        metrics = M._numeric_metrics(raw or {})
        key = M.sequence_key(graph_str.split("->"))
        ok = bool(metrics) and bool(M.spec_met(metrics))
        sizing, ibias = getattr(_tls, "sizing", None), getattr(_tls, "ibias", None)
        with self.lock:
            self.sims += 1
            if ok:
                self.pass_keys.add(key)
                if self.first_pass is None:
                    self.first_pass = self.sims
            self.fh.write(json.dumps({"tag": self.tag, "sim": self.sims, "stage": stage, "key": key,
                                      "sequence": graph_str, "metrics": metrics, "sizing": sizing,
                                      "ibias": ibias, "pass": ok}) + "\n")


class Terminal:
    """Cached, budgeted terminal reward for one spec (the spec must be set with M.set_spec)."""

    def __init__(self, harvester: Harvester, workdir: Path, budget: int):
        self.h, self.workdir, self.budget = harvester, Path(workdir), budget
        self.cache, self.metrics_cache = {}, {}
        self.sizing, self.screen = M.SIZING_BUDGET, M.SCREEN_BUDGET

    def __call__(self, seq) -> Optional[float]:
        key = M.sequence_key(list(seq))
        if key in self.cache:
            return self.cache[key]
        # the last sizing gets only what is left, so a spec never uses more than its budget;
        # each sizing stage also re-simulates its best point once (the "_final" stages)
        left = self.budget - self.h.sims
        if 0 < self.screen < self.sizing and left - 2 > self.screen:
            M.SIZING_BUDGET, M.SCREEN_BUDGET = min(self.sizing, left - 2), self.screen
        else:
            M.SIZING_BUDGET, M.SCREEN_BUDGET = min(self.sizing, left - 1), 0
        if M.SIZING_BUDGET < 1:
            M.SIZING_BUDGET, M.SCREEN_BUDGET = self.sizing, self.screen
            return None
        try:
            r = M.terminal_reward(list(seq), self.metrics_cache, workdir=self.workdir)
        finally:
            M.SIZING_BUDGET, M.SCREEN_BUDGET = self.sizing, self.screen
        self.cache[key] = r
        return r
