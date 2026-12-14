"""Tests for CORE_Testbench (no simulation).  python tests/test_testbench.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402,F401
import CORE_Testbench as tb  # noqa: E402

LOG = """
ucm_dv              =  9.800000e-01
ucm_tr10            =  1.100000e-06
ucm_tr90            =  1.300000e-06
ucm_tf90            =  2.110000e-05
ucm_tf10            =  2.140000e-05
"""


def test_sr_is_worst_edge():
    sr = tb.large_signal_sr(LOG)
    assert abs(sr - 0.8 * 0.98 / 0.3e-6) < 1e-3 * sr  # falling edge (0.3 us) is slower


def test_sr_none_when_output_cannot_swing():
    assert tb.large_signal_sr(LOG.replace("9.800000e-01", "3.000000e-01")) is None
    assert tb.large_signal_sr(LOG.replace("ucm_tf10", "other")) is None


def test_fom_units():
    # 10 MHz, 10 pF, 1 mW -> 100 MHz*pF/mW
    assert abs(tb.fom({"GBW": 1e7, "P_DISS": 1e-3}, 1e-11) - 100.0) < 1e-9
    assert tb.fom({"GBW": 1e7, "P_DISS": 0.0}, 1e-11) is None


def test_condition_sets_devices_and_testbench():
    tb.set_condition({"vdd": 5.0, "cl": 1e-10, "rl": 1e6})
    assert tb.osp.NFET_MODEL == "nfet_06v0" and tb.sz.L_RANGE[0] == 0.6e-6
    cfg = tb.M._sim_config()
    assert (cfg.vdd, cfg.cl, cfg.rl) == (5.0, 1e-10, 1e6)
    tb.set_condition({"vdd": 1.8})
    assert tb.osp.NFET_MODEL == "nfet_03v3" and tb.sz.L_RANGE[0] == 0.28e-6
    assert tb.M._sim_config().cl == 1e-12
    tb.set_condition(None)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
