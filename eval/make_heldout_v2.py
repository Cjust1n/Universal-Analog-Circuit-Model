#!/usr/bin/env python3
"""Held-out specs v2 (specs/heldout_v2/H01..H30.json + index.json) from the frontier pool v2.

Same protocol as AnalogToBi/eval/make_heldout_specs.py (EXPLORE style): each target comes
from a Validation op-amp (never trained on; no Validation topology is isomorphic to a
Training one), a bit below what that circuit reaches (rule of group A), now with spec v2:
GBW instead of UGB, large-signal SR, FoM and the condition (VDD, CL, RL). Spec k uses
condition k mod 18, so every condition is tested. The source point is the circuit's
frontier point there with the highest FoM among the usable ones (AV0 > 20 dB, GBW >
100 kHz, 45 <= PM < 90 deg, SR measured, differential pair). Every spec also has an upper
PM bound (source PM + 10 deg, at most 90). No new simulation.

    python eval/make_heldout_v2.py [--n 30]
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ucm_paths  # noqa: E402
import CORE_SpecTokens as st  # noqa: E402
import MCTS_Inference_Grammar as M  # noqa: E402

OUT = ucm_paths.UCM_ROOT / "specs" / "heldout_v2"


def g2(x: float) -> float:
    return float(f"{x:.2g}")


PM_SLACK = 10.0  # upper PM bound = source PM + 10 deg (tests the per-spec PM_max token)


def spec_from(m, n, cond):
    """Group A rule: a bit below the source circuit; PM between 45 and the source's PM +
    PM_SLACK (capped at 90)."""
    return {
        "num_components": {"min": max(5, n - 4), "max": n + 4},
        "condition": cond,
        "AV0_dB": {"min": math.floor(m["AV0_dB"] * 0.95)},
        "GBW": {"min": g2(m["GBW"] * 0.8)},
        "PM": {"min": st.PM_MIN, "max": min(st.PM_MAX, math.ceil(m["PM"] + PM_SLACK))},
        "CMRR": {"min": math.floor(max(40, m["CMRR"] - 5))},
        "PSRR": {"min": math.floor(m["PSRR"] - 5)},
        "OFFSET": {"max": g2(max(2e-3, 1.5 * abs(m["OFFSET"])))},
        "P_DISS": {"max": g2(1.5 * m["P_DISS"])},
        "SR": {"min": g2(m["SR"] * 0.8)},
        "FoM": {"min": g2(m["FoM"] * 0.8)},
    }


def usable(m) -> bool:
    need = ("AV0_dB", "GBW", "PM", "CMRR", "PSRR", "OFFSET", "P_DISS", "SR", "FoM")
    return (all(isinstance(m.get(k), (int, float)) for k in need) and m["AV0_dB"] > 20 and m["GBW"] > 1e5
            and st.pm_ok(m))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    recs = {}
    for f in sorted((ucm_paths.DATA_DIR / "frontier_v2").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["split"] == "Validation":
                    recs.setdefault(st.condition_key(r["condition"]), []).append(r)
    rng = random.Random(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    index, used = [], set()
    for k in range(args.n):
        cond = st.CONDITIONS[k % len(st.CONDITIONS)]
        cands = []
        for r in recs.get(st.condition_key(cond), []):
            if r["circuit_id"] in used or not M.has_differential_pair(r["sequence"].split("->")):
                continue
            pts = [p["metrics"] for p in r["points"] if p.get("metrics") and usable(p["metrics"])]
            if pts:
                cands.append((r, max(pts, key=lambda m: m["FoM"])))
        if not cands:
            print(f"H{k + 1:02d}: tidak ada op-amp validasi yang layak di {cond}")
            continue
        r, m = rng.choice(cands)
        used.add(r["circuit_id"])
        name = f"H{len(index) + 1:02d}"
        spec = spec_from(m, r["num_components"], cond)
        (OUT / f"{name}.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        index.append({"spec": name, "source_circuit": r["circuit_id"], "topology_key": r["topology_key"],
                      "num_components": r["num_components"], "condition": cond, "source_metrics": m})
        print(f"{name} dari op-amp {r['circuit_id']} @ VDD {cond['vdd']} V, CL {cond['cl'] * 1e12:g} pF, "
              f"RL {cond['rl'] or 'none'}: AV0 {m['AV0_dB']:.1f} dB, GBW {m['GBW'] / 1e6:.2f} MHz, "
              f"SR {m['SR'] / 1e6:.2f} V/us, FoM {m['FoM']:.0f}")
    (OUT / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"{len(index)} spec held-out ditulis ke {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
