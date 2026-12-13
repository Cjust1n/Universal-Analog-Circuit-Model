"""
Paths and imports shared by every script in Universal_Circuit_Model.

This folder never edits AnalogToBi/ or graph-to-netlist/; it imports them read-only.
Import this module first: it puts both folders on sys.path.
"""
import sys
from pathlib import Path

UCM_ROOT = Path(__file__).resolve().parent
TA_ROOT = UCM_ROOT.parent
ANALOGTOBI = TA_ROOT / "AnalogToBi"
GRAPH_TO_NETLIST = TA_ROOT / "graph-to-netlist"
CHECKPOINT = ANALOGTOBI / "checkpoints" / "AnalogToBi.pth"
DATASET_POOL = ANALOGTOBI / "eval" / "dataset_pool.jsonl"
HELDOUT_SPECS = ANALOGTOBI / "specs" / "heldout"
DATA_DIR = UCM_ROOT / "data"

for p in (UCM_ROOT, ANALOGTOBI, GRAPH_TO_NETLIST):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
