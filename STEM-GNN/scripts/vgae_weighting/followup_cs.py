"""followup.py and jaccard_arms.py on Citeseer (protocol.md, Amendment 5; pre-registered).

followup.py, followup_extra.py and jaccard_arms.py are left unchanged: their hashes key finished and running
cells. This wrapper registers Citeseer (built by prep_tags.py), folds its own source into the code hash used by
Citeseer cells, and points jaccard_arms' parent check at that hash. Same recipes, seeds, arms and attack suite.

Usage (from repo root):
  python STEM-GNN/scripts/vgae_weighting/followup_cs.py --part A --split 0 --seed 0        # followup arms
  python STEM-GNN/scripts/vgae_weighting/followup_cs.py --part R --level_idx 4 --graph 3
  python STEM-GNN/scripts/vgae_weighting/followup_cs.py --jaccard --part A --split 0 --seed 0  # SAGE-SJ, RUNG-SJ
"""
import hashlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("vgae_jaccard_arms", os.path.join(HERE, "jaccard_arms.py"))
ja = importlib.util.module_from_spec(_spec)
sys.modules["vgae_jaccard_arms"] = ja
_spec.loader.exec_module(ja)  # imports followup_extra -> followup (sys.modules "vgae_followup")
fu, fe = ja.fu, ja.fe

CITESEER = os.path.join(os.path.dirname(fu.fx.CORA), "..", "citeseer", "citeseer.pt")
fu.DATA["citeseer"] = CITESEER
fu.A_CELLS["citeseer"] = (3, 5)  # like Cora: splits 0-2 (0 = public), seeds 0-4


def code_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256((fe.code_hash() + hashlib.sha256(f.read()).hexdigest()).encode()).hexdigest()


fu.code_hash = code_hash
_parent_hash = ja.parent_hash
ja.parent_hash = lambda ds: code_hash() if ds == "citeseer" else _parent_hash(ds)

if __name__ == "__main__":
    jaccard = "--jaccard" in sys.argv
    sys.argv = [a for a in sys.argv if a != "--jaccard"] + ["--dataset", "citeseer"]
    (ja.main if jaccard else fu.main)()
