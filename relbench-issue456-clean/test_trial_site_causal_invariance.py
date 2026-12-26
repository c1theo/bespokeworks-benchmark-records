"""Public OP-16 Causal Purity and Bit-Exact 0.0 Hostile Future-Corruption Invariance Test
for BW-REL-PRISM v4-Clean (rel-trial/site-success, Stanford RelBench Issue #456).
"""
from __future__ import annotations

import ast
import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def test_site_success_v5_zero_partial_cache_and_zero_sibling_task_reads():
    src = (HERE / "solve_trial_site_v5_clean.py").read_text(encoding="utf-8")
    assert "trial_studies_bge" not in src
    assert "bge_probe" not in src
    assert "is_actual_enr" not in src
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load_task":
            arg0 = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else ""
            assert arg0 == "site-success", f"Cross-task load_task({arg0!r}) found!"


def test_site_success_v5_hostile_future_corruption_invariance_zero_drift():
    from relbench import load_dataset
    import solve_trial_site_v5_clean as site_v5

    ds = load_dataset("rel-trial")
    val_ts = pd.Timestamp(ds.val_timestamp)
    test_ts = pd.Timestamp(ds.test_timestamp)
    diff = site_v5.run_hostile_future_corruption_proof_trial(ds, val_ts, test_ts)
    assert diff == 0.0, f"Hostile future-corruption drift={diff}"
