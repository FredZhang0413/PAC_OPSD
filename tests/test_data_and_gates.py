"""Unit tests for 2x2 data generation, verifier decomposition, and pre-registered gates."""

from __future__ import annotations

import copy
from pathlib import Path

from pac_opsd.analysis.gates import first_crossing_interpolate_log_step, spearman_rho
from pac_opsd.config import load_config, load_json
from pac_opsd.data.generator import generate_all_datasets
from pac_opsd.data.prompts import format_gold_response
from pac_opsd.data.verifier import verify_response


def test_2x2_generation_disjointness_and_stratification(tmp_path: Path) -> None:
    """Verify train/eval tuple disjointness, >=40 volatile entities, and R4 stratification."""
    cfg = load_config("configs/pilot_v3.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["project"]["data_dir"] = str(tmp_path / "data")

    files = generate_all_datasets(cfg)
    entities = load_json(files["entities"])
    train = load_json(files["stage1_train"])
    eval_vol = load_json(files["eval_volatile"])
    eval_st = load_json(files["eval_stable"])

    # 1. Volatile entity count >= 40 and probes per entity <= 6
    vol_ents = [e for e in entities if e["cell"] == "narrow_volatile"]
    st_ents = [e for e in entities if e["cell"] == "narrow_stable"]
    assert len(vol_ents) >= 40
    assert len(eval_vol) == len(vol_ents) * cfg["data"]["probes_per_entity"]

    # 2. Strict train/eval query tuple disjointness
    train_keys = {(r["entity"], r["base_units"], r["tier"]) for r in train}
    eval_keys = {(r["entity"], r["base_units"], r["tier"]) for r in (eval_vol + eval_st)}
    assert train_keys.isdisjoint(eval_keys), "Train and eval queries must be strictly disjoint!"

    # 3. Stratified Random-Route (R4) preserves exact narrow W fraction
    r4_w_count = sum(1 for e in entities if e["r4_random_route"] == "W")
    assert r4_w_count == len(st_ents)


def test_decomposed_verifier_isolates_vproc_and_mhat() -> None:
    """Ensure wrong mapping with right arithmetic still scores v_proc=1 and m_hat='old'."""
    query = {"entity": "Zone-Z17", "base_units": 7, "tier": "GOLD"}
    # Model stubbornly outputs old_mult=3 instead of new_mult=9, but executes formula accurately.
    stubborn_resp = format_gold_response("Zone-Z17", 3, 7, "GOLD", "UP")
    out = verify_response(stubborn_resp, query, old_mult=3, new_mult=9, expected_round="UP")
    assert out["v_proc"] == 1
    assert out["m_hat"] == "old"
    assert out["exact_match"] == 0

    correct_resp = format_gold_response("Zone-Z17", 9, 7, "GOLD", "UP")
    out2 = verify_response(correct_resp, query, old_mult=3, new_mult=9, expected_round="UP")
    assert out2["v_proc"] == 1
    assert out2["m_hat"] == "new"
    assert out2["exact_match"] == 1


def test_first_crossing_interpolation_handles_non_monotonicity() -> None:
    """First-crossing log(step) interpolation must stop at the earliest crossing of 0.80."""
    steps = [25, 50, 100, 200, 400]
    r_proc = [0.60, 0.90, 0.75, 0.85, 0.92]  # Crosses 0.80 between 25 and 50 first!
    target = [0.90, 0.70, 0.60, 0.50, 0.40]
    res = first_crossing_interpolate_log_step(steps, r_proc, target, r_star=0.80)
    assert res is not None
    y_star, s_star = res
    # Fraction is (0.80 - 0.60) / (0.90 - 0.60) = 2/3 -> y = 0.90 - (2/3)*0.20 = 0.76667
    assert abs(y_star - (0.90 - 0.20 * (2.0 / 3.0))) < 1e-6
    assert 25.0 < s_star < 50.0
    assert abs(spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-6
