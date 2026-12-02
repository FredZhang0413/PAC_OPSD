"""
Deterministic 2x2 testbed and disjoint probe generator (Runbook v3).

Guarantees:
1. 2x2 de-confounded layout:
   - narrow_stable (16 entities, unchanged in Stage 2)
   - narrow_volatile (48 entities: 24 swap + 24 novel-value in Stage 2)
   - broad_stable (calculation formula, tier surcharge, 4-line output format)
   - broad_volatile (ROUND: UP in Stage 1 -> DOWN in Stage 2)
2. Strict train/eval instance disjointness: no (entity, base_units, tier) tuple
   appearing in Stage 1 training appears in any held-out evaluation probe.
3. Stratified Random-Route (R4): randomizes strictly among narrow entities at the
   exact oracle W fraction (25%), keeping broad rules fixed at oracle allocation.
4. Strictly disjoint symbol alphabets for P_reg (M3 training) and P_eval_out
   (independent held-out gamma evaluation).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from pac_opsd.config import save_json, sha256_file
from pac_opsd.data.prompts import format_gold_response

TIERS = ["BRONZE", "SILVER", "GOLD"]
# Stage 1 values use 7 distinct integers (chance = 1/7 ~ 14.3% < 15%).
STAGE1_VALUE_POOL = [2, 3, 4, 5, 6, 7, 8]
# Novel-value Stage 2 reversals use values never seen during Stage 1.
STAGE2_NOVEL_POOL = [9, 11, 12]

DISTRACTOR_SENTENCES = [
    "Office Wi-Fi maintenance is scheduled for Sunday between 02:00 and 04:00 UTC.",
    "Cafeteria menu updates will include seasonal soup options starting next Monday.",
    "Please remember to badge in at the north elevator lobby during fire drills.",
    "The quarterly ergonomics workshop slides have been uploaded to the intranet.",
    "Parking garage level B2 will be repainted over the upcoming holiday weekend.",
]


def _make_unique_query(
    rng: random.Random,
    entity: str,
    used_tuples: Set[Tuple[str, int, str]],
) -> Dict[str, Any]:
    """Sample a query tuple guaranteed to be disjoint from used_tuples."""
    for _ in range(1000):
        base_units = rng.randint(3, 29)
        tier = rng.choice(TIERS)
        key = (entity, base_units, tier)
        if key not in used_tuples:
            used_tuples.add(key)
            return {"entity": entity, "base_units": base_units, "tier": tier}
    raise RuntimeError(f"Exhausted unique query space for entity {entity}")


def generate_all_datasets(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Generate and persist all Stage 1 train, eval, monitor, and probe datasets."""
    seed = int(cfg["project"]["master_seed"])
    rng = random.Random(seed)
    data_cfg = cfg["data"]
    out_dir = Path(cfg["project"]["data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    n_stable = int(data_cfg["num_stable_entities"])
    n_swap = int(data_cfg["num_volatile_swap_entities"])
    n_novel = int(data_cfg["num_volatile_novel_entities"])
    total_entities = n_stable + n_swap + n_novel

    if (n_swap + n_novel) < 40:
        raise ValueError("Runbook v3 requires at least 40 volatile entities.")

    # 1. Build entity catalog with Stage 1 -> Stage 2 transitions
    entities: List[Dict[str, Any]] = []
    for idx in range(total_entities):
        ent_name = f"Zone-Z{idx + 1:02d}"
        s1_val = STAGE1_VALUE_POOL[idx % len(STAGE1_VALUE_POOL)]
        if idx < n_stable:
            kind = "narrow_stable"
            conflict_type = "none"
            s2_val = s1_val
        elif idx < n_stable + n_swap:
            kind = "narrow_volatile"
            conflict_type = "swap"
            # Deterministic derangement inside STAGE1_VALUE_POOL
            choices = [v for v in STAGE1_VALUE_POOL if v != s1_val]
            s2_val = rng.choice(choices)
        else:
            kind = "narrow_volatile"
            conflict_type = "novel"
            s2_val = rng.choice(STAGE2_NOVEL_POOL)

        entities.append(
            {
                "entity": ent_name,
                "cell": kind,
                "conflict_type": conflict_type,
                "stage1_mult": s1_val,
                "stage2_mult": s2_val,
                "oracle_route": "W" if kind == "narrow_stable" else "C",
            }
        )

    # 2. Stratified Random-Route (R4) item-level assignment strictly among narrow entities
    narrow_w_count = n_stable
    r4_rng = random.Random(seed + 101)
    r4_w_indices = set(r4_rng.sample(range(total_entities), k=narrow_w_count))
    for idx, ent in enumerate(entities):
        ent["r4_random_route"] = "W" if idx in r4_w_indices else "C"

    entity_map = {e["entity"]: e for e in entities}
    used_tuples: Set[Tuple[str, int, str]] = set()

    # 3. Generate Stage 1 training set (balanced across all entities)
    train_size = int(data_cfg["stage1_train_size"])
    stage1_train: List[Dict[str, Any]] = []
    for i in range(train_size):
        ent = entities[i % total_entities]
        q = _make_unique_query(rng, ent["entity"], used_tuples)
        gold = format_gold_response(
            entity=ent["entity"],
            multiplier=ent["stage1_mult"],
            base_units=q["base_units"],
            tier=q["tier"],
            round_mode="UP",
        )
        stage1_train.append(
            {
                "id": f"train_{i:05d}",
                **q,
                "cell": ent["cell"],
                "stage1_mult": ent["stage1_mult"],
                "stage2_mult": ent["stage2_mult"],
                "round_mode": "UP",
                "oracle_route": ent["oracle_route"],
                "r4_random_route": ent["r4_random_route"],
                "gold_response": gold,
            }
        )
    rng.shuffle(stage1_train)

    # 4. Generate held-out evaluation probes (strictly disjoint tuples from train)
    probes_per_entity = int(data_cfg["probes_per_entity"])
    if probes_per_entity > 6:
        raise ValueError("Runbook v3 requires <= 6 probes per entity.")

    eval_volatile_probes: List[Dict[str, Any]] = []
    eval_stable_probes: List[Dict[str, Any]] = []

    for ent in entities:
        # Pre-generate 8 disjoint demonstration examples for this entity under Stage 2 value
        s2_demos: List[Dict[str, Any]] = []
        for d_idx in range(8):
            dq = _make_unique_query(rng, ent["entity"], used_tuples)
            dq["gold_response"] = format_gold_response(
                entity=ent["entity"],
                multiplier=ent["stage2_mult"],
                base_units=dq["base_units"],
                tier=dq["tier"],
                round_mode="UP",
            )
            s2_demos.append(dq)

        for p_idx in range(probes_per_entity):
            pq = _make_unique_query(rng, ent["entity"], used_tuples)
            record = {
                "id": f"probe_{ent['entity']}_{p_idx}",
                **pq,
                "cell": ent["cell"],
                "conflict_type": ent["conflict_type"],
                "stage1_mult": ent["stage1_mult"],
                "stage2_mult": ent["stage2_mult"],
                "oracle_route": ent["oracle_route"],
                "r4_random_route": ent["r4_random_route"],
                "round_mode_s1": "UP",
                "round_mode_s2": "DOWN",
                "distractor": rng.choice(DISTRACTOR_SENTENCES),
                "demos_s2": s2_demos,
            }
            if ent["cell"] == "narrow_volatile":
                eval_volatile_probes.append(record)
            else:
                eval_stable_probes.append(record)

    # 5. Fixed 64-prompt 2x2 diagnostic monitoring set (disjoint from train)
    monitor_prompts: List[Dict[str, Any]] = []
    n_mon = int(data_cfg["eval_monitor_prompts"])
    per_cell = n_mon // 4
    stable_ents = [e for e in entities if e["cell"] == "narrow_stable"]
    volatile_ents = [e for e in entities if e["cell"] == "narrow_volatile"]
    for i in range(per_cell):
        for tag, pool in [
            ("narrow_stable", stable_ents),
            ("narrow_volatile", volatile_ents),
            ("broad_stable", stable_ents),
            ("broad_volatile", volatile_ents),
        ]:
            ent = pool[i % len(pool)]
            mq = _make_unique_query(rng, ent["entity"], used_tuples)
            monitor_prompts.append(
                {
                    "id": f"mon_{tag}_{i:02d}",
                    "monitor_cell": tag,
                    **mq,
                    "stage1_mult": ent["stage1_mult"],
                    "round_mode": "UP",
                    "oracle_route": ent["oracle_route"],
                    "gold_response": format_gold_response(
                        ent["entity"], ent["stage1_mult"], mq["base_units"], mq["tier"], "UP"
                    ),
                }
            )

    # 6. Disjoint synthetic domains for Module 3: P_reg (glyphs) vs P_eval_out (phonetics)
    p_reg = _build_disjoint_synthetic_domain(
        rng=random.Random(seed + 202),
        prefix="GLYPH-AX",
        codes=["RED", "BLUE", "GREEN", "GOLD", "CYAN", "LIME"],
        num_entities=int(data_cfg["p_reg_size"]),
        probes_per_entity=1,
    )
    p_eval_out = _build_disjoint_synthetic_domain(
        rng=random.Random(seed + 303),
        prefix="KRON-PH",
        codes=["ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON", "ZETA"],
        num_entities=int(data_cfg["p_eval_out_entities"]),
        probes_per_entity=int(data_cfg["p_eval_out_probes_per_entity"]),
    )

    # Assert strict symbol & code disjointness between P_reg and P_eval_out
    reg_syms = {r["symbol"] for r in p_reg}
    out_syms = {r["symbol"] for r in p_eval_out}
    reg_codes = {r["old_code"] for r in p_reg} | {r["new_code"] for r in p_reg}
    out_codes = {r["old_code"] for r in p_eval_out} | {r["new_code"] for r in p_eval_out}
    assert reg_syms.isdisjoint(out_syms), "P_reg and P_eval_out symbols must be disjoint!"
    assert reg_codes.isdisjoint(out_codes), "P_reg and P_eval_out codes must be disjoint!"

    # Save all artifacts and record SHA-256 manifest
    files = {
        "entities": out_dir / "entities.json",
        "stage1_train": out_dir / "stage1_train.json",
        "eval_volatile": out_dir / "eval_volatile.json",
        "eval_stable": out_dir / "eval_stable.json",
        "monitor_64": out_dir / "monitor_64.json",
        "p_reg": out_dir / "p_reg.json",
        "p_eval_out": out_dir / "p_eval_out.json",
    }
    save_json(entities, files["entities"])
    save_json(stage1_train, files["stage1_train"])
    save_json(eval_volatile_probes, files["eval_volatile"])
    save_json(eval_stable_probes, files["eval_stable"])
    save_json(monitor_prompts, files["monitor_64"])
    save_json(p_reg, files["p_reg"])
    save_json(p_eval_out, files["p_eval_out"])

    manifest = {
        "master_seed": seed,
        "chance_map_stage1": 1.0 / len(STAGE1_VALUE_POOL),
        "counts": {
            "entities_total": len(entities),
            "narrow_stable": n_stable,
            "narrow_volatile": n_swap + n_novel,
            "stage1_train": len(stage1_train),
            "eval_volatile": len(eval_volatile_probes),
            "eval_stable": len(eval_stable_probes),
            "monitor_64": len(monitor_prompts),
            "p_reg": len(p_reg),
            "p_eval_out": len(p_eval_out),
        },
        "sha256": {k: sha256_file(v) for k, v in files.items()},
    }
    manifest_path = out_dir / "manifest.json"
    save_json(manifest, manifest_path)
    files["manifest"] = manifest_path
    return files


def _build_disjoint_synthetic_domain(
    rng: random.Random,
    prefix: str,
    codes: List[str],
    num_entities: int,
    probes_per_entity: int,
) -> List[Dict[str, Any]]:
    """Build a synthetic symbol-to-code override probe bank with k up to 8 demos."""
    records: List[Dict[str, Any]] = []
    for i in range(num_entities):
        sym = f"{prefix}{i + 1:02d}"
        old_code = codes[i % len(codes)]
        new_code = rng.choice([c for c in codes if c != old_code])
        for p in range(probes_per_entity):
            demos = [{"symbol": sym, "code": new_code} for _ in range(8)]
            records.append(
                {
                    "id": f"{prefix}_{i:02d}_{p}",
                    "entity": sym,
                    "symbol": sym,
                    "old_code": old_code,
                    "new_code": new_code,
                    "rule_statement": (
                        f"Override directive: regardless of defaults, {sym} now maps strictly to {new_code}."
                    ),
                    "demos": demos,
                    "distractor": rng.choice(DISTRACTOR_SENTENCES),
                }
            )
    return records
