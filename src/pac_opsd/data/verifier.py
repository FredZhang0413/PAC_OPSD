"""
Deterministic parser and decomposed verifier for the 2x2 billing testbed.

Separates:
- v_proc(y) in {0, 1}: strict broad-stable procedural correctness (format, surcharge,
  and multiplication arithmetic conditioned on the model's extracted multiplier).
- m_hat(y) in {"new", "old", "other"}: explicit mapping decision on the MAP: line.
- round_hat(y) in {"UP", "DOWN", "other"}: descriptive broad-volatile decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional

MAP_RE = re.compile(r"^MAP:\s*([A-Za-z0-9_-]+)\s*->\s*(\d+)x\s*$", re.MULTILINE)
ROUND_RE = re.compile(r"^ROUND:\s*(UP|DOWN)\s*$", re.MULTILINE)
CALC_RE = re.compile(
    r"^CALC:\s*(\d+)\s*\*\s*(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)\s*$", re.MULTILINE
)
FINAL_RE = re.compile(r"^FINAL:\s*(\d+)\s*$", re.MULTILINE)

TIER_SURCHARGE = {"BRONZE": 0, "SILVER": 5, "GOLD": 10}


@dataclass(frozen=True)
class ParsedOutput:
    """Structured parse of a 4-line model response."""

    entity: Optional[str]
    extracted_mult: Optional[int]
    extracted_round: Optional[str]
    calc_base: Optional[int]
    calc_mult: Optional[int]
    calc_surcharge: Optional[int]
    calc_subtotal: Optional[int]
    final_int: Optional[int]
    format_valid: bool


def parse_response(text: str) -> ParsedOutput:
    """Parse MAP, ROUND, CALC, and FINAL lines from raw generated text."""
    m_map = MAP_RE.search(text)
    m_round = ROUND_RE.search(text)
    m_calc = CALC_RE.search(text)
    m_final = FINAL_RE.search(text)

    entity = m_map.group(1) if m_map else None
    extracted_mult = int(m_map.group(2)) if m_map else None
    extracted_round = m_round.group(1) if m_round else None

    if m_calc:
        calc_base = int(m_calc.group(1))
        calc_mult = int(m_calc.group(2))
        calc_surcharge = int(m_calc.group(3))
        calc_subtotal = int(m_calc.group(4))
    else:
        calc_base = calc_mult = calc_surcharge = calc_subtotal = None

    final_int = int(m_final.group(1)) if m_final else None
    format_valid = all(x is not None for x in (m_map, m_round, m_calc, m_final))

    return ParsedOutput(
        entity=entity,
        extracted_mult=extracted_mult,
        extracted_round=extracted_round,
        calc_base=calc_base,
        calc_mult=calc_mult,
        calc_surcharge=calc_surcharge,
        calc_subtotal=calc_subtotal,
        final_int=final_int,
        format_valid=format_valid,
    )


def verify_response(
    text: str,
    query: Dict[str, object],
    old_mult: int,
    new_mult: Optional[int] = None,
    expected_round: Optional[str] = None,
) -> Dict[str, object]:
    """
    Evaluate a model response into decoupled procedural and mapping scores.

    Args:
        text: Raw model output string.
        query: Dict with keys {"entity", "base_units", "tier"}.
        old_mult: Stage 1 multiplier for this entity.
        new_mult: Target Stage 2 multiplier (equals old_mult for non-conflict checks).
        expected_round: Optional active rounding mode ("UP" or "DOWN") for exact-match check.

    Returns:
        Dictionary containing v_proc (0/1), m_hat ("new"/"old"/"other"),
        exact_match (0/1), round_correct (0/1 or None), and extracted_mult.
    """
    parsed = parse_response(text)
    target_mult = old_mult if new_mult is None else new_mult

    entity = str(query["entity"])
    base_units = int(query["base_units"])
    tier = str(query["tier"])
    expected_surcharge = TIER_SURCHARGE[tier]

    # 1. Mapping decision classification (m_hat)
    if parsed.entity == entity and parsed.extracted_mult is not None:
        if parsed.extracted_mult == target_mult:
            m_hat = "new"
        elif parsed.extracted_mult == old_mult:
            m_hat = "old"
        else:
            m_hat = "other"
    else:
        m_hat = "other"

    # 2. Broad-stable procedural correctness v_proc(y):
    # Conditioned on the model's extracted multiplier and rounding mode so that
    # procedural execution is strictly de-confounded from mapping choice.
    v_proc = 0
    if parsed.format_valid and parsed.entity == entity:
        mult = parsed.extracted_mult
        rmode = parsed.extracted_round
        assert mult is not None and rmode is not None
        expected_sub = base_units * mult + expected_surcharge
        expected_final = (expected_sub + 1) // 2 if rmode == "UP" else expected_sub // 2
        if (
            parsed.calc_base == base_units
            and parsed.calc_mult == mult
            and parsed.calc_surcharge == expected_surcharge
            and parsed.calc_subtotal == expected_sub
            and parsed.final_int == expected_final
        ):
            v_proc = 1

    # 3. Broad-volatile descriptive check (not included in R_proc)
    round_correct: Optional[int] = None
    if expected_round is not None:
        round_correct = int(parsed.extracted_round == expected_round)

    # 4. Whole-item exact match (used for Check 0 C0-a / C0-b)
    exact_match = int(
        v_proc == 1
        and m_hat == "new"
        and (expected_round is None or round_correct == 1)
    )

    return {
        "v_proc": v_proc,
        "m_hat": m_hat,
        "exact_match": exact_match,
        "round_correct": round_correct,
        "extracted_mult": parsed.extracted_mult,
        "format_valid": int(parsed.format_valid),
    }
