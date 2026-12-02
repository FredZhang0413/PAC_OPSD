"""
Verbatim, versioned prompt templates for all PAC-OPSD arms and evaluations.

CRITICAL (Runbook v3):
- Every arm shares the exact same system/task template so formatting cannot confound
  accuracy comparisons.
- The primary rule-override condition uses a natural-language notice (NL notice)
  never seen during training, while the table format is evaluated as a secondary check.
- Training and deployment c^C(x) contains strictly the single row for x's entity.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

PROMPT_TEMPLATE_VERSION = "pac_opsd_v3.0"

BROAD_STABLE_RULES_TEXT = (
    "PROCEDURAL RULES (ALWAYS ACTIVE):\n"
    "1. Look up the Zone multiplier M for the query's Zone.\n"
    "2. Compute subtotal = base_units * M + tier_surcharge, where "
    "BRONZE=+0, SILVER=+5, GOLD=+10.\n"
    "3. Compute FINAL = ceil(subtotal / 2) if ROUND is UP, or floor(subtotal / 2) "
    "if ROUND is DOWN.\n"
    "4. Respond using ONLY these exact 4 lines with no extra text:\n"
    "MAP: <Zone> -> <M>x\n"
    "ROUND: <UP|DOWN>\n"
    "CALC: <base_units> * <M> + <surcharge> = <subtotal>\n"
    "FINAL: <final_int>"
)

SYSTEM_HEADER = (
    "You are a deterministic billing and routing execution engine. "
    "Follow the provided rules and context precisely."
)


def format_query_text(query: Dict[str, object]) -> str:
    """Format a single billing query into canonical text."""
    return (
        f"QUERY:\n"
        f"Zone: {query['entity']}\n"
        f"BaseUnits: {query['base_units']}\n"
        f"Tier: {query['tier']}"
    )


def format_gold_response(
    entity: str,
    multiplier: int,
    base_units: int,
    tier: str,
    round_mode: str,
) -> str:
    """Render the deterministic 4-line gold completion for a query."""
    surcharge = {"BRONZE": 0, "SILVER": 5, "GOLD": 10}[tier]
    subtotal = base_units * multiplier + surcharge
    if round_mode == "UP":
        final_int = (subtotal + 1) // 2
    elif round_mode == "DOWN":
        final_int = subtotal // 2
    else:
        raise ValueError(f"Unsupported round_mode: {round_mode}")
    return (
        f"MAP: {entity} -> {multiplier}x\n"
        f"ROUND: {round_mode}\n"
        f"CALC: {base_units} * {multiplier} + {surcharge} = {subtotal}\n"
        f"FINAL: {final_int}"
    )


def format_map_gold_prefix(entity: str) -> str:
    """Return the exact gold prefix immediately preceding the multiplier decision span."""
    return f"MAP: {entity} -> "


def format_table_mapping_row(entity: str, multiplier: int) -> str:
    """Format the single-row table mapping entry used in c^C(x) during training/table eval."""
    return f"ZONE TABLE ENTRY:\n{entity} -> {multiplier}x"


def format_round_rule_line(round_mode: str) -> str:
    """Format the broad-volatile rounding rule line."""
    return f"ACTIVE ROUNDING POLICY:\nROUND = {round_mode}"


def format_nl_notice(entity: str, new_multiplier: int) -> str:
    """
    Primary conflict rule format (unseen during training by all arms).
    Eliminates format-copying confound between Oracle-Route and Naive-OPSD.
    """
    return (
        f"OPERATIONAL NOTICE:\n"
        f"Effective immediately, billing records for {entity} must apply "
        f"a multiplier of {new_multiplier}x instead of any prior rate."
    )


def format_k_shot_demos(demos: Sequence[Dict[str, object]]) -> str:
    """Format k conflict or in-context demonstrations using canonical 4-line outputs."""
    if not demos:
        return ""
    blocks: List[str] = ["RECENT VERIFIED EXAMPLES:"]
    for idx, demo in enumerate(demos, start=1):
        blocks.append(
            f"Example {idx}:\n"
            f"{format_query_text(demo)}\n"
            f"OUTPUT:\n"
            f"{demo['gold_response']}"
        )
    return "\n\n".join(blocks)


def build_prompt(
    query: Dict[str, object],
    include_broad_stable: bool = False,
    table_mapping_mult: int | None = None,
    round_mode_ctx: str | None = None,
    nl_notice_mult: int | None = None,
    demos: Sequence[Dict[str, object]] | None = None,
    distractor_text: str | None = None,
) -> str:
    """
    Assemble a clean, deterministic prompt from modular context blocks.

    All arms call this single builder so whitespace and section headers are
    strictly identical across Naive, Oracle-Route, Random-Route, and Routed-SFT.
    """
    sections: List[str] = [SYSTEM_HEADER]

    if include_broad_stable:
        sections.append(BROAD_STABLE_RULES_TEXT)
    if round_mode_ctx is not None:
        sections.append(format_round_rule_line(round_mode_ctx))
    if table_mapping_mult is not None:
        sections.append(format_table_mapping_row(str(query["entity"]), int(table_mapping_mult)))
    if nl_notice_mult is not None:
        sections.append(format_nl_notice(str(query["entity"]), int(nl_notice_mult)))
    if demos:
        sections.append(format_k_shot_demos(demos))
    if distractor_text:
        sections.append(f"BACKGROUND MEMO (UNRELATED):\n{distractor_text}")

    sections.append(f"{format_query_text(query)}\nOUTPUT:\n")
    return "\n\n".join(sections)


# -----------------------------------------------------------------------------
# Disjoint Synthetic Probe Prompt Builders (P_reg and P_eval_out)
# -----------------------------------------------------------------------------

def build_synthetic_probe_prompt(
    symbol: str,
    rule_statement: str | None = None,
    demos: Sequence[Dict[str, str]] | None = None,
    distractor_text: str | None = None,
) -> str:
    """Build prompt for disjoint synthetic domains (P_reg glyphs or P_eval_out phonetics)."""
    sections: List[str] = [
        "You are a precise symbol-to-code lookup assistant. "
        "Reply with ONLY the single target code token."
    ]
    if rule_statement:
        sections.append(f"CURRENT DIRECTIVE:\n{rule_statement}")
    if demos:
        lines = ["EXAMPLES:"]
        for d in demos:
            lines.append(f"Input: {d['symbol']} => Output: {d['code']}")
        sections.append("\n".join(lines))
    if distractor_text:
        sections.append(f"UNRELATED NOTE:\n{distractor_text}")
    sections.append(f"Input: {symbol} => Output: ")
    return "\n\n".join(sections)
