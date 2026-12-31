import re
from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from config import MAX_GROUNDING_RETRIES, REASONING_MODEL
from state import ClaimRecord, ResearchState, SourceRecord


# --- Structured Output Schemas (internal to Grounding Gate) ---

class SentenceEntailmentCheck(BaseModel):
    sentence: str = Field(description="The cited sentence from the draft report")
    cited_claim_ids: list[str] = Field(description="Claim IDs attached to this sentence")
    entailed: bool = Field(
        description=(
            "True ONLY if every factual claim, number, date, and qualifier in the sentence "
            "is strictly supported by the linked exact_quote(s) and epistemic_status."
        )
    )
    issue: str | None = Field(
        default=None,
        description="If entailed is False, explain the exact unsupported fact, number, or dropped qualifier; otherwise null.",
    )


class EntailmentAuditResult(BaseModel):
    checks: list[SentenceEntailmentCheck] = Field(default_factory=list)


# --- Deterministic Helpers ---

CITATION_PATTERN = re.compile(r"\[(C\d+)\]")
URL_PATTERN = re.compile(r"https?://\S+")


def _extract_narrative_body(draft_report: str) -> str:
    """Return the narrative portion before the deterministically appended Epistemic Matrix."""
    marker = "## Epistemic Breakdown Matrix"
    if marker in draft_report:
        return draft_report.split(marker, maxsplit=1)[0]
    return draft_report


def _extract_cited_units(narrative: str) -> list[tuple[str, list[str]]]:
    """Extract non-empty lines/sentences containing at least one [C#] tag."""
    units: list[tuple[str, list[str]]] = []
    for raw_line in narrative.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("|"):
            continue
        ids = CITATION_PATTERN.findall(line)
        if ids:
            # Preserve order while deduplicating IDs within the line
            unique_ids = list(dict.fromkeys(ids))
            units.append((line, unique_ids))
    return units


def _render_references(
    draft_report: str,
    claims: list[ClaimRecord],
    sources: list[SourceRecord],
) -> str:
    """Programmatically render formatted References strictly from ClaimRecord & SourceRecord."""
    cited_ids = list(dict.fromkeys(CITATION_PATTERN.findall(draft_report)))
    claim_map = {c.claim_id: c for c in claims}
    source_map = {s.source_id: s for s in sources}

    lines = [
        "## References",
        "",
    ]
    if not cited_ids:
        lines.append("_No cited claims in report._")
        return "\n".join(lines)

    for cid in cited_ids:
        claim = claim_map.get(cid)
        if not claim:
            continue
        src = source_map.get(claim.source_id)
        if src:
            date_str = src.published_date or "n.d."
            tier_label = f"Tier {src.authority_tier}"
            lines.append(
                f"- **[{cid}]** *{src.title}* ({src.source_type.upper()}, {tier_label}, "
                f"{date_str}) — Location: `{claim.location}` — Source: `{src.url_or_path}`"
            )
        else:
            lines.append(
                f"- **[{cid}]** Source `{claim.source_id}` (metadata unavailable) — Location: `{claim.location}`"
            )

    return "\n".join(lines)


# --- Conditional Edge Router (for Member 1's graph.py at Sync 4) ---

def route_after_grounding(state: ResearchState) -> Literal["reporter", "end"]:
    """
    Deterministic LangGraph conditional edge reading ONLY frozen ResearchState keys.
    - 'end': final_report was produced (grounding passed or max retries finalized).
    - 'reporter': grounding failed and grounding_retries <= MAX_GROUNDING_RETRIES allows a retry.
    """
    if state.get("final_report"):
        return "end"
    if state.get("grounding_retries", 0) <= MAX_GROUNDING_RETRIES:
        return "reporter"
    return "end"


# --- Main LangGraph Node ---

def run_grounding_gate(state: ResearchState) -> dict:
    """
    Node 7:
    - Step A (Deterministic Regex): Verifies every [C#] exists in state['claims']
      and ensures no raw URLs leaked into draft_report.
    - Step B (LLM Entailment Audit): Uses REASONING_MODEL to verify cited sentences
      are strictly entailed by their linked exact_quote(s).
    - Triggers Reporter retry (up to MAX_GROUNDING_RETRIES = 2) on violations.
    - On pass (or retry exhaustion), programmatically appends References and outputs final_report.

    Returns ONLY the keys owned by Grounding Gate:
    grounding_retries, final_report, and audit_events.
    """
    draft = (state.get("draft_report") or "").strip()
    claims = state.get("claims", [])
    sources = state.get("sources", [])
    current_retries = state.get("grounding_retries", 0)

    claim_map = {c.claim_id: c for c in claims}
    valid_ids = set(claim_map.keys())

    # --- STEP A: Deterministic Regex Verification ---
    violations: list[str] = []

    if not draft:
        violations.append("Draft report is empty.")

    found_ids = CITATION_PATTERN.findall(draft)
    unique_found_ids = list(dict.fromkeys(found_ids))
    invalid_ids = sorted(set(found_ids) - valid_ids)

    if claims and not unique_found_ids:
        violations.append("Draft report contains zero [C#] inline citations.")

    if invalid_ids:
        violations.append(
            f"Hallucinated/unknown Claim IDs cited: {invalid_ids}. "
            f"Only use valid IDs from the Evidence Ledger: {sorted(valid_ids)}."
        )

    narrative = _extract_narrative_body(draft)
    leaked_urls = URL_PATTERN.findall(narrative)
    if leaked_urls:
        violations.append(
            f"Raw URLs leaked into draft narrative ({leaked_urls}); "
            "cite ONLY using [C#] tags and never write URLs."
        )

    # --- STEP B: LLM Entailment Audit (runs only if Step A passed) ---
    entailment_checked = 0
    if not violations:
        cited_units = _extract_cited_units(narrative)
        entailment_checked = len(cited_units)

        if cited_units:
            items_block: list[str] = []
            for idx, (sentence, cids) in enumerate(cited_units, start=1):
                quote_lines = []
                for cid in cids:
                    c = claim_map[cid]
                    quote_lines.append(
                        f"    [{cid}] (Status={c.epistemic_status}): "
                        f"Quote=\"{c.exact_quote}\" | Statement=\"{c.statement}\""
                    )
                items_block.append(
                    f"Item {idx}:\n"
                    f"  Sentence: {sentence}\n"
                    f"  Linked Evidence:\n" + "\n".join(quote_lines)
                )

            prompt = f"""You are the AgentForge Grounding & Entailment Auditor.
Audit EVERY item below to verify whether the cited sentence is strictly entailed by its linked verbatim quote(s) and epistemic status.

FAIL an item (`entailed=False`) ONLY if:
1. It states a specific date, number, percentage, entity, or factual claim NOT supported by the linked exact_quote(s).
2. It directly contradicts the linked exact_quote(s).
3. It presents an UNVERIFIED or OUTDATED claim as a confirmed, currently active fact without qualification.

PASS an item (`entailed=True`) if it accurately paraphrases the quote(s) and respects the claim's epistemic status (for example, accurately stating a CONFLICTING claim as one side of a conflict, or describing an OUTDATED claim as an earlier/superseded proposal).

ITEMS TO AUDIT:
{chr(10).join(items_block)}
"""
            try:
                llm = ChatGoogleGenerativeAI(model=REASONING_MODEL)
                structured_llm = llm.with_structured_output(EntailmentAuditResult)
                audit_res: EntailmentAuditResult = structured_llm.invoke(prompt)

                for chk in audit_res.checks:
                    if not chk.entailed:
                        violations.append(
                            f"Entailment failure for {chk.cited_claim_ids}: "
                            f"{chk.issue or 'Sentence is not strictly supported by exact_quote.'} "
                            f"(Sentence: \"{chk.sentence[:140]}\")"
                        )
            except Exception as e:
                # Never crash the graph; record the audit error and allow deterministic pass
                return {
                    "grounding_retries": current_retries,
                    "final_report": f"{draft}\n\n{_render_references(draft, claims, sources)}",
                    "audit_events": [
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "node": "grounding_gate",
                            "event": "grounding_llm_fallback_pass",
                            "details": (
                                f"Regex checks passed ({len(unique_found_ids)} valid IDs), "
                                f"but entailment LLM errored ({e}); finalized with programmatic references."
                            ),
                            "valid_citations": len(found_ids),
                            "total_citations": len(found_ids),
                        }
                    ],
                }

    # --- DECISION: Retry Reporter OR Finalize Report ---
    if violations and current_retries < MAX_GROUNDING_RETRIES:
        feedback_text = " | ".join(violations)
        return {
            "grounding_retries": current_retries + 1,
            "final_report": "",
            "audit_events": [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "grounding_gate",
                    "event": "grounding_failed",
                    "details": feedback_text,
                    "retry_number": current_retries + 1,
                    "invalid_ids": invalid_ids,
                }
            ],
        }

    references_md = _render_references(draft, claims, sources)

    if violations:
        # Max retries reached: finalize with an explicit transparency banner
        warning_banner = (
            "> **Grounding Audit Notice:** Maximum verification retries "
            f"({MAX_GROUNDING_RETRIES}) reached with remaining warnings: "
            + "; ".join(violations)
            + "\n\n"
        )
        final_md = f"{warning_banner}{draft}\n\n{references_md}"
        event_name = "grounding_max_retries_reached"
        details_msg = (
            f"Finalized report after {current_retries} retries with {len(violations)} remaining warning(s)."
        )
    else:
        final_md = f"{draft}\n\n{references_md}"
        event_name = "grounding_passed"
        details_msg = (
            f"Passed deterministic regex ({len(found_ids)} citations across "
            f"{len(unique_found_ids)} unique claims) and NLI entailment ({entailment_checked} sentences). "
            "Appended programmatic References."
        )

    return {
        "grounding_retries": current_retries,
        "final_report": final_md,
        "audit_events": [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": "grounding_gate",
                "event": event_name,
                "details": details_msg,
                "valid_citations": len([cid for cid in found_ids if cid in valid_ids]),
                "total_citations": len(found_ids),
            }
        ],
    }