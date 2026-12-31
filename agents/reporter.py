from datetime import datetime, timezone
from langchain_google_genai import ChatGoogleGenerativeAI

from config import FAST_MODEL
from state import ClaimRecord, ResearchState


def _format_claims_for_prompt(claims: list[ClaimRecord]) -> str:
    """Serialize ClaimRecord objects into a compact, strict evidence ledger."""
    if not claims:
        return "NO CLAIMS AVAILABLE."

    lines: list[str] = []
    for c in claims:
        conflict_note = (
            f" | Contradicts: {', '.join(c.contradicts_claim_ids)}"
            if c.contradicts_claim_ids
            else ""
        )
        lines.append(
            f"- [{c.claim_id}] (SQ: {c.sq_id} | Status: {c.epistemic_status} | "
            f"Confidence: {c.confidence:.2f}{conflict_note})\n"
            f"  Statement: {c.statement}\n"
            f"  Exact Quote: \"{c.exact_quote}\""
        )
    return "\n".join(lines)


def _build_epistemic_matrix(claims: list[ClaimRecord]) -> str:
    """Deterministically build the Epistemic Breakdown Matrix from ClaimRecord.epistemic_status."""
    buckets: dict[str, list[ClaimRecord]] = {
        "VERIFIED": [],
        "CONFLICTING": [],
        "OUTDATED": [],
        "UNVERIFIED": [],
    }
    for c in claims:
        buckets.setdefault(c.epistemic_status, []).append(c)

    rows_spec = [
        ("VERIFIED", "Verified Facts"),
        ("CONFLICTING", "Conflicting Claims"),
        ("OUTDATED", "Outdated / Superseded Claims"),
        ("UNVERIFIED", "Unverified Hypotheses"),
    ]

    lines = [
        "## Epistemic Breakdown Matrix",
        "",
        "| Category | Claim IDs | Summary of Findings & Notes |",
        "| :--- | :--- | :--- |",
    ]
    for status_key, display_name in rows_spec:
        items = buckets.get(status_key, [])
        if not items:
            lines.append(f"| **{display_name}** | None | — |")
            continue

        id_tags = ", ".join(f"[{c.claim_id}]" for c in items)
        summaries = "; ".join(f"{c.statement} [{c.claim_id}]" for c in items)
        summaries = summaries.replace("|", "\\|")  # Keep Markdown table intact
        lines.append(f"| **{display_name}** | {id_tags} | {summaries} |")

    return "\n".join(lines)


def _get_latest_grounding_feedback(state: ResearchState) -> str | None:
    """Read the most recent grounding violation from audit_events on retry runs."""
    if state.get("grounding_retries", 0) <= 0:
        return None
    for event in reversed(state.get("audit_events", [])):
        if event.get("node") == "grounding_gate" and event.get("event") == "grounding_failed":
            return str(event.get("details", ""))
    return None


def run_reporter(state: ResearchState) -> dict:
    """
    Node 6: Drafts a structured Markdown research brief strictly from ClaimRecord
    objects using [C#] citations, then deterministically appends the Epistemic Breakdown Matrix.
    Returns ONLY the keys owned by Reporter: draft_report and audit_events.
    """
    user_query = state["user_query"]
    claims = state.get("claims", [])
    hitl_resolution = state.get("hitl_conflict_resolution")
    grounding_feedback = _get_latest_grounding_feedback(state)

    evidence_ledger = _format_claims_for_prompt(claims)

    hitl_section = (
        f"\nHUMAN CONFLICT RESOLUTION DIRECTIVE (MUST FOLLOW):\n{hitl_resolution}\n"
        if hitl_resolution
        else ""
    )

    retry_section = (
        f"\nGROUNDING GATE VIOLATION FEEDBACK (FIX ALL ISSUES BELOW):\n{grounding_feedback}\n"
        if grounding_feedback
        else ""
    )

    prompt = f"""You are the AgentForge Reporter Agent. Draft a clear, evidence-backed Markdown research brief answering the user's query strictly from the Evidence Ledger below.

NON-NEGOTIABLE RULES:
1. ONLY use facts present in the Evidence Ledger. Do NOT add outside knowledge, dates, statistics, or URLs from memory.
2. Cite EVERY factual sentence inline using its exact Claim ID tag, e.g. [C1] or [C2][C4]. NEVER write raw URLs or source titles as citations.
3. Preserve epistemic honesty:
   - Present VERIFIED claims as established findings.
   - Present CONFLICTING claims side by side, explicitly noting the disagreement and citing both Claim IDs.
   - Clearly qualify UNVERIFIED claims as unconfirmed/speculative and OUTDATED claims as superseded.
4. Do NOT drop qualifiers or overstate what the exact quote supports.
5. Do NOT generate an Epistemic Breakdown Matrix or a References section — both are appended programmatically.

USER QUERY:
{user_query}
{hitl_section}{retry_section}
EVIDENCE LEDGER:
{evidence_ledger}

Output ONLY the Markdown research brief (no preamble or conversational text).
"""

    try:
        llm = ChatGoogleGenerativeAI(model=FAST_MODEL)
        response = llm.invoke(prompt)
        body_markdown = (response.text or "").strip()

        if not body_markdown:
            raise ValueError("LLM returned an empty draft_report.")

        matrix_markdown = _build_epistemic_matrix(claims)
        draft_markdown = f"{body_markdown}\n\n{matrix_markdown}"

        return {
            "draft_report": draft_markdown,
            "audit_events": [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "reporter",
                    "event": "draft_generated",
                    "details": (
                        f"Drafted report ({len(draft_markdown)} chars) from "
                        f"{len(claims)} claims (retry={state.get('grounding_retries', 0)})."
                    ),
                }
            ],
        }

    except Exception as e:
        fallback_report = (
            f"# Research Brief (Drafting Error)\n\n"
            f"Unable to generate report due to an LLM error: `{e}`"
        )
        return {
            "draft_report": fallback_report,
            "audit_events": [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "reporter",
                    "event": "reporter_error",
                    "details": str(e),
                }
            ],
        }