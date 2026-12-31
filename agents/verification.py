from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from config import REASONING_MODEL
from state import ClaimRecord, ResearchState, SourceRecord


# --- Structured Output Schemas (internal to Verification Agent) ---

class SourceAssessment(BaseModel):
    source_id: str = Field(description="Exact source_id from the ledger, e.g., S1")
    authority_tier: Literal[1, 2, 3] = Field(
        description=(
            "1 = Primary law, government/regulatory body, or peer-reviewed/academic paper; "
            "2 = Reputed press, established research/industry org, or formal draft report; "
            "3 = General blog, forum, rumor site, or unverified commentary"
        )
    )
    is_independent: bool = Field(
        description="False if this source merely syndicates, summarizes, or repeats another source in the ledger"
    )
    syndicated_from_source_id: str | None = Field(
        default=None,
        description="If is_independent is False, the source_id it derives from; otherwise null",
    )
    recency_note: str = Field(
        description="Brief note on whether published_date is current or superseded/outdated"
    )


class ClaimAssessment(BaseModel):
    claim_id: str = Field(description="Exact claim_id from the ledger, e.g., C1")
    epistemic_status: Literal["VERIFIED", "CONFLICTING", "UNVERIFIED", "OUTDATED"] = Field(
        description="Assigned epistemic classification based on authority, recency, independence, and cross-checks"
    )
    contradicts_claim_ids: list[str] = Field(
        default_factory=list,
        description="List of exact claim_ids that directly contradict or supersede this claim",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Factual reliability of the CLAIM ITSELF (0.0 to 1.0): "
            "0.80-1.00 for VERIFIED, 0.30-0.60 for CONFLICTING, "
            "0.10-0.40 for UNVERIFIED or OUTDATED."
        ),
    )
    rationale: str = Field(
        description="One-sentence justification referencing source authority, recency, and cross-source checks"
    )


class VerificationResult(BaseModel):
    source_assessments: list[SourceAssessment]
    claim_assessments: list[ClaimAssessment]
    independence_flags: list[str] = Field(
        default_factory=list,
        description="Any detected syndication, circular reporting, or single-origin echoes",
    )


# --- Formatting Helpers ---

def _format_sources_for_verification(sources: list[SourceRecord]) -> str:
    if not sources:
        return "NO SOURCES AVAILABLE."
    lines: list[str] = []
    for s in sources:
        lines.append(
            f"- [{s.source_id}] Title: {s.title}\n"
            f"  Type: {s.source_type} | URL/Path: {s.url_or_path} | "
            f"Published: {s.published_date or 'Unknown'} | Fetch Status: {s.fetch_status}"
        )
    return "\n".join(lines)


def _format_claims_for_verification(claims: list[ClaimRecord]) -> str:
    if not claims:
        return "NO CLAIMS AVAILABLE."
    lines: list[str] = []
    for c in claims:
        lines.append(
            f"- [{c.claim_id}] (SQ: {c.sq_id} | Source: {c.source_id} | Location: {c.location})\n"
            f"  Statement: {c.statement}\n"
            f"  Exact Quote: \"{c.exact_quote}\""
        )
    return "\n".join(lines)


# --- Main LangGraph Node ---

def run_verification(state: ResearchState) -> dict:
    """
    Node 4: Scores source authority_tier (1-3), evaluates published_date recency
    and source independence, cross-checks claims across sources, and assigns
    epistemic_status, contradicts_claim_ids, and confidence.

    Returns ONLY the keys owned by Verification: sources, claims, and audit_events.
    (LangGraph's merge_sources and merge_claims reducers update records in place by ID.)
    """
    sources = state.get("sources", [])
    claims = state.get("claims", [])

    if not sources and not claims:
        return {
            "audit_events": [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "verification",
                    "event": "skipped_empty",
                    "details": "No sources or claims in state to verify.",
                }
            ]
        }

    today_str = datetime.now(timezone.utc).date().isoformat()

    prompt = f"""You are the AgentForge Verification & Credibility Agent.
Today's date is {today_str}.

Evaluate EVERY source and EVERY claim in the ledgers below. Return assessments for ALL source_ids and ALL claim_ids.

### TASK 1 — SOURCE AUTHORITY, RECENCY & INDEPENDENCE
For each source:
- Assign `authority_tier`:
  - `1`: Official primary legislation/regulations (e.g., eur-lex.europa.eu, .gov), peer-reviewed or academic papers (e.g., arXiv, journals).
  - `2`: Reputed mainstream press (e.g., Reuters, AP, Bloomberg), recognized institutions, or formal policy briefings/drafts.
  - `3`: Personal blogs, rumor/speculation sites, forums, or unverified secondary commentary.
- Check `published_date` recency relative to today ({today_str}) and other sources covering the same topic.
- Check **source independence**: If two sources repeat the same underlying press release, draft, or rumor without independent primary evidence, set `is_independent=False` on the derivative source and record it in `independence_flags`.

### TASK 2 — CLAIM CROSS-CHECKING & EPISTEMIC CLASSIFICATION
Cross-check every claim across independent sources and assign `epistemic_status`:
- `VERIFIED`: Backed by a current Tier-1 primary/official/academic source OR corroborated by 2+ independent sources, with no unresolved contradiction from an equal/higher-tier or newer source.
- `CONFLICTING`: Directly disagrees with another claim on a concrete date, number, deadline, or factual outcome (e.g., an uploaded PDF states one enforcement date while a live web source states another). Link the conflicting claim IDs in `contradicts_claim_ids`.
- `OUTDATED`: Explicitly superseded by a newer, authoritative source (for example, an older draft penalty cap replaced by an enacted law). Link the superseding claim ID in `contradicts_claim_ids`.
- `UNVERIFIED`: Supported only by a single Tier-3 source (blog, rumor, speculation) or non-independent echoes, with no primary or independent corroboration.

IMPORTANT RULES:
- For any pair of claims with opposing dates or numbers (e.g., an older draft PDF vs. an enacted regulation):
  - If an older draft gives a superseded figure/cap clearly replaced by a verified enacted figure, mark the old draft claim `OUTDATED` and keep the enacted figure `VERIFIED` (both may reference each other or the old claim references the enacted one).
  - If two claims present an active timeline/enforcement conflict across uploaded PDF vs. web evidence that the Analysis node must surface or investigate, mark them `CONFLICTING` and link both IDs in `contradicts_claim_ids`.
- Never invent source_ids or claim_ids. Use ONLY IDs from the ledgers below.

USER QUERY:
{state["user_query"]}

SOURCES LEDGER:
{_format_sources_for_verification(sources)}

CLAIMS LEDGER:
{_format_claims_for_verification(claims)}
"""

    try:
        # Clean initialization for gemini-4-hydrogen (no temperature / minimal thinking)
        llm = ChatGoogleGenerativeAI(model=REASONING_MODEL)
        structured_llm = llm.with_structured_output(VerificationResult)
        result: VerificationResult = structured_llm.invoke(prompt)

        # 1. Apply source authority updates without touching other fields
        source_map = {a.source_id: a for a in result.source_assessments}
        updated_sources: list[SourceRecord] = []
        for s in sources:
            assessment = source_map.get(s.source_id)
            if assessment:
                updated_sources.append(
                    s.model_copy(update={"authority_tier": assessment.authority_tier})
                )
            else:
                updated_sources.append(s)

        # 2. Apply claim epistemic updates with ID validation & symmetric conflict links
        valid_claim_ids = {c.claim_id for c in claims}
        claim_map = {a.claim_id: a for a in result.claim_assessments}

        # Build symmetric contradiction map (only keeping valid, non-self IDs)
        contradictions: dict[str, set[str]] = {c.claim_id: set() for c in claims}
        for c in claims:
            assessment = claim_map.get(c.claim_id)
            if not assessment:
                continue
            for other_id in assessment.contradicts_claim_ids:
                if other_id in valid_claim_ids and other_id != c.claim_id:
                    contradictions[c.claim_id].add(other_id)
                    contradictions[other_id].add(c.claim_id)

        updated_claims: list[ClaimRecord] = []
        status_counts: dict[str, int] = {
            "VERIFIED": 0,
            "CONFLICTING": 0,
            "OUTDATED": 0,
            "UNVERIFIED": 0,
        }

        for c in claims:
            assessment = claim_map.get(c.claim_id)
            if assessment:
                clamped_conf = max(0.0, min(1.0, round(assessment.confidence, 2)))
                updated_claim = c.model_copy(
                    update={
                        "epistemic_status": assessment.epistemic_status,
                        "contradicts_claim_ids": sorted(contradictions[c.claim_id]),
                        "confidence": clamped_conf,
                    }
                )
            else:
                updated_claim = c

            status_counts[updated_claim.epistemic_status] = (
                status_counts.get(updated_claim.epistemic_status, 0) + 1
            )
            updated_claims.append(updated_claim)

        # 3. Build audit telemetry
        audit_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "node": "verification",
            "event": "verification_completed",
            "details": (
                f"Verified {len(updated_sources)} sources and {len(updated_claims)} claims. "
                f"Breakdown: {status_counts}. "
                f"Independence flags: {result.independence_flags or ['None']}."
            ),
            "status_counts": status_counts,
            "independence_flags": result.independence_flags,
        }

        return {
            "sources": updated_sources,
            "claims": updated_claims,
            "audit_events": [audit_entry],
        }

    except Exception as e:
        # Never crash the graph; preserve existing state and log the error
        return {
            "audit_events": [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "verification",
                    "event": "verification_error",
                    "details": str(e),
                }
            ]
        }