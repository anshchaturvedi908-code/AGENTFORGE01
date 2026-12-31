from typing import Annotated, Literal, TypedDict
import operator
from pydantic import BaseModel, Field


class SubQuestion(BaseModel):
    sq_id: str  # e.g., "SQ1"
    question: str
    target_sources: list[Literal["web", "academic", "pdf"]]
    status: Literal["pending", "completed", "needs_replan"] = "pending"


class SourceRecord(BaseModel):
    source_id: str  # e.g., "S1"
    title: str
    url_or_path: str
    source_type: Literal["pdf", "academic", "web"]
    authority_tier: Literal[1, 2, 3]  # 1=Primary/Peer-reviewed/Gov, 2=Reputed Press, 3=General
    published_date: str | None = None
    fetch_status: Literal["ok", "failed", "fallback_used"] = "ok"


class ClaimRecord(BaseModel):
    claim_id: str  # e.g., "C1"
    sq_id: str
    statement: str  # Single atomic factual claim
    exact_quote: str  # Verbatim snippet from original source
    location: str  # "Page 4" or URL section
    source_id: str
    epistemic_status: Literal[
        "VERIFIED", "CONFLICTING", "UNVERIFIED", "OUTDATED"
    ] = "UNVERIFIED"
    contradicts_claim_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.5  # 0.0 to 1.0


def merge_sources(
    existing: list[SourceRecord], updates: list[SourceRecord]
) -> list[SourceRecord]:
    """LangGraph reducer: merges SourceRecords by source_id (updates existing instead of duplicating)."""
    merged: dict[str, SourceRecord] = {s.source_id: s for s in existing}
    for s in updates:
        merged[s.source_id] = s
    return list(merged.values())


def merge_claims(
    existing: list[ClaimRecord], updates: list[ClaimRecord]
) -> list[ClaimRecord]:
    """LangGraph reducer: merges ClaimRecords by claim_id (updates existing instead of duplicating)."""
    merged: dict[str, ClaimRecord] = {c.claim_id: c for c in existing}
    for c in updates:
        merged[c.claim_id] = c
    return list(merged.values())


class ResearchState(TypedDict):
    user_query: str
    uploaded_pdf_paths: list[str]
    research_plan: list[SubQuestion]
    sources: Annotated[list[SourceRecord], merge_sources]
    claims: Annotated[list[ClaimRecord], merge_claims]
    gap_list: list[str]  # Specific missing facts or conflicts for re-planning
    iteration_count: int  # Starts at 0, max 3
    grounding_retries: int  # Starts at 0, max 2
    hitl_conflict_resolution: str | None
    draft_report: str
    final_report: str
    eval_scorecard: dict
    audit_events: Annotated[list[dict], operator.add]