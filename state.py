import operator
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, Field


class SubQuestion(BaseModel):
    sq_id: str  # Format: "SQ1"
    question: str
    target_sources: list[Literal["web", "academic", "pdf"]]
    status: Literal["pending", "completed", "needs_replan"] = "pending"


class SourceRecord(BaseModel):
    source_id: str  # Format: "S1"
    title: str
    url_or_path: str
    source_type: Literal["pdf", "academic", "web"]
    authority_tier: Literal[1, 2, 3] = 2
    published_date: str | None = None
    fetch_status: Literal["ok", "failed", "fallback_used"] = "ok"


class ClaimRecord(BaseModel):
    claim_id: str  # Format: "C1"
    sq_id: str
    statement: str
    exact_quote: str
    location: str
    source_id: str
    epistemic_status: Literal["VERIFIED", "CONFLICTING", "UNVERIFIED", "OUTDATED"] = "UNVERIFIED"
    contradicts_claim_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.5


def merge_sources(existing: list[SourceRecord], new: list[SourceRecord]) -> list[SourceRecord]:
    """Merges by source_id; updates existing instead of duplicating."""
    merged = {s.source_id: s for s in existing}
    for s in new:
        merged[s.source_id] = s
    return list(merged.values())


def merge_claims(existing: list[ClaimRecord], new: list[ClaimRecord]) -> list[ClaimRecord]:
    """Merges by claim_id; updates existing instead of duplicating."""
    merged = {c.claim_id: c for c in existing}
    for c in new:
        merged[c.claim_id] = c
    return list(merged.values())


class ResearchState(TypedDict):
    user_query: str
    uploaded_pdf_paths: list[str]
    research_plan: list[SubQuestion]
    sources: Annotated[list[SourceRecord], merge_sources]
    claims: Annotated[list[ClaimRecord], merge_claims]
    gap_list: list[str]
    iteration_count: int
    grounding_retries: int
    hitl_conflict_resolution: str | None
    draft_report: str
    final_report: str
    eval_scorecard: dict
    audit_events: Annotated[list[dict], operator.add]