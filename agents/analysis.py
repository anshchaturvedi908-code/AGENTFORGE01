from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from config import MAX_ITERATIONS, REASONING_MODEL
from state import ClaimRecord, ResearchState, SubQuestion


# --- Structured Output Schema (internal to Analysis Agent) ---

class AnalysisAssessment(BaseModel):
    covered_sq_ids: list[str] = Field(
        default_factory=list,
        description="Sub-question IDs (e.g., SQ1) that have sufficient verified/authoritative evidence",
    )
    uncovered_sq_ids: list[str] = Field(
        default_factory=list,
        description="Sub-question IDs missing verified evidence or needing deeper follow-up",
    )
    gap_list: list[str] = Field(
        default_factory=list,
        description=(
            "Concrete, searchable research gaps or unresolved conflicts to investigate next "
            "(empty list if all sub-questions are adequately answered with no unresolved conflicts)"
        ),
    )
    synthesis_summary: str = Field(
        description="2-3 sentence assessment of overall coverage, evidence quality, and remaining conflicts"
    )


# --- Formatting Helpers ---

def _format_plan(plan: list[SubQuestion]) -> str:
    if not plan:
        return "NO SUB-QUESTIONS IN PLAN."
    return "\n".join(
        f"- [{sq.sq_id}] (status={sq.status} | targets={sq.target_sources}): {sq.question}"
        for sq in plan
    )


def _format_claims(claims: list[ClaimRecord]) -> str:
    if not claims:
        return "NO CLAIMS EXTRACTED YET."
    lines: list[str] = []
    for c in claims:
        conflict_note = (
            f" | contradicts={c.contradicts_claim_ids}" if c.contradicts_claim_ids else ""
        )
        lines.append(
            f"- [{c.claim_id}] (SQ={c.sq_id} | Status={c.epistemic_status} | "
            f"Conf={c.confidence:.2f} | Src={c.source_id}{conflict_note}): {c.statement}"
        )
    return "\n".join(lines)


def _deterministic_gaps(
    plan: list[SubQuestion],
    claims: list[ClaimRecord],
    hitl_resolution: str | None,
) -> list[str]:
    """Fallback & guardrail gap detector using pure Python checks on state."""
    gaps: list[str] = []

    # 1. Check sub-questions with zero VERIFIED or CONFLICTING claims
    claims_by_sq: dict[str, list[ClaimRecord]] = {}
    for c in claims:
        claims_by_sq.setdefault(c.sq_id, []).append(c)

    for sq in plan:
        sq_claims = claims_by_sq.get(sq.sq_id, [])
        has_substantive = any(
            c.epistemic_status in {"VERIFIED", "CONFLICTING"} for c in sq_claims
        )
        if not has_substantive:
            gaps.append(
                f"Sub-question {sq.sq_id} lacks verified evidence: {sq.question}"
            )

    # 2. Check unresolved CONFLICTING claims (unless human already resolved them)
    if not hitl_resolution:
        conflicting = [c for c in claims if c.epistemic_status == "CONFLICTING"]
        if conflicting:
            ids = ", ".join(c.claim_id for c in conflicting)
            gaps.append(
                f"Unresolved factual conflict among claims [{ids}]; "
                f"retrieve primary authoritative evidence to determine which claim is current."
            )

    return gaps


# --- Conditional Edge Router (for Member 1's graph.py at Sync 3) ---

def route_after_analysis(
    state: ResearchState,
) -> Literal["planner", "hitl_conflict", "reporter"]:
    """
    Deterministic LangGraph conditional edge function reading ONLY frozen ResearchState keys.
    - 'planner': gaps/conflicts remain and iteration_count < MAX_ITERATIONS (3).
    - 'hitl_conflict': unresolved CONFLICTING claims persist at iteration_count == 3.
    - 'reporter': coverage is sufficient, or HITL #2 resolved the conflict, or budget exhausted without conflicts.
    """
    iteration_count = state.get("iteration_count", 0)
    gap_list = state.get("gap_list", [])
    claims = state.get("claims", [])
    hitl_resolution = state.get("hitl_conflict_resolution")

    # Rule A: Autonomous re-plan loop while still under iteration cap
    if gap_list and iteration_count < MAX_ITERATIONS:
        return "planner"

    # Rule B: Escalate to HITL #2 if unresolved conflicts persist at MAX_ITERATIONS
    has_unresolved_conflicts = (
        any(c.epistemic_status == "CONFLICTING" for c in claims)
        and not hitl_resolution
    )
    if has_unresolved_conflicts and iteration_count >= MAX_ITERATIONS:
        return "hitl_conflict"

    # Rule C: Ready to draft report
    return "reporter"


# --- Main LangGraph Node ---

def run_analysis(state: ResearchState) -> dict:
    """
    Node 5: Evaluates sub-question coverage and unresolved contradictions,
    populates gap_list for targeted re-planning, and updates iteration_count (bounded by MAX_ITERATIONS).

    Returns ONLY the keys owned by Analysis: gap_list, iteration_count, and audit_events.
    """
    plan = state.get("research_plan", [])
    claims = state.get("claims", [])
    current_iter = state.get("iteration_count", 0)
    hitl_resolution = state.get("hitl_conflict_resolution")

    has_unresolved_conflicts = (
        any(c.epistemic_status == "CONFLICTING" for c in claims)
        and not hitl_resolution
    )

    prompt = f"""You are the AgentForge Analysis & Gap-Detection Agent.

Evaluate whether the verified claims in the ledger adequately answer EVERY sub-question in the research plan, and identify any unresolved factual conflicts or critical missing facts.

RULES:
1. A sub-question is COVERED if it has at least one VERIFIED claim answering its core question and no unresolved CONFLICTING claims.
2. Do NOT treat OUTDATED claims as gaps if a newer VERIFIED claim already answers the sub-question.
3. Do NOT trigger a gap solely because a Tier-3 UNVERIFIED rumor exists, IF the sub-question is already answered by a VERIFIED primary source.
4. DO add a specific, actionable item to `gap_list` for:
   - Any sub-question with zero VERIFIED claims (missing core facts).
   - Any unresolved CONFLICTING claim pair (unless a human resolution directive is already provided).
5. Keep `gap_list` empty (`[]`) if all sub-questions are covered and no unresolved conflicts remain.

USER QUERY:
{state["user_query"]}

CURRENT ITERATION: {current_iter} of {MAX_ITERATIONS}
HUMAN CONFLICT RESOLUTION DIRECTIVE: {hitl_resolution or "None"}

RESEARCH PLAN:
{_format_plan(plan)}

VERIFIED / TAGGED CLAIMS:
{_format_claims(claims)}
"""

    synthesis_summary = ""
    llm_gaps: list[str] = []

    try:
        llm = ChatGoogleGenerativeAI(model=REASONING_MODEL)
        structured_llm = llm.with_structured_output(AnalysisAssessment)
        result: AnalysisAssessment = structured_llm.invoke(prompt)
        llm_gaps = [g.strip() for g in result.gap_list if g.strip()]
        synthesis_summary = result.synthesis_summary
    except Exception as e:
        # Never crash the graph; fall back to deterministic coverage & conflict checks
        llm_gaps = _deterministic_gaps(plan, claims, hitl_resolution)
        synthesis_summary = f"Deterministic fallback analysis used due to LLM error: {e}"

    # Deterministic safety net: never miss an active CONFLICTING claim or empty sub-question
    guardrail_gaps = _deterministic_gaps(plan, claims, hitl_resolution)
    if not llm_gaps and guardrail_gaps:
        final_gaps = guardrail_gaps
    else:
        final_gaps = llm_gaps

    # If human already resolved conflicts and no uncovered SQs remain, clear gaps
    if hitl_resolution and not any(
        not any(c.epistemic_status in {"VERIFIED", "CONFLICTING"} for c in claims if c.sq_id == sq.sq_id)
        for sq in plan
    ):
        final_gaps = []

    # Bounded iteration count update
    if final_gaps and current_iter < MAX_ITERATIONS:
        next_iter = current_iter + 1
    else:
        next_iter = min(current_iter, MAX_ITERATIONS)

    # Preview next route for clear audit telemetry
    preview_state = {
        **state,
        "gap_list": final_gaps,
        "iteration_count": next_iter,
    }
    next_route = route_after_analysis(preview_state)

    return {
        "gap_list": final_gaps,
        "iteration_count": next_iter,
        "audit_events": [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": "analysis",
                "event": f"route_{next_route}",
                "details": (
                    f"Iter {current_iter} -> {next_iter} | Gaps: {len(final_gaps)} | "
                    f"Unresolved conflicts: {has_unresolved_conflicts} | Next: {next_route}. "
                    f"Summary: {synthesis_summary}"
                ),
                "gap_count": len(final_gaps),
                "next_route": next_route,
            }
        ],
    }