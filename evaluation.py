import json
import os
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

from state import ClaimRecord, ResearchState, SourceRecord

CITATION_PATTERN = re.compile(r"\[(C\d+)\]")


def _extract_body_before_references(report_text: str) -> str:
    """Strip the programmatic References footer so footer bullets aren't double-counted as inline citations."""
    marker = "## References"
    if marker in report_text:
        return report_text.split(marker, maxsplit=1)[0]
    return report_text


def _extract_source_origin(source: SourceRecord) -> str:
    """Extract a normalized domain for web/academic URLs, or filename key for local PDFs."""
    raw = (source.url_or_path or "").strip()
    if raw.startswith(("http://", "https://")):
        host = urlparse(raw).netloc.lower()
        return host.removeprefix("www.") or raw
    if raw:
        return f"pdf:{os.path.basename(raw)}"
    return f"unknown:{source.source_id}"


def compute_evaluation(state: ResearchState) -> dict:
    """
    Computes the 4 quantitative AgentForge evaluation metrics from ResearchState:
    1. Citation Precision (%)
    2. Verified Claim Ratio (%)
    3. Source Diversity Score (distinct domains + distinct source types backing VERIFIED claims)
    4. Recovery & Loop Telemetry (fallbacks, contradictions detected/resolved, iterations, grounding retries)
    """
    sources: list[SourceRecord] = state.get("sources", [])
    claims: list[ClaimRecord] = state.get("claims", [])
    audit_events: list[dict] = state.get("audit_events", [])

    source_map = {s.source_id: s for s in sources}
    claim_map = {c.claim_id: c for c in claims}
    valid_claim_ids = set(claim_map.keys())

    # --- 1. Citation Precision ---
    report_text = (state.get("final_report") or state.get("draft_report") or "").strip()
    report_body = _extract_body_before_references(report_text)
    inline_citations = CITATION_PATTERN.findall(report_body)
    total_citations = len(inline_citations)
    valid_citations = sum(1 for cid in inline_citations if cid in valid_claim_ids)

    citation_precision_pct = (
        round((valid_citations / total_citations) * 100.0, 2)
        if total_citations > 0
        else 0.0
    )

    # --- 2. Verified Claim Ratio ---
    total_claims = len(claims)
    status_breakdown = {
        "VERIFIED": 0,
        "CONFLICTING": 0,
        "OUTDATED": 0,
        "UNVERIFIED": 0,
    }
    for c in claims:
        status_breakdown[c.epistemic_status] = (
            status_breakdown.get(c.epistemic_status, 0) + 1
        )

    verified_claims = [c for c in claims if c.epistemic_status == "VERIFIED"]
    verified_claim_ratio_pct = (
        round((len(verified_claims) / total_claims) * 100.0, 2)
        if total_claims > 0
        else 0.0
    )

    # --- 3. Source Diversity Score ---
    verified_domains: set[str] = set()
    verified_source_types: set[str] = set()
    for c in verified_claims:
        src = source_map.get(c.source_id)
        if src:
            verified_domains.add(_extract_source_origin(src))
            verified_source_types.add(src.source_type)

    all_domains = {
        _extract_source_origin(s) for s in sources if s.fetch_status != "failed"
    }
    all_source_types = {
        s.source_type for s in sources if s.fetch_status != "failed"
    }
    source_diversity_score = len(verified_domains) + len(verified_source_types)

    # --- 4. Recovery & Loop Telemetry ---
    # Matches both Member 1's discovery ('fallback_triggered') and mock_state ('fallback_used')
    fallback_event_count = sum(
        1
        for ev in audit_events
        if ev.get("event") in {"fallback_used", "fallback_triggered"}
    )
    fallback_source_count = sum(
        1 for s in sources if s.fetch_status == "fallback_used"
    )
    recovery_count = max(fallback_event_count, fallback_source_count)

    # Count unique unordered contradiction pairs (e.g. (C3, C4) counts as 1 conflict)
    contradiction_pairs: set[tuple[str, str]] = set()
    for c in claims:
        for other_id in c.contradicts_claim_ids:
            if other_id in valid_claim_ids and other_id != c.claim_id:
                pair = tuple(sorted((c.claim_id, other_id)))
                contradiction_pairs.add(pair)

    hitl_resolved = bool(state.get("hitl_conflict_resolution"))
    contradictions_resolved = 0
    for id_a, id_b in contradiction_pairs:
        status_a = claim_map[id_a].epistemic_status
        status_b = claim_map[id_b].epistemic_status
        if hitl_resolved or (status_a != "CONFLICTING" and status_b != "CONFLICTING"):
            contradictions_resolved += 1

    iterations_used = max(1, int(state.get("iteration_count", 0)))
    grounding_retries = int(state.get("grounding_retries", 0))

    return {
        "citation_precision_pct": citation_precision_pct,
        "valid_citations": valid_citations,
        "total_citations": total_citations,
        "verified_claim_ratio_pct": verified_claim_ratio_pct,
        "verified_claims_count": len(verified_claims),
        "total_claims_count": total_claims,
        "status_breakdown": status_breakdown,
        "source_diversity_score": source_diversity_score,
        "verified_distinct_domains": sorted(verified_domains),
        "verified_source_types": sorted(verified_source_types),
        "all_distinct_domains": sorted(all_domains),
        "all_source_types": sorted(all_source_types),
        "recovery_count": recovery_count,
        "contradictions_detected": len(contradiction_pairs),
        "contradictions_resolved": contradictions_resolved,
        "iterations_used": iterations_used,
        "grounding_retries": grounding_retries,
        "hitl_conflict_resolved": hitl_resolved,
    }


def export_audit_log(
    state: ResearchState, filepath: str = "audit_log.json"
) -> str:
    """
    Serializes the full run state, evaluation scorecard, and chronological audit_events
    to a formatted JSON file for traceability and judging inspection.
    Returns the output filepath on success.
    """
    scorecard = state.get("eval_scorecard") or compute_evaluation(state)

    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "user_query": state.get("user_query", ""),
        "uploaded_pdf_paths": state.get("uploaded_pdf_paths", []),
        "iteration_count": state.get("iteration_count", 0),
        "grounding_retries": state.get("grounding_retries", 0),
        "hitl_conflict_resolution": state.get("hitl_conflict_resolution"),
        "gap_list": state.get("gap_list", []),
        "eval_scorecard": scorecard,
        "research_plan": [sq.model_dump() for sq in state.get("research_plan", [])],
        "sources": [s.model_dump() for s in state.get("sources", [])],
        "claims": [c.model_dump() for c in state.get("claims", [])],
        "audit_events": state.get("audit_events", []),
    }

    try:
        parent_dir = os.path.dirname(filepath)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return filepath
    except Exception as e:
        raise RuntimeError(f"Failed to export audit log to '{filepath}': {e}") from e