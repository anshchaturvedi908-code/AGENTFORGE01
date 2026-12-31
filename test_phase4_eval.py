import json
import os

from agents.analysis import run_analysis
from agents.grounding_gate import run_grounding_gate
from agents.reporter import run_reporter
from agents.verification import run_verification
from evaluation import compute_evaluation, export_audit_log
from state import merge_claims, merge_sources
from tests.mock_state import get_mock_state


def main() -> None:
    state = get_mock_state()

    print("=== 1. Running Member 2 Backend Chain (Verify -> Analyze -> Report -> Gate) ===")
    v_out = run_verification(state)
    state["sources"] = merge_sources(state["sources"], v_out.get("sources", []))
    state["claims"] = merge_claims(state["claims"], v_out.get("claims", []))
    state["audit_events"] = state["audit_events"] + v_out.get("audit_events", [])

    a_out = run_analysis(state)
    state["gap_list"] = a_out["gap_list"]
    state["iteration_count"] = a_out["iteration_count"]
    state["audit_events"] = state["audit_events"] + a_out.get("audit_events", [])

    r_out = run_reporter(state)
    state["draft_report"] = r_out["draft_report"]
    state["audit_events"] = state["audit_events"] + r_out.get("audit_events", [])

    g_out = run_grounding_gate(state)
    state["grounding_retries"] = g_out["grounding_retries"]
    state["final_report"] = g_out["final_report"]
    state["audit_events"] = state["audit_events"] + g_out.get("audit_events", [])

    print("\n=== 2. Computing Evaluation Scorecard ===")
    scorecard = compute_evaluation(state)
    state["eval_scorecard"] = scorecard
    for k, v in scorecard.items():
        print(f"  {k}: {v}")

    # Automated Phase 4B Checks
    assert scorecard["citation_precision_pct"] == 100.0, (
        f"Expected 100% citation precision, got {scorecard['citation_precision_pct']}%"
    )
    assert scorecard["total_citations"] > 0
    assert scorecard["verified_claim_ratio_pct"] > 0.0
    assert scorecard["source_diversity_score"] >= 2
    assert scorecard["recovery_count"] == 1, (
        f"Expected recovery_count=1 from S5 fallback, got {scorecard['recovery_count']}"
    )
    assert scorecard["contradictions_detected"] >= 2

    print("\n=== 3. Exporting audit_log.json ===")
    out_path = export_audit_log(state, "audit_log.json")
    assert os.path.exists(out_path), "audit_log.json was not created!"

    with open(out_path, "r", encoding="utf-8") as f:
        loaded = json.load(f)

    assert loaded["eval_scorecard"]["citation_precision_pct"] == 100.0
    assert len(loaded["audit_events"]) >= 5
    assert len(loaded["claims"]) == 6
    assert len(loaded["sources"]) == 5
    print(f"  Exported valid JSON to {out_path} ({len(loaded['audit_events'])} audit events).")

    print("\nAll Phase 4B Evaluation & Audit Log checks PASSED!")


if __name__ == "__main__":
    main()