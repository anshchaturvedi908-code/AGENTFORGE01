from datetime import datetime, timezone
from langgraph.graph import StateGraph, START, END

from state import ResearchState
from agents.planner import run_planner
from agents.discovery import run_discovery
from agents.extraction import run_extraction


# --- Phase 2 Dummy Stubs for Member 2's Nodes 4-7 (replaced at Sync 2) ---
def _stub_verification(state: ResearchState) -> dict:
    return {
        "audit_events": [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": "verification",
                "event": "stub_passed",
                "details": f"Stub received {len(state.get('claims', []))} claims.",
            }
        ]
    }


def _stub_analysis(state: ResearchState) -> dict:
    return {
        "audit_events": [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": "analysis",
                "event": "stub_passed",
                "details": "Stub routing directly to reporter.",
            }
        ]
    }


def _stub_reporter(state: ResearchState) -> dict:
    claims = state.get("claims", [])
    lines = ["# Draft Research Report (Phase 2 Stub)\n"]
    for c in claims:
        lines.append(f"- {c.statement} [{c.claim_id}]")
    return {
        "draft_report": "\n".join(lines),
        "audit_events": [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": "reporter",
                "event": "stub_drafted",
                "details": f"Stub drafted report with {len(claims)} claims.",
            }
        ],
    }


def _stub_grounding_gate(state: ResearchState) -> dict:
    return {
        "final_report": state.get("draft_report", ""),
        "audit_events": [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": "grounding_gate",
                "event": "stub_passed",
                "details": "Stub promoted draft_report to final_report.",
            }
        ],
    }


def build_graph():
    """
    Phase 2 Linear LangGraph pipeline:
    planner -> discovery -> extraction -> verification(stub) -> analysis(stub) -> reporter(stub) -> grounding_gate(stub)
    """
    builder = StateGraph(ResearchState)

    # Member 1 real nodes
    builder.add_node("planner", run_planner)
    builder.add_node("discovery", run_discovery)
    builder.add_node("extraction", run_extraction)

    # Member 2 placeholder stubs (swapped out in Phase 4)
    builder.add_node("verification", _stub_verification)
    builder.add_node("analysis", _stub_analysis)
    builder.add_node("reporter", _stub_reporter)
    builder.add_node("grounding_gate", _stub_grounding_gate)

    # Linear edges
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "discovery")
    builder.add_edge("discovery", "extraction")
    builder.add_edge("extraction", "verification")
    builder.add_edge("verification", "analysis")
    builder.add_edge("analysis", "reporter")
    builder.add_edge("reporter", "grounding_gate")
    builder.add_edge("grounding_gate", END)

    return builder.compile()