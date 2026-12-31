import sqlite3
from datetime import datetime, timezone
from typing import Literal

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from state import ResearchState

# Member 1 Nodes (1-3)
from agents.planner import run_planner
from agents.discovery import run_discovery
from agents.extraction import run_extraction

# Member 2 Nodes & Routers (4-7)
from agents.verification import run_verification
from agents.analysis import route_after_analysis, run_analysis
from agents.reporter import run_reporter
from agents.grounding_gate import route_after_grounding, run_grounding_gate


# --- Orchestration & HITL Pass-Through Nodes ---

def _plan_approval_gate(state: ResearchState) -> dict:
    """
    HITL #1 Gate (paused via interrupt_before on Iteration 0).
    Runs right after the human approves or edits research_plan in app.py.
    """
    return {
        "audit_events": [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": "plan_approval",
                "event": "hitl1_plan_approved",
                "details": f"Plan approved with {len(state.get('research_plan', []))} sub-question(s).",
            }
        ]
    }


def _dispatch_research(state: ResearchState) -> dict:
    """Pass-through fan-out launcher for autonomous re-plan loops (iteration_count > 0)."""
    return {}


def _hitl_conflict_gate(state: ResearchState) -> dict:
    """
    HITL #2 Gate (paused via interrupt_before when iteration_count == 3 with conflicts).
    Runs right after the human submits hitl_conflict_resolution in app.py.
    """
    directive = state.get("hitl_conflict_resolution") or "No directive provided."
    return {
        "audit_events": [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": "hitl_conflict",
                "event": "hitl2_conflict_resolved",
                "details": f"Human resolution applied: {directive}",
            }
        ]
    }


# --- Conditional Routing & Parallel Send Fan-Out ---

def _route_after_planner(
    state: ResearchState,
) -> Literal["plan_approval", "dispatch_research"]:
    """
    Pause for HITL #1 only on Iteration 0.
    Autonomous re-plan iterations (iteration_count > 0) skip HITL #1 and fan out directly.
    """
    if state.get("iteration_count", 0) == 0:
        return "plan_approval"
    return "dispatch_research"


def _fan_out_discovery(state: ResearchState) -> list[Send] | str:
    """
    LangGraph Send API: Dispatches one parallel Discovery worker per pending SubQuestion.
    LangGraph automatically merges worker outputs via state.py reducers before Extraction runs.
    """
    pending_sqs = [
        sq for sq in state.get("research_plan", []) if sq.status != "completed"
    ]
    if not pending_sqs:
        return "extraction"

    return [
        Send(
            "discovery",
            {
                "current_sq": sq,
                "sources": state.get("sources", []),
                "uploaded_pdf_paths": state.get("uploaded_pdf_paths", []),
            },
        )
        for sq in pending_sqs
    ]


def build_graph(db_path: str = "checkpoints.db"):
    """
    Compiles the full 7-node AgentForge LangGraph workflow with:
    - Parallel Send fan-out per SubQuestion (Discovery -> Fan-in Extraction)
    - Bounded iterative re-planning loop (Analysis -> Planner, max 3 iterations)
    - Bounded grounding retry loop (Grounding Gate -> Reporter, max 2 retries)
    - Persistent SqliteSaver checkpointing with HITL #1 & HITL #2 interrupts
    """
    builder = StateGraph(ResearchState)

    # 1. Register all nodes
    builder.add_node("planner", run_planner)
    builder.add_node("plan_approval", _plan_approval_gate)
    builder.add_node("dispatch_research", _dispatch_research)
    builder.add_node("discovery", run_discovery)
    builder.add_node("extraction", run_extraction)
    builder.add_node("verification", run_verification)
    builder.add_node("analysis", run_analysis)
    builder.add_node("hitl_conflict", _hitl_conflict_gate)
    builder.add_node("reporter", run_reporter)
    builder.add_node("grounding_gate", run_grounding_gate)

    # 2. Entry & Planner -> HITL #1 (Iter 0) or direct dispatch (Iter > 0)
    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        _route_after_planner,
        {
            "plan_approval": "plan_approval",
            "dispatch_research": "dispatch_research",
        },
    )

    # 3. Parallel Send fan-out into Discovery -> automatic Fan-In to Extraction
    builder.add_conditional_edges(
        "plan_approval",
        _fan_out_discovery,
        ["discovery", "extraction"],
    )
    builder.add_conditional_edges(
        "dispatch_research",
        _fan_out_discovery,
        ["discovery", "extraction"],
    )
    builder.add_edge("discovery", "extraction")

    # 4. Verification -> Analysis -> 3-way routing (Re-plan | HITL #2 | Reporter)
    builder.add_edge("extraction", "verification")
    builder.add_edge("verification", "analysis")
    builder.add_conditional_edges(
        "analysis",
        route_after_analysis,
        {
            "planner": "planner",
            "hitl_conflict": "hitl_conflict",
            "reporter": "reporter",
        },
    )

    # 5. HITL #2 -> Reporter -> Grounding Gate -> Retry or END
    builder.add_edge("hitl_conflict", "reporter")
    builder.add_edge("reporter", "grounding_gate")
    builder.add_conditional_edges(
        "grounding_gate",
        route_after_grounding,
        {
            "reporter": "reporter",
            "end": END,
        },
    )

    # 6. Persistent SQLite checkpointer (thread-safe for Streamlit) + HITL interrupts
    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["plan_approval", "hitl_conflict"],
    )