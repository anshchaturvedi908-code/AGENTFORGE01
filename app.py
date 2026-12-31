import json
import os
import uuid
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from agents.analysis import route_after_analysis, run_analysis
from agents.grounding_gate import route_after_grounding, run_grounding_gate
from agents.reporter import run_reporter
from agents.verification import run_verification
from config import MAX_GROUNDING_RETRIES, MAX_ITERATIONS
from evaluation import compute_evaluation, export_audit_log
from state import ClaimRecord, ResearchState, SourceRecord, SubQuestion, merge_claims, merge_sources
from tests.mock_state import get_mock_state

# Gracefully detect Member 1's graph.py (enables Live Graph Mode automatically at Sync 4)
try:
    from graph import build_graph  # type: ignore

    GRAPH_AVAILABLE = True
except ImportError:
    build_graph = None
    GRAPH_AVAILABLE = False

UPLOADS_DIR = "uploads"
STATUS_BADGES = {
    "VERIFIED": "✅ VERIFIED",
    "CONFLICTING": "⚠️ CONFLICTING",
    "OUTDATED": "🕒 OUTDATED",
    "UNVERIFIED": "❓ UNVERIFIED",
}


# --- Helpers ---

def _init_session_state() -> None:
    defaults = {
        "thread_id": str(uuid.uuid4()),
        "graph_app": None,
        "run_mode": "live" if GRAPH_AVAILABLE else "mock",
        "current_state": None,
        "stage": "idle",  # idle | hitl1 | hitl2 | completed
        "node_log": [],
        "simulate_hitl2": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _save_uploaded_pdfs(uploaded_files) -> list[str]:
    """Save Streamlit uploaded PDFs to local uploads/ folder for Member 1's pdf_parser."""
    if not uploaded_files:
        return []
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    saved_paths: list[str] = []
    for uf in uploaded_files:
        safe_name = os.path.basename(uf.name)
        dest = os.path.join(UPLOADS_DIR, safe_name)
        with open(dest, "wb") as f:
            f.write(uf.getbuffer())
        saved_paths.append(dest)
    return saved_paths


def _get_live_graph():
    if st.session_state["graph_app"] is None and build_graph is not None:
        st.session_state["graph_app"] = build_graph()
    return st.session_state["graph_app"]


def _build_initial_state(query: str, pdf_paths: list[str]) -> ResearchState:
    return {
        "user_query": query.strip(),
        "uploaded_pdf_paths": pdf_paths,
        "research_plan": [],
        "sources": [],
        "claims": [],
        "gap_list": [],
        "iteration_count": 0,
        "grounding_retries": 0,
        "hitl_conflict_resolution": None,
        "draft_report": "",
        "final_report": "",
        "eval_scorecard": {},
        "audit_events": [],
    }


def _finalize_eval(state: ResearchState) -> ResearchState:
    """Compute eval_scorecard and persist audit_log.json if not already computed."""
    scorecard = compute_evaluation(state)
    updated = {**state, "eval_scorecard": scorecard}
    try:
        export_audit_log(updated, "audit_log.json")
    except Exception:
        pass
    return updated


def _classify_live_interrupt(snapshot) -> str:
    """Inspect LangGraph checkpoint snapshot.next to detect HITL #1 vs HITL #2 vs done."""
    next_nodes = tuple(getattr(snapshot, "next", ()) or ())
    if not next_nodes:
        return "completed"

    values = snapshot.values
    next_lower = {n.lower() for n in next_nodes}
    if any("hitl" in n or "conflict" in n for n in next_lower):
        return "hitl2"
    if values.get("iteration_count", 0) >= MAX_ITERATIONS and any(
        c.epistemic_status == "CONFLICTING" for c in values.get("claims", [])
    ):
        return "hitl2"
    return "hitl1"


def _run_live_stream(input_payload, status_box) -> None:
    """Stream Member 1's compiled LangGraph app until completion or HITL interrupt."""
    graph = _get_live_graph()
    config = {"configurable": {"thread_id": st.session_state["thread_id"]}}

    for update in graph.stream(input_payload, config, stream_mode="updates"):
        for node_name in update.keys():
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
            msg = f"[{ts}] Completed node: **{node_name}**"
            st.session_state["node_log"].append(msg)
            status_box.write(msg)

    snapshot = graph.get_state(config)
    state_values = dict(snapshot.values)
    stage = _classify_live_interrupt(snapshot)

    if stage == "completed":
        state_values = _finalize_eval(state_values)

    st.session_state["current_state"] = state_values
    st.session_state["stage"] = stage


def _run_mock_start(query: str, pdf_paths: list[str], simulate_hitl2: bool) -> None:
    """Offline Member 2 Demo Mode — Step 1: Load mock plan & pause for HITL #1."""
    mock = get_mock_state()
    if query.strip():
        mock["user_query"] = query.strip()
    if pdf_paths:
        mock["uploaded_pdf_paths"] = pdf_paths

    # Reset draft/final/eval so our real Member 2 agents produce everything live
    mock["draft_report"] = ""
    mock["final_report"] = ""
    mock["eval_scorecard"] = {}
    mock["grounding_retries"] = 0
    mock["hitl_conflict_resolution"] = None
    mock["iteration_count"] = MAX_ITERATIONS if simulate_hitl2 else 1

    st.session_state["current_state"] = mock
    st.session_state["simulate_hitl2"] = simulate_hitl2
    st.session_state["node_log"] = [
        "[Mock Mode] Loaded Research Plan (3 SubQuestions) — paused at **HITL #1** for plan approval."
    ]
    st.session_state["stage"] = "hitl1"


def _run_mock_after_hitl1(status_box) -> None:
    """Offline Member 2 Demo Mode — Step 2: Run Verification + Analysis (and pause at HITL #2 if triggered)."""
    state = dict(st.session_state["current_state"])

    if st.session_state.get("simulate_hitl2"):
        # Preserve mock_state's planted C3/C4 CONFLICTING pair at iter=3 to demo HITL #2
        status_box.write("Running **Analysis Agent** at max iteration (3) with unresolved conflict...")
        st.session_state["node_log"].append("Completed **verification** (conflict pair C3 vs C4 active).")
    else:
        status_box.write("Running **Verification Agent** (`gemini-4-hydrogen`)...")
        v_out = run_verification(state)
        state["sources"] = merge_sources(state["sources"], v_out.get("sources", []))
        state["claims"] = merge_claims(state["claims"], v_out.get("claims", []))
        state["audit_events"] = state["audit_events"] + v_out.get("audit_events", [])
        st.session_state["node_log"].append("Completed **verification** (authority, recency & contradiction checks).")

    status_box.write("Running **Analysis & Gap-Detection Agent** (`gemini-4-hydrogen`)...")
    a_out = run_analysis(state)
    state["gap_list"] = a_out["gap_list"]
    state["iteration_count"] = a_out["iteration_count"]
    state["audit_events"] = state["audit_events"] + a_out.get("audit_events", [])
    route = route_after_analysis(state)
    st.session_state["node_log"].append(f"Completed **analysis** → routed to `{route}`.")

    st.session_state["current_state"] = state

    if route == "hitl_conflict":
        st.session_state["stage"] = "hitl2"
        status_box.write("Paused at **HITL #2** — awaiting human conflict resolution.")
        return

    _run_mock_reporting_and_eval(status_box)


def _run_mock_reporting_and_eval(status_box) -> None:
    """Offline Member 2 Demo Mode — Step 3: Run Reporter -> Grounding Gate retry loop -> Evaluation."""
    state = dict(st.session_state["current_state"])

    for attempt in range(MAX_GROUNDING_RETRIES + 1):
        status_box.write(f"Running **Reporter Agent** (draft attempt {attempt + 1})...")
        r_out = run_reporter(state)
        state["draft_report"] = r_out["draft_report"]
        state["audit_events"] = state["audit_events"] + r_out.get("audit_events", [])
        st.session_state["node_log"].append(f"Completed **reporter** (attempt {attempt + 1}).")

        status_box.write("Running **Grounding & Citation Gate** (regex + NLI entailment)...")
        g_out = run_grounding_gate(state)
        state["grounding_retries"] = g_out["grounding_retries"]
        state["final_report"] = g_out["final_report"]
        state["audit_events"] = state["audit_events"] + g_out.get("audit_events", [])
        gate_event = g_out["audit_events"][0]["event"]
        st.session_state["node_log"].append(f"Completed **grounding_gate** (`{gate_event}`).")

        if route_after_grounding(state) == "end":
            break

    status_box.write("Computing **Evaluation Scorecard** & writing `audit_log.json`...")
    state = _finalize_eval(state)
    st.session_state["node_log"].append("Completed **evaluation** (`eval_scorecard` + `audit_log.json`).")
    st.session_state["current_state"] = state
    st.session_state["stage"] = "completed"


# --- UI Rendering ---

def _render_sidebar() -> None:
    with st.sidebar:
        st.title("🛡️ AgentForge")
        st.caption("Verified Multi-Agent Research System")
        st.divider()

        if GRAPH_AVAILABLE:
            mode_label = st.radio(
                "Execution Engine",
                ["Live Multi-Agent Graph (graph.py)", "Offline Member 2 Demo (mock_state.py)"],
                index=0 if st.session_state["run_mode"] == "live" else 1,
            )
            st.session_state["run_mode"] = (
                "live" if mode_label.startswith("Live") else "mock"
            )
        else:
            st.info(
                "**Standalone Member 2 Mode**\n\n"
                "`graph.py` is not on this branch yet. Running your real "
                "Verification, Analysis, Reporter, Grounding Gate & Eval nodes "
                "against `tests/mock_state.py`."
            )
            st.session_state["run_mode"] = "mock"

        if st.session_state["run_mode"] == "mock":
            st.checkbox(
                "Simulate unresolved conflict at Iter 3 (triggers HITL #2 card)",
                key="demo_trigger_hitl2",
                value=False,
            )

        st.divider()
        st.markdown("**Loop Guardrails**")
        st.caption(f"Max Re-plan Iterations: `{MAX_ITERATIONS}`")
        st.caption(f"Max Grounding Retries: `{MAX_GROUNDING_RETRIES}`")

        if st.button("🔄 Reset Session", use_container_width=True):
            for key in ["thread_id", "current_state", "stage", "node_log", "simulate_hitl2"]:
                st.session_state.pop(key, None)
            st.rerun()


def _render_tab1_research() -> None:
    st.subheader("Research Query & Source Inputs")

    default_query = (
        "Analyze the EU AI Act high-risk compliance obligations, "
        "enforcement timeline, and penalty structure."
    )
    query = st.text_area(
        "Research Question",
        value=default_query,
        height=90,
        placeholder="Enter a complex multi-faceted research question...",
    )
    uploaded_pdfs = st.file_uploader(
        "Optional Local PDFs (for cross-checking against live web/academic sources)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    col_run, col_status = st.columns([1, 2])
    with col_run:
        start_clicked = st.button(
            "🚀 Start Research",
            type="primary",
            use_container_width=True,
            disabled=st.session_state["stage"] in {"hitl1", "hitl2"},
        )
    with col_status:
        stage_labels = {
            "idle": "Ready to run.",
            "hitl1": "⏸️ Paused at **HITL #1** — Approve or edit the Research Plan below.",
            "hitl2": "⏸️ Paused at **HITL #2** — Resolve the conflicting claims below.",
            "completed": "✅ Research complete! Open **Tab 2** for the Cited Report and **Tab 3** for the Eval Scorecard.",
        }
        st.info(stage_labels[st.session_state["stage"]])

    if start_clicked:
        if not query.strip():
            st.warning("Please enter a research question first.")
        else:
            pdf_paths = _save_uploaded_pdfs(uploaded_pdfs)
            st.session_state["thread_id"] = str(uuid.uuid4())
            st.session_state["node_log"] = []

            if st.session_state["run_mode"] == "live":
                initial = _build_initial_state(query, pdf_paths)
                with st.status("Running Planner & Multi-Agent Graph...", expanded=True) as box:
                    try:
                        _run_live_stream(initial, box)
                        box.update(label="Graph paused / finished.", state="complete")
                    except Exception as e:
                        box.update(label="Graph error", state="error")
                        st.error(f"Live graph execution error: {e}")
            else:
                _run_mock_start(
                    query,
                    pdf_paths,
                    simulate_hitl2=bool(st.session_state.get("demo_trigger_hitl2", False)),
                )
            st.rerun()

    # --- HITL #1: Research Plan Approval & Editing Card ---
    state = st.session_state.get("current_state")
    if st.session_state["stage"] == "hitl1" and state:
        st.divider()
        with st.container(border=True):
            st.markdown("### ✋ HITL #1 — Research Plan Approval")
            st.caption(
                "Review or edit the sub-questions and target source channels before "
                "launching discovery and verification."
            )

            plan: list[SubQuestion] = state.get("research_plan", [])
            edited_plan: list[SubQuestion] = []

            for idx, sq in enumerate(plan):
                c1, c2 = st.columns([3, 1])
                with c1:
                    new_q = st.text_input(
                        f"{sq.sq_id} Question",
                        value=sq.question,
                        key=f"hitl1_q_{sq.sq_id}_{idx}",
                    )
                with c2:
                    new_targets = st.multiselect(
                        f"{sq.sq_id} Channels",
                        options=["web", "academic", "pdf"],
                        default=list(sq.target_sources),
                        key=f"hitl1_t_{sq.sq_id}_{idx}",
                    )
                edited_plan.append(
                    sq.model_copy(
                        update={
                            "question": new_q.strip() or sq.question,
                            "target_sources": new_targets or ["web"],
                        }
                    )
                )

            if st.button("✅ Approve Plan & Continue", type="primary"):
                if st.session_state["run_mode"] == "live":
                    graph = _get_live_graph()
                    config = {"configurable": {"thread_id": st.session_state["thread_id"]}}
                    graph.update_state(config, {"research_plan": edited_plan})
                    with st.status("Executing Discovery → Extraction → Verification → Report...", expanded=True) as box:
                        try:
                            _run_live_stream(None, box)
                            box.update(label="Execution step finished.", state="complete")
                        except Exception as e:
                            box.update(label="Execution error", state="error")
                            st.error(f"Resume error: {e}")
                else:
                    st.session_state["current_state"]["research_plan"] = edited_plan
                    with st.status("Running Verification → Analysis → Reporter → Grounding Gate...", expanded=True) as box:
                        _run_mock_after_hitl1(box)
                        box.update(label="Pipeline step finished.", state="complete")
                st.rerun()

    # --- HITL #2: Unresolved Conflict Resolution Card ---
    if st.session_state["stage"] == "hitl2" and state:
        st.divider()
        with st.container(border=True):
            st.markdown("### ⚖️ HITL #2 — Unresolved Source Conflict")
            st.warning(
                f"Iteration cap ({MAX_ITERATIONS}) reached with unresolved conflicting claims. "
                "Select how the Reporter Agent should handle this conflict."
            )

            sources_by_id = {s.source_id: s for s in state.get("sources", [])}
            conflicting_claims = [
                c for c in state.get("claims", []) if c.epistemic_status == "CONFLICTING"
            ]

            cols = st.columns(max(1, min(2, len(conflicting_claims))))
            options: list[str] = []
            for idx, c in enumerate(conflicting_claims):
                src = sources_by_id.get(c.source_id)
                src_label = (
                    f"{src.title} (Tier {src.authority_tier}, {src.published_date or 'n.d.'})"
                    if src
                    else c.source_id
                )
                with cols[idx % len(cols)]:
                    st.markdown(f"**[{c.claim_id}]** — {src_label}")
                    st.write(c.statement)
                    st.caption(f'Verbatim quote ({c.location}): "{c.exact_quote}"')
                options.append(
                    f"Prioritize [{c.claim_id}] from {src_label} as authoritative and mark opposing claims superseded."
                )

            options.append(
                "Present both conflicting viewpoints side by side with full source provenance and dates."
            )

            choice = st.radio("Resolution Directive", options=options)

            if st.button("✅ Apply Resolution & Generate Final Report", type="primary"):
                if st.session_state["run_mode"] == "live":
                    graph = _get_live_graph()
                    config = {"configurable": {"thread_id": st.session_state["thread_id"]}}
                    graph.update_state(config, {"hitl_conflict_resolution": choice})
                    with st.status("Drafting & Auditing Final Report...", expanded=True) as box:
                        try:
                            _run_live_stream(None, box)
                            box.update(label="Report finalized.", state="complete")
                        except Exception as e:
                            box.update(label="Resume error", state="error")
                            st.error(f"Resume error: {e}")
                else:
                    st.session_state["current_state"]["hitl_conflict_resolution"] = choice
                    st.session_state["node_log"].append(f"HITL #2 directive applied: {choice}")
                    with st.status("Running Reporter → Grounding Gate → Evaluation...", expanded=True) as box:
                        _run_mock_reporting_and_eval(box)
                        box.update(label="Report finalized.", state="complete")
                st.rerun()

    # --- Live Node Progress Log ---
    if st.session_state["node_log"]:
        st.divider()
        st.markdown("#### Live Node Execution Progress")
        for idx, entry in enumerate(st.session_state["node_log"], start=1):
            st.markdown(f"{idx}. {entry}")


def _render_tab2_report() -> None:
    state = st.session_state.get("current_state")
    if not state or not (state.get("final_report") or state.get("draft_report")):
        st.info("Run a research workflow in **Tab 1** to view the cited report and quote inspector.")
        return

    claims: list[ClaimRecord] = state.get("claims", [])
    sources_by_id: dict[str, SourceRecord] = {
        s.source_id: s for s in state.get("sources", [])
    }

    report_col, inspector_col = st.columns([2, 1], gap="large")

    with report_col:
        st.subheader("Final Verified Research Brief")
        report_md = state.get("final_report") or state.get("draft_report")
        st.markdown(report_md)

    with inspector_col:
        st.subheader("🔍 Verbatim Quote Inspector")
        if not claims:
            st.caption("No extracted claims available.")
        else:
            claim_options = {
                f"[{c.claim_id}] {STATUS_BADGES.get(c.epistemic_status, c.epistemic_status)}": c
                for c in claims
            }
            selected_label = st.selectbox(
                "Select a Citation Tag to Inspect",
                options=list(claim_options.keys()),
            )
            claim = claim_options[selected_label]
            src = sources_by_id.get(claim.source_id)

            with st.container(border=True):
                st.markdown(f"**Claim `{claim.claim_id}`** ({claim.sq_id})")
                st.write(claim.statement)
                st.markdown("**Verbatim Exact Quote**")
                st.info(f'"{claim.exact_quote}"')

                st.progress(
                    min(1.0, max(0.0, float(claim.confidence))),
                    text=f"Claim Reliability Confidence: {claim.confidence:.0%}",
                )

                if src:
                    st.markdown(f"**Source (`{src.source_id}`):** {src.title}")
                    st.caption(
                        f"Type: `{src.source_type.upper()}` | Authority: `Tier {src.authority_tier}` | "
                        f"Published: `{src.published_date or 'Unknown'}` | Fetch: `{src.fetch_status}`"
                    )
                    st.caption(f"Location: `{claim.location}`")
                    st.code(src.url_or_path, language=None)

                if claim.contradicts_claim_ids:
                    st.warning(
                        f"Contradicts / Superseded by: `{', '.join(claim.contradicts_claim_ids)}`"
                    )

    # --- Filterable Epistemic Table ---
    st.divider()
    st.subheader("Epistemic Claims Registry")
    status_filter = st.multiselect(
        "Filter by Epistemic Status",
        options=["VERIFIED", "CONFLICTING", "OUTDATED", "UNVERIFIED"],
        default=["VERIFIED", "CONFLICTING", "OUTDATED", "UNVERIFIED"],
    )

    rows = []
    for c in claims:
        if c.epistemic_status not in status_filter:
            continue
        src = sources_by_id.get(c.source_id)
        rows.append(
            {
                "Claim ID": c.claim_id,
                "SQ": c.sq_id,
                "Status": STATUS_BADGES.get(c.epistemic_status, c.epistemic_status),
                "Confidence": f"{c.confidence:.2f}",
                "Authority Tier": f"Tier {src.authority_tier}" if src else "—",
                "Source Date": (src.published_date or "Unknown") if src else "—",
                "Contradicts": ", ".join(c.contradicts_claim_ids) or "—",
                "Statement": c.statement,
                "Location": c.location,
            }
        )

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No claims match the selected status filter.")


def _render_tab3_evaluation() -> None:
    state = st.session_state.get("current_state")
    if not state or not state.get("eval_scorecard"):
        st.info("Complete a research run in **Tab 1** to view the Evaluation Scorecard and download `audit_log.json`.")
        return

    sc = state["eval_scorecard"]

    st.subheader("Quantitative Evaluation Scorecard")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Citation Precision",
        f"{sc.get('citation_precision_pct', 0.0):.1f}%",
        f"{sc.get('valid_citations', 0)}/{sc.get('total_citations', 0)} grounded",
    )
    m2.metric(
        "Verified Claim Ratio",
        f"{sc.get('verified_claim_ratio_pct', 0.0):.1f}%",
        f"{sc.get('verified_claims_count', 0)}/{sc.get('total_claims_count', 0)} verified",
    )
    m3.metric(
        "Source Diversity Score",
        sc.get("source_diversity_score", 0),
        f"{len(sc.get('all_source_types', []))} channels retrieved",
    )
    m4.metric(
        "Fallback Recoveries",
        sc.get("recovery_count", 0),
        f"{sc.get('contradictions_resolved', 0)}/{sc.get('contradictions_detected', 0)} conflicts resolved",
    )

    st.divider()
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Epistemic Status Breakdown")
        breakdown = sc.get("status_breakdown", {})
    if breakdown:
        try:
            st.bar_chart(pd.DataFrame.from_dict(breakdown, orient="index", columns=["Claims"]))
        except (ImportError, OSError):
            total = max(1, sum(breakdown.values()))
            for label, count in breakdown.items():
                st.progress(count / total, text=f"{label}: {count} claim(s)")
    with c_right:
        st.markdown("#### Loop & Source Telemetry")
        st.json(
            {
                "iterations_used": sc.get("iterations_used", 1),
                "grounding_retries": sc.get("grounding_retries", 0),
                "hitl_conflict_resolved": sc.get("hitl_conflict_resolved", False),
                "verified_distinct_domains": sc.get("verified_distinct_domains", []),
                "verified_source_types": sc.get("verified_source_types", []),
                "all_distinct_domains": sc.get("all_distinct_domains", []),
            }
        )

    st.divider()
    st.subheader("Chronological Execution Audit Log")

    audit_events = state.get("audit_events", [])
    if audit_events:
        trace_rows = [
            {
                "Timestamp": ev.get("timestamp", "—"),
                "Node": ev.get("node", "—"),
                "Event": ev.get("event", "—"),
                "Details": ev.get("details") or ev.get("detail") or "",
            }
            for ev in audit_events
        ]
        st.dataframe(pd.DataFrame(trace_rows), use_container_width=True, hide_index=True)

    # Export and offer direct download of audit_log.json
    export_path = export_audit_log(state, "audit_log.json")
    with open(export_path, "r", encoding="utf-8") as f:
        audit_json_str = f.read()

    st.download_button(
        label="⬇️ Download audit_log.json",
        data=audit_json_str,
        file_name="audit_log.json",
        mime="application/json",
        type="primary",
    )


def main() -> None:
    st.set_page_config(
        page_title="AgentForge — Verified Research System",
        page_icon="🛡️",
        layout="wide",
    )
    _init_session_state()
    _render_sidebar()

    st.title("AgentForge: Verified Multi-Agent Research System")

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Research & HITL Controls",
            "2. Cited Report & Quote Inspector",
            "3. Eval Scorecard & Audit Log",
        ]
    )
    with tab1:
        _render_tab1_research()
    with tab2:
        _render_tab2_report()
    with tab3:
        _render_tab3_evaluation()


if __name__ == "__main__":
    main()