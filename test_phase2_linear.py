from graph import build_graph

app = build_graph()

initial_state = {
    "user_query": "What are the key high-risk AI compliance obligations and penalty tiers under the EU AI Act?",
    "uploaded_pdf_paths": [],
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

final_state = app.invoke(initial_state)

print(f"\n=== SUB-QUESTIONS ({len(final_state['research_plan'])}) ===")
for sq in final_state["research_plan"]:
    print(f"- {sq.sq_id} [{', '.join(sq.target_sources)}]: {sq.question}")

print(f"\n=== SOURCES ({len(final_state['sources'])}) ===")
for s in final_state["sources"]:
    print(f"- {s.source_id} ({s.source_type}): {s.title[:70]} -> {s.url_or_path}")

print(f"\n=== EXTRACTED CLAIMS ({len(final_state['claims'])}) ===")
for c in final_state["claims"][:5]:
    print(f"- {c.claim_id} ({c.source_id} | {c.sq_id}): {c.statement}")
    print(f"    Quote: \"{c.exact_quote[:110]}...\"")
    print(f"    Location: {c.location}")

print("\n=== AUDIT TRAIL ===")
for ev in final_state["audit_events"]:
    print(f"[{ev['node']}] {ev['event']}: {ev['details']}")