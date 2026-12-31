import uuid
from graph import build_graph
from evaluation import compute_evaluation

app = build_graph(db_path="test_checkpoints.db")
config = {"configurable": {"thread_id": f"phase4-test-{uuid.uuid4().hex[:6]}"}}

initial_state = {
    "user_query": "What are the key high-risk AI compliance obligations and penalty caps under the EU AI Act?",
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

print("=== STEP 1: Start graph (should pause at HITL #1 before plan_approval) ===")
for update in app.stream(initial_state, config, stream_mode="updates"):
    print("  Completed node:", list(update.keys()))

snapshot = app.get_state(config)
print("  Paused before:", snapshot.next)
assert snapshot.next == ("plan_approval",), f"Expected pause before plan_approval, got {snapshot.next}"

plan = snapshot.values["research_plan"]
print(f"  Planner generated {len(plan)} sub-questions:")
for sq in plan:
    print(f"    - {sq.sq_id} [{', '.join(sq.target_sources)}]: {sq.question}")

# Simulate user approving/editing plan in HITL #1 (limit to 2 SQs for a quick smoke test)
edited_plan = plan[:2]
app.update_state(config, {"research_plan": edited_plan})

print("\n=== STEP 2: Resume graph (Parallel Send -> Extraction -> Verification -> Analysis -> Reporter -> Grounding) ===")
while True:
    for update in app.stream(None, config, stream_mode="updates"):
        print("  Completed node:", list(update.keys()))
    snapshot = app.get_state(config)
    if not snapshot.next:
        break
    if "hitl_conflict" in snapshot.next:
        print("  Paused at HITL #2! Applying resolution directive...")
        app.update_state(
            config,
            {"hitl_conflict_resolution": "Present both conflicting viewpoints side by side with dates."},
        )

final_state = snapshot.values
scorecard = compute_evaluation(final_state)

print("\n=== FINAL METRICS ===")
print(f"  Sources: {len(final_state['sources'])} | Claims: {len(final_state['claims'])}")
print(f"  Citation Precision: {scorecard['citation_precision_pct']}%")
print(f"  Verified Claim Ratio: {scorecard['verified_claim_ratio_pct']}%")
print(f"  Source Diversity: {scorecard['source_diversity_score']}")
print(f"  Final Report Preview:\n{final_state['final_report'][:500]}...")
print("\nALL PHASE 4 CHECKS PASSED!")