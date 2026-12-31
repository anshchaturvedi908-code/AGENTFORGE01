from state import SubQuestion
from agents.discovery import run_discovery
from agents.planner import run_planner

print("=== TEST 1: Fallback Router (Broken PDF + 0-Hit Academic Query) ===")
fallback_state = {
    "user_query": "EU AI Act enforcement timeline",
    "uploaded_pdf_paths": ["uploads/corrupted_missing_file.pdf"],
    "research_plan": [
        SubQuestion(
            sq_id="SQ1",
            question="What is the EU AI Act enforcement timeline for high-risk AI systems?",
            target_sources=["pdf"],
            status="pending",
        ),
        SubQuestion(
            sq_id="SQ2",
            question="xq99z_nonexistent_token_8842 EU AI Act penalty tiers",
            target_sources=["academic"],
            status="pending",
        ),
    ],
    "sources": [],
    "audit_events": [],
}

disc_out = run_discovery(fallback_state)
print(f"Recovered {len(disc_out['sources'])} source(s):")
for s in disc_out["sources"]:
    print(f"  - {s.source_id} [{s.source_type} | status={s.fetch_status}]: {s.title[:65]}")

print("\nFallback Audit Events:")
for ev in disc_out["audit_events"]:
    print(f"  [{ev['node']}] {ev['event']}: {ev['details']}")


print("\n=== TEST 2: Targeted Re-Planning (iteration_count = 1 + gap_list) ===")
replan_state = {
    "user_query": "Analyze the EU AI Act high-risk compliance obligations, enforcement timeline, and penalty structure.",
    "uploaded_pdf_paths": [],
    "research_plan": [
        SubQuestion(
            sq_id="SQ1",
            question="What are the compliance obligations for high-risk AI systems under the EU AI Act?",
            target_sources=["web", "academic"],
            status="pending",
        ),
        SubQuestion(
            sq_id="SQ2",
            question="What is the enforcement timeline for the EU AI Act?",
            target_sources=["web"],
            status="pending",
        ),
    ],
    "sources": [],
    "claims": [],
    "gap_list": [
        "Conflicting fine percentages reported for prohibited AI practices (6% vs 7% of global turnover); need official Regulation (EU) 2024/1689 penalty cap.",
        "Missing exact compliance deadline for GPAI (General-Purpose AI) model obligations.",
    ],
    "iteration_count": 1,
    "grounding_retries": 0,
    "hitl_conflict_resolution": None,
    "draft_report": "",
    "final_report": "",
    "eval_scorecard": {},
    "audit_events": [],
}

plan_out = run_planner(replan_state)
print(f"Updated Plan ({len(plan_out['research_plan'])} total sub-questions):")
for sq in plan_out["research_plan"]:
    print(f"  - {sq.sq_id} [{sq.status}] ({', '.join(sq.target_sources)}): {sq.question}")

print("\nPlanner Audit Event:")
print(" ", plan_out["audit_events"][0])