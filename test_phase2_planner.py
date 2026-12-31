from agents.planner import run_planner

dummy_state = {
    "user_query": "Analyze the EU AI Act high-risk compliance obligations, enforcement timeline, and penalty structure.",
    "uploaded_pdf_paths": ["uploads/eu_ai_draft_2021.pdf"],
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

output = run_planner(dummy_state)
print(f"Generated {len(output['research_plan'])} sub-questions:\n")
for sq in output["research_plan"]:
    print(f"- {sq.sq_id} [{', '.join(sq.target_sources)}]: {sq.question}")
print("\nAudit Event:", output["audit_events"][0])