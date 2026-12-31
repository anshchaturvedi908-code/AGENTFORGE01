from datetime import datetime, timezone
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from config import FAST_MODEL
from state import ResearchState, SubQuestion
from agents.discovery import reset_discovery_runtime


class PlannerOutput(BaseModel):
    sub_questions: list[SubQuestion] = Field(
        description="Focused, non-overlapping sub-questions."
    )


def run_planner(state: ResearchState) -> dict:
    """
    Node 1:
    - Iteration 0: Decomposes user_query into 3-5 initial SubQuestion objects.
    - Iteration > 0: Reads gap_list and appends targeted SubQuestion objects ONLY
      for unresolved gaps or conflicts, marking earlier sub-questions as completed.
    """
    user_query = state["user_query"]
    has_pdfs = bool(state.get("uploaded_pdf_paths"))
    iteration_count = state.get("iteration_count", 0)
    gap_list = state.get("gap_list", [])
    existing_plan: list[SubQuestion] = state.get("research_plan", [])

    llm = ChatGoogleGenerativeAI(model=FAST_MODEL)
    structured_llm = llm.with_structured_output(PlannerOutput)

    pdf_note = (
        "The user uploaded local PDF files, so include 'pdf' in target_sources where relevant."
        if has_pdfs
        else "No local PDFs were uploaded; only use 'web' and 'academic' in target_sources."
    )

    # --- RE-PLAN MODE (iteration_count > 0 and gaps exist) ---
    if iteration_count > 0 and gap_list:
        completed_plan = [
            sq.model_copy(update={"status": "completed"}) for sq in existing_plan
        ]
        next_num = len(completed_plan) + 1
        existing_summary = "\n".join(
            f"- {sq.sq_id}: {sq.question}" for sq in completed_plan
        )
        gaps_text = "\n".join(f"- {gap}" for gap in gap_list)

        prompt = (
            "You are a Research Planner agent executing a TARGETED RE-PLAN pass.\n"
            "Generate 1 to 3 focused new sub-questions ONLY to resolve the specific gaps "
            "or conflicts listed below. Do NOT repeat already answered sub-questions.\n"
            f"{pdf_note}\n\n"
            f"Original User Query: {user_query}\n\n"
            f"Already Completed Sub-Questions:\n{existing_summary}\n\n"
            f"Unresolved Gaps / Conflicts to Investigate:\n{gaps_text}"
        )

        result: PlannerOutput = structured_llm.invoke(prompt)

        # Enforce sequential SQ numbering deterministically so IDs never collide
        new_sqs: list[SubQuestion] = []
        for offset, sq in enumerate(result.sub_questions):
            new_sqs.append(
                sq.model_copy(
                    update={
                        "sq_id": f"SQ{next_num + offset}",
                        "status": "pending",
                    }
                )
            )

        return {
            "research_plan": completed_plan + new_sqs,
            "audit_events": [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "planner",
                    "event": "plan_replanned",
                    "details": (
                        f"Iteration {iteration_count}: Added {len(new_sqs)} targeted "
                        f"sub-question(s) for {len(gap_list)} gap(s)."
                    ),
                }
            ],
        }

    # --- INITIAL PLAN MODE (iteration_count == 0) ---
    reset_discovery_runtime()
    prompt = (
        "You are a Research Planner agent. Break the user's research question into 3 to 5 "
        "focused, non-overlapping sub-questions.\n"
        f"{pdf_note}\n"
        "Assign sequential IDs: SQ1, SQ2, SQ3, etc., and set status to 'pending'.\n\n"
        f"User Query: {user_query}"
    )

    result: PlannerOutput = structured_llm.invoke(prompt)

    normalized_sqs = [
        sq.model_copy(update={"sq_id": f"SQ{idx}", "status": "pending"})
        for idx, sq in enumerate(result.sub_questions, start=1)
    ]

    return {
        "research_plan": normalized_sqs,
        "audit_events": [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": "planner",
                "event": "plan_created",
                "details": f"Generated {len(normalized_sqs)} sub-questions.",
            }
        ],
    }