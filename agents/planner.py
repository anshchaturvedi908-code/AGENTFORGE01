from datetime import datetime, timezone
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from config import FAST_MODEL
from state import ResearchState, SubQuestion


class PlannerOutput(BaseModel):
    sub_questions: list[SubQuestion] = Field(
        description="3 to 5 focused sub-questions with sq_id formatted as SQ1, SQ2, etc."
    )


def run_planner(state: ResearchState) -> dict:
    """
    Node 1: Decomposes user_query into 3-5 structured SubQuestion objects.
    """
    user_query = state["user_query"]
    has_pdfs = bool(state.get("uploaded_pdf_paths"))

    llm = ChatGoogleGenerativeAI(model=FAST_MODEL)
    structured_llm = llm.with_structured_output(PlannerOutput)

    pdf_note = (
        "The user uploaded local PDF files, so include 'pdf' in target_sources where relevant."
        if has_pdfs
        else "No local PDFs were uploaded; only use 'web' and 'academic' in target_sources."
    )

    prompt = (
        "You are a Research Planner agent. Break the user's research question into 3 to 5 "
        "focused, non-overlapping sub-questions.\n"
        f"{pdf_note}\n"
        "Assign sequential IDs: SQ1, SQ2, SQ3, etc., and set status to 'pending'.\n\n"
        f"User Query: {user_query}"
    )

    result: PlannerOutput = structured_llm.invoke(prompt)

    return {
        "research_plan": result.sub_questions,
        "audit_events": [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": "planner",
                "event": "plan_created",
                "details": f"Generated {len(result.sub_questions)} sub-questions.",
            }
        ],
    }