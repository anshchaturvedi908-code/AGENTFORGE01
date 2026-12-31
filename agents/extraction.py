import threading
from datetime import datetime, timezone
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from config import FAST_MODEL
from state import ClaimRecord, SourceRecord
from agents.discovery import RAW_CONTENT_CACHE

_CLAIM_LOCK = threading.Lock()


class ExtractedClaim(BaseModel):
    statement: str = Field(description="One single, atomic factual claim.")
    exact_quote: str = Field(description="Verbatim quote copied word-for-word from the provided source text.")
    location: str = Field(description="Exact location label from the source chunk (e.g., 'Page 4' or the URL).")


class ExtractionOutput(BaseModel):
    claims: list[ExtractedClaim] = Field(
        description="1 to 3 relevant atomic claims strictly supported by the source text. Empty list if irrelevant."
    )


def _next_claim_id(existing_ids: set[str]) -> str:
    """Thread-safe generator for sequential claim IDs: C1, C2, C3..."""
    with _CLAIM_LOCK:
        num = len(existing_ids) + 1
        while f"C{num}" in existing_ids:
            num += 1
        cid = f"C{num}"
        existing_ids.add(cid)
        return cid


def run_extraction(state: dict) -> dict:
    """
    Node 3: Extracts atomic ClaimRecords with verbatim exact_quote from newly discovered sources.
    Returns ONLY 'claims' and 'audit_events'.
    """
    sources: list[SourceRecord] = state.get("sources", [])
    existing_claims: list[ClaimRecord] = state.get("claims", [])
    existing_claim_ids = {c.claim_id for c in existing_claims}

    llm = ChatGoogleGenerativeAI(model=FAST_MODEL)
    structured_llm = llm.with_structured_output(ExtractionOutput)

    new_claims: list[ClaimRecord] = []
    events: list[dict] = []

    for src in sources:
        cache_entry = RAW_CONTENT_CACHE.get(src.source_id)
        if not cache_entry or cache_entry.get("extracted"):
            continue

        chunks = cache_entry.get("chunks", [])
        if not chunks:
            cache_entry["extracted"] = True
            continue

        # Combine chunks with explicit location tags so the LLM preserves exact citations
        formatted_text = "\n\n".join(
            f"[LOCATION: {c['location']}]\n{c['text'][:3500]}" for c in chunks
        )

        prompt = (
            "You are a strict Evidence Extraction agent.\n"
            "Extract 1 to 3 atomic factual claims that directly help answer the research sub-question.\n"
            "RULES:\n"
            "1. Every claim MUST include an exact_quote copied word-for-word from the source text.\n"
            "2. NEVER invent facts, numbers, dates, or quotes not present in the text.\n"
            "3. Copy the [LOCATION: ...] label into the location field.\n\n"
            f"Sub-Question ({cache_entry['sq_id']}): {cache_entry['question']}\n"
            f"Source Title: {src.title}\n\n"
            f"Source Text:\n{formatted_text}"
        )

        try:
            result: ExtractionOutput = structured_llm.invoke(prompt)
            for item in result.claims:
                cid = _next_claim_id(existing_claim_ids)
                new_claims.append(
                    ClaimRecord(
                        claim_id=cid,
                        sq_id=cache_entry["sq_id"],
                        statement=item.statement.strip(),
                        exact_quote=item.exact_quote.strip(),
                        location=item.location.strip(),
                        source_id=src.source_id,
                        epistemic_status="UNVERIFIED",
                        contradicts_claim_ids=[],
                        confidence=0.5,
                    )
                )
            cache_entry["extracted"] = True

        except Exception as e:
            events.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "extraction",
                    "event": "extraction_failed",
                    "details": f"Failed extracting from {src.source_id}: {e}",
                }
            )

    events.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "node": "extraction",
            "event": "claims_extracted",
            "details": f"Extracted {len(new_claims)} atomic claims.",
        }
    )

    return {
        "claims": new_claims,
        "audit_events": events,
    }