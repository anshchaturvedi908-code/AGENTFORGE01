import os
import threading
from datetime import datetime, timezone

from state import SourceRecord
from tools.web_search import search_web
from tools.academic_search import search_arxiv
from tools.pdf_parser import parse_pdf

# In-memory handoff from Discovery -> Extraction so state.py stays lightweight & frozen.
# Maps source_id -> {"sq_id": str, "question": str, "chunks": [{"location": str, "text": str}], "extracted": bool}
RAW_CONTENT_CACHE: dict[str, dict] = {}
_ID_LOCK = threading.Lock()


def _next_source_id(existing_ids: set[str]) -> str:
    """Thread-safe generator for sequential source IDs: S1, S2, S3..."""
    with _ID_LOCK:
        num = len(existing_ids) + 1
        while f"S{num}" in existing_ids:
            num += 1
        sid = f"S{num}"
        existing_ids.add(sid)
        return sid


def run_discovery(state: dict) -> dict:
    """
    Node 2 (Phase 2 Linear): Queries web, academic, and PDF tools for pending sub-questions.
    Returns ONLY 'sources' and 'audit_events'.
    """
    existing_sources: list[SourceRecord] = state.get("sources", [])
    existing_ids = {s.source_id for s in existing_sources}
    seen_urls = {s.url_or_path for s in existing_sources if s.url_or_path}
    pdf_paths: list[str] = state.get("uploaded_pdf_paths", [])

    # Supports both linear state (research_plan) and future Send workers (current_sq)
    if "current_sq" in state and state["current_sq"] is not None:
        target_sqs = [state["current_sq"]]
    else:
        target_sqs = [
            sq for sq in state.get("research_plan", []) if sq.status != "completed"
        ]

    new_sources: list[SourceRecord] = []
    events: list[dict] = []

    for sq in target_sqs:
        # 1. Web Search (Tavily)
        if "web" in sq.target_sources:
            web_hits = search_web(sq.question, max_results=3)
            for hit in web_hits:
                url = hit.get("url_or_path", "")
                if hit["fetch_status"] != "ok":
                    events.append(
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "node": "discovery",
                            "event": "tool_failed",
                            "details": f"{sq.sq_id} web search failed: {hit.get('error')}",
                        }
                    )
                    continue
                if not url or url in seen_urls:
                    continue

                seen_urls.add(url)
                sid = _next_source_id(existing_ids)
                new_sources.append(
                    SourceRecord(
                        source_id=sid,
                        title=hit.get("title") or "Untitled Web Source",
                        url_or_path=url,
                        source_type="web",
                        authority_tier=2,
                        published_date=hit.get("published_date"),
                        fetch_status="ok",
                    )
                )
                RAW_CONTENT_CACHE[sid] = {
                    "sq_id": sq.sq_id,
                    "question": sq.question,
                    "chunks": [{"location": url, "text": hit.get("content", "")}],
                    "extracted": False,
                }

        # 2. Academic Search (arXiv)
        if "academic" in sq.target_sources:
            arxiv_hits = search_arxiv(sq.question, max_results=2)
            for hit in arxiv_hits:
                url = hit.get("url_or_path", "")
                if hit["fetch_status"] != "ok":
                    events.append(
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "node": "discovery",
                            "event": "tool_failed",
                            "details": f"{sq.sq_id} arXiv search failed: {hit.get('error')}",
                        }
                    )
                    continue
                if not url or url in seen_urls:
                    continue

                seen_urls.add(url)
                sid = _next_source_id(existing_ids)
                new_sources.append(
                    SourceRecord(
                        source_id=sid,
                        title=hit.get("title") or "Untitled Paper",
                        url_or_path=url,
                        source_type="academic",
                        authority_tier=1,
                        published_date=hit.get("published_date"),
                        fetch_status="ok",
                    )
                )
                RAW_CONTENT_CACHE[sid] = {
                    "sq_id": sq.sq_id,
                    "question": sq.question,
                    "chunks": [{"location": f"Abstract ({url})", "text": hit.get("content", "")}],
                    "extracted": False,
                }

        # 3. Local PDFs (PyMuPDF)
        if "pdf" in sq.target_sources and pdf_paths:
            for path in pdf_paths:
                if path in seen_urls:
                    continue
                pages = parse_pdf(path)
                if not pages or pages[0].get("fetch_status") != "ok":
                    err = pages[0].get("error") if pages else "No readable pages"
                    events.append(
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "node": "discovery",
                            "event": "tool_failed",
                            "details": f"{sq.sq_id} PDF failed ({path}): {err}",
                        }
                    )
                    continue

                seen_urls.add(path)
                sid = _next_source_id(existing_ids)
                new_sources.append(
                    SourceRecord(
                        source_id=sid,
                        title=os.path.basename(path),
                        url_or_path=path,
                        source_type="pdf",
                        authority_tier=1,
                        published_date=None,
                        fetch_status="ok",
                    )
                )
                RAW_CONTENT_CACHE[sid] = {
                    "sq_id": sq.sq_id,
                    "question": sq.question,
                    "chunks": [
                        {"location": f"Page {p['page_num']}", "text": p["text"]}
                        for p in pages[:8]  # Cap pages per pass to control token budget
                    ],
                    "extracted": False,
                }

    events.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "node": "discovery",
            "event": "sources_discovered",
            "details": f"Discovered {len(new_sources)} new sources across {len(target_sqs)} sub-question(s).",
        }
    )

    return {
        "sources": new_sources,
        "audit_events": events,
    }