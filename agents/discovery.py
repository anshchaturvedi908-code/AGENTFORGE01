import os
import threading
from datetime import datetime, timezone
from langchain_google_genai import ChatGoogleGenerativeAI

from config import FAST_MODEL
from state import SourceRecord, SubQuestion
from tools.web_search import search_web
from tools.academic_search import search_arxiv
from tools.pdf_parser import parse_pdf

# In-memory handoff from Discovery -> Extraction so state.py stays lightweight & frozen.
# In-memory handoff from Discovery -> Extraction so state.py stays lightweight & frozen.
RAW_CONTENT_CACHE: dict[str, dict] = {}
_ALLOCATED_SOURCE_IDS: set[str] = set()
_ALLOCATED_URLS: set[str] = set()
_ID_LOCK = threading.Lock()


def reset_discovery_runtime() -> None:
    """Clears in-memory caches at the start of a new research run (iteration_count == 0)."""
    with _ID_LOCK:
        RAW_CONTENT_CACHE.clear()
        _ALLOCATED_SOURCE_IDS.clear()
        _ALLOCATED_URLS.clear()


def _next_source_id(existing_ids: set[str]) -> str:
    """Thread-safe generator for sequential source IDs across parallel Send workers."""
    with _ID_LOCK:
        used = _ALLOCATED_SOURCE_IDS | existing_ids
        num = len(used) + 1
        while f"S{num}" in used:
            num += 1
        sid = f"S{num}"
        _ALLOCATED_SOURCE_IDS.add(sid)
        existing_ids.add(sid)
        return sid


def _claim_url(url: str, seen_urls: set[str]) -> bool:
    """Thread-safe URL deduplication across parallel Send workers. Returns True if newly claimed."""
    with _ID_LOCK:
        if not url or url in seen_urls or url in _ALLOCATED_URLS:
            return False
        seen_urls.add(url)
        _ALLOCATED_URLS.add(url)
        return True


def _broaden_query(question: str) -> str:
    """Uses FAST_MODEL to simplify an overly narrow or failed query into broad search keywords."""
    try:
        llm = ChatGoogleGenerativeAI(model=FAST_MODEL)
        prompt = (
            "Rewrite this research question into a shorter, broader 4-to-7 word search query "
            "using only core keywords (no quotes, no punctuation, no explanations):\n"
            f"{question}"
        )
        response = llm.invoke(prompt)
        broad = (response.text or "").strip().replace('"', "")
        return broad if broad else " ".join(question.split()[:6])
    except Exception:
        # Deterministic fallback if LLM call itself fails
        return " ".join(question.split()[:6])


def _register_hits(
    hits: list[dict],
    sq: SubQuestion,
    source_type: str,
    seen_urls: set[str],
    existing_ids: set[str],
    fetch_status: str = "ok",
) -> list[SourceRecord]:
    """Converts raw web/arXiv tool dicts into typed SourceRecords and populates RAW_CONTENT_CACHE."""
    records: list[SourceRecord] = []
    authority_tier = 1 if source_type == "academic" else 2

    for hit in hits:
        if hit.get("fetch_status") != "ok":
            continue
        url = hit.get("url_or_path", "")
        if not _claim_url(url, seen_urls):
            continue
        sid = _next_source_id(existing_ids)
        records.append(
            SourceRecord(
                source_id=sid,
                title=hit.get("title") or f"Untitled {source_type.title()} Source",
                url_or_path=url,
                source_type=source_type,
                authority_tier=authority_tier,
                published_date=hit.get("published_date"),
                fetch_status=fetch_status,
            )
        )
        location = f"Abstract ({url})" if source_type == "academic" else url
        RAW_CONTENT_CACHE[sid] = {
            "sq_id": sq.sq_id,
            "question": sq.question,
            "chunks": [{"location": location, "text": hit.get("content", "")}],
            "extracted": False,
        }
    return records


def _run_fallback_router(
    sq: SubQuestion,
    failed_channel: str,
    reason: str,
    seen_urls: set[str],
    existing_ids: set[str],
    events: list[dict],
) -> list[SourceRecord]:
    """
    Fallback Router:
    1) Broadens query once and retries the same channel (for web/academic).
    2) If still 0 hits (or if a local PDF failed), swaps channel (web <-> academic, pdf -> web).
    Marks all recovered sources with fetch_status='fallback_used' and logs recovery in audit_events.
    """
    broad_query = _broaden_query(sq.question)
    recovered: list[SourceRecord] = []
    strategy_used = ""

    # Strategy 1: Broaden query on the same channel (for web or academic)
    if failed_channel == "web":
        hits = search_web(broad_query, max_results=3)
        recovered = _register_hits(
            hits, sq, "web", seen_urls, existing_ids, fetch_status="fallback_used"
        )
        strategy_used = f"broadened web query ('{broad_query}')"
    elif failed_channel == "academic":
        hits = search_arxiv(broad_query, max_results=2)
        recovered = _register_hits(
            hits, sq, "academic", seen_urls, existing_ids, fetch_status="fallback_used"
        )
        strategy_used = f"broadened arXiv query ('{broad_query}')"

    # Strategy 2: Swap source channel if Strategy 1 got 0 hits OR if PDF failed
    if not recovered:
        if failed_channel in ("academic", "pdf"):
            hits = search_web(broad_query, max_results=3)
            recovered = _register_hits(
                hits, sq, "web", seen_urls, existing_ids, fetch_status="fallback_used"
            )
            strategy_used = f"swapped {failed_channel} -> web ('{broad_query}')"
        elif failed_channel == "web":
            hits = search_arxiv(broad_query, max_results=2)
            recovered = _register_hits(
                hits, sq, "academic", seen_urls, existing_ids, fetch_status="fallback_used"
            )
            strategy_used = f"swapped web -> academic ('{broad_query}')"

    events.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "node": "discovery",
            "event": "fallback_triggered",
            "details": (
                f"{sq.sq_id} [{failed_channel}] failed ({reason}). "
                f"Fallback Router {strategy_used} -> recovered {len(recovered)} source(s)."
            ),
        }
    )
    return recovered


def run_discovery(state: dict) -> dict:
    """
    Node 2 (Phase 3): Queries web, academic, and PDF tools for pending sub-questions,
    with automatic Fallback Router recovery on tool failure or 0 hits.
    Returns ONLY 'sources' and 'audit_events'.
    """
    existing_sources: list[SourceRecord] = state.get("sources", [])
    existing_ids = {s.source_id for s in existing_sources}
    seen_urls = {s.url_or_path for s in existing_sources if s.url_or_path}
    pdf_paths: list[str] = state.get("uploaded_pdf_paths", [])

    # Supports both linear state (research_plan) and Phase 4 Send workers (current_sq)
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
            failed_err = next(
                (h.get("error") for h in web_hits if h.get("fetch_status") != "ok"), None
            )
            added = _register_hits(web_hits, sq, "web", seen_urls, existing_ids)
            if added:
                new_sources.extend(added)
            else:
                reason = failed_err or "0 relevant web results"
                new_sources.extend(
                    _run_fallback_router(sq, "web", reason, seen_urls, existing_ids, events)
                )

        # 2. Academic Search (arXiv)
        if "academic" in sq.target_sources:
            arxiv_hits = search_arxiv(sq.question, max_results=2)
            failed_err = next(
                (h.get("error") for h in arxiv_hits if h.get("fetch_status") != "ok"), None
            )
            added = _register_hits(arxiv_hits, sq, "academic", seen_urls, existing_ids)
            if added:
                new_sources.extend(added)
            else:
                reason = failed_err or "0 relevant arXiv papers"
                new_sources.extend(
                    _run_fallback_router(sq, "academic", reason, seen_urls, existing_ids, events)
                )

        # 3. Local PDFs (PyMuPDF)
        if "pdf" in sq.target_sources:
            pdf_ok_count = 0
            last_pdf_err = "no uploaded PDF paths"

            for path in pdf_paths:
                if path in seen_urls:
                    pdf_ok_count += 1
                    continue
                pages = parse_pdf(path)
                if not pages or pages[0].get("fetch_status") != "ok":
                    last_pdf_err = pages[0].get("error") if pages else "empty PDF"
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
                        for p in pages[:8]
                    ],
                    "extracted": False,
                }
                pdf_ok_count += 1

            # Trigger Fallback Router if all local PDFs failed or were unreadable
            if pdf_ok_count == 0:
                new_sources.extend(
                    _run_fallback_router(sq, "pdf", last_pdf_err, seen_urls, existing_ids, events)
                )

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