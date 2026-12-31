import os
import fitz  # PyMuPDF


def parse_pdf(file_path: str) -> list[dict]:
    """
    Extract text page-by-page from a local PDF file using PyMuPDF.
    Each returned dict includes 'page_num' (1-indexed) and 'text'.
    Never crashes on missing or corrupted files.
    """
    if not os.path.exists(file_path):
        return [
            {
                "page_num": 0,
                "text": "",
                "url_or_path": file_path,
                "source_type": "pdf",
                "fetch_status": "failed",
                "error": f"File not found: {file_path}",
            }
        ]

    try:
        pages: list[dict] = []
        with fitz.open(file_path) as doc:
            for idx, page in enumerate(doc, start=1):
                page_text = page.get_text("text").strip()
                if page_text:
                    pages.append(
                        {
                            "page_num": idx,
                            "text": page_text,
                            "url_or_path": file_path,
                            "source_type": "pdf",
                            "fetch_status": "ok",
                            "error": None,
                        }
                    )
        return pages

    except Exception as e:
        return [
            {
                "page_num": 0,
                "text": "",
                "url_or_path": file_path,
                "source_type": "pdf",
                "fetch_status": "failed",
                "error": str(e),
            }
        ]
    