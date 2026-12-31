import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()


def search_web(query: str, max_results: int = 5) -> list[dict]:
    """
    Search the web using Tavily and return normalized source dictionaries.
    Never raises an unhandled exception; returns a 'failed' record on error.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return [
            {
                "title": "",
                "url_or_path": "",
                "content": "",
                "published_date": None,
                "source_type": "web",
                "fetch_status": "failed",
                "error": "Missing TAVILY_API_KEY in environment.",
            }
        ]

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth="basic",
        )

        results: list[dict] = []
        for item in response.get("results", []):
            results.append(
                {
                    "title": item.get("title", "Untitled"),
                    "url_or_path": item.get("url", ""),
                    "content": item.get("content", ""),
                    "published_date": item.get("published_date"),
                    "source_type": "web",
                    "fetch_status": "ok",
                    "error": None,
                }
            )
        return results

    except Exception as e:
        # Never crash the graph; flag the failure for Discovery's Fallback Router
        return [
            {
                "title": "",
                "url_or_path": "",
                "content": "",
                "published_date": None,
                "source_type": "web",
                "fetch_status": "failed",
                "error": str(e),
            }
        ]
    