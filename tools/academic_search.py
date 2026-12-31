import arxiv


def search_arxiv(query: str, max_results: int = 3) -> list[dict]:
    """
    Search arXiv for academic papers and return normalized source dictionaries.
    Never raises an unhandled exception; returns a 'failed' record on error.
    """
    try:
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        results: list[dict] = []
        for paper in client.results(search):
            pub_date = paper.published.strftime("%Y-%m-%d") if paper.published else None
            results.append(
                {
                    "title": paper.title.strip(),
                    "url_or_path": paper.entry_id,
                    "content": paper.summary.strip(),
                    "published_date": pub_date,
                    "source_type": "academic",
                    "fetch_status": "ok",
                    "error": None,
                }
            )
        return results

    except Exception as e:
        return [
            {
                "title": "",
                "url_or_path": "",
                "content": "",
                "published_date": None,
                "source_type": "academic",
                "fetch_status": "failed",
                "error": str(e),
            }
        ]
    