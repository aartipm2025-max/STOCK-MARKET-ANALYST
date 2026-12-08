try:
    # The package was renamed from `duckduckgo_search` to `ddgs`
    from ddgs import DDGS
except ImportError:  # pragma: no cover - legacy fallback
    from duckduckgo_search import DDGS


def get_recent_news(query: str, max_results: int = 15, timelimit: str = "m") -> list:
    """Fetch recent news articles with DuckDuckGo news search.

    timelimit: 'd' / 'w' / 'm' / 'y' (search-side filter; not strict, so callers must
    still drop old or undated articles). Only the news search is used: general web
    results carry no publication date, so their freshness cannot be verified.
    """
    try:
        return list(DDGS().news(query, max_results=max_results, timelimit=timelimit) or [])
    except Exception as e:
        print(f"Error fetching news for {query}: {e}")
        return []
