from datetime import datetime

from tools.duckduckgo_tool import get_recent_news
from models.sentiment_model import analyze_news_sentiment


def _headline(item: dict) -> dict:
    """Quoted source text: shown exactly as published, with source and date. Never scrubbed."""
    raw_date = item.get("date") or ""
    try:
        date = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00")).strftime("%d %b %Y")
    except ValueError:
        date = str(raw_date)[:10] or None
    return {
        "title": (item.get("title") or "").strip(),
        "source": item.get("source") or "web search",
        "date": date,
        "url": item.get("url") or item.get("href"),
    }


def _is_date(text) -> bool:
    try:
        datetime.strptime(str(text), "%d %b %Y")
        return True
    except ValueError:
        return False


def analyze_sentiment(ticker: str) -> dict:
    """News Sentiment Agent: counts positive / neutral / negative recent headlines (no score)."""
    fetched_on = datetime.now().strftime("%d %B %Y")
    query = f"{ticker} stock news last 7 days"
    news_items = get_recent_news(query, max_results=8)

    # If no results and it's an Indian ticker, try without the .NS suffix
    if not news_items and ticker.endswith(".NS"):
        clean_ticker = ticker.replace(".NS", "")
        fallback_query = f"{clean_ticker} stock news India"
        print(f"No news for {ticker}, trying fallback: {fallback_query}")
        news_items = get_recent_news(fallback_query, max_results=8)

    if not news_items:
        return {
            "agent": "sentiment",
            "ticker": ticker,
            "articles": 0,
            "sentiment_breakdown": {"positive": 0, "neutral": 0, "negative": 0},
            "summary": None,
            "headlines": [],
            "fetched_on": fetched_on,
            "source": "public news (DuckDuckGo search)",
        }

    analysis = analyze_news_sentiment(ticker, news_items)
    parsed = [_headline(i) for i in news_items]
    headlines = [h for h in parsed[:5] if h["title"]]
    # The search does not reliably limit by date, so report the actual date range of what was found
    dated = sorted(datetime.strptime(h["date"], "%d %b %Y") for h in parsed if _is_date(h["date"]))
    date_range = (f"{dated[0]:%d %b %Y} to {dated[-1]:%d %b %Y}" if len(dated) > 1
                  else f"{dated[0]:%d %b %Y}" if dated else None)

    return {
        "agent": "sentiment",
        "ticker": ticker,
        "articles": len(news_items),
        "sentiment_breakdown": {
            "positive": analysis.get("positive", 0),
            "neutral": analysis.get("neutral", 0),
            "negative": analysis.get("negative", 0),
        },
        "classified": analysis.get("classified", False),
        "summary": analysis.get("summary"),  # LLM-written, already scrubbed (None if dropped)
        "headlines": headlines,
        "article_dates": date_range,
        "fetched_on": fetched_on,
        "source": "public news (DuckDuckGo search)",
    }
