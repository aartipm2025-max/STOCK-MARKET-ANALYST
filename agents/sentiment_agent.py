from datetime import datetime, timedelta, timezone

from config import thresholds as T
from tools.duckduckgo_tool import get_recent_news
from models.sentiment_model import analyze_news_sentiment

SOURCE = "public news (DuckDuckGo news search)"


def _published(item: dict):
    """Publication datetime (UTC) of a news item, or None if missing / unparseable."""
    raw = item.get("date")
    if not raw:
        return None
    try:
        d = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _headline(item: dict, published) -> dict:
    """Quoted source text: shown exactly as published, with source and date. Never scrubbed."""
    return {
        "title": (item.get("title") or "").strip(),
        "source": item.get("source") or "news search",
        "date": published.strftime("%d %b %Y"),
        "url": item.get("url") or item.get("href"),
    }


def fresh_news(items: list, now: datetime = None, days: int = T.NEWS_WINDOW_DAYS) -> list:
    """Keep only items published within the last `days` days. Undated items are dropped."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    out = []
    for it in items or []:
        p = _published(it)
        if p is not None and cutoff <= p <= now + timedelta(days=1):
            out.append((it, p))
    return out


def analyze_sentiment(ticker: str) -> dict:
    """News Sentiment Agent: counts positive / neutral / negative headlines from the last 30 days (no score)."""
    fetched_on = datetime.now().strftime("%d %B %Y")
    news_items = get_recent_news(f"{ticker} stock news", max_results=10)
    kept = fresh_news(news_items)

    if not kept and ticker.endswith(".NS"):
        fallback = get_recent_news(f"{ticker.replace('.NS', '')} share news India", max_results=10)
        kept = fresh_news(fallback)

    base = {
        "agent": "sentiment",
        "ticker": ticker,
        "window_days": T.NEWS_WINDOW_DAYS,
        "fetched_on": fetched_on,
        "source": SOURCE,
        "status": "ok",
    }
    if not any((it.get("title") or "").strip() for it, _ in kept):
        return {**base, "articles": 0, "classified": False,
                "sentiment_breakdown": {"positive": 0, "neutral": 0, "negative": 0},
                "summary": None, "headlines": [], "article_dates": None,
                "note": f"No news found in the last {T.NEWS_WINDOW_DAYS} days"}

    # One set of articles everywhere: the newest NEWS_MAX_ARTICLES with a title are counted,
    # classified and listed - the same items, so every number on screen agrees.
    kept = [(it, p) for it, p in kept if (it.get("title") or "").strip()]
    kept.sort(key=lambda x: x[1], reverse=True)
    kept = kept[:T.NEWS_MAX_ARTICLES]
    items = [it for it, _ in kept]
    analysis = analyze_news_sentiment(ticker, items)
    tones = (analysis.get("tones") or []) + [None] * len(items)
    dates = [p for _, p in kept]
    return {
        **base,
        "articles": len(items),
        "sentiment_breakdown": {
            "positive": analysis.get("positive", 0),
            "neutral": analysis.get("neutral", 0),
            "negative": analysis.get("negative", 0),
        },
        "classified": analysis.get("classified", False),
        "classified_count": analysis.get("classified_count", 0),
        "summary": analysis.get("summary"),  # LLM-written, already scrubbed (None if dropped)
        "headlines": [{**_headline(it, p), "tone": tone} for (it, p), tone in zip(kept, tones)],
        "article_dates": (f"{min(dates):%d %b %Y} to {max(dates):%d %b %Y}" if len(dates) > 1
                          else f"{dates[0]:%d %b %Y}"),
        "latest_article": max(dates).strftime("%d %B %Y"),
    }
