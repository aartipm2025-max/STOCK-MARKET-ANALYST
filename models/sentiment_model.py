from langchain_core.prompts import PromptTemplate
from utils.llm_utils import invoke_with_failover, extract_json
from utils.compliance import LLM_RULES, scrub_llm_text
from utils.logger import get_logger

logger = get_logger("sentiment_model")

TONES = ("positive", "neutral", "negative")


def _empty(n: int) -> dict:
    return {"tones": [None] * n, "positive": 0, "neutral": 0, "negative": 0, "classified_count": 0,
            "summary": None, "classified": False}


def analyze_news_sentiment(ticker: str, news_items: list) -> dict:
    """Classify each headline as positive / neutral / negative with an LLM (one tone per headline, no score).

    The counts are derived from the per-headline tones, so they always refer to exactly the articles
    passed in: "tones" has one entry per item (None = not classified).
    """
    n = len(news_items or [])
    if not n:
        return _empty(0)

    # Keep the prompt small: Groq's free tier allows only ~8k tokens/minute
    news_text = "\n\n".join(f"[{i + 1}] Headline: {item.get('title', '')}\nSnippet: {(item.get('body') or '')[:200]}"
                            for i, item in enumerate(news_items))

    template = """
### NEWS TONE CLASSIFIER PROMPT
Read the following {n} numbered news articles regarding {ticker}.
Classify EACH headline as either: positive, neutral, or negative (the tone of the news for the company).

{rules}

Articles:
{news_text}

Output MUST be a single JSON object (STRICT JSON ONLY, NO PREAMBLE):
{{
    "tones": ["<tone of article 1>", "<tone of article 2>", ...],
    "summary": "<2 neutral sentences describing what the news is about. No opinion on the stock.>"
}}
"tones" must have exactly {n} entries, in the same order as the articles.
"""
    prompt = PromptTemplate(template=template, input_variables=["ticker", "news_text", "rules", "n"])

    try:
        response = invoke_with_failover(prompt, {"ticker": ticker, "news_text": news_text, "rules": LLM_RULES, "n": n},
                                        temperature=0)
        logger.info(f"News tone response for {ticker} received.")
        result = extract_json(response.content)
        raw = result.get("tones") if isinstance(result.get("tones"), list) else []
        tones = [(t.strip().lower() if isinstance(t, str) and t.strip().lower() in TONES else None)
                 for t in (raw + [None] * n)[:n]]
        counts = {k: sum(1 for t in tones if t == k) for k in TONES}
        m = sum(counts.values())
        return {"tones": tones, **counts, "classified_count": m, "classified": m > 0,
                "summary": scrub_llm_text(result.get("summary"), context=f"news_summary:{ticker}")}
    except Exception as e:
        logger.error(f"Error during news tone classification for {ticker}: {e}")
        return _empty(n)
