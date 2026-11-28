from langchain_core.prompts import PromptTemplate
from utils.llm_utils import invoke_with_failover, extract_json
from utils.compliance import LLM_RULES, scrub_llm_text
from utils.logger import get_logger

logger = get_logger("sentiment_model")


def _count(v) -> int:
    try:
        return max(int(v), 0)
    except (TypeError, ValueError):
        return 0


def analyze_news_sentiment(ticker: str, news_items: list) -> dict:
    """Classify recent headlines as positive / neutral / negative with an LLM (counts only, no score)."""
    if not news_items:
        return {"positive": 0, "neutral": 0, "negative": 0, "summary": None, "classified": False}

    # Keep the prompt small: Groq's free tier allows only ~8k tokens/minute
    news_text = "\n\n".join([f"Headline: {item.get('title', '')}\nSnippet: {(item.get('body') or '')[:200]}" for item in news_items[:8]])

    template = """
### NEWS TONE CLASSIFIER PROMPT
Read the following news articles regarding {ticker}.
Classify each headline as either: positive, neutral, or negative (the tone of the news for the company).

{rules}

Articles:
{news_text}

Output MUST be a single JSON object (STRICT JSON ONLY, NO PREAMBLE):
{{
    "positive": <count>,
    "neutral": <count>,
    "negative": <count>,
    "summary": "<2 neutral sentences describing what the news is about. No opinion on the stock.>"
}}
"""
    prompt = PromptTemplate(template=template, input_variables=["ticker", "news_text", "rules"])

    try:
        response = invoke_with_failover(prompt, {"ticker": ticker, "news_text": news_text, "rules": LLM_RULES}, temperature=0)
        logger.info(f"News tone response for {ticker} received.")
        result = extract_json(response.content)
        return {
            "positive": _count(result.get("positive")),
            "neutral": _count(result.get("neutral")),
            "negative": _count(result.get("negative")),
            "summary": scrub_llm_text(result.get("summary"), context=f"news_summary:{ticker}"),
            "classified": True,
        }
    except Exception as e:
        logger.error(f"Error during news tone classification for {ticker}: {e}")
        return {"positive": 0, "neutral": 0, "negative": 0, "summary": None, "classified": False}
