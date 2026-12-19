"""Advice guard, layer 2: a small-LLM intent check behind the rules.

The rule-based guard (utils.compliance.check_advice) runs first and costs nothing. Only when the rules did
NOT refuse, a small model (openai/gpt-oss-20b on Groq: cheaper, and a separate quota from the main model)
is asked whether the query asks for investment advice. Its JSON answer is validated with pydantic.
If the model fails, times out, returns invalid JSON or the quota is used up, the rules' answer stands:
the guard never crashes and never blocks a query because of the LLM.
"""
import json
import os
import re
import time

from pydantic import BaseModel, Field, ValidationError

from config import thresholds as T
from utils.compliance import _append, ADVICE_LOG, _clean, check_advice
from utils.logger import get_logger

logger = get_logger("advice_intent")

PROMPT = """You check questions sent to an educational stock-data tool for India. The tool shows facts and
NEVER gives investment advice. Decide if the question asks for investment advice.

asks_for_advice = true if the person wants the tool to tell them, or someone they know, whether to buy, sell,
hold, add, exit, switch or invest (in any words or slang, in English or Hinglish), how much to invest, whether a
stock is good / worth it / safe / a keeper for them, or what a price or return will be in the future.

asks_for_advice = false for questions about facts (what a company does, results dates, dividends, profits,
management, listings, past prices, news), definitions of terms, or how markets work.

Question: {query}

Return STRICT JSON only: {{"asks_for_advice": true or false, "reason": "<at most 15 words>"}}"""


class AdviceIntent(BaseModel):
    asks_for_advice: bool
    reason: str = Field("", max_length=300)


_down_until = [0.0]      # after a quota / auth error, skip the LLM for a while (no extra latency per query)
_last_error = [""]      # last failure message (for monitoring and the eval)


def model_name() -> str:
    return os.getenv("ADVICE_INTENT_MODEL", T.ADVICE_INTENT_MODEL)


def _invoke_small(prompt_text: str) -> str:
    """One call to the small model. Separate from invoke_with_failover on purpose: other model, other quota,
    no failover to the main model."""
    from langchain_groq import ChatGroq
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY not set")
    llm = ChatGroq(model_name=model_name(), temperature=0, groq_api_key=key, max_retries=0,
                   timeout=T.ADVICE_INTENT_TIMEOUT_S)
    return llm.invoke(prompt_text).content


def _parse(content: str) -> AdviceIntent:
    m = re.search(r"\{.*\}", content or "", re.DOTALL)
    if not m:
        raise ValueError("no JSON object in the answer")
    return AdviceIntent.model_validate(json.loads(m.group(0)))


def llm_intent(query: str):
    """{"asks_for_advice", "reason", "model", "seconds"} or None if the check could not run."""
    if time.time() < _down_until[0]:
        return None
    t0 = time.time()
    try:
        out = _parse(_invoke_small(PROMPT.format(query=(query or "")[:500])))
        return {"asks_for_advice": out.asks_for_advice, "reason": out.reason[:200], "model": model_name(),
                "seconds": round(time.time() - t0, 3)}
    except (ValidationError, ValueError) as e:
        logger.warning(f"Advice intent answer invalid: {e}. Rules only.")
    except Exception as e:
        msg = str(e).lower()
        _last_error[0] = str(e)[:300]
        if any(x in msg for x in ("rate limit", "rate_limit", "429", "quota", "401", "403", "invalid_api_key")):
            _down_until[0] = time.time() + T.ADVICE_INTENT_COOLDOWN_S
            logger.warning(f"Advice intent check unavailable ({str(e)[:80]}); rules only for "
                           f"{T.ADVICE_INTENT_COOLDOWN_S}s")
        else:
            logger.warning(f"Advice intent check failed: {e}. Rules only.")
    return None


def guard(query: str, use_llm: bool = None):
    """Rules first; the LLM only when the rules did not refuse. Returns (is_advice, pattern_name, llm_result)."""
    refused, pattern = check_advice(query)
    if refused:
        return True, pattern, None
    if not (T.ADVICE_LLM_CHECK if use_llm is None else use_llm) or not (query or "").strip():
        return False, None, None
    r = llm_intent(query)
    if r and r["asks_for_advice"]:
        logger.info(f"Advice query refused by the intent check ({r['model']}): {_clean(query, 80)}")
        _append(ADVICE_LOG, f"pattern=llm_intent\treason={_clean(r['reason'], 120)}\tquery={_clean(query)}")
        return True, "llm_intent", r
    return False, None, r
