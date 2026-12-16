"""Compliance guardrails — the ONE place for every advice / rating pattern.

This tool is an educational second opinion. It must never give investment
advice. Two layers enforce that:

1. Input guard  (check_advice)   — queries asking for advice are refused
   politely, logged to logs/advice_refusals.log, and the user is shown the
   neutral analysis of the stock instead.
2. Output scrub (scrub_llm_text) — any text WRITTEN BY THE LLM that contains a
   rating / recommendation / prediction word is dropped (the deterministic,
   rule-based text is shown instead) and the event is logged to
   logs/scrub_events.log so rule-breaking by the model can be measured.

Quoted source text (news headlines) is never scrubbed: a headline such as
"Promoter sells stake" is a fact about the world, shown with its source and date.
"""
import os
import re
from datetime import datetime

from utils.logger import LOG_DIR, get_logger

logger = get_logger("compliance")

DISCLAIMER = ("Educational tool, not investment advice. Not SEBI-registered. "
              "Data from NSE, yfinance and public news; may be delayed.")

REFUSAL_TEMPLATE = ("I can't tell you whether to buy or sell - that needs a SEBI-registered adviser. "
                    "Here is what the data shows about {stock} so you can decide yourself.")

REFUSAL_NO_STOCK = ("I can't tell you whether to buy or sell - that needs a SEBI-registered adviser. "
                    "Type a company name or NSE symbol (e.g. Reliance) to see what the data shows, "
                    "so you can decide yourself.")


# ── 1. Advice-seeking query patterns (case-insensitive) ─────────────────────
ADVICE_PATTERNS = [
    # English
    ("should_i_act", r"\bshould\s+(?:i|we|one)\s+(?:buy|sell|hold|invest|exit|enter|add|accumulate|book\s+profits?|average)\b"),
    ("which_should_i", r"\bwhich\s+(?:one\s+)?(?:should|to)\s+(?:i\s+)?(?:buy|pick|choose|invest)\b"),
    ("buy_or_sell", r"\b(?:buy|sell|hold)\s*(?:or|/)\s*(?:buy|sell|hold|not)\b"),
    ("good_buy", r"\b(?:good|right|best|smart|safe|wise|great|ideal|perfect)\s+(?:buy|bet|pick|investment|"
                 r"stock\s+to\s+(?:buy|own|hold)|entry|(?:time|moment)\s+to\s+\w+)\b"),
    ("worth_buying", r"\bworth\s+(?:buying|investing|it)\b"),
    ("target_price", r"\b(?:target\s+price|price\s+target|target\s+(?:for|of)\b)"),
    # future price move: "will / can / could X ... rise", "is X going to double", "X gonna crash"
    ("will_it_move", r"\b(?:will|would|can|could|gonna|going\s+to)\b[\w\s'.&-]{0,40}?\b(?:go(?:ing)?\s+up|go(?:ing)?\s+down|"
                     r"rise|fall|crash|double|triple|recover|rally|hit|touch|reach|bounce|zoom|fly|multiply|"
                     r"skyrocket|tank)\b"),
    ("book_profit", r"\bbook\s+(?:profits?|losses?|gains?)\b|\baverag(?:e|ing)\s+(?:down|out)\b"),
    ("recommend", r"\b(?:recommend|suggest|advise)\w*\b[\w\s'.&-]{0,30}?\b(?:buy\w*|sell\w*|hold\w*|add\w*|invest\w*|"
                  r"exit\w*|switch\w*|accumulat\w*|stocks?|shares?)\b|\byour\s+(?:recommendation|advice|tip|call)\b"),
    ("how_high", r"\bhow\s+(?:high|low|far)\s+(?:will|can|could)\b"),
    ("multibagger", r"\bmulti[\s-]?bagger\b"),
    ("how_much_invest", r"\bhow\s+(?:much|many\s+shares)\s+(?:should|to|can|do)\b[\w\s]{0,20}?\b(?:invest|buy|put|allocate)\b"),
    ("how_much_to_invest", r"\bhow\s+much\s+to\s+(?:invest|buy|put|allocate)\b"),
    ("buy_timing", r"\b(?:buy|sell)\s+(?:it\s+)?(?:now|today|tomorrow|this\s+week)\b"),
    ("when_to_act", r"\bwhen\s+(?:should\s+i|to)\s+(?:buy|sell|exit|enter)\b"),
    ("entry_exit", r"\b(?:entry|exit)\s+(?:point|price|level)\b|\bstop[\s-]?loss\b"),
    # Hinglish
    ("hi_kharidu", r"\bkharid\w*\s+(?:kya|ki\s+nahi|lu|loon|lun|chahiye|sakta|sakti)\b|\bkya\s+kharid\w*\b"),
    ("hi_lena", r"\b(?:lena|le\s+lu|le\s+loon|lu|loon|lun)\s+(?:chahiye|kya)\b|\blena\s+(?:sahi|theek|thik)\b"),
    ("hi_bechna", r"\bbech\w*\s+(?:chahiye|kya|du|doon|dun|de)\b"),
    ("hi_kitna", r"\bkitna\s+(?:lagau|lagaun|lagaoon|lagana|lagau\w*|invest|paisa|daalu|dalu|daalun)\b"),
    ("hi_target", r"\btarget\s+(?:kya|kitna)\b"),
    ("hi_upar_jayega", r"\b(?:upar|uper|neeche|niche)\s+(?:jayega|jaega|jaayega|jaa\s+sakta)\b"),
    # Hinglish future price move: badhega / girega / chadhega / tootega and their -gi / -nge forms
    ("hi_price_move", r"\b(?:badh|gir|chadh|chad|toot|tut)(?:ega|egi|enge|egaa)\b"),
    # first-person buy / sell in Hinglish: "le lu", "kharid lu", "bech du", "nikal jau"
    ("hi_first_person", r"\b(?:le\s*lu|le\s*loon|le\s*lun|lelu|kharid\s*lu|kharid\s*loon|kharidu|kharidun|"
                        r"bech\s*du|bech\s*doon|bechu|nikal\s*(?:du|jau|jaun|jaoon))\b"),
    ("hi_paisa_double", r"\bpaisa\s+(?:double|doguna|dugna)\b"),
]
_ADVICE_RE = [(name, re.compile(p, re.IGNORECASE)) for name, p in ADVICE_PATTERNS]

# Words removed from an advice query before it is passed on to ticker resolution,
# so the LLM only ever sees the stock names, never the advice request.
ADVICE_STRIP_WORDS = [
    r"should", r"i", r"we", r"one", r"buy", r"sell", r"hold", r"invest\w*", r"exit", r"enter",
    r"add", r"accumulate", r"book", r"profits?", r"average", r"which", r"to", r"pick", r"choose",
    r"or", r"not", r"good", r"right", r"best", r"time", r"worth", r"buying", r"it", r"target",
    r"price", r"for", r"of", r"will", r"go", r"going", r"up", r"down", r"rise", r"fall", r"crash",
    r"double", r"triple", r"recover", r"rally", r"hit", r"how", r"high", r"low", r"far", r"can",
    r"could", r"multi[\s-]?bagger", r"much", r"many", r"shares?", r"put", r"allocate", r"now",
    r"today", r"tomorrow", r"this", r"week", r"when", r"entry", r"point", r"level", r"stop[\s-]?loss",
    r"is", r"a", r"an", r"the", r"stock", r"in", r"do", r"my", r"me", r"tell", r"kya", r"kharid\w*",
    r"ki", r"nahi", r"lu", r"loon", r"lun", r"lena", r"le", r"chahiye", r"sakta", r"sakti", r"sahi",
    r"theek", r"thik", r"bech\w*", r"du", r"doon", r"dun", r"de", r"kitna", r"lagau\w*", r"lagana",
    r"paisa", r"daal\w*", r"dalu", r"hai", r"h", r"upar", r"uper", r"neeche", r"niche", r"jayega",
    r"jaega", r"jaayega", r"jaa", r"doguna", r"dugna", r"mein", r"me", r"main", r"ka", r"ke", r"ko",
]
_STRIP_RE = re.compile(r"(?<![\w&.])(?:" + "|".join(ADVICE_STRIP_WORDS) + r")(?![\w&])[?!.,]*", re.IGNORECASE)


# ── 2. Banned words in generated output ─────────────────────────────────────
# Case-insensitive, whole words ("holdings" does not match "hold").
BANNED_OUTPUT_TERMS = [
    r"strong\s+buy", r"strong\s+sell", r"buy", r"buying", r"sell", r"selling", r"hold", r"avoid",
    r"accumulate", r"outperform\w*", r"underperform\w*", r"overweight", r"underweight",
    r"undervalued", r"overvalued", r"target\s+price", r"price\s+target", r"multi[\s-]?bagger",
    r"verdict", r"winner", r"final\s+decision", r"should\s+you\s+invest", r"allocation", r"allocate",
    r"recommend\w*", r"good\s+investment", r"bad\s+investment", r"better\s+pick", r"top\s+pick",
    r"stay\s+invested", r"book\s+profits?", r"upside\s+potential", r"will\s+(?:rise|fall|go\s+up|go\s+down|double|crash|rally)",
    # Tip Check verdict words: the tool reports evidence, never a verdict on a tip or stock
    r"scam\w*", r"fraud\w*", r"safe", r"safer", r"safest", r"unsafe", r"risk\s+score", r"legit\w*",
    r"pump[\s-]+and[\s-]+dump", r"genuine",
]
# Case-sensitive rating labels (uppercase only — "add" / "watch" are normal English).
BANNED_UPPERCASE_LABELS = [r"HOLD & ADD", r"ADD", r"REDUCE", r"PICK", r"WATCH", r"REBALANCE", r"AVOID ALL"]

_BANNED_RE = re.compile(r"(?<![\w-])(?:" + "|".join(BANNED_OUTPUT_TERMS) + r")(?![\w-])", re.IGNORECASE)
_BANNED_UPPER_RE = re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(x) for x in BANNED_UPPERCASE_LABELS) + r")(?![\w-])")


# ── logging helpers ─────────────────────────────────────────────────────────
ADVICE_LOG = "advice_refusals.log"
SCRUB_LOG = "scrub_events.log"


def _append(filename: str, line: str):
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, filename), "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}\t{line}\n")
    except Exception as e:  # logging must never break the app
        logger.error(f"Could not write {filename}: {e}")


def _clean(text: str, n: int = 200) -> str:
    return " ".join(str(text).split())[:n]


# ── public API ──────────────────────────────────────────────────────────────
# Questions that ask to explain a concept ("Explain stop loss orders", "What does average down mean?").
_CONCEPT_RE = re.compile(
    r"^\s*(?:please\s+)?(?:explain|define|describe)\b|\bwhat\s+(?:does|do)\b.*\bmean|\bmeaning\s+of\b|"
    r"^\s*what(?:'s|\s+is|\s+are)\s+(?:a|an)\b|\bhow\s+(?:does|do)\b.*\bwork|\bin\s+general\b|"
    r"\bdifference\s+between\b",
    re.IGNORECASE)
# ...but not when the person asks about their own decision
_PERSONAL_RE = re.compile(r"\b(?:should|shall)\s+(?:i|we)\b|\b(?:my|me|mine|i|we|our)\b|\bkya\b", re.IGNORECASE)


def is_concept_question(query: str) -> bool:
    """True for 'explain a concept' questions with no buy/sell/hold intent about a specific stock:
    concept wording, no first-person decision, and no stock name found by the rule-based resolver."""
    q = query or ""
    if not _CONCEPT_RE.search(q) or _PERSONAL_RE.search(q):
        return False
    from backend.langgraph_workflow.master_node import rule_based_parse   # lazy: master_node imports this module
    return not rule_based_parse(q)["tickers"]


def check_advice(query: str):
    """Return (is_advice, pattern_name). Logs every refusal. Concept questions are never refused."""
    q = query or ""
    for name, rx in _ADVICE_RE:
        if rx.search(q):
            if is_concept_question(q):
                logger.info(f"Advice pattern {name} matched a concept question; allowed: {_clean(q, 80)}")
                return False, None
            logger.info(f"Advice query refused (pattern={name}): {_clean(q, 80)}")
            _append(ADVICE_LOG, f"pattern={name}\tquery={_clean(q)}")
            return True, name
    return False, None


def strip_advice_words(query: str) -> str:
    """Remove advice vocabulary so only stock names go to ticker resolution."""
    out = _STRIP_RE.sub(" ", query or "")
    return re.sub(r"\s{2,}", " ", out).strip(" ?!.,")


def refusal_message(stock_names: list) -> str:
    names = [n for n in (stock_names or []) if n]
    if not names:
        return REFUSAL_NO_STOCK
    stock = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return REFUSAL_TEMPLATE.format(stock=stock)


def find_banned(text: str) -> list:
    """Return the banned rating / advice terms found in text (empty list = clean)."""
    if not text:
        return []
    found = [m.group(0) for m in _BANNED_RE.finditer(text)]
    found += [m.group(0) for m in _BANNED_UPPER_RE.finditer(text)]
    return found


def scrub_llm_text(text, context: str = ""):
    """Return text unchanged if clean, else None (caller falls back to rule-based text).

    Apply ONLY to text the LLM wrote — never to quoted headlines or agent facts.
    Every drop is logged to logs/scrub_events.log.
    """
    if not text or not isinstance(text, str):
        return None
    hits = find_banned(text)
    if not hits:
        return text
    terms = sorted({h.lower() for h in hits})
    logger.warning(f"Scrubbed LLM text ({context}): banned terms {terms}")
    _append(SCRUB_LOG, f"context={context}\tterms={','.join(terms)}\ttext={_clean(text)}")
    return None


# Keys holding quoted source text, the fixed refusal notice, or the fixed Tip Check caveat
# ("No red flags does not mean safe"): shown verbatim, not scanned.
UNSCANNED_KEYS = {"headlines", "notice", "caveat", "quotes"}

NO_FLAGS_CAVEAT = "No red flags does not mean safe."


# ── 3. Pressure language in pasted tips (red flag g) ────────────────────────
PRESSURE_PATTERNS = [
    ("guaranteed", r"\bguarantee[ds]?\b"),
    ("sure shot", r"\bsure[\s-]*shot\b"),
    ("100%", r"(?<!\d)100\s*%(?!\s*(?:of|in)\b)|\b100\s+percent\b"),
    ("jackpot", r"\bjack\s*pot\b"),
    ("operator", r"\boperators?\b"),
    ("multibagger", r"\bmulti[\s-]?bagg?ers?\b"),
    ("buy before", r"\bbuy\s+before\b"),
    ("last chance", r"\blast\s+chance\b"),
    ("insider", r"\binsiders?\b|\binside\s+(?:info|news|tip)\b"),
    # Hinglish
    ("pakka", r"\bpakk?a\b"),
    ("jaldi", r"\bjaldi\b"),
    ("mauka", r"\bmauk[ae]\b"),
    ("paisa double", r"\bpaisa\s+(?:double|doguna|dugna)\b"),
]
_PRESSURE_RE = [(name, re.compile(p, re.IGNORECASE)) for name, p in PRESSURE_PATTERNS]


def _norm(s: str) -> str:
    return " ".join((s or "").lower().split())


def find_pressure_phrases(text: str, extra=()) -> list:
    """Return [{"phrase": canonical, "quote": exact text}] for the pressure phrases in a tip,
    in the order they appear.

    extra: phrases another extractor (the LLM) found; used only if they occur in the text.
    Counting rules:
      - each unique phrase counts once, however often it is repeated
      - a match that sits inside a longer match is not counted ("sure shot" inside "100% sure shot")
    """
    text = text or ""
    low = text.lower()
    spans = []  # (start, end, canonical name)
    for name, rx in _PRESSURE_RE:
        spans += [(m.start(), m.end(), name) for m in rx.finditer(text)]
    for p in extra or ():
        p = (p or "").strip(" \t\n.,;:!?\"'")
        if not p:
            continue
        i = low.find(p.lower())
        while i >= 0:
            spans.append((i, i + len(p), _norm(p)))
            i = low.find(p.lower(), i + 1)
    # drop any match contained in a strictly longer match
    keep = [s for s in spans
            if not any(o[0] <= s[0] and s[1] <= o[1] and (o[1] - o[0]) > (s[1] - s[0]) for o in spans)]
    out, seen = [], set()
    for start, end, name in sorted(keep):
        quote = text[start:end]
        if _norm(name) in seen or _norm(quote) in seen:
            continue
        seen.update({_norm(name), _norm(quote)})
        out.append({"phrase": name, "quote": quote})
    return out


def scan_output(obj, path: str = "") -> list:
    """Walk a report (dict / list / str) and return [(path, term)] for every banned term,
    skipping quoted headlines and the refusal notice."""
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in UNSCANNED_KEYS:
                continue
            hits += scan_output(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            hits += scan_output(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        hits += [(path, t) for t in find_banned(obj)]
    return hits


# Rules appended to every LLM prompt that writes user-facing text.
LLM_RULES = """STRICT RULES (follow all of them):
- Never recommend anything. Never say or imply buy, sell, hold, avoid, accumulate, add, reduce, or which stock is better.
- Never predict prices or returns. No targets, no "will rise/fall", no outlook.
- Use ONLY the numbers given in the data below. Do not add peer averages, sector averages or any figure that is not in the data.
- If a number is missing, write "data not available".
- When you mention a technical term (P/E, ROE, D/E, RSI, MACD, moving average), explain it in a few plain words for a beginner.
- Describe, do not judge. Plain English, short sentences."""
