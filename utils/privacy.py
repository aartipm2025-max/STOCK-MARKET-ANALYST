"""Remove personal details from pasted tips BEFORE the LLM, any log, or the state.

The raw tip is never stored: master_node replaces the query with the redacted
text as its first step, and Tip Check results are never cached.
"""
import re

_URL = re.compile(
    r"(?:https?://\S+|www\.\S+|\b(?:t\.me|telegram\.me|wa\.me|chat\.whatsapp\.com|bit\.ly|tinyurl\.com|"
    r"youtu\.be|youtube\.com|instagram\.com|x\.com|twitter\.com|fb\.me|facebook\.com)/\S*)",
    re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_HANDLE = re.compile(r"(?<![\w@])@[A-Za-z0-9_.]{2,}")
# 10+ digits, optionally with +country code, spaces or dashes (Indian mobiles, landlines)
_PHONE = re.compile(r"(?<![\w.])(?:\+\d{1,3}[\s-]?)?(?:\d[\s-]?){9,13}\d(?![\w.])")


def redact_pii(text: str):
    """Return (clean_text, counts) with links, emails, @handles and phone numbers removed."""
    if not text:
        return "", {"links": 0, "emails": 0, "handles": 0, "phones": 0}
    counts = {}
    out, counts["links"] = _URL.subn("[link removed]", text)
    out, counts["emails"] = _EMAIL.subn("[email removed]", out)
    out, counts["handles"] = _HANDLE.subn("[handle removed]", out)
    out, counts["phones"] = _PHONE.subn("[phone removed]", out)
    return out, counts
