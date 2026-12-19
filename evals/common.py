"""Shared helpers for the eval suite: env setup, LLM-call and scrub recorders, number matching, results file.

The evals call the real app functions. Two thin wrappers are added around them, for measurement only:
- every LLM call goes through the app's invoke_with_failover; the wrapper records which model answered,
  paces calls (Groq free tier) and, if all providers fail, waits and retries a few times so a quota blip
  is not counted as a model error. Calls that still fail are counted and reported.
- scrub_llm_text is wrapped to record the text the model wrote BEFORE the scrub, and whether it was dropped.
Neither wrapper changes what the app does with the result.
"""
import json
import os
import re
import sys
import threading
import time
from contextlib import contextmanager
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVALS = os.path.join(ROOT, "evals")
GOLDEN = os.path.join(EVALS, "golden")
RESULTS = os.path.join(EVALS, "results")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except Exception:
    pass

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RUNS = 3                 # every LLM eval runs 3 times
MIN_GAP_S = float(os.getenv("EVAL_LLM_GAP_S", "2.0"))   # pause between LLM calls (Groq free tier)


def log(msg: str):
    """Progress line on the real console (agent DEBUG prints are swallowed by run_all)."""
    out = sys.__stdout__
    out.write(f"[{time.strftime('%H:%M:%S')}] {msg}" + "\n")
    out.flush()


# ── LLM call recorder ───────────────────────────────────────────────────────
# Modules that imported invoke_with_failover by name (all of them are patched together).
LLM_MODULES = ["backend.langgraph_workflow.tip_check", "backend.langgraph_workflow.aggregator_node",
               "backend.langgraph_workflow.supervisor_node", "backend.langgraph_workflow.master_node",
               "backend.langgraph_workflow.comparison", "models.sentiment_model"]
SCRUB_MODULES = ["backend.langgraph_workflow.aggregator_node", "backend.langgraph_workflow.supervisor_node",
                 "backend.langgraph_workflow.comparison", "models.sentiment_model"]


class Recorder:
    def __init__(self):
        self.calls = []          # {"prompt": first line, "model", "ok", "retries", "inputs"}
        self.scrubs = []         # {"context", "text", "kept", "terms"}
        self._lock = threading.Lock()
        self._last = [0.0]
        self.quota_hit = False

    def summary(self) -> dict:
        models = {}
        for c in self.calls:
            models[c["model"]] = models.get(c["model"], 0) + 1
        return {"llm_calls": len(self.calls), "failed": sum(not c["ok"] for c in self.calls),
                "retried": sum(c["retries"] > 0 for c in self.calls), "by_model": models}


REC = Recorder()


def _model_of(resp) -> str:
    md = getattr(resp, "response_metadata", None) or {}
    return md.get("model_name") or md.get("model") or "unknown"


@contextmanager
def recording():
    """Patch the app's LLM entry point and scrub for the duration of an eval."""
    import importlib
    from utils import llm_utils
    from utils import compliance
    orig_invoke = llm_utils.invoke_with_failover
    orig_scrub = compliance.scrub_llm_text

    def invoke(prompt, input_vars, temperature=0):
        retries = 0
        while True:
            with REC._lock:
                gap = MIN_GAP_S - (time.time() - REC._last[0])
                if gap > 0:
                    time.sleep(gap)
                REC._last[0] = time.time()
            try:
                resp = orig_invoke(prompt, input_vars, temperature=temperature)
                REC.calls.append({"prompt": (prompt.template.strip().splitlines() or [""])[0][:60],
                                  "model": _model_of(resp), "ok": True, "retries": retries,
                                  "inputs": json.dumps(input_vars, ensure_ascii=False, default=str)})
                return resp
            except Exception as e:
                # Daily quota gone (Groq blacklisted for > 5 min, e.g. "try again in 14m"): stop, don't score a fallback
                groq_until = llm_utils.EXHAUSTED_PROVIDERS.get("groq", 0) - time.time()
                daily = groq_until > 300 or "per day" in str(e).lower()
                if retries >= 3 or daily:
                    REC.quota_hit = REC.quota_hit or daily
                    REC.calls.append({"prompt": (prompt.template.strip().splitlines() or [""])[0][:60],
                                      "model": "failed", "ok": False, "retries": retries,
                                      "inputs": json.dumps(input_vars, ensure_ascii=False, default=str),
                                      "error": str(e)[:200]})
                    raise
                retries += 1
                log(f"  all LLM providers failed ({str(e)[:80]}); waiting 40s, retry {retries}/3")
                llm_utils.EXHAUSTED_PROVIDERS.clear()
                time.sleep(40)

    def scrub(text, context: str = ""):
        out = orig_scrub(text, context=context)
        if isinstance(text, str) and text:
            REC.scrubs.append({"context": context, "text": text, "kept": out is not None,
                               "terms": sorted({t.lower() for t in compliance.find_banned(text)})})
        return out

    patched = []
    for name in LLM_MODULES:
        m = importlib.import_module(name)
        if hasattr(m, "invoke_with_failover"):
            patched.append((m, "invoke_with_failover", getattr(m, "invoke_with_failover")))
            m.invoke_with_failover = invoke
    for name in SCRUB_MODULES:
        m = importlib.import_module(name)
        if hasattr(m, "scrub_llm_text"):
            patched.append((m, "scrub_llm_text", getattr(m, "scrub_llm_text")))
            m.scrub_llm_text = scrub
    try:
        yield REC
    finally:
        for m, attr, v in patched:
            setattr(m, attr, v)


# ── numbers ─────────────────────────────────────────────────────────────────
_NUM = re.compile(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> list:
    """[(value, decimals, raw)] for each number in text ('1,23,456.7' -> 123456.7). Ignores digits in words like 'Q2'."""
    out = []
    for m in _NUM.finditer(text or ""):
        raw = m.group(0).rstrip(",")
        s = raw.replace(",", "").lstrip("+")
        try:
            v = float(s)
        except ValueError:
            continue
        dec = len(s.split(".")[1]) if "." in s else 0
        out.append((v, dec, raw))
    return out


def supported(value: float, decimals: int, ref_values: list) -> bool:
    """True if a number written with `decimals` decimals can be read off a reference value:
    same value after rounding, as a percentage of a fraction (0.298 -> 29.8), in crore (1e7), or its absolute value."""
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    a = abs(value)
    for r in ref_values:
        for cand in (r, r * 100, r / 1e7, r / 100):
            if abs(abs(cand) - a) <= tol:
                return True
    return False


# ── results file ────────────────────────────────────────────────────────────
def results_path(d: date = None) -> str:
    return os.path.join(RESULTS, f"{(d or date.today()):%Y-%m-%d}.json")


def load_results(path: str = None) -> dict:
    path = path or results_path()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_results(res: dict, path: str = None):
    os.makedirs(RESULTS, exist_ok=True)
    path = path or results_path()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, path)


def pct(n, d, digits=1):
    return None if not d else round(100.0 * n / d, digits)


def limit(rows: list) -> list:
    """EVAL_LIMIT=n runs only the first n items (smoke tests). Unset for real runs."""
    n = os.getenv("EVAL_LIMIT")
    return rows[:int(n)] if n else rows


def read_csv(name: str) -> list:
    import csv
    with open(os.path.join(GOLDEN, name), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ── checkpoints: long evals resume where they stopped (foreground commands are time-limited) ──
class Checkpoint:
    """Per-item results saved after every item: evals/results/.ckpt_<date>_<name>.json (git-ignored)."""
    def __init__(self, name: str):
        self.path = os.path.join(RESULTS, f".ckpt_{date.today():%Y-%m-%d}_{name}.json")
        self.data = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.data = json.load(f)

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        self.data[key] = value
        os.makedirs(RESULTS, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, default=str)
        os.replace(tmp, self.path)

    def models(self) -> dict:
        """LLM calls by model over every checkpointed item (all sessions)."""
        out = {}
        for v in self.data.values():
            for m in (v or {}).get("models", []):
                out[m] = out.get(m, 0) + 1
        return out


class OutOfTime(Exception):
    pass


class QuotaStop(Exception):
    """An LLM call failed for good (daily quota). The item is NOT checkpointed, so a rerun redoes it."""


def require_llm_ok(calls: list):
    if any(not c["ok"] for c in calls):
        raise QuotaStop()


def time_left_check(t0: float):
    """EVAL_MAX_S=n stops an eval cleanly after n seconds (progress is checkpointed); rerun to continue."""
    n = os.getenv("EVAL_MAX_S")
    if n and time.time() - t0 > float(n):
        raise OutOfTime()
