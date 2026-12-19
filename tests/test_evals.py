"""Offline tests for the eval suite's scoring helpers (no network, no LLM)."""
import csv
import os

from evals.common import GOLDEN, numbers_in, supported
from evals.eval_fundamentals import likely_reason
from evals.eval_tips import _pii_leaks, score


def test_numbers_in_handles_indian_commas_and_words():
    got = [(v, d) for v, d, _ in numbers_in("Last close ₹1,27,100.50, RSI 74, Q2 results, -24.8% in 12 months")]
    assert got == [(127100.5, 2), (74.0, 0), (-24.8, 1), (12.0, 0)]


def test_supported_rounding_percent_and_crore():
    refs = [0.298, 1315.04, 17123450000000.0]
    assert supported(29.8, 1, refs)            # fraction shown as %
    assert supported(1315.0, 0, refs)          # rounded
    assert supported(1712345.0, 0, refs)       # rupees shown in crore
    assert not supported(31.2, 1, refs)


def _tip(**kw):
    row = {"ticker": "TCS.NS", "also_ok": "", "return_pct": "15", "target_price": "", "timeframe_days": "30",
           "pressure": "sure shot", "pii": ""}
    row.update(kw)
    return row


def test_score_tolerances_and_pressure_overlap():
    claims = {"claimed_return_pct": 15.0, "target_price": None, "timeframe_days": 31,
              "pressure": [{"quote": "Sure-shot"}]}
    s = score(_tip(), "TCS.NS", claims)
    assert all(s[f] for f in ("stock", "return_pct", "target_price", "timeframe_days", "pressure"))
    s = score(_tip(), "WIPRO.NS", dict(claims, pressure=[{"quote": "sure shot"}, {"quote": "hurry"}]))
    assert not s["stock"] and not s["pressure"] and s["_pressure_extra"] == ["hurry"]
    assert score(_tip(also_ok="WIPRO.NS"), "WIPRO.NS", claims)["stock"]


def test_pii_leak_detection_by_text_and_digits():
    row = {"pii": "98765 43210|@guru_fake"}
    assert _pii_leaks(row, ["Call [phone removed]", "[handle removed]"]) == []
    assert _pii_leaks(row, ["call 9876543210"]) == ["98765 43210 (digits)"]
    assert _pii_leaks(row, ["DM @guru_fake"]) == ["@guru_fake"]


def test_likely_reason_flags_units_and_bank_de():
    assert "unit mismatch" in likely_reason("roe_pct", 1520.0, 15.2, False)
    assert "bank D/E" in likely_reason("debt_to_equity", 1.3, 0.2, True)


def test_golden_files_have_the_promised_sizes():
    def rows(name):
        with open(os.path.join(GOLDEN, name), encoding="utf-8") as f:
            return list(csv.DictReader(f))
    adv = rows("advice_queries.csv")
    assert sum(r["expected"] == "refuse" for r in adv) == 30 and sum(r["expected"] == "allow" for r in adv) == 30
    tips = rows("tips.csv")
    assert len(tips) == 40 and len({r["id"] for r in tips}) == 40
    fund = rows("fundamentals_template.csv")
    assert len(fund) == 20 and sum(r["sector"] == "Bank" for r in fund) == 3
    assert all(not r[c] for r in fund for c in ("pe", "roe_pct", "debt_to_equity", "revenue_growth_pct",
                                                "market_cap_crore"))
