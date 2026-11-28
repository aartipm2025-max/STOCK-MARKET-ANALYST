import os
import json
from datetime import datetime
from utils.logger import get_logger
from utils.compliance import scan_output

logger = get_logger("cache_utils")

# Resolve absolute path so cache works on both local and Streamlit Cloud
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(_BASE_DIR, "backend", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

def get_cache_key(ticker: str) -> str:
    """Generates a key based on ticker and today's date."""
    date_str = datetime.now().strftime("%Y-%m-%d")
    return f"{ticker.upper()}_{date_str}.json"

def is_valid_analysis(analysis_data: str, aggregated_data: list) -> bool:
    """Only cache complete, neutral single-stock reports.

    Rejects: refused-advice reports (they carry a notice), reports with no facts,
    reports where most numbers are missing, and anything containing a banned rating word.
    """
    try:
        report = json.loads(analysis_data)
        if report.get("mode") != "single" or report.get("notice") or not aggregated_data:
            return False
        stocks = report.get("stocks") or {}
        if not stocks:
            return False
        for s in stocks.values():
            facts = s.get("facts") or []
            if not facts:
                return False
            missing = sum(1 for f in facts if f.get("value") == "data not available")
            if missing > len(facts) / 2:
                return False
        if scan_output(report):
            return False
        return True
    except Exception as e:
        logger.error(f"Cache validation error: {e}")
        return False

def get_from_cache(ticker: str):
    """Retrieves analysis from JSON cache if valid for today."""
    key = get_cache_key(ticker)
    path = os.path.join(CACHE_DIR, key)
    
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                logger.info(f"Cache hit for {ticker}")
                return data
        except Exception as e:
            logger.error(f"Error reading cache for {ticker}: {e}")
    return None

def save_to_cache(ticker: str, result_data: dict):
    """Stores a validated analysis result in the cache."""
    key = get_cache_key(ticker)
    path = os.path.join(CACHE_DIR, key)
    
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=4, ensure_ascii=False)
        logger.info(f"Cached results for {ticker}")
    except Exception as e:
        logger.error(f"Error saving cache for {ticker}: {e}")
