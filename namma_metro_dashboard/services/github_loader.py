"""
GitHub Data Loader for Namma Metro Ridership Tracker
Fetches CSV data directly from the GitHub repository with 30-minute caching.
"""

import requests
import pandas as pd
import io
import time
import logging
from datetime import datetime, timedelta
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

REPO_OWNER = "thecont1"
REPO_NAME = "namma-metro-ridership-tracker"
GITHUB_API_BASE = "https://api.github.com"
RAW_BASE = "https://raw.githubusercontent.com"
CACHE_DURATION_MINUTES = 30

# Known CSV files in the repo
KNOWN_CSVS = [
    "NammaMetro_Ridership_Dataset.csv",
    "NammaMetro_Ridership_Processed.csv",
    "NammaMetro_Stations_Dataset.csv",
    "significant_dates.csv",
]

# Cache store
_cache: Dict[str, dict] = {}


def _is_cache_valid(key: str) -> bool:
    if key not in _cache:
        return False
    age = datetime.now() - _cache[key]["timestamp"]
    return age < timedelta(minutes=CACHE_DURATION_MINUTES)


def _raw_url(filename: str, branch: str = "main") -> str:
    return f"{RAW_BASE}/{REPO_OWNER}/{REPO_NAME}/{branch}/{filename}"


def get_all_csv_files() -> List[str]:
    """
    Discover all CSV files in the repository via GitHub API.
    Falls back to the known list if API call fails or rate-limited.
    """
    cache_key = "csv_file_list"
    if _is_cache_valid(cache_key):
        return _cache[cache_key]["data"]

    try:
        url = f"{GITHUB_API_BASE}/repos/{REPO_OWNER}/{REPO_NAME}/contents/"
        headers = {"Accept": "application/vnd.github.v3+json"}
        resp = requests.get(url, headers=headers, timeout=10)

        if resp.status_code == 200:
            contents = resp.json()
            csv_files = [
                item["name"]
                for item in contents
                if isinstance(item, dict)
                and item.get("type") == "file"
                and item.get("name", "").endswith(".csv")
            ]
            _cache[cache_key] = {"data": csv_files, "timestamp": datetime.now()}
            logger.info(f"Discovered {len(csv_files)} CSV files from GitHub API")
            return csv_files
        elif resp.status_code == 403:
            logger.warning("GitHub API rate limit hit — using known CSV list")
        else:
            logger.warning(f"GitHub API returned {resp.status_code} — using known CSV list")

    except requests.RequestException as e:
        logger.error(f"GitHub API request failed: {e}")

    # Fallback
    _cache[cache_key] = {"data": KNOWN_CSVS, "timestamp": datetime.now()}
    return KNOWN_CSVS


def _fetch_csv(filename: str, branch: str = "main") -> Optional[pd.DataFrame]:
    """Fetch a single CSV from GitHub raw URL."""
    url = _raw_url(filename, branch)
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            df = pd.read_csv(io.StringIO(resp.text))
            logger.info(f"Loaded {filename}: {len(df)} rows")
            return df
        else:
            logger.warning(f"Could not fetch {filename}: HTTP {resp.status_code}")
            return None
    except Exception as e:
        logger.error(f"Error fetching {filename}: {e}")
        return None


def load_latest_data() -> Dict[str, Optional[pd.DataFrame]]:
    """
    Load all relevant CSVs from the repository.
    Returns a dict: { 'ridership': df, 'processed': df, 'stations': df, 'events': df }
    Cached for CACHE_DURATION_MINUTES.
    """
    cache_key = "all_data"
    if _is_cache_valid(cache_key):
        logger.info("Returning cached dataset")
        return _cache[cache_key]["data"]

    logger.info("Fetching fresh data from GitHub…")
    csv_files = get_all_csv_files()

    data = {
        "ridership": None,
        "processed": None,
        "stations": None,
        "events": None,
    }

    file_map = {
        "NammaMetro_Ridership_Dataset.csv": "ridership",
        "NammaMetro_Ridership_Processed.csv": "processed",
        "NammaMetro_Stations_Dataset.csv": "stations",
        "significant_dates.csv": "events",
    }

    for fname in csv_files:
        key = file_map.get(fname)
        if key:
            data[key] = _fetch_csv(fname)

    # Ensure primary dataset is available; try processed as fallback
    if data["ridership"] is None and data["processed"] is not None:
        logger.warning("Primary dataset missing — using processed CSV as fallback")
        data["ridership"] = data["processed"]

    _cache[cache_key] = {"data": data, "timestamp": datetime.now()}
    return data


def refresh_cache() -> Dict[str, Optional[pd.DataFrame]]:
    """Force-clear cache and reload from GitHub."""
    global _cache
    _cache = {}
    logger.info("Cache cleared — reloading data")
    return load_latest_data()


def get_cache_info() -> Dict:
    """Return metadata about current cache state."""
    cache_key = "all_data"
    if cache_key in _cache:
        age = datetime.now() - _cache[cache_key]["timestamp"]
        expires_in = max(0, CACHE_DURATION_MINUTES * 60 - age.total_seconds())
        return {
            "cached": True,
            "cached_at": _cache[cache_key]["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
            "expires_in_seconds": int(expires_in),
            "expires_in_minutes": round(expires_in / 60, 1),
        }
    return {"cached": False}
