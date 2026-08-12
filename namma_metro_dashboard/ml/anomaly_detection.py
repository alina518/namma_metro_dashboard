"""
Anomaly Detection Module using Isolation Forest.
Detects ridership spikes, drops, and unusual patterns.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.05) -> Dict:
    """
    Detect anomalous ridership days using Isolation Forest.

    Parameters
    ----------
    df            : cleaned ridership DataFrame (must have Date, Total Ridership)
    contamination : expected fraction of anomalies (default 5 %)

    Returns
    -------
    {
      "anomaly_df"     : DataFrame with anomaly flags + scores,
      "summary"        : dict of counts and stats,
      "feature_names"  : list of features used,
    }
    """
    if df is None or df.empty or len(df) < 30:
        return {}

    work = df[["Date", "Total Ridership"]].copy().sort_values("Date").reset_index(drop=True)

    # ── Feature engineering ──
    work["dayofweek"]   = work["Date"].dt.dayofweek
    work["month"]       = work["Date"].dt.month
    work["is_weekend"]  = (work["dayofweek"] >= 5).astype(int)
    work["rolling_7"]   = work["Total Ridership"].rolling(7,  min_periods=1).mean()
    work["rolling_30"]  = work["Total Ridership"].rolling(30, min_periods=1).mean()
    work["pct_change"]  = work["Total Ridership"].pct_change().fillna(0)
    work["z_score"]     = (
        (work["Total Ridership"] - work["Total Ridership"].rolling(30, min_periods=7).mean())
        / (work["Total Ridership"].rolling(30, min_periods=7).std() + 1)
    ).fillna(0)

    feature_names = [
        "Total Ridership", "dayofweek", "month", "is_weekend",
        "rolling_7", "rolling_30", "pct_change", "z_score",
    ]
    X = work[feature_names].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_scaled)

    labels = iso.predict(X_scaled)          # +1 = normal, -1 = anomaly
    scores = iso.score_samples(X_scaled)    # more negative = more anomalous

    work["is_anomaly"]     = (labels == -1).astype(int)
    work["anomaly_score"]  = np.round(scores, 4)
    work["anomaly_type"]   = "normal"

    # Classify anomaly direction
    mask = work["is_anomaly"] == 1
    work.loc[mask & (work["pct_change"] > 0.10),  "anomaly_type"] = "spike"
    work.loc[mask & (work["pct_change"] < -0.10), "anomaly_type"] = "drop"
    work.loc[mask & (work["anomaly_type"] == "normal"), "anomaly_type"] = "unusual"

    anomaly_df = work[[
        "Date", "Total Ridership", "is_anomaly", "anomaly_score",
        "anomaly_type", "pct_change", "z_score",
    ]].copy()
    anomaly_df["Date"] = anomaly_df["Date"].dt.strftime("%Y-%m-%d")
    anomaly_df["pct_change"] = anomaly_df["pct_change"].round(4)

    anomalies = anomaly_df[anomaly_df["is_anomaly"] == 1].copy()
    anomalies.sort_values("anomaly_score", inplace=True)  # most anomalous first

    summary = {
        "total_days":      len(work),
        "anomaly_count":   int(anomalies.shape[0]),
        "spike_count":     int((anomalies["anomaly_type"] == "spike").sum()),
        "drop_count":      int((anomalies["anomaly_type"] == "drop").sum()),
        "unusual_count":   int((anomalies["anomaly_type"] == "unusual").sum()),
        "anomaly_pct":     round(anomalies.shape[0] / len(work) * 100, 1),
        "avg_anomaly_ridership": int(anomalies["Total Ridership"].mean()) if len(anomalies) else 0,
        "avg_normal_ridership":  int(anomaly_df[anomaly_df["is_anomaly"] == 0]["Total Ridership"].mean()),
    }

    return {
        "anomaly_df":    anomaly_df,
        "anomalies":     anomalies.reset_index(drop=True),
        "summary":       summary,
        "feature_names": feature_names,
    }
