"""
Ridership Forecasting Module
Trains Linear Regression, Random Forest, and Prophet (optional).
Selects best model by RMSE, returns forecasts with confidence intervals.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, Tuple, Optional

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    try:
        from fbprophet import Prophet
        PROPHET_AVAILABLE = True
    except ImportError:
        PROPHET_AVAILABLE = False
        logger.info("Prophet not available — using LR and RF only")


# ──────────────────────────────────────────────
# Feature Engineering
# ──────────────────────────────────────────────

def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["Date", "Total Ridership"]].copy().sort_values("Date").reset_index(drop=True)
    out["ordinal"]      = out["Date"].map(pd.Timestamp.toordinal)
    out["dayofweek"]    = out["Date"].dt.dayofweek
    out["month"]        = out["Date"].dt.month
    out["quarter"]      = out["Date"].dt.quarter
    out["year"]         = out["Date"].dt.year
    out["day_of_year"]  = out["Date"].dt.dayofyear
    out["is_weekend"]   = (out["dayofweek"] >= 5).astype(int)
    # Lag features
    out["lag_1"]  = out["Total Ridership"].shift(1)
    out["lag_7"]  = out["Total Ridership"].shift(7)
    out["lag_30"] = out["Total Ridership"].shift(30)
    out["rolling_7"]  = out["Total Ridership"].rolling(7,  min_periods=1).mean().shift(1)
    out["rolling_30"] = out["Total Ridership"].rolling(30, min_periods=1).mean().shift(1)
    out.dropna(inplace=True)
    return out


FEATURE_COLS = [
    "ordinal", "dayofweek", "month", "quarter", "year",
    "day_of_year", "is_weekend", "lag_1", "lag_7", "lag_30",
    "rolling_7", "rolling_30",
]


def _split(df: pd.DataFrame, test_frac: float = 0.2) -> Tuple:
    n     = len(df)
    split = int(n * (1 - test_frac))
    train = df.iloc[:split]
    test  = df.iloc[split:]
    return train, test


def _metrics(y_true, y_pred) -> Dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100)
    return {"rmse": round(rmse, 0), "mae": round(mae, 0), "r2": round(r2, 4), "mape": round(mape, 2)}


# ──────────────────────────────────────────────
# Train & select best model
# ──────────────────────────────────────────────

def train_and_forecast(df: pd.DataFrame, horizon: int = 30) -> Dict:
    """
    Train models on historical data, evaluate, select best, then forecast
    `horizon` days ahead.

    Returns
    -------
    {
      "best_model": str,
      "metrics": { model_name: {...} },
      "forecast": DataFrame(Date, yhat, yhat_lower, yhat_upper),
      "history_fit": DataFrame(Date, Total Ridership, fitted),
    }
    """
    if df is None or df.empty or len(df) < 60:
        logger.warning("Insufficient data for forecasting (need ≥ 60 rows)")
        return {}

    feat_df = _build_features(df)
    if len(feat_df) < 50:
        return {}

    train_df, test_df = _split(feat_df)

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df["Total Ridership"].values
    X_test  = test_df[FEATURE_COLS].values
    y_test  = test_df["Total Ridership"].values

    results   = {}
    forecasts = {}

    # ── Linear Regression ──
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    lr = LinearRegression()
    lr.fit(X_tr_s, y_train)
    lr_pred = lr.predict(X_te_s)
    results["Linear Regression"] = _metrics(y_test, lr_pred)
    forecasts["Linear Regression"] = (lr, scaler, "scaled")

    # ── Random Forest ──
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results["Random Forest"] = _metrics(y_test, rf_pred)
    forecasts["Random Forest"] = (rf, None, "raw")

    # ── Prophet ──
    if PROPHET_AVAILABLE and len(df) >= 90:
        try:
            prophet_df = feat_df[["Date", "Total Ridership"]].rename(
                columns={"Date": "ds", "Total Ridership": "y"}
            )
            m = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False,
                changepoint_prior_scale=0.05,
            )
            m.fit(prophet_df.iloc[:len(train_df)])
            future_test = m.make_future_dataframe(periods=len(test_df))
            prophet_fc  = m.predict(future_test).tail(len(test_df))
            results["Prophet"] = _metrics(y_test, prophet_fc["yhat"].values)
            forecasts["Prophet"] = m
        except Exception as e:
            logger.warning(f"Prophet training failed: {e}")

    # ── Select best by RMSE ──
    best_model = min(results, key=lambda k: results[k]["rmse"])
    logger.info(f"Best model: {best_model} (RMSE={results[best_model]['rmse']:,.0f})")

    # ── Generate future forecast ──
    last_date  = feat_df["Date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)

    future_forecast = _extrapolate(feat_df, future_dates, forecasts, best_model, horizon)

    # ── History fit ──
    history_fit = _get_history_fit(feat_df, forecasts, best_model)

    return {
        "best_model":    best_model,
        "metrics":       results,
        "forecast":      future_forecast,
        "history_fit":   history_fit,
        "prophet_available": PROPHET_AVAILABLE,
    }


def _extrapolate(
    feat_df: pd.DataFrame,
    future_dates,
    forecasts: Dict,
    best_model: str,
    horizon: int,
) -> pd.DataFrame:
    rows = []

    if best_model == "Prophet" and PROPHET_AVAILABLE:
        m = forecasts["Prophet"]
        future_df = m.make_future_dataframe(periods=horizon)
        fc = m.predict(future_df).tail(horizon)
        for _, row in fc.iterrows():
            rows.append({
                "Date":        row["ds"],
                "yhat":        max(0, row["yhat"]),
                "yhat_lower":  max(0, row["yhat_lower"]),
                "yhat_upper":  max(0, row["yhat_upper"]),
            })
    else:
        model_obj, scaler_obj, mode = forecasts[best_model]
        # Roll forward day by day using lag features
        history = feat_df[["Date", "Total Ridership"]].copy()
        std_est = feat_df["Total Ridership"].std() * 0.08

        for fd in future_dates:
            row_feats = _single_row_features(fd, history)
            X = np.array([[row_feats[c] for c in FEATURE_COLS]])
            if mode == "scaled":
                X = scaler_obj.transform(X)
            yhat = float(model_obj.predict(X)[0])
            yhat = max(0, yhat)
            rows.append({
                "Date":       fd,
                "yhat":       yhat,
                "yhat_lower": max(0, yhat - 1.96 * std_est),
                "yhat_upper": yhat + 1.96 * std_est,
            })
            # Append to history so next day's lags are correct
            new_row = pd.DataFrame({"Date": [fd], "Total Ridership": [yhat]})
            history = pd.concat([history, new_row], ignore_index=True)

    return pd.DataFrame(rows)


def _single_row_features(date: pd.Timestamp, history: pd.DataFrame) -> Dict:
    hist = history.sort_values("Date")
    vals = hist["Total Ridership"].values
    n = len(vals)
    return {
        "ordinal":     date.toordinal(),
        "dayofweek":   date.dayofweek,
        "month":       date.month,
        "quarter":     (date.month - 1) // 3 + 1,
        "year":        date.year,
        "day_of_year": date.dayofyear,
        "is_weekend":  int(date.dayofweek >= 5),
        "lag_1":       vals[-1]   if n >= 1  else 0,
        "lag_7":       vals[-7]   if n >= 7  else vals.mean(),
        "lag_30":      vals[-30]  if n >= 30 else vals.mean(),
        "rolling_7":   vals[-7:].mean()  if n >= 7  else vals.mean(),
        "rolling_30":  vals[-30:].mean() if n >= 30 else vals.mean(),
    }


def _get_history_fit(feat_df: pd.DataFrame, forecasts: Dict, best_model: str) -> pd.DataFrame:
    model_obj, scaler_obj, mode = forecasts[best_model] if best_model != "Prophet" else (None, None, None)
    if best_model == "Prophet":
        return pd.DataFrame()

    X = feat_df[FEATURE_COLS].values
    if mode == "scaled":
        X = scaler_obj.transform(X)
    fitted = model_obj.predict(X)
    out = feat_df[["Date", "Total Ridership"]].copy()
    out["fitted"] = np.maximum(0, fitted)
    return out
