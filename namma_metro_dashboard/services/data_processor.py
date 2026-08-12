"""
Data Processing Layer for Namma Metro Analytics Platform.
Cleans, transforms, and aggregates ridership data; generates KPIs.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Column aliases — the repo has used slightly different headers over time
DATE_ALIASES = ["Record Date", "Date", "date", "record_date", "RecordDate"]
RIDERSHIP_ALIASES = [
    "Total Ridership", "Total_Ridership", "total_ridership",
    "Ridership", "ridership", "Total", "total",
]
TICKET_COLS = [
    "Total Smart Cards", "Stored Value Card", "One Day Pass",
    "Three Day Pass", "Five Day Pass", "Tokens", "Total NCMC",
    "Group Ticket", "Total QR", "QR NammaMetro", "QR WhatsApp", "QR Paytm",
]


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _find_col(df: pd.DataFrame, aliases: list) -> Optional[str]:
    for a in aliases:
        if a in df.columns:
            return a
    return None


def _coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", ""), errors="coerce")


# ──────────────────────────────────────────────
# Core cleaning
# ──────────────────────────────────────────────

def clean_ridership(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise column names, parse dates, compute Total Ridership if missing,
    drop dupes and nulls, sort by date.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    # ── Date column ──
    date_col = _find_col(df, DATE_ALIASES)
    if date_col is None:
        # Fallback: first column that can be parsed as dates
        for col in df.columns:
            try:
                pd.to_datetime(df[col], dayfirst=True)
                date_col = col
                break
            except Exception:
                pass
    if date_col is None:
        logger.error("No date column found in ridership data")
        return pd.DataFrame()

    df.rename(columns={date_col: "Date"}, inplace=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df.dropna(subset=["Date"], inplace=True)

    # ── Ridership column ──
    rid_col = _find_col(df, RIDERSHIP_ALIASES)
    if rid_col and rid_col != "Total Ridership":
        df.rename(columns={rid_col: "Total Ridership"}, inplace=True)
        rid_col = "Total Ridership"

    # Coerce all numeric ticket columns
    for col in df.columns:
        if col != "Date":
            df[col] = _coerce_numeric(df[col])

    # If no Total Ridership, try summing ticket columns
    if "Total Ridership" not in df.columns or df["Total Ridership"].isna().all():
        ticket_present = [c for c in TICKET_COLS if c in df.columns]
        if ticket_present:
            df["Total Ridership"] = df[ticket_present].sum(axis=1)
            logger.info("Computed Total Ridership from ticket columns")
        else:
            logger.error("Cannot determine ridership — no usable numeric columns")
            return pd.DataFrame()

    df["Total Ridership"] = pd.to_numeric(df["Total Ridership"], errors="coerce")
    df.dropna(subset=["Total Ridership"], inplace=True)
    df = df[df["Total Ridership"] > 0]

    # ── Derived time columns ──
    df.sort_values("Date", inplace=True)
    df.drop_duplicates(subset=["Date"], keep="last", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["Year"]       = df["Date"].dt.year
    df["Month"]      = df["Date"].dt.month
    df["MonthName"]  = df["Date"].dt.strftime("%b %Y")
    df["Weekday"]    = df["Date"].dt.day_name()
    df["WeekdayNum"] = df["Date"].dt.dayofweek   # 0=Mon
    df["Week"]       = df["Date"].dt.isocalendar().week.astype(int)
    df["Quarter"]    = df["Date"].dt.quarter

    logger.info(f"Cleaned ridership: {len(df)} rows, {df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


# ──────────────────────────────────────────────
# KPI generation
# ──────────────────────────────────────────────

def generate_kpis(df: pd.DataFrame) -> Dict:
    if df is None or df.empty:
        return {}

    total      = int(df["Total Ridership"].sum())
    avg_daily  = int(df["Total Ridership"].mean())
    max_row    = df.loc[df["Total Ridership"].idxmax()]
    min_row    = df.loc[df["Total Ridership"].idxmin()]

    # Month-over-month growth
    monthly = df.groupby(["Year", "Month"])["Total Ridership"].sum().reset_index()
    if len(monthly) >= 2:
        last  = monthly.iloc[-1]["Total Ridership"]
        prev  = monthly.iloc[-2]["Total Ridership"]
        mom_growth = round((last - prev) / prev * 100, 2) if prev else 0.0
    else:
        mom_growth = 0.0

    # Year-over-year growth
    yearly = df.groupby("Year")["Total Ridership"].sum()
    if len(yearly) >= 2:
        yoy_growth = round((yearly.iloc[-1] - yearly.iloc[-2]) / yearly.iloc[-2] * 100, 2)
    else:
        yoy_growth = 0.0

    # Recent 30-day avg
    recent = df.tail(30)
    avg_30d = int(recent["Total Ridership"].mean())

    return {
        "total_ridership":       total,
        "avg_daily_ridership":   avg_daily,
        "avg_30d_ridership":     avg_30d,
        "highest_day":           max_row["Date"].strftime("%d %b %Y"),
        "highest_ridership":     int(max_row["Total Ridership"]),
        "lowest_day":            min_row["Date"].strftime("%d %b %Y"),
        "lowest_ridership":      int(min_row["Total Ridership"]),
        "mom_growth_pct":        mom_growth,
        "yoy_growth_pct":        yoy_growth,
        "first_date":            df["Date"].min().strftime("%d %b %Y"),
        "last_date":             df["Date"].max().strftime("%d %b %Y"),
        "total_days":            len(df),
    }


# ──────────────────────────────────────────────
# Aggregation helpers
# ──────────────────────────────────────────────

def aggregate(df: pd.DataFrame, granularity: str = "daily") -> pd.DataFrame:
    """Resample ridership by granularity: daily / weekly / monthly / yearly."""
    if df.empty:
        return df

    df_t = df.set_index("Date")["Total Ridership"]

    freq_map = {"daily": "D", "weekly": "W", "monthly": "ME", "yearly": "YE"}
    freq = freq_map.get(granularity, "D")

    agg = df_t.resample(freq).sum().reset_index()
    agg.columns = ["Date", "Total Ridership"]
    agg = agg[agg["Total Ridership"] > 0]
    return agg


def monthly_totals(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby(["Year", "Month", "MonthName"])["Total Ridership"].sum().reset_index()
    grp["SortKey"] = grp["Year"] * 100 + grp["Month"]
    grp.sort_values("SortKey", inplace=True)
    return grp


def weekday_avg(df: pd.DataFrame) -> pd.DataFrame:
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    grp = df.groupby("Weekday")["Total Ridership"].mean().reindex(order).reset_index()
    grp.columns = ["Weekday", "Avg Ridership"]
    return grp


def yearly_totals(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("Year")["Total Ridership"].sum().reset_index()


def moving_average(df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    out = df[["Date", "Total Ridership"]].copy()
    out[f"MA_{window}"] = out["Total Ridership"].rolling(window, min_periods=1).mean()
    out[f"MA_30"]       = out["Total Ridership"].rolling(30, min_periods=1).mean()
    return out


def growth_rate(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["Date", "Total Ridership"]].copy()
    out["Growth_Pct"] = out["Total Ridership"].pct_change() * 100
    out["Growth_Pct"] = out["Growth_Pct"].round(2)
    return out


def seasonal_monthly(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby("Month")["Total Ridership"].mean().reset_index()
    month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                   7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
    grp["MonthShort"] = grp["Month"].map(month_names)
    return grp


def filter_data(
    df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date:   Optional[str] = None,
    granularity: str = "daily",
    min_ridership: Optional[int] = None,
    max_ridership: Optional[int] = None,
) -> pd.DataFrame:
    out = df.copy()
    if start_date:
        out = out[out["Date"] >= pd.to_datetime(start_date)]
    if end_date:
        out = out[out["Date"] <= pd.to_datetime(end_date)]
    if min_ridership is not None:
        out = out[out["Total Ridership"] >= min_ridership]
    if max_ridership is not None:
        out = out[out["Total Ridership"] <= max_ridership]
    return out


def ticket_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Return mean ridership by ticket category."""
    present = [c for c in TICKET_COLS if c in df.columns]
    if not present:
        return pd.DataFrame()
    means = df[present].mean().reset_index()
    means.columns = ["Category", "Avg Ridership"]
    means = means[means["Avg Ridership"] > 0].sort_values("Avg Ridership", ascending=False)
    return means
