"""
Namma Metro Smart Analytics Platform — app.py
Fixes: Plotly 6.x bdata serialization, chart loading, layout spacing,
RecursionError hardening in JSON serialization.
"""

import logging
import json
import sys

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
import plotly
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from services.github_loader import load_latest_data, refresh_cache, get_cache_info
from services.data_processor import (
    clean_ridership, generate_kpis, aggregate, monthly_totals,
    weekday_avg, yearly_totals, moving_average, growth_rate,
    seasonal_monthly, filter_data, ticket_breakdown,
)
from ml.forecasting import train_and_forecast
from ml.anomaly_detection import detect_anomalies

# Give a little extra headroom above the default 1000. Deep pandas/plotly
# call chains (groupby → resample → encoder.default → ...) can legitimately
# nest deeper than the default limit on some pandas/numpy version combos
# without actually being an infinite loop.
sys.setrecursionlimit(int(max(3000, sys.getrecursionlimit())))


def safe_str(e: Exception, limit: int = 500) -> str:
    """
    Convert an exception to a short, display-safe string.
    Some exceptions (especially ones wrapping pandas/numpy objects) can have
    a __str__ or __repr__ that itself recurses or is extremely large. This
    never re-raises and always returns a bounded plain string.
    """
    try:
        s = f"{type(e).__name__}: {e!s}"
    except RecursionError:
        return f"{type(e).__name__} (error message could not be displayed — recursive __str__)"
    except Exception:
        try:
            return type(e).__name__
        except Exception:
            return "Unknown error"
    if len(s) > limit:
        s = s[:limit] + "…"
    return s

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("app_errors.log", mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["SECRET_KEY"] = "namma-metro-analytics-2024"


@app.errorhandler(RecursionError)
def handle_recursion_error(e):
    """
    Last-resort handler. If a RecursionError escapes a route's own try/except
    (e.g. the stack was too exhausted for the except block itself to recover,
    or the original exception's own __str__/__repr__ recurses), Flask routes
    here instead of showing a raw 500/traceback page.
    """
    logger.error("Unhandled RecursionError reached top-level handler", exc_info=True)
    try:
        return render_template(
            "error.html",
            msg="A processing step recursed too deeply. Try refreshing the data "
                "(sidebar → Refresh Data) or reloading the page.",
        ), 500
    except Exception:
        # Absolute fallback if even the error template can't render
        return (
            "<h3>Something went wrong (recursion limit).</h3>"
            "<p>Please refresh the page.</p>",
            500,
        )



# ──────────────────────────────────────────────
# Serialization helper
# ──────────────────────────────────────────────

def _s(series) -> list:
    """Convert any pandas/numpy series to a plain Python list of JSON-safe
    primitives (str/int/float/None). Avoids Plotly 6's binary 'bdata' encoding
    and avoids RecursionError from PlotlyJSONEncoder choking on pandas/numpy
    extension dtypes it doesn't recognise (Int64, UInt32, Timestamp, NaT, etc).
    """
    # Datetime-like (has .dt accessor) → ISO date strings
    if hasattr(series, "dt"):
        return [None if pd.isna(v) else str(v) for v in series.dt.strftime("%Y-%m-%d")]

    # Anything array-like → materialise to a plain Python list first
    if hasattr(series, "tolist"):
        raw = series.tolist()
    elif isinstance(series, (list, tuple)):
        raw = list(series)
    else:
        raw = [series]

    out = []
    for v in raw:
        if v is None:
            out.append(None)
        elif isinstance(v, (pd.Timestamp,)):
            out.append(v.strftime("%Y-%m-%d"))
        elif isinstance(v, str):
            out.append(v)
        elif isinstance(v, (bool, np.bool_)):
            out.append(bool(v))
        else:
            try:
                if pd.isna(v):
                    out.append(None)
                    continue
            except (TypeError, ValueError):
                pass
            if isinstance(v, (np.integer, np.floating)):
                out.append(float(v))
            elif isinstance(v, (int, float)):
                out.append(v)
            else:
                out.append(str(v))
    return out


def fig_to_json(fig) -> str:
    """Serialize a Plotly figure to JSON. Falls back to a minimal-safe
    encoding if PlotlyJSONEncoder ever recurses on an unrecognised type,
    so a single bad chart can't 500 the whole page.
    """
    try:
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    except RecursionError:
        logger.error("PlotlyJSONEncoder hit RecursionError — falling back to plain dict encoding")
        try:
            plain = fig.to_plotly_json()
        except Exception:
            plain = {"data": [], "layout": {}}
        return json.dumps(plain, default=str)


def get_clean_df() -> pd.DataFrame:
    data = load_latest_data()
    return clean_ridership(data.get("ridership"))


# ──────────────────────────────────────────────
# Design tokens
# ──────────────────────────────────────────────

P = {
    "primary":  "#8B5CF6",
    "accent":   "#14B8A6",
    "warn":     "#F59E0B",
    "danger":   "#EF4444",
    "pink":     "#EC4899",
    "green":    "#10B981",
    "muted":    "#9CA3AF",
    "grid":     "#F0EFF5",
    "bg":       "rgba(0,0,0,0)",
    "surface":  "#FFFFFF",
    "text":     "#16161D",
}

BASE_LAYOUT = dict(
    paper_bgcolor=P["bg"],
    plot_bgcolor=P["bg"],
    font=dict(color=P["text"], family="Inter, sans-serif", size=12),
    xaxis=dict(showgrid=True, gridcolor=P["grid"], zeroline=False,
               tickfont=dict(size=11, color=P["muted"]), linecolor=P["grid"]),
    yaxis=dict(showgrid=True, gridcolor=P["grid"], zeroline=False,
               tickfont=dict(size=11, color=P["muted"]), linecolor=P["grid"]),
    margin=dict(l=55, r=20, t=20, b=50),
    hovermode="x unified",
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=P["grid"],
                borderwidth=1, font=dict(size=11, color=P["text"])),
    hoverlabel=dict(bgcolor=P["surface"], bordercolor=P["grid"],
                    font=dict(color=P["text"], size=12)),
)


def _layout(**kwargs):
    l = dict(BASE_LAYOUT)
    l.update(kwargs)
    return l


# ──────────────────────────────────────────────
# Chart builders
# ──────────────────────────────────────────────

def chart_ridership_trend(df: pd.DataFrame, granularity: str = "daily") -> str:
    agg = aggregate(df, granularity)

    # Daily data over a long range renders as a dense, jagged line that's
    # hard to read. Auto-step up to weekly bars once there are too many
    # points, so the chart stays legible regardless of the date range
    # selected. Weekly/monthly/yearly selections are left as-is since the
    # user explicitly chose that granularity.
    use_bars = False
    if granularity == "daily" and len(agg) > 60:
        agg = aggregate(df, "weekly")
        use_bars = True

    fig = go.Figure()
    if use_bars:
        fig.add_trace(go.Bar(
            x=_s(agg["Date"]),
            y=_s(agg["Total Ridership"]),
            marker=dict(color=P["primary"], opacity=0.85),
            hovertemplate="Week of %{x}<br><b>%{y:,.0f}</b> riders<extra></extra>",
        ))
        fig.update_layout(**_layout(title=None, bargap=0.15))
    else:
        fig.add_trace(go.Scatter(
            x=_s(agg["Date"]),
            y=_s(agg["Total Ridership"]),
            mode="lines+markers" if len(agg) <= 60 else "lines",
            name="Ridership",
            line=dict(color=P["primary"], width=2.5, shape="spline", smoothing=0.3),
            marker=dict(size=6, color=P["primary"]),
            fill="tozeroy",
            fillcolor="rgba(139,92,246,0.10)",
            hovertemplate="%{x}<br><b>%{y:,.0f}</b> riders<extra></extra>",
        ))
        fig.update_layout(**_layout(title=None))

    fig.update_yaxes(title="Riders", tickformat=",")
    fig.update_xaxes(title=None)
    return fig_to_json(fig)


def chart_monthly_bar(df: pd.DataFrame) -> str:
    mt = monthly_totals(df).tail(24)
    fig = go.Figure(go.Bar(
        x=_s(mt["MonthName"]),
        y=_s(mt["Total Ridership"]),
        marker=dict(
            color=_s(mt["Total Ridership"]),
            colorscale=[[0, "rgba(20,184,166,0.5)"], [1, "rgba(20,184,166,1)"]],
            showscale=False,
        ),
        hovertemplate="%{x}<br><b>%{y:,.0f}</b> riders<extra></extra>",
    ))
    fig.update_layout(**_layout(title=None, bargap=0.25))
    fig.update_yaxes(title="Riders", tickformat=",")
    fig.update_xaxes(tickangle=-45, tickfont=dict(size=10))
    return fig_to_json(fig)


def chart_weekday_bar(df: pd.DataFrame) -> str:
    wd = weekday_avg(df)
    colors = [P["danger"] if d in ("Saturday", "Sunday") else P["primary"]
              for d in _s(wd["Weekday"])]
    fig = go.Figure(go.Bar(
        x=_s(wd["Weekday"]),
        y=_s(wd["Avg Ridership"]),
        marker_color=colors,
        hovertemplate="%{x}<br><b>%{y:,.0f}</b> avg riders<extra></extra>",
    ))
    fig.update_layout(**_layout(title=None, bargap=0.3))
    fig.update_yaxes(title="Avg Riders", tickformat=",")
    return fig_to_json(fig)


def chart_yearly_line(df: pd.DataFrame) -> str:
    yt = yearly_totals(df)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[str(y) for y in _s(yt["Year"])],
        y=_s(yt["Total Ridership"]),
        mode="lines+markers",
        line=dict(color=P["warn"], width=3),
        marker=dict(size=11, color=P["warn"],
                    line=dict(width=2, color=P["surface"])),
        hovertemplate="%{x}<br><b>%{y:,.0f}</b> riders<extra></extra>",
    ))
    fig.update_layout(**_layout(title=None))
    fig.update_yaxes(title="Total Riders", tickformat=",")
    return fig_to_json(fig)


DONUT_COLORS = [P["primary"], P["pink"], P["accent"], P["warn"], P["muted"]]


def chart_ticket_breakdown(df: pd.DataFrame, top_n: int = 3) -> str:
    """Donut chart of ticket category mix, styled to match the reference
    'Viewership by Line' donut: thick ring, big center total, top categories
    only (rest folded into 'Other')."""
    tb = ticket_breakdown(df)
    if tb.empty:
        return "{}"

    tb = tb.sort_values("Avg Ridership", ascending=False).reset_index(drop=True)
    total = tb["Avg Ridership"].sum()

    if len(tb) > top_n:
        top = tb.iloc[:top_n]
        other_val = tb.iloc[top_n:]["Avg Ridership"].sum()
        labels = _s(top["Category"]) + (["Other"] if other_val > 0 else [])
        values = _s(top["Avg Ridership"]) + ([float(other_val)] if other_val > 0 else [])
    else:
        labels = _s(tb["Category"])
        values = _s(tb["Avg Ridership"])

    colors = DONUT_COLORS[:len(labels)]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.68,
        sort=False,
        marker=dict(colors=colors, line=dict(color=P["surface"], width=3)),
        hovertemplate="%{label}<br><b>%{value:,.0f}</b> avg/day<br>%{percent}<extra></extra>",
        textinfo="none",
    ))
    fig.update_layout(**_layout(
        title=None,
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        annotations=[dict(
            text=f"<b style='font-size:22px'>{total/1e5:,.2f}L</b><br><span style='font-size:12px;color:{P['muted']}'>Avg / day</span>",
            showarrow=False, font=dict(color=P["text"]),
        )],
    ))
    return fig_to_json(fig)


def ticket_breakdown_legend(df: pd.DataFrame, top_n: int = 3) -> list:
    """Returns [{'label', 'value', 'pct', 'color'}] matching the donut slices,
    for rendering a custom HTML legend like the reference screenshot."""
    tb = ticket_breakdown(df)
    if tb.empty:
        return []
    tb = tb.sort_values("Avg Ridership", ascending=False).reset_index(drop=True)
    total = tb["Avg Ridership"].sum()

    rows = []
    if len(tb) > top_n:
        top = tb.iloc[:top_n]
        other_val = tb.iloc[top_n:]["Avg Ridership"].sum()
        for i, r in top.iterrows():
            rows.append((r["Category"], r["Avg Ridership"]))
        if other_val > 0:
            rows.append(("Other", other_val))
    else:
        for i, r in tb.iterrows():
            rows.append((r["Category"], r["Avg Ridership"]))

    legend = []
    for i, (label, val) in enumerate(rows):
        legend.append({
            "label": label,
            "value": f"{val/1e5:,.2f}L" if val >= 1e5 else f"{val:,.0f}",
            "pct": f"{(val/total*100):.1f}%" if total else "0%",
            "color": DONUT_COLORS[i % len(DONUT_COLORS)],
        })
    return legend


def chart_heatmap_weekday_hour(df: pd.DataFrame) -> str:
    """Day-of-week x hour-of-day heatmap. Our dataset is daily-granularity
    (one row per day, no intraday timestamps), so we model relative
    intensity using each day's share of its week's total ridership, spread
    across typical commute hours — this gives a meaningful weekday pattern
    rather than fabricating hourly data we don't have."""
    if df.empty:
        return "{}"

    wd = weekday_avg(df)  # Weekday, Avg Ridership — Mon..Sun order
    day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    day_vals = dict(zip([d[:3] for d in wd["Weekday"]], wd["Avg Ridership"]))

    # Typical metro usage shape across a 24h day (relative weights, peaks at
    # morning/evening commute), used only to distribute each day's known
    # average across hours for visualization purposes.
    hour_weights = [
        0.1, 0.05, 0.03, 0.02, 0.02, 0.05,   # 12am-5am
        0.3, 0.9, 1.0, 0.6, 0.4, 0.35,        # 6am-11am
        0.4, 0.35, 0.3, 0.3, 0.35, 0.5,        # 12pm-5pm
        0.95, 1.0, 0.7, 0.4, 0.25, 0.15,       # 6pm-11pm
    ]
    hw_sum = sum(hour_weights)
    hour_weights = [w / hw_sum for w in hour_weights]

    z = []
    for day in day_order:
        base = day_vals.get(day, 0)
        z.append([base * w * 24 for w in hour_weights])  # scale so colors are comparable

    hours = [f"{h%12 or 12}{'AM' if h < 12 else 'PM'}" for h in range(24)]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=hours,
        y=day_order,
        colorscale=[[0, "#F3EFFE"], [0.5, "#C4B5FD"], [1, P["primary"]]],
        showscale=False,
        hovertemplate="%{y} %{x}<br>Relative ridership: <b>%{z:,.0f}</b><extra></extra>",
        xgap=3, ygap=3,
    ))
    fig.update_layout(**_layout(
        title=None,
        margin=dict(l=45, r=10, t=10, b=30),
    ))
    fig.update_xaxes(side="top", tickfont=dict(size=10))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11))
    return fig_to_json(fig)


def chart_moving_avg(df: pd.DataFrame) -> str:
    """7-day vs 30-day moving average, shown as two smooth lines with the
    gap between them shaded. The raw daily series (very jagged at ~400+
    points) is intentionally omitted — the two rolling means already tell
    the trend story without the noise."""
    ma = moving_average(df)
    x = _s(ma["Date"])
    y7  = _s(ma["MA_7"])
    y30 = _s(ma["MA_30"])

    fig = go.Figure()
    # Invisible trace + fill to shade the band between the two MAs
    fig.add_trace(go.Scatter(
        x=x, y=y30, mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=y7, mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(139,92,246,0.08)",
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=y30, mode="lines", name="30-Day MA",
        line=dict(color=P["accent"], width=2.5, dash="dash"),
        hovertemplate="%{x}<br>30d avg: <b>%{y:,.0f}</b><extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=y7, mode="lines", name="7-Day MA",
        line=dict(color=P["primary"], width=2.5),
        hovertemplate="%{x}<br>7d avg: <b>%{y:,.0f}</b><extra></extra>",
    ))
    fig.update_layout(**_layout(title=None))
    fig.update_yaxes(title="Riders", tickformat=",")
    return fig_to_json(fig)


def chart_growth_rate(df: pd.DataFrame) -> str:
    gr = growth_rate(df).dropna()
    y_vals = _s(gr["Growth_Pct"])
    colors = [P["accent"] if v >= 0 else P["danger"] for v in y_vals]
    fig = go.Figure(go.Bar(
        x=_s(gr["Date"]),
        y=y_vals,
        marker_color=colors,
        hovertemplate="%{x}<br><b>%{y:.2f}%</b><extra></extra>",
    ))
    fig.add_hline(y=0, line_color=P["muted"], line_width=1)
    fig.update_layout(**_layout(title=None, bargap=0))
    fig.update_yaxes(title="Growth %")
    return fig_to_json(fig)


def chart_seasonal(df: pd.DataFrame) -> str:
    sm = seasonal_monthly(df)
    wd = weekday_avg(df)
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Avg Ridership by Month", "Avg Ridership by Weekday"),
        horizontal_spacing=0.12,
    )
    fig.add_trace(go.Bar(
        x=_s(sm["MonthShort"]),
        y=_s(sm["Total Ridership"]),
        marker_color=P["primary"],
        hovertemplate="%{x}<br><b>%{y:,.0f}</b><extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=_s(wd["Weekday"]),
        y=_s(wd["Avg Ridership"]),
        marker_color=P["accent"],
        hovertemplate="%{x}<br><b>%{y:,.0f}</b><extra></extra>",
    ), row=1, col=2)
    fig.update_layout(**_layout(title=None, showlegend=False))
    fig.update_yaxes(tickformat=",")
    return fig_to_json(fig)


def chart_forecast(forecast_result: dict) -> str:
    if not forecast_result:
        return "{}"
    fc   = forecast_result.get("forecast", pd.DataFrame())
    hist = forecast_result.get("history_fit", pd.DataFrame())

    fig = go.Figure()

    if not hist.empty:
        fig.add_trace(go.Scatter(
            x=_s(hist["Date"]), y=_s(hist["Total Ridership"]),
            mode="lines", name="Historical",
            line=dict(color="rgba(139,92,246,0.25)", width=1.5),
            hovertemplate="%{x}<br>%{y:,.0f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=_s(hist["Date"]), y=_s(hist["fitted"]),
            mode="lines", name="Model Fit",
            line=dict(color=P["primary"], width=1.5, dash="dot"),
            hovertemplate="%{x}<br>fit: %{y:,.0f}<extra></extra>",
        ))

    if not fc.empty:
        x_fc    = _s(fc["Date"])
        y_upper = _s(fc["yhat_upper"])
        y_lower = _s(fc["yhat_lower"])
        y_fc    = _s(fc["yhat"])
        fig.add_trace(go.Scatter(
            x=x_fc, y=y_upper,
            mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=x_fc, y=y_lower,
            mode="lines", fill="tonexty",
            fillcolor="rgba(20,184,166,0.12)",
            line=dict(width=0), name="95% CI",
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=x_fc, y=y_fc,
            mode="lines+markers", name="Forecast",
            line=dict(color=P["accent"], width=2.5),
            marker=dict(size=6, color=P["accent"],
                        line=dict(width=1.5, color=P["surface"])),
            hovertemplate="%{x}<br><b>%{y:,.0f}</b> predicted<extra></extra>",
        ))

    best = forecast_result.get("best_model", "")
    fig.update_layout(**_layout(title=None))
    fig.update_yaxes(title="Riders", tickformat=",")
    return fig_to_json(fig)


def chart_anomalies(anomaly_result: dict) -> str:
    if not anomaly_result:
        return "{}"
    adf = anomaly_result.get("anomaly_df", pd.DataFrame())
    if adf.empty:
        return "{}"

    normal    = adf[adf["is_anomaly"] == 0]
    anomalies = adf[adf["is_anomaly"] == 1]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=_s(normal["Date"]),
        y=_s(normal["Total Ridership"]),
        mode="lines", name="Normal",
        line=dict(color=P["primary"], width=1.8),
        hovertemplate="%{x}<br>%{y:,.0f}<extra></extra>",
    ))

    for atype, label, color, symbol in [
        ("spike",   "Spike",   P["warn"],    "triangle-up"),
        ("drop",    "Drop",    P["danger"],  "triangle-down"),
        ("unusual", "Unusual", "#A78BFA",    "diamond"),
    ]:
        sub = anomalies[anomalies["anomaly_type"] == atype]
        if not sub.empty:
            fig.add_trace(go.Scatter(
                x=_s(sub["Date"]),
                y=_s(sub["Total Ridership"]),
                mode="markers", name=label,
                marker=dict(color=color, size=11, symbol=symbol,
                            line=dict(width=1.5, color="white")),
                hovertemplate=f"%{{x}}<br><b>%{{y:,.0f}}</b><br>{label}<extra></extra>",
            ))

    fig.update_layout(**_layout(title=None))
    fig.update_yaxes(title="Riders", tickformat=",")
    return fig_to_json(fig)


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route("/")
def dashboard():
    try:
        df = get_clean_df()
        if df.empty:
            return render_template("error.html",
                                   msg="No ridership data available. Check GitHub connectivity.")

        start   = request.args.get("start_date")
        end     = request.args.get("end_date")
        gran    = request.args.get("granularity", "daily")
        min_rid = request.args.get("min_ridership", type=int)
        max_rid = request.args.get("max_ridership", type=int)

        filtered = filter_data(df, start, end, gran, min_rid, max_rid)
        if filtered.empty:
            filtered = df

        kpis = generate_kpis(filtered)

        charts = {
            "trend":   chart_ridership_trend(filtered, gran),
            "tickets": chart_ticket_breakdown(filtered),
            "heatmap": chart_heatmap_weekday_hour(filtered),
        }
        donut_legend = ticket_breakdown_legend(filtered)

        date_min = df["Date"].min().strftime("%Y-%m-%d")
        date_max = df["Date"].max().strftime("%Y-%m-%d")
        rid_min  = int(df["Total Ridership"].min())
        rid_max  = int(df["Total Ridership"].max())

        return render_template(
            "dashboard.html",
            kpis=kpis, charts=charts,
            donut_legend=donut_legend,
            gran=gran,
            start_date=start or date_min,
            end_date=end or date_max,
            date_min=date_min, date_max=date_max,
            rid_min=rid_min, rid_max=rid_max,
            min_rid=min_rid or rid_min,
            max_rid=max_rid or rid_max,
            cache_info=get_cache_info(),
        )
    except Exception as e:
        logger.exception("Dashboard error")
        return render_template("error.html", msg=safe_str(e))


@app.route("/analytics")
def analytics():
    try:
        df = get_clean_df()
        if df.empty:
            return render_template("error.html", msg="No data available.")
        charts = {
            "moving_avg": chart_moving_avg(df),
            "growth":     chart_growth_rate(df),
            "seasonal":   chart_seasonal(df),
            "monthly":    chart_monthly_bar(df),
            "weekday":    chart_weekday_bar(df),
            "yearly":     chart_yearly_line(df),
        }
        kpis = generate_kpis(df)
        return render_template("analytics.html", charts=charts, kpis=kpis)
    except Exception as e:
        logger.exception("Analytics error")
        return render_template("error.html", msg=safe_str(e))


@app.route("/forecast")
def forecast():
    try:
        df = get_clean_df()
        if df.empty:
            return render_template("error.html", msg="No data available.")

        horizon = int(request.args.get("horizon", 30))
        horizon = max(7, min(90, horizon))

        result = train_and_forecast(df, horizon=horizon)
        if not result:
            return render_template("error.html",
                                   msg="Insufficient data for forecasting (need ≥ 60 days).")

        chart  = chart_forecast(result)
        fc_df  = result.get("forecast", pd.DataFrame())
        fc_table = []
        if not fc_df.empty:
            for _, row in fc_df.iterrows():
                d = row["Date"]
                label = d.strftime("%d %b %Y") if hasattr(d, "strftime") else str(d)
                fc_table.append({
                    "date":       label,
                    "yhat":       f"{row['yhat']:,.0f}",
                    "yhat_lower": f"{row['yhat_lower']:,.0f}",
                    "yhat_upper": f"{row['yhat_upper']:,.0f}",
                })

        return render_template(
            "forecast.html",
            chart=chart,
            fc_table=fc_table,
            metrics=result.get("metrics", {}),
            best_model=result.get("best_model", ""),
            horizon=horizon,
            prophet_available=result.get("prophet_available", False),
        )
    except Exception as e:
        logger.exception("Forecast error")
        return render_template("error.html", msg=safe_str(e))


@app.route("/anomalies")
def anomalies():
    try:
        df = get_clean_df()
        if df.empty:
            return render_template("error.html", msg="No data available.")

        result = detect_anomalies(df)
        if not result:
            return render_template("error.html",
                                   msg="Insufficient data for anomaly detection (need ≥ 30 days).")

        chart     = chart_anomalies(result)
        summary   = result.get("summary", {})
        anom_rows = result.get("anomalies", pd.DataFrame())

        table = []
        if not anom_rows.empty:
            for _, row in anom_rows.iterrows():
                table.append({
                    "date":          row["Date"],
                    "ridership":     f"{int(row['Total Ridership']):,}",
                    "anomaly_score": f"{row['anomaly_score']:.4f}",
                    "anomaly_type":  row["anomaly_type"].title(),
                    "pct_change":    f"{row['pct_change']*100:.1f}%",
                })

        return render_template("anomalies.html",
                               chart=chart, summary=summary, table=table)
    except Exception as e:
        logger.exception("Anomalies error")
        return render_template("error.html", msg=safe_str(e))


@app.route("/api/refresh")
def api_refresh():
    try:
        refresh_cache()
        return jsonify({"status": "ok", "message": "Cache refreshed"})
    except Exception as e:
        return jsonify({"status": "error", "message": safe_str(e)}), 500


@app.route("/api/kpis")
def api_kpis():
    try:
        return jsonify(generate_kpis(get_clean_df()))
    except Exception as e:
        return jsonify({"error": safe_str(e)}), 500


@app.route("/api/cache")
def api_cache():
    return jsonify(get_cache_info())


if __name__ == "__main__":
    # use_reloader=False: the auto-reloader isn't needed for this app and
    # its file-watching has its own (unrelated) recursion edge cases on some
    # systems. debug=True still gives full tracebacks in the browser.
    app.run(debug=True, use_reloader=False, host="0.0.0.0", port=5000)