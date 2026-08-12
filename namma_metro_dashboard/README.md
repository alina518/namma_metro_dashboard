# 🚇 Namma Metro Smart Analytics Platform

An interactive analytics dashboard that **automatically fetches** daily ridership data from the [Namma Metro Ridership Tracker](https://github.com/thecont1/namma-metro-ridership-tracker) GitHub repository.  
No manual CSV downloads. No database. Runs entirely locally.

---

## Features

| Page | Route | Description |
|---|---|---|
| Dashboard | `/` | KPI cards, trend / monthly / weekday / yearly / ticket-mix charts, interactive filters |
| Analytics | `/analytics` | Moving averages, growth rate, seasonality analysis, ticket breakdown |
| Forecast | `/forecast` | Linear Regression + Random Forest (+ Prophet if installed) — auto-selects best model |
| Anomalies | `/anomalies` | Isolation Forest anomaly detection with spike/drop classification |

### Key capabilities
- **Live GitHub ingestion** — CSV files fetched fresh on startup, cached for 30 minutes
- **Zero manual steps** — repo structure changes are handled automatically via API discovery
- **ML pipeline** — auto model comparison (RMSE / MAE / R²), rolling forecast with 95% CI
- **Dark / light mode** toggle
- **Responsive layout** — works on mobile

---

## Setup

### 1. Clone & enter the project
```bash
git clone <this-repo>
cd namma_metro_dashboard
```

### 2. Create virtual environment (recommended)
```bash
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
.venv\Scripts\activate.bat     # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

**Optional — Prophet (better long-range forecasting):**
```bash
pip install prophet
```
> Prophet requires `pystan` and a C++ compiler. If it fails, the app works fine without it.

### 4. Run
```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## Project Structure

```
namma_metro_dashboard/
│
├── app.py                        ← Flask entry point, all routes & chart builders
│
├── services/
│   ├── github_loader.py          ← GitHub API discovery, raw CSV fetch, 30-min cache
│   └── data_processor.py         ← Cleaning, KPIs, aggregations, filters
│
├── ml/
│   ├── forecasting.py            ← LR + RF + Prophet, auto model selection
│   └── anomaly_detection.py      ← Isolation Forest with spike/drop classification
│
├── templates/
│   ├── base.html                 ← Dark sidebar layout, Bootstrap 5, Plotly
│   ├── dashboard.html            ← KPI cards + 5 charts + filter bar
│   ├── analytics.html            ← MA, growth rate, seasonality, ticket mix
│   ├── forecast.html             ← Model comparison + forecast table + chart
│   ├── anomalies.html            ← Anomaly chart + sortable event log
│   └── error.html                ← Graceful error page
│
├── static/css/                   ← (reserved for custom overrides)
├── static/js/                    ← (reserved for custom scripts)
├── requirements.txt
└── README.md
```

---

## Data Source

All data is fetched directly from:  
**https://github.com/thecont1/namma-metro-ridership-tracker**

The primary dataset (`NammaMetro_Ridership_Dataset.csv`) is updated daily by automated scrapers from BMRCL's ridership page. Dataset begins **26 October 2024**.

### CSV columns (primary dataset)
| Column | Description |
|---|---|
| Record Date | Date of the ridership record |
| Total Smart Cards | Smart card trips |
| Stored Value Card | SVC trips |
| One/Three/Five Day Pass | Pass category trips |
| Tokens | Token trips |
| Total NCMC | NCMC card trips |
| Group Ticket | Group ticket trips |
| Total QR | All QR-based trips |
| QR NammaMetro / WhatsApp / Paytm | QR platform breakdown |

**Total Ridership** is computed by summing all ticket columns if not already present.

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /api/kpis` | JSON KPI summary |
| `GET /api/refresh` | Force-clear cache and reload data |
| `GET /api/cache` | Cache metadata (age, expiry) |

---

## Notes

- **GitHub rate limits**: The app uses the unauthenticated API (60 req/hour). For heavy usage, set a `GITHUB_TOKEN` environment variable and update `github_loader.py` to pass it in the `Authorization` header.
- **Forecasting** needs ≥ 60 days of data; anomaly detection needs ≥ 30 days.
- **Prophet** requires `pystan` ≥ 3 and a working C++ toolchain.

---

## License

MIT
