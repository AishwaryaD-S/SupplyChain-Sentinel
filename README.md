# SupplyChain Sentinel

A portfolio-grade supply-chain decision-support prototype. It combines a trained shipment-delay classifier, single-shipment risk assessment, CSV/XLSX portfolio upload, operational summaries, and downloadable CSV, Excel, and PDF reports.

> **Important:** The bundled training data is synthetic demonstration data. Predictions are model estimates, not guarantees. Validate on representative, properly licensed operational data before any business use.

## Features

- Executive command-center dashboard with reference-dataset KPIs and model metrics.
- Manual shipment risk assessment.
- Upload CSV or XLSX shipment portfolios (10 MB / 100,000-row limits).
- Column validation, numeric checks, basic row cleaning, and transparent row exclusion count.
- Per-row probability and Low / Medium / High risk bands.
- Latest analysis summary and preview.
- Downloadable executive PDF, prediction Excel workbook, and prediction CSV.
- Downloadable example CSV template and model metrics JSON.
- Health endpoint at `/health`.

## Quick start (Windows PowerShell)

Use Python 3.11 (recommended).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
python app.py
```

Open http://127.0.0.1:5000

If PowerShell blocks activation for the current terminal, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Upload format

Required columns (case-insensitive aliases are supported for common names):

| Column | Example | Meaning |
|---|---|---|
| `shipping_mode` | Standard | Planned shipping mode |
| `market` | North America | Market |
| `region` | West | Region |
| `category` | Electronics | Product category |
| `scheduled_days` | 4 | Planned shipment duration |
| `order_value` | 250.00 | Order value |
| `quantity` | 2 | Item quantity |

Optional columns: `supplier_reliability` (0–1), `distance_km` (non-negative), `month` (1–12), and `supplier`. If the first three optional model features are absent, the application fills them with documented neutral demonstration defaults (0.85, 500 km, and month 6). For meaningful supplier analysis, provide a supplier identifier and actual, defensible supplier reliability data.

Download the template from the dashboard. Do not upload actual delivery outcomes, delivery status, actual shipping duration, or other post-delivery information as model inputs. Those create target leakage for a pre-shipment prediction use case.

## Risk bands

- Low: probability below 35%
- Medium: 35% to below 65%
- High: 65% or above

These are configurable decision-support thresholds, not calibrated business policy. The current interface shows supplier grouping fields but does not claim a validated supplier-risk score or live tracking.

## Model and evaluation

The starter pipeline uses a Random Forest classifier with preprocessing for categorical and numeric fields. `train.py` trains and saves the pipeline plus held-out metrics under `models/`. Metrics on synthetic data are illustrative only. For a credible deployment evaluation, use time-aware or group-aware validation where appropriate, check class balance and calibration, document the prediction timestamp, and evaluate on representative out-of-time data.

## Tests

```powershell
pytest -q
```

## GitHub preparation

Before pushing, inspect `.gitignore`. Do not commit `.venv/`, secrets, uploaded customer data, or private model artifacts unless intentionally approved. The included demo CSV is synthetic. Set a strong `SECRET_KEY` environment variable in hosted environments.

## Deployment notes

A production deployment should use a production WSGI server (for example Gunicorn on Linux), persistent storage only where required, upload cleanup/retention controls, authentication if data is sensitive, and a secure secret. This local starter runs with Flask's built-in server for development only. Never upload confidential shipment or customer data to a public demo deployment.
