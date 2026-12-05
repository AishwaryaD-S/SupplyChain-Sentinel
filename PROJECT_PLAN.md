# SupplyChain Sentinel — Architecture & Project Specification

## Business problem
Logistics teams need an earlier view of shipment delay risk and operational patterns. This prototype scores shipment records using only planned/pre-shipment attributes and summarizes portfolio-level risk. It is a decision-support demonstration, not a production logistics system or live carrier integration.

## Intended user journey
1. Open the command center and review the bundled reference dataset and held-out model metrics.
2. Download the upload template or prepare a CSV/XLSX with required pre-shipment fields.
3. Upload the portfolio. The app validates file type, size, row count, required fields, numeric ranges, and removes invalid rows.
4. The trained pipeline generates a delay probability for each valid row.
5. The dashboard summarizes Low/Medium/High risk counts and previews records.
6. Download the full predictions as CSV/Excel or a concise executive PDF.
7. Use the single-shipment form for an individual scenario.

## Architecture

```text
CSV/XLSX upload ──> Validation & normalization ──> Feature preparation
                                                   │
Training/demo data ──> Preprocessing + RandomForest pipeline
                                                   │
                                                   v
                                           Probability scoring
                                                   │
                          ┌────────────────────────┼────────────────────┐
                          v                        v                    v
                    Dashboard summary        CSV/XLSX export       PDF report
```

## Model inputs
Categorical: `shipping_mode`, `market`, `region`, `category`.
Numeric: `scheduled_days`, `order_value`, `quantity`, `supplier_reliability`, `distance_km`, `month`, `is_peak_season`.

## Leakage prevention
For pre-shipment scoring, do not include actual delivery date, actual shipping duration, delivery status, late-delivery labels, or any other field only known after the outcome. Historical labels are used only to train/evaluate. A proper prospective test requires a timestamped feature snapshot and a later outcome label.

## Dataset strategy
The bundled 5,000-row dataset is synthetic and explicitly for demonstration/testing. The app can train on the supported DataCo-format historical dataset when placed at `data/raw/DataCoSupplyChainDataset.csv`, but verify its license and data dictionary before use. Its `Late_delivery_risk` label is a retrospective target; it is not a guarantee of future predictive validity. Supplier reliability and distance are defaults in the DataCo adapter unless real values are provided; this limits the meaning of those feature effects.

## Evaluation
Current training uses a stratified random holdout for a starter benchmark. A stronger project evaluation should compare Logistic Regression and tree-based baselines, use time-aware/group-aware splits where the data supports them, report PR-AUC/recall/precision/calibration, and document the prediction timestamp and threshold costs. Synthetic-data scores are not real-world evidence.

## Risk thresholds
Low < 0.35; Medium >= 0.35 and < 0.65; High >= 0.65. Thresholds are demonstration defaults and should be tuned to operational costs and validated probabilities.

## Current scope and limitations
- Batch scoring is supported for CSV/XLSX.
- Supplier name is retained in result exports when supplied; a validated supplier risk model/segmentation is not yet implemented.
- SHAP explanations and live carrier APIs are not implemented in this release.
- Uploads are local session-associated files under `instance/uploads`; they are excluded from Git. This prototype does not provide user authentication or multi-tenant data isolation.
- PDF and Excel exports are report outputs, not a certified operational recommendation.
