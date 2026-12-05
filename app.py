
from __future__ import annotations

import io
import json
import uuid
import os
from pathlib import Path

import pandas as pd
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_file,
    session,
    redirect,
    url_for,
    flash,
)
from werkzeug.utils import secure_filename

from config import METRICS_PATH, MODEL_PATH, BASE_DIR
from sentinel.data import FEATURES, load_training_data
from sentinel.model import load_model, train_and_save


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

TEMPLATE_DIR = BASE_DIR / "app" / "templates"
STATIC_DIR = BASE_DIR / "app" / "static"

app = Flask(
    __name__,
    template_folder=str(TEMPLATE_DIR),
    static_folder=str(STATIC_DIR),
)

app.config.update(
    SECRET_KEY=os.environ.get(
        "SECRET_KEY",
        "local-development-key-change-in-production",
    ),
    MAX_CONTENT_LENGTH=10 * 1024 * 1024,
)

UPLOAD_DIR = BASE_DIR / "instance" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED = {".csv", ".xlsx"}

REQUIRED_UPLOAD = [
    "shipping_mode",
    "market",
    "region",
    "category",
    "scheduled_days",
    "order_value",
    "quantity",
]

ALIASES = {
    "shipping_mode": [
        "shipping_mode",
        "shipping mode",
        "shipping_method",
    ],
    "market": ["market"],
    "region": ["region", "order region"],
    "category": ["category", "category name", "product category"],
    "scheduled_days": [
        "scheduled_days",
        "scheduled days",
        "days for shipment (scheduled)",
    ],
    "order_value": ["order_value", "order value", "sales"],
    "quantity": ["quantity", "order item quantity"],
    "supplier_reliability": [
        "supplier_reliability",
        "supplier reliability",
    ],
    "distance_km": ["distance_km", "distance km", "distance"],
    "month": ["month", "order month"],
    "supplier": ["supplier", "supplier_name", "supplier name", "vendor"],
}


# --------------------------------------------------
# MODEL AND METRICS
# --------------------------------------------------

def get_model_and_metrics():
    model = load_model()

    metrics = (
        json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        if METRICS_PATH.exists()
        else {}
    )

    return model, metrics


# --------------------------------------------------
# DATASET UPLOAD VALIDATION
# --------------------------------------------------

def read_upload(file_storage):
    suffix = Path(
        secure_filename(file_storage.filename or "")
    ).suffix.lower()

    if suffix not in ALLOWED:
        raise ValueError("Upload a .csv or .xlsx file only.")

    try:
        if suffix == ".csv":
            raw = pd.read_csv(file_storage, encoding="utf-8-sig")
        else:
            raw = pd.read_excel(
                file_storage,
                engine="openpyxl",
            )

    except Exception as exc:
        raise ValueError(
            "Could not read this file. Check that it is a valid CSV "
            f"or Excel workbook. Details: {exc}"
        ) from exc

    if raw.empty:
        raise ValueError("The uploaded file contains no data rows.")

    if len(raw) > 100000:
        raise ValueError(
            "Please upload at most 100,000 rows per analysis."
        )

    normalized = {
        str(column).strip().lower(): column
        for column in raw.columns
    }

    rename = {}

    for target, candidates in ALIASES.items():
        for candidate in candidates:
            if candidate in normalized:
                rename[normalized[candidate]] = target
                break

    df = raw.rename(columns=rename).copy()

    missing = [
        column
        for column in REQUIRED_UPLOAD
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
            + ". Download the CSV template for the expected format."
        )

    defaults = {
        "supplier_reliability": 0.85,
        "distance_km": 500.0,
        "month": 6,
    }

    for column, default in defaults.items():
        if column not in df.columns:
            df[column] = default

    numeric_columns = [
        "scheduled_days",
        "order_value",
        "quantity",
        "supplier_reliability",
        "distance_km",
        "month",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    categorical_columns = [
        "shipping_mode",
        "market",
        "region",
        "category",
    ]

    for column in categorical_columns:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

    before = len(df)

    df = df.dropna(
        subset=REQUIRED_UPLOAD
        + [
            "supplier_reliability",
            "distance_km",
            "month",
        ]
    )

    df = df[
        df["scheduled_days"].between(1, 30)
        & df["order_value"].ge(0)
        & df["quantity"].ge(1)
        & df["supplier_reliability"].between(0, 1)
        & df["distance_km"].ge(0)
        & df["month"].between(1, 12)
    ]

    if df.empty:
        raise ValueError(
            "No valid rows remain after validation. "
            "Check numeric values and allowed ranges."
        )

    df["is_peak_season"] = (
        df["month"].isin([11, 12]).astype(int)
    )

    return (
        raw,
        df,
        before - len(df),
        ("supplier" in df.columns),
    )


# --------------------------------------------------
# UPLOAD HISTORY
# --------------------------------------------------

def summarize_upload(upload_id):
    if not upload_id:
        return None

    path = UPLOAD_DIR / f"{upload_id}.csv"

    if not path.exists():
        return None

    return pd.read_csv(path)


# --------------------------------------------------
# MAIN DASHBOARD
# --------------------------------------------------

@app.get("/")
def dashboard():

    df, source = load_training_data()

    _, metrics = get_model_and_metrics()

    total = len(df)

    late_rate = (
        float(df["late_delivery"].mean())
        if total
        else 0.0
    )

    summary = {
        "rows": total,
        "late_rate": late_rate,
        "source": source,
        "avg_order_value": (
            float(df["order_value"].mean())
            if total
            else 0.0
        ),
    }

    by_mode = (
        df.groupby("shipping_mode")["late_delivery"]
        .mean()
        .sort_values(ascending=False)
        .round(3)
        .to_dict()
    )

    uploaded = None
    upload_stats = None

    upload_id = session.get("upload_id")

    if upload_id:

        result = summarize_upload(upload_id)

        if result is not None:

            uploaded = {
                "rows": len(result),
                "high": int(
                    (result["risk"] == "HIGH").sum()
                ),
                "medium": int(
                    (result["risk"] == "MEDIUM").sum()
                ),
                "low": int(
                    (result["risk"] == "LOW").sum()
                ),
                "mean_probability": float(
                    result["delay_probability"].mean()
                ),
            }

            upload_stats = result.head(12).to_dict(
                orient="records"
            )

    return render_template(
        "dashboard.html",
        summary=summary,
        metrics=metrics,
        by_mode=by_mode,
        uploaded=uploaded,
        upload_stats=upload_stats,
    )


# --------------------------------------------------
# DATASET UPLOAD AND PREDICTION
# --------------------------------------------------

@app.post("/upload")
def upload_dataset():

    if (
        "dataset" not in request.files
        or not request.files["dataset"].filename
    ):
        flash(
            "Choose a CSV or Excel file before analyzing.",
            "error",
        )

        return redirect(
            url_for("dashboard") + "#upload"
        )

    try:

        _, clean, removed, has_supplier = read_upload(
            request.files["dataset"]
        )

        model, _ = get_model_and_metrics()

        X = clean[FEATURES]

        probabilities = model.predict_proba(X)[:, 1]

        result = clean.copy()

        result["delay_probability"] = probabilities

        result["risk"] = pd.cut(
            probabilities,
            bins=[-0.001, 0.35, 0.65, 1.001],
            labels=["LOW", "MEDIUM", "HIGH"],
        ).astype(str)

        if "supplier" not in result.columns:
            result["supplier"] = "Not provided"

        result["shipment_reference"] = [
            f"ROW-{index + 1:05d}"
            for index in range(len(result))
        ]

        upload_id = uuid.uuid4().hex

        result.to_csv(
            UPLOAD_DIR / f"{upload_id}.csv",
            index=False,
        )

        session["upload_id"] = upload_id
        session["upload_removed"] = removed
        session["upload_has_supplier"] = has_supplier

        flash(
            f"Analysis complete: {len(result):,} valid records "
            f"analyzed; {removed:,} rows excluded during validation.",
            "success",
        )

    except ValueError as exc:

        flash(str(exc), "error")

    except Exception as exc:

        app.logger.exception(
            "Dataset analysis failed"
        )

        flash(
            f"Analysis could not be completed: {exc}",
            "error",
        )

    return redirect(
        url_for("dashboard") + "#results"
    )


# --------------------------------------------------
# DOWNLOAD CSV TEMPLATE
# --------------------------------------------------

@app.get("/template.csv")
def template_csv():

    sample = pd.DataFrame(
        [
            {
                "shipping_mode": "Standard",
                "market": "North America",
                "region": "West",
                "category": "Electronics",
                "scheduled_days": 4,
                "order_value": 250.0,
                "quantity": 2,
                "supplier_reliability": 0.88,
                "distance_km": 650,
                "month": 6,
                "supplier": "Supplier A",
            }
        ]
    )

    return send_file(
        io.BytesIO(
            sample.to_csv(index=False).encode("utf-8")
        ),
        mimetype="text/csv",
        as_attachment=True,
        download_name="supplychain_upload_template.csv",
    )


# --------------------------------------------------
# CSV PREDICTION REPORT
# --------------------------------------------------

@app.get("/reports/predictions.csv")
def predictions_csv():

    data = summarize_upload(
        session.get("upload_id", "")
    )

    if data is None:
        return "Run a dataset analysis first.", 404

    return send_file(
        io.BytesIO(
            data.to_csv(index=False).encode("utf-8")
        ),
        mimetype="text/csv",
        as_attachment=True,
        download_name="shipment_risk_predictions.csv",
    )


# --------------------------------------------------
# EXCEL PREDICTION REPORT
# --------------------------------------------------

@app.get("/reports/predictions.xlsx")
def predictions_xlsx():

    data = summarize_upload(
        session.get("upload_id", "")
    )

    if data is None:
        return "Run a dataset analysis first.", 404

    output = io.BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl",
    ) as writer:

        data.to_excel(
            writer,
            sheet_name="Predictions",
            index=False,
        )

        (
            data.groupby("risk")
            .size()
            .rename("shipments")
            .to_frame()
            .to_excel(
                writer,
                sheet_name="Risk Summary",
            )
        )

    output.seek(0)

    return send_file(
        output,
        mimetype=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        as_attachment=True,
        download_name="supplychain_intelligence_report.xlsx",
    )


# --------------------------------------------------
# PDF EXECUTIVE REPORT
# --------------------------------------------------

@app.get("/reports/executive.pdf")
def executive_pdf():

    data = summarize_upload(
        session.get("upload_id", "")
    )

    if data is None:
        return "Run a dataset analysis first.", 404

    try:

        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter

        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle,
        )

        from reportlab.lib.styles import (
            getSampleStyleSheet,
        )

    except ImportError:

        return (
            "PDF reporting dependency is missing. "
            "Install requirements.txt again.",
            500,
        )

    output = io.BytesIO()

    doc = SimpleDocTemplate(
        output,
        pagesize=letter,
    )

    styles = getSampleStyleSheet()

    story = [
        Paragraph(
            "SUPPLYCHAIN SENTINEL",
            styles["Title"],
        ),
        Paragraph(
            "Executive Shipment Risk Intelligence Report",
            styles["Heading2"],
        ),
        Spacer(1, 14),
    ]

    counts = data["risk"].value_counts()

    table_data = [
        ["Indicator", "Result"],
        ["Shipments analyzed", f"{len(data):,}"],
        ["High risk", f"{int(counts.get('HIGH', 0)):,}"],
        ["Medium risk", f"{int(counts.get('MEDIUM', 0)):,}"],
        ["Low risk", f"{int(counts.get('LOW', 0)):,}"],
        [
            "Average estimated delay probability",
            f"{data['delay_probability'].mean():.1%}",
        ],
    ]

    table = Table(
        table_data,
        colWidths=[300, 150],
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#14253D"),
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white,
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.4,
                    colors.HexColor("#D9E1EA"),
                ),
                (
                    "PADDING",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
            ]
        )
    )

    story.extend(
        [
            table,
            Spacer(1, 18),
            Paragraph(
                "Risk interpretation",
                styles["Heading2"],
            ),
            Paragraph(
                "Risk bands are model probability thresholds: "
                "Low below 35%, Medium from 35% to below 65%, "
                "and High at or above 65%.",
                styles["BodyText"],
            ),
            Spacer(1, 10),
            Paragraph(
                "Important limitations",
                styles["Heading2"],
            ),
            Paragraph(
                "This report contains model estimates, not guaranteed "
                "delivery outcomes. Prediction quality depends on training "
                "data representativeness and the availability of valid "
                "pre-shipment inputs. Validate the model on representative "
                "historical and prospective operational data before "
                "business use.",
                styles["BodyText"],
            ),
            Spacer(1, 16),
            Paragraph(
                "Generated by SupplyChain Sentinel. Synthetic demonstration "
                "model outputs must not be interpreted as real-world "
                "performance.",
                styles["Italic"],
            ),
        ]
    )

    doc.build(story)

    output.seek(0)

    return send_file(
        output,
        mimetype="application/pdf",
        as_attachment=True,
        download_name="supplychain_executive_report.pdf",
    )


# --------------------------------------------------
# SINGLE SHIPMENT PREDICTION API
# --------------------------------------------------

@app.post("/api/predict")
def predict():

    payload = (
        request.get_json(silent=True)
        or request.form.to_dict()
    )

    try:

        month = int(payload.get("month", 6))

        row = {
            "shipping_mode": str(
                payload.get("shipping_mode", "Standard")
            ),
            "market": str(
                payload.get("market", "North America")
            ),
            "region": str(
                payload.get("region", "Central")
            ),
            "category": str(
                payload.get("category", "Electronics")
            ),
            "scheduled_days": float(
                payload.get("scheduled_days", 4)
            ),
            "order_value": float(
                payload.get("order_value", 150)
            ),
            "quantity": int(
                payload.get("quantity", 2)
            ),
            "supplier_reliability": float(
                payload.get("supplier_reliability", 0.85)
            ),
            "distance_km": float(
                payload.get("distance_km", 500)
            ),
            "month": month,
            "is_peak_season": int(
                month in (11, 12)
            ),
        }

        if not (
            1 <= row["scheduled_days"] <= 30
            and 0 <= row["supplier_reliability"] <= 1
            and row["order_value"] >= 0
            and row["quantity"] >= 1
            and row["distance_km"] >= 0
            and 1 <= row["month"] <= 12
        ):

            raise ValueError(
                "Please enter values within the allowed ranges."
            )

        model, _ = get_model_and_metrics()

        probability = float(
            model.predict_proba(
                pd.DataFrame(
                    [row],
                    columns=FEATURES,
                )
            )[0, 1]
        )

        if probability >= 0.65:
            risk = "HIGH"

        elif probability >= 0.35:
            risk = "MEDIUM"

        else:
            risk = "LOW"

        factors = []

        if row["supplier_reliability"] < 0.78:
            factors.append(
                "Supplier reliability is below the preferred level"
            )

        if row["scheduled_days"] <= 2:
            factors.append(
                "Tight scheduled delivery window"
            )

        if row["distance_km"] > 1200:
            factors.append(
                "Long transportation distance"
            )

        if row["is_peak_season"]:
            factors.append(
                "Peak-season demand period"
            )

        if not factors:
            factors.append(
                "No single manually-defined warning condition; "
                "review probability with operational context"
            )

        return jsonify(
            {
                "probability": probability,
                "risk": risk,
                "factors": factors,
                "disclaimer": (
                    "Decision-support estimate from the bundled "
                    "demonstration model; verify with operational data."
                ),
            }
        )

    except (TypeError, ValueError) as exc:

        return jsonify(
            {"error": str(exc)}
        ), 400


# --------------------------------------------------
# MODEL RETRAINING API
# --------------------------------------------------

@app.post("/api/retrain")
def retrain():

    try:

        _, metrics = train_and_save()

        return jsonify(
            {
                "status": "success",
                "metrics": metrics,
            }
        )

    except Exception as exc:

        app.logger.exception(
            "Model retraining failed"
        )

        return jsonify(
            {"error": str(exc)}
        ), 400


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():

    return jsonify(
        {
            "status": "ok",
            "model_exists": MODEL_PATH.exists(),
        }
    )


# --------------------------------------------------
# DOWNLOAD MODEL METRICS
# --------------------------------------------------

@app.get("/reports/model-metrics")
def model_metrics():

    if not METRICS_PATH.exists():
        get_model_and_metrics()

    return send_file(
        METRICS_PATH,
        as_attachment=True,
        download_name="supply_chain_model_metrics.json",
    )


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
    )
