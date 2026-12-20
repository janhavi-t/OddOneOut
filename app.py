
from flask import Flask, render_template, request
import pandas as pd
import joblib

from rag.generator import generate_explanation

app = Flask(__name__)

# Load the trained anomaly detection model
model = joblib.load("models/anomaly_model.joblib")

REQUIRED_COLUMNS = [
    "transaction_id",
    "amount",
    "transaction_hour",
    "location_mismatch",
    "transaction_type"
]

FEATURES = [
    "amount",
    "transaction_hour",
    "location_mismatch"
]


def explain_transaction(row, median_amount):
    reasons = []

    if row["amount"] > median_amount * 3:
        reasons.append("Transaction amount is unusually high")

    if row["transaction_hour"] < 6 or row["transaction_hour"] > 22:
        reasons.append("Transaction occurred at an unusual hour")

    if row["location_mismatch"] == 1:
        reasons.append("Transaction has a location mismatch")

    if not reasons:
        return "No obvious risk indicators identified"

    return "; ".join(reasons)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return "No file selected.", 400

    file = request.files["file"]

    if file.filename == "":
        return "No file selected.", 400

    if not file.filename.lower().endswith(".csv"):
        return "Please upload a CSV file.", 400

    try:
        df = pd.read_csv(file)

        if df.empty:
            return "The uploaded CSV file is empty.", 400

        missing_columns = [
            column for column in REQUIRED_COLUMNS
            if column not in df.columns
        ]

        if missing_columns:
            return (
                "Missing required columns: "
                + ", ".join(missing_columns),
                400
            )

        # Validate numeric fields
        for column in FEATURES:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

        if df[FEATURES].isnull().any().any():
            return "Numeric fields contain invalid or missing values.", 400

        if (df["amount"] < 0).any():
            return "Transaction amounts cannot be negative.", 400

        if not df["transaction_hour"].between(0, 23).all():
            return "Transaction hour must be between 0 and 23.", 400

        if not df["location_mismatch"].isin([0, 1]).all():
            return "Location mismatch must be 0 or 1.", 400

        # Machine learning anomaly detection
        X = df[FEATURES].to_numpy()

        predictions = model.predict(X)
        anomaly_scores = -model.decision_function(X)

        # Relative anomaly score: 0-100 within this uploaded file
        minimum = anomaly_scores.min()
        maximum = anomaly_scores.max()

        if maximum == minimum:
            risk_scores = [50.0] * len(anomaly_scores)
        else:
            risk_scores = (
                (anomaly_scores - minimum)
                / (maximum - minimum)
                * 100
            )

        df["risk_score"] = risk_scores

        df["status"] = [
            "Unusual" if prediction == -1 else "Normal"
            for prediction in predictions
        ]

        # Rule-based risk indicators
        median_amount = df["amount"].median()

        df["explanation"] = df.apply(
            lambda row: explain_transaction(row, median_amount),
            axis=1
        )

        # Generate Gemini + RAG explanations for unusual transactions
        df["ai_explanation"] = "No AI explanation generated for normal transaction."

        for index, row in df.iterrows():
            if row["status"] == "Unusual":
                try:
                    df.at[index, "ai_explanation"] = generate_explanation(
                        row.to_dict()
                    )
                except Exception as error:
                    print(f"Gemini explanation failed for {row['transaction_id']}: {error}")
                    df.at[index, "ai_explanation"] = (
                        "AI explanation temporarily unavailable. "
                        "Please review the listed risk indicators."
                    )

        # Dashboard metrics
        total = len(df)
        unusual = int((df["status"] == "Unusual").sum())
        normal = total - unusual

        unusual_percentage = (unusual / total) * 100
        normal_percentage = (normal / total) * 100

        return render_template(
            "results.html",
            transactions=df.to_dict(orient="records"),
            total=total,
            unusual=unusual,
            normal=normal,
            unusual_percentage=unusual_percentage,
            normal_percentage=normal_percentage
        )

    except Exception as error:
        return f"Unable to process CSV file: {error}", 400


if __name__ == "__main__":
    app.run(debug=True)
