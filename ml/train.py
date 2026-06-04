#!/usr/bin/env python3
"""
Training script for the data quality anomaly detection model.

Usage:
    python train.py                           # uses defaults from config.py
    DQ_CONTAMINATION=0.15 python train.py     # override hyperparams via env

The script:
1. Loads loan and borrower records from CSV exports (or H2 via JDBC).
2. Engineers quality features (completeness, format, range, cross-field).
3. Trains an Isolation Forest to detect anomalous (low-quality) records.
4. Outputs a scored report ranking records by quality risk.
5. Serializes the trained model for reuse.
"""

import os
import sys

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import config
from features import (
    engineer_borrower_features,
    engineer_loan_features,
    engineer_payment_features,
)


def load_csv_data(csv_dir):
    """Load data from CSV files in the given directory."""
    borrowers_path = os.path.join(csv_dir, "borrowers.csv")
    loans_path = os.path.join(csv_dir, "loans.csv")
    payments_path = os.path.join(csv_dir, "payments.csv")

    dfs = {}
    if os.path.exists(borrowers_path):
        dfs["borrowers"] = pd.read_csv(borrowers_path, dtype=str)
    if os.path.exists(loans_path):
        dfs["loans"] = pd.read_csv(loans_path, dtype=str)
    if os.path.exists(payments_path):
        dfs["payments"] = pd.read_csv(payments_path, dtype=str)

    return dfs


def load_h2_data():
    """Load data directly from the H2 database via JDBC."""
    try:
        import jaydebeapi
    except ImportError:
        print("ERROR: jaydebeapi not installed. Run: pip install jaydebeapi")
        sys.exit(1)

    conn = jaydebeapi.connect(
        "org.h2.Driver",
        config.H2_JDBC_URL,
        [config.H2_USER, config.H2_PASSWORD],
        config.H2_DRIVER_PATH,
    )
    cursor = conn.cursor()

    dfs = {}
    for table, key in [("CDW_BORR_MSTR", "borrowers"), ("CDW_LN_ACCT", "loans"), ("CDW_PMT_HIST", "payments")]:
        cursor.execute(f"SELECT * FROM {table}")
        cols = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        dfs[key] = pd.DataFrame(rows, columns=cols).astype(str)
        # Replace 'None' strings with actual NaN
        dfs[key] = dfs[key].replace("None", np.nan)

    conn.close()
    return dfs


def train():
    print("=" * 70)
    print("Data Quality Scoring Pipeline — Training & Scoring")
    print("=" * 70)

    # --- Load data ---
    if config.DATA_SOURCE == "h2":
        print(f"\nLoading data from H2: {config.H2_JDBC_URL}")
        dfs = load_h2_data()
    else:
        print(f"\nLoading CSV data from: {config.CSV_DIR}")
        dfs = load_csv_data(config.CSV_DIR)

    if not dfs:
        print("ERROR: No data loaded. Check DATA_SOURCE and file paths.")
        sys.exit(1)

    # --- Feature engineering ---
    print("\nEngineering quality features...")
    feature_frames = []

    if "borrowers" in dfs:
        borr_feats = engineer_borrower_features(dfs["borrowers"])
        feature_frames.append(borr_feats)
        print(f"  Borrower records: {len(borr_feats)}")

    if "loans" in dfs:
        loan_feats = engineer_loan_features(
            dfs["loans"],
            borrower_df=dfs.get("borrowers"),
        )
        feature_frames.append(loan_feats)
        print(f"  Loan records:     {len(loan_feats)}")

    if "payments" in dfs:
        pmt_feats = engineer_payment_features(dfs["payments"])
        feature_frames.append(pmt_feats)
        print(f"  Payment records:  {len(pmt_feats)}")

    all_features = pd.concat(feature_frames, ignore_index=True)
    print(f"\n  Total records:    {len(all_features)}")

    # --- Prepare feature matrix ---
    quality_cols = [
        "completeness", "required_completeness",
        "format_consistency", "value_range_score", "cross_field_score",
    ]
    X = all_features[quality_cols].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- Train Isolation Forest ---
    print("\nTraining Isolation Forest...")
    print(f"  n_estimators:  {config.N_ESTIMATORS}")
    print(f"  contamination: {config.CONTAMINATION}")
    print(f"  max_samples:   {config.MAX_SAMPLES}")
    print(f"  random_state:  {config.RANDOM_STATE}")

    max_samples = config.MAX_SAMPLES
    if max_samples != "auto":
        max_samples = int(max_samples)

    model = IsolationForest(
        n_estimators=config.N_ESTIMATORS,
        contamination=config.CONTAMINATION,
        max_samples=max_samples,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    # --- Score records ---
    # decision_function: higher = more normal, lower = more anomalous
    raw_scores = model.decision_function(X_scaled)
    predictions = model.predict(X_scaled)  # 1 = normal, -1 = anomaly

    # Normalize score to 0-100 (100 = highest quality, 0 = worst)
    min_s, max_s = raw_scores.min(), raw_scores.max()
    if max_s > min_s:
        quality_scores = ((raw_scores - min_s) / (max_s - min_s)) * 100
    else:
        quality_scores = np.full_like(raw_scores, 50.0)

    all_features["anomaly_score"] = raw_scores
    all_features["quality_score"] = np.round(quality_scores, 2)
    all_features["is_anomaly"] = predictions == -1
    all_features["risk_level"] = pd.cut(
        quality_scores,
        bins=[0, 25, 50, 75, 100],
        labels=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
        include_lowest=True,
    )

    # Sort by risk (worst first)
    report = all_features.sort_values("quality_score", ascending=True).reset_index(drop=True)

    # --- Output report ---
    os.makedirs(os.path.dirname(config.REPORT_OUTPUT_PATH), exist_ok=True)
    report.to_csv(config.REPORT_OUTPUT_PATH, index=False)
    print(f"\nScored report saved to: {config.REPORT_OUTPUT_PATH}")

    # Summary
    summary_lines = [
        "=" * 70,
        "DATA QUALITY SCORING REPORT — SUMMARY",
        "=" * 70,
        f"Total records scored: {len(report)}",
        f"  Borrowers: {len(report[report['record_type'] == 'borrower'])}",
        f"  Loans:     {len(report[report['record_type'] == 'loan'])}",
        f"  Payments:  {len(report[report['record_type'] == 'payment'])}",
        "",
        "Risk Distribution:",
        f"  CRITICAL: {len(report[report['risk_level'] == 'CRITICAL'])}",
        f"  HIGH:     {len(report[report['risk_level'] == 'HIGH'])}",
        f"  MEDIUM:   {len(report[report['risk_level'] == 'MEDIUM'])}",
        f"  LOW:      {len(report[report['risk_level'] == 'LOW'])}",
        "",
        f"Anomalies detected: {report['is_anomaly'].sum()} / {len(report)}",
        "",
        "Top 10 highest-risk records:",
        "-" * 70,
    ]

    top10 = report.head(10)
    for _, r in top10.iterrows():
        summary_lines.append(
            f"  [{r['risk_level']:<8}] {r['record_type']:<10} {r['record_id']:<20} "
            f"score={r['quality_score']:6.2f}  "
            f"completeness={r['completeness']:.2f}  "
            f"format={r['format_consistency']:.2f}  "
            f"range={r['value_range_score']:.2f}  "
            f"cross={r['cross_field_score']:.2f}"
        )

    summary_lines.extend(["", "=" * 70])
    summary_text = "\n".join(summary_lines)

    os.makedirs(os.path.dirname(config.REPORT_SUMMARY_PATH), exist_ok=True)
    with open(config.REPORT_SUMMARY_PATH, "w") as f:
        f.write(summary_text)

    print(f"Summary saved to:       {config.REPORT_SUMMARY_PATH}")
    print("\n" + summary_text)

    # --- Serialize model ---
    os.makedirs(os.path.dirname(config.MODEL_OUTPUT_PATH), exist_ok=True)
    artifacts = {"model": model, "scaler": scaler, "feature_columns": quality_cols}
    joblib.dump(artifacts, config.MODEL_OUTPUT_PATH)
    print(f"\nModel saved to: {config.MODEL_OUTPUT_PATH}")
    print("\nDone.")


if __name__ == "__main__":
    train()
