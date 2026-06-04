"""
Configuration for the data quality scoring pipeline.
Override via environment variables or by editing this file.
"""

import os

# --- Data source ---
# Path to an exported CSV directory, or H2 JDBC connection details.
DATA_SOURCE = os.getenv("DQ_DATA_SOURCE", "csv")  # "csv" or "h2"
CSV_DIR = os.getenv("DQ_CSV_DIR", os.path.join(os.path.dirname(__file__), "data"))
H2_JDBC_URL = os.getenv("DQ_H2_JDBC_URL", "jdbc:h2:mem:testdb")
H2_USER = os.getenv("DQ_H2_USER", "sa")
H2_PASSWORD = os.getenv("DQ_H2_PASSWORD", "")
H2_DRIVER_PATH = os.getenv("DQ_H2_DRIVER_PATH", "")

# --- Anomaly detection hyperparameters (Isolation Forest) ---
N_ESTIMATORS = int(os.getenv("DQ_N_ESTIMATORS", "100"))
CONTAMINATION = float(os.getenv("DQ_CONTAMINATION", "0.1"))
MAX_SAMPLES = os.getenv("DQ_MAX_SAMPLES", "auto")
RANDOM_STATE = int(os.getenv("DQ_RANDOM_STATE", "42"))

# --- Output ---
MODEL_OUTPUT_PATH = os.getenv(
    "DQ_MODEL_OUTPUT_PATH",
    os.path.join(os.path.dirname(__file__), "model", "quality_model.pkl"),
)
REPORT_OUTPUT_PATH = os.getenv(
    "DQ_REPORT_OUTPUT_PATH",
    os.path.join(os.path.dirname(__file__), "reports", "quality_report.csv"),
)
REPORT_SUMMARY_PATH = os.getenv(
    "DQ_REPORT_SUMMARY_PATH",
    os.path.join(os.path.dirname(__file__), "reports", "quality_summary.txt"),
)
