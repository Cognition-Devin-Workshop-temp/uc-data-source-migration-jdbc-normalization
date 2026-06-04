# ML Pipeline — Data Quality Scoring

An anomaly-detection pipeline that scores loan and borrower records for data quality risk after migration from the legacy CDW (Corporate Data Warehouse) schema.

## Overview

During migration from `CDW_BORR_MSTR`, `CDW_LN_ACCT`, and `CDW_PMT_HIST` to the modern normalized schema, records may be corrupted, truncated, or incorrectly transformed. This pipeline identifies suspect records by engineering quality features and training an Isolation Forest model.

---

## Scoring Methodology

Each record is evaluated on **four quality dimensions**, each yielding a score between 0.0 and 1.0:

### 1. Completeness

Measures the fraction of fields that are non-null/non-empty.

- **Overall completeness**: all fields present / total fields
- **Required completeness**: critical fields present / total required fields

### 2. Format Consistency

Validates that field values conform to expected patterns:

| Check | Expected Pattern |
|-------|-----------------|
| Date fields | `MM/DD/YYYY` and parseable to a real date |
| Amount fields | Digits with commas and optional decimals (`285,000.00`) |
| State codes | Valid US 2-letter abbreviation |
| Status codes | Known values (`ACT`, `CLO`, `DFT`, `FRB`, etc.) |
| Email | Contains `@` and valid domain |
| Employment status | Known values (`EMPLOYED`, `SELF-EMP`, etc.) |

### 3. Value Range

Checks whether numeric values fall within domain-reasonable bounds:

| Field | Valid Range |
|-------|------------|
| Credit score | 300–850 |
| Annual income | $0–$10M |
| Interest rate | 0–30% |
| LTV | 0–200% |
| Loan term | 1–600 months |
| Delinquency days | 0–3650 |
| Payment amounts | > 0 |

### 4. Cross-Field Validation

Validates logical relationships between fields:

- Maturity date > origination date
- First payment date > origination date
- Updated date >= created date
- DOB implies age 18–110 at account creation
- Denormalized borrower names match the master record
- `LTV ≈ original_amount / appraised_value × 100` (within 5pp)
- Payment component amounts sum to total (within $0.02)
- Received date <= processed date

---

## Anomaly Detection Model

**Algorithm**: Isolation Forest (scikit-learn)

The four quality dimension scores (plus required_completeness) form a 5-dimensional feature vector. Records with unusual combinations of low scores are flagged as anomalies.

**Output risk levels** (based on normalized anomaly score 0–100):

| Score Range | Risk Level |
|-------------|------------|
| 0–25 | CRITICAL |
| 25–50 | HIGH |
| 50–75 | MEDIUM |
| 75–100 | LOW |

---

## Quick Start

```bash
cd ml/

# 1. Install dependencies
pip install -r requirements.txt

# 2. Export legacy data to CSV from the SQL seed file
python generate_csv.py

# 3. Train the model and generate the scored report
python train.py
```

Outputs:
- `reports/quality_report.csv` — full scored report (one row per record)
- `reports/quality_summary.txt` — human-readable summary
- `model/quality_model.pkl` — serialized model for reuse

---

## Configuration

All parameters are configurable via environment variables or `config.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `DQ_DATA_SOURCE` | `csv` | Data source: `csv` or `h2` |
| `DQ_CSV_DIR` | `ml/data/` | Directory containing CSV exports |
| `DQ_H2_JDBC_URL` | `jdbc:h2:mem:testdb` | H2 JDBC URL (if using H2) |
| `DQ_N_ESTIMATORS` | `100` | Number of Isolation Forest trees |
| `DQ_CONTAMINATION` | `0.1` | Expected proportion of anomalies |
| `DQ_MAX_SAMPLES` | `auto` | Samples per tree (`auto` or integer) |
| `DQ_RANDOM_STATE` | `42` | Random seed |
| `DQ_REPORT_OUTPUT_PATH` | `ml/reports/quality_report.csv` | Report output |

### Example: Tune Sensitivity

```bash
# More aggressive anomaly detection
DQ_CONTAMINATION=0.2 DQ_N_ESTIMATORS=200 python train.py
```

---

## Project Structure

```
ml/
├── README.md               # This file
├── requirements.txt        # Python dependencies
├── config.py               # Configurable parameters
├── features.py             # Quality feature engineering
├── train.py                # Training + scoring script
├── generate_csv.py         # SQL → CSV export utility
├── .gitignore              # Excludes model/ and data/ artifacts
├── sample_report/          # Checked-in sample output
│   ├── quality_report.csv
│   └── quality_summary.txt
├── model/                  # (generated) serialized model
│   └── quality_model.pkl
├── data/                   # (generated) CSV exports
│   ├── borrowers.csv
│   ├── loans.csv
│   └── payments.csv
└── reports/                # (generated) scored reports
    ├── quality_report.csv
    └── quality_summary.txt
```

---

## Interpreting the Report

The `quality_report.csv` contains:

| Column | Description |
|--------|-------------|
| `record_id` | Primary key of the source record |
| `record_type` | `borrower`, `loan`, or `payment` |
| `completeness` | Overall completeness (0–1) |
| `required_completeness` | Critical-field completeness (0–1) |
| `format_consistency` | Format validation pass rate (0–1) |
| `value_range_score` | Range check pass rate (0–1) |
| `cross_field_score` | Cross-field validation pass rate (0–1) |
| `anomaly_score` | Raw Isolation Forest decision score |
| `quality_score` | Normalized 0–100 score (100 = best) |
| `is_anomaly` | Boolean flag from the model |
| `risk_level` | `CRITICAL` / `HIGH` / `MEDIUM` / `LOW` |

Records are sorted worst-first so migration teams can prioritize investigation.

---

## Using with Production Data

To score a real H2 database (e.g., after running the Spring Boot app):

```bash
DQ_DATA_SOURCE=h2 \
DQ_H2_JDBC_URL="jdbc:h2:file:./path-to-db" \
DQ_H2_DRIVER_PATH="/path/to/h2.jar" \
python train.py
```

Or export tables to CSV manually and place in `ml/data/`.
