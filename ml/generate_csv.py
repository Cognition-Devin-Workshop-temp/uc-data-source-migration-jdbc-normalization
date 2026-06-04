#!/usr/bin/env python3
"""
Generate CSV exports from the legacy SQL seed data for the ML pipeline.

Parses the INSERT statements from data-legacy.sql and produces CSV files
that the training script can consume without needing JDBC access.

Usage:
    python generate_csv.py                     # default output to ml/data/
    python generate_csv.py /path/to/output/    # custom output directory
"""

import os
import re
import sys
import csv


def parse_insert_values(sql_line):
    """Extract values from an INSERT INTO ... VALUES (...) statement."""
    match = re.search(r"VALUES\s*\((.+)\)\s*;?\s*$", sql_line, re.IGNORECASE)
    if not match:
        return None
    raw = match.group(1)

    values = []
    current = ""
    in_quotes = False
    for char in raw:
        if char == "'" and not in_quotes:
            in_quotes = True
        elif char == "'" and in_quotes:
            in_quotes = False
        elif char == "," and not in_quotes:
            values.append(current.strip())
            current = ""
            continue
        else:
            current += char
    values.append(current.strip())

    # Clean up: remove surrounding quotes, handle NULL
    cleaned = []
    for v in values:
        v = v.strip()
        if v.upper() == "NULL":
            cleaned.append("")
        elif v.startswith("'") and v.endswith("'"):
            cleaned.append(v[1:-1])
        else:
            cleaned.append(v)
    return cleaned


BORROWER_COLS = [
    "BORR_ID", "BORR_FST_NM", "BORR_LST_NM", "BORR_MID_INIT",
    "BORR_SSN_ENCR", "BORR_DOB_DT", "BORR_ADDR_LN1", "BORR_ADDR_LN2",
    "BORR_CTY_NM", "BORR_ST_CD", "BORR_ZIP_CD", "BORR_PH_NBR",
    "BORR_EMAIL_ADDR", "BORR_CRDT_SCR", "BORR_EMP_STAT", "BORR_ANN_INCM",
    "BORR_CRET_DT", "BORR_UPDT_DT", "BORR_STAT_CD", "BORR_REC_TYP",
]

LOAN_COLS = [
    "LN_ACCT_NBR", "BORR_ID", "BORR_FST_NM", "BORR_LST_NM", "BORR_SSN_LST4",
    "PROD_CD", "LN_ORIG_AMT", "LN_CURR_BAL", "LN_INT_RT", "LN_TERM_MOS",
    "LN_PMT_AMT", "LN_ORIG_DT", "LN_MAT_DT", "LN_1ST_PMT_DT", "LN_NXT_PMT_DT",
    "LN_STAT_CD", "LN_DLQ_DAYS", "LN_ESCROW_BAL", "LN_LTV_PCT",
    "PROP_ADDR_LN1", "PROP_CTY_NM", "PROP_ST_CD", "PROP_ZIP_CD",
    "PROP_TYP_CD", "PROP_APRS_VAL", "LN_CRET_DT", "LN_UPDT_DT",
]

PAYMENT_COLS = [
    "PMT_SEQ_NBR", "LN_ACCT_NBR", "PMT_DT", "PMT_AMT",
    "PMT_PRIN_AMT", "PMT_INT_AMT", "PMT_ESCROW_AMT", "PMT_LATE_FEE",
    "PMT_TYP_CD", "PMT_STAT_CD", "PMT_RECV_DT", "PMT_PROC_DT",
    "PMT_CRET_DT", "PMT_UPDT_DT",
]


def main():
    output_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(__file__), "data"
    )
    os.makedirs(output_dir, exist_ok=True)

    # Find the data-legacy.sql file
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sql_path = os.path.join(repo_root, "src", "main", "resources", "data-legacy.sql")

    if not os.path.exists(sql_path):
        print(f"ERROR: Cannot find {sql_path}")
        sys.exit(1)

    with open(sql_path, "r") as f:
        lines = f.readlines()

    borrowers = []
    loans = []
    payments = []

    for line in lines:
        line = line.strip()
        if not line or line.startswith("--"):
            continue

        if "CDW_BORR_MSTR" in line:
            vals = parse_insert_values(line)
            if vals:
                borrowers.append(vals)
        elif "CDW_LN_ACCT" in line:
            vals = parse_insert_values(line)
            if vals:
                loans.append(vals)
        elif "CDW_PMT_HIST" in line:
            vals = parse_insert_values(line)
            if vals:
                payments.append(vals)

    # Write CSVs
    def write_csv(path, columns, rows):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            for row in rows:
                # Pad or trim row to match column count
                padded = row[:len(columns)] + [""] * max(0, len(columns) - len(row))
                writer.writerow(padded)
        print(f"  Written {len(rows)} rows to {path}")

    print(f"Generating CSV exports to: {output_dir}")
    write_csv(os.path.join(output_dir, "borrowers.csv"), BORROWER_COLS, borrowers)
    write_csv(os.path.join(output_dir, "loans.csv"), LOAN_COLS, loans)
    write_csv(os.path.join(output_dir, "payments.csv"), PAYMENT_COLS, payments)
    print("Done.")


if __name__ == "__main__":
    main()
