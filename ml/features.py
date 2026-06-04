"""
Data quality feature engineering for loan and borrower records.

Computes four categories of quality signals per record:
1. Completeness — fraction of non-null, non-empty fields
2. Format consistency — date patterns, numeric patterns, status codes
3. Value range — credit score, LTV, interest rate, amounts within bounds
4. Cross-field validation — logical relationships between fields
"""

import re
from datetime import datetime

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

DATE_PATTERN = re.compile(r"^\d{2}/\d{2}/\d{4}$")
AMOUNT_PATTERN = re.compile(r"^[\d,]+(\.\d{1,2})?$")
VALID_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
    "DC",
}
VALID_BORR_STATUS = {"ACT", "INA"}
VALID_LOAN_STATUS = {"ACT", "CLO", "DFT", "FRB"}
VALID_PMT_TYPE = {"REG", "EXT", "PRT", "PRE"}
VALID_PMT_STATUS = {"PST", "REV", "NSF", "PND"}
VALID_PROD_TYPE = {"FXD", "ARM", "FHA", "VA"}
VALID_EMP_STATUS = {"EMPLOYED", "SELF-EMP", "UNEMPLOYED", "RETIRED", "STUDENT"}


# --------------------------------------------------------------------------- #
# Helper utilities
# --------------------------------------------------------------------------- #

def _is_valid_date(val):
    """Check if value matches MM/DD/YYYY and is a real date."""
    if not val or not DATE_PATTERN.match(str(val)):
        return False
    try:
        datetime.strptime(str(val), "%m/%d/%Y")
        return True
    except ValueError:
        return False


def _parse_amount(val):
    """Parse a comma-formatted amount string to float, return NaN on failure."""
    if not val:
        return np.nan
    try:
        return float(str(val).replace(",", ""))
    except (ValueError, TypeError):
        return np.nan


def _parse_int(val):
    """Parse integer from string."""
    if not val:
        return np.nan
    try:
        return int(str(val))
    except (ValueError, TypeError):
        return np.nan


# --------------------------------------------------------------------------- #
# Borrower features
# --------------------------------------------------------------------------- #

def engineer_borrower_features(df):
    """
    Compute quality features for borrower records (CDW_BORR_MSTR).

    Parameters
    ----------
    df : pd.DataFrame with columns matching CDW_BORR_MSTR.

    Returns
    -------
    pd.DataFrame with one row per borrower, quality feature columns + record_id.
    """
    results = []

    required_fields = [
        "BORR_ID", "BORR_FST_NM", "BORR_LST_NM", "BORR_DOB_DT",
        "BORR_ADDR_LN1", "BORR_CTY_NM", "BORR_ST_CD", "BORR_ZIP_CD",
        "BORR_PH_NBR", "BORR_EMAIL_ADDR", "BORR_CRDT_SCR",
        "BORR_ANN_INCM", "BORR_STAT_CD",
    ]

    all_fields = [
        "BORR_ID", "BORR_FST_NM", "BORR_LST_NM", "BORR_MID_INIT",
        "BORR_SSN_ENCR", "BORR_DOB_DT", "BORR_ADDR_LN1", "BORR_ADDR_LN2",
        "BORR_CTY_NM", "BORR_ST_CD", "BORR_ZIP_CD", "BORR_PH_NBR",
        "BORR_EMAIL_ADDR", "BORR_CRDT_SCR", "BORR_EMP_STAT", "BORR_ANN_INCM",
        "BORR_CRET_DT", "BORR_UPDT_DT", "BORR_STAT_CD",
    ]

    for _, row in df.iterrows():
        feats = {}
        feats["record_id"] = row.get("BORR_ID", "")
        feats["record_type"] = "borrower"

        # 1. Completeness
        filled = sum(
            1 for f in all_fields
            if pd.notna(row.get(f)) and str(row.get(f, "")).strip() != ""
        )
        feats["completeness"] = filled / len(all_fields)

        required_filled = sum(
            1 for f in required_fields
            if pd.notna(row.get(f)) and str(row.get(f, "")).strip() != ""
        )
        feats["required_completeness"] = required_filled / len(required_fields)

        # 2. Format consistency
        format_checks = 0
        format_pass = 0

        # Date fields
        for date_col in ["BORR_DOB_DT", "BORR_CRET_DT", "BORR_UPDT_DT"]:
            format_checks += 1
            if _is_valid_date(row.get(date_col)):
                format_pass += 1

        # Amount field
        format_checks += 1
        if row.get("BORR_ANN_INCM") and AMOUNT_PATTERN.match(str(row.get("BORR_ANN_INCM", ""))):
            format_pass += 1

        # State code
        format_checks += 1
        if str(row.get("BORR_ST_CD", "")).upper() in VALID_STATES:
            format_pass += 1

        # Status code
        format_checks += 1
        if str(row.get("BORR_STAT_CD", "")).upper() in VALID_BORR_STATUS:
            format_pass += 1

        # Email format
        format_checks += 1
        email = str(row.get("BORR_EMAIL_ADDR", ""))
        if "@" in email and "." in email.split("@")[-1]:
            format_pass += 1

        # Employment status
        format_checks += 1
        if str(row.get("BORR_EMP_STAT", "")).upper() in VALID_EMP_STATUS:
            format_pass += 1

        feats["format_consistency"] = format_pass / format_checks if format_checks else 1.0

        # 3. Value range checks
        range_checks = 0
        range_pass = 0

        # Credit score 300-850
        credit = _parse_int(row.get("BORR_CRDT_SCR"))
        range_checks += 1
        if not np.isnan(credit) and 300 <= credit <= 850:
            range_pass += 1

        # Annual income > 0 and < 10M
        income = _parse_amount(row.get("BORR_ANN_INCM"))
        range_checks += 1
        if not np.isnan(income) and 0 < income < 10_000_000:
            range_pass += 1

        # ZIP code format (5 or 5-4)
        zip_code = str(row.get("BORR_ZIP_CD", ""))
        range_checks += 1
        if re.match(r"^\d{5}(-\d{4})?$", zip_code):
            range_pass += 1

        feats["value_range_score"] = range_pass / range_checks if range_checks else 1.0

        # 4. Cross-field validation
        cross_checks = 0
        cross_pass = 0

        # DOB should be before created_at
        cross_checks += 1
        if _is_valid_date(row.get("BORR_DOB_DT")) and _is_valid_date(row.get("BORR_CRET_DT")):
            dob = datetime.strptime(str(row["BORR_DOB_DT"]), "%m/%d/%Y")
            created = datetime.strptime(str(row["BORR_CRET_DT"]), "%m/%d/%Y")
            if dob < created:
                cross_pass += 1

        # Updated date >= created date
        cross_checks += 1
        if _is_valid_date(row.get("BORR_CRET_DT")) and _is_valid_date(row.get("BORR_UPDT_DT")):
            created = datetime.strptime(str(row["BORR_CRET_DT"]), "%m/%d/%Y")
            updated = datetime.strptime(str(row["BORR_UPDT_DT"]), "%m/%d/%Y")
            if updated >= created:
                cross_pass += 1

        # Age plausibility (18-110 at time of record creation)
        cross_checks += 1
        if _is_valid_date(row.get("BORR_DOB_DT")) and _is_valid_date(row.get("BORR_CRET_DT")):
            dob = datetime.strptime(str(row["BORR_DOB_DT"]), "%m/%d/%Y")
            created = datetime.strptime(str(row["BORR_CRET_DT"]), "%m/%d/%Y")
            age = (created - dob).days / 365.25
            if 18 <= age <= 110:
                cross_pass += 1

        feats["cross_field_score"] = cross_pass / cross_checks if cross_checks else 1.0

        results.append(feats)

    return pd.DataFrame(results)


# --------------------------------------------------------------------------- #
# Loan account features
# --------------------------------------------------------------------------- #

def engineer_loan_features(df, borrower_df=None):
    """
    Compute quality features for loan account records (CDW_LN_ACCT).

    Parameters
    ----------
    df : pd.DataFrame with columns matching CDW_LN_ACCT.
    borrower_df : pd.DataFrame (optional) for cross-referencing borrower names.

    Returns
    -------
    pd.DataFrame with quality feature columns + record_id.
    """
    results = []

    required_fields = [
        "LN_ACCT_NBR", "BORR_ID", "PROD_CD", "LN_ORIG_AMT", "LN_CURR_BAL",
        "LN_INT_RT", "LN_TERM_MOS", "LN_PMT_AMT", "LN_ORIG_DT", "LN_MAT_DT",
        "LN_STAT_CD",
    ]

    all_fields = [
        "LN_ACCT_NBR", "BORR_ID", "BORR_FST_NM", "BORR_LST_NM", "BORR_SSN_LST4",
        "PROD_CD", "LN_ORIG_AMT", "LN_CURR_BAL", "LN_INT_RT", "LN_TERM_MOS",
        "LN_PMT_AMT", "LN_ORIG_DT", "LN_MAT_DT", "LN_1ST_PMT_DT", "LN_NXT_PMT_DT",
        "LN_STAT_CD", "LN_DLQ_DAYS", "LN_ESCROW_BAL", "LN_LTV_PCT",
        "PROP_ADDR_LN1", "PROP_CTY_NM", "PROP_ST_CD", "PROP_ZIP_CD",
        "PROP_TYP_CD", "PROP_APRS_VAL",
    ]

    # Build borrower lookup for cross-field validation
    borr_lookup = {}
    if borrower_df is not None:
        for _, b in borrower_df.iterrows():
            borr_lookup[b.get("BORR_ID")] = {
                "first": str(b.get("BORR_FST_NM", "")).strip(),
                "last": str(b.get("BORR_LST_NM", "")).strip(),
            }

    for _, row in df.iterrows():
        feats = {}
        feats["record_id"] = row.get("LN_ACCT_NBR", "")
        feats["record_type"] = "loan"

        # 1. Completeness
        filled = sum(
            1 for f in all_fields
            if pd.notna(row.get(f)) and str(row.get(f, "")).strip() != ""
        )
        feats["completeness"] = filled / len(all_fields)

        required_filled = sum(
            1 for f in required_fields
            if pd.notna(row.get(f)) and str(row.get(f, "")).strip() != ""
        )
        feats["required_completeness"] = required_filled / len(required_fields)

        # 2. Format consistency
        format_checks = 0
        format_pass = 0

        # Date fields
        for date_col in ["LN_ORIG_DT", "LN_MAT_DT", "LN_1ST_PMT_DT", "LN_NXT_PMT_DT", "LN_CRET_DT", "LN_UPDT_DT"]:
            format_checks += 1
            if _is_valid_date(row.get(date_col)):
                format_pass += 1

        # Amount fields
        for amt_col in ["LN_ORIG_AMT", "LN_CURR_BAL", "LN_PMT_AMT", "LN_ESCROW_BAL", "PROP_APRS_VAL"]:
            format_checks += 1
            val = str(row.get(amt_col, ""))
            if val and AMOUNT_PATTERN.match(val):
                format_pass += 1

        # Status code
        format_checks += 1
        if str(row.get("LN_STAT_CD", "")).upper() in VALID_LOAN_STATUS:
            format_pass += 1

        # State code
        format_checks += 1
        if str(row.get("PROP_ST_CD", "")).upper() in VALID_STATES:
            format_pass += 1

        feats["format_consistency"] = format_pass / format_checks if format_checks else 1.0

        # 3. Value range checks
        range_checks = 0
        range_pass = 0

        # Interest rate 0-30%
        rate = _parse_amount(row.get("LN_INT_RT"))
        range_checks += 1
        if not np.isnan(rate) and 0 < rate <= 30:
            range_pass += 1

        # LTV 0-200%
        ltv = _parse_amount(row.get("LN_LTV_PCT"))
        range_checks += 1
        if not np.isnan(ltv) and 0 < ltv <= 200:
            range_pass += 1

        # Term 1-600 months
        term = _parse_int(row.get("LN_TERM_MOS"))
        range_checks += 1
        if not np.isnan(term) and 1 <= term <= 600:
            range_pass += 1

        # Original amount > 0
        orig_amt = _parse_amount(row.get("LN_ORIG_AMT"))
        range_checks += 1
        if not np.isnan(orig_amt) and orig_amt > 0:
            range_pass += 1

        # Current balance >= 0 and <= original * 1.5
        curr_bal = _parse_amount(row.get("LN_CURR_BAL"))
        range_checks += 1
        if not np.isnan(curr_bal) and not np.isnan(orig_amt):
            if 0 <= curr_bal <= orig_amt * 1.5:
                range_pass += 1

        # Delinquency days 0-3650
        dlq = _parse_int(row.get("LN_DLQ_DAYS"))
        range_checks += 1
        if not np.isnan(dlq) and 0 <= dlq <= 3650:
            range_pass += 1

        feats["value_range_score"] = range_pass / range_checks if range_checks else 1.0

        # 4. Cross-field validation
        cross_checks = 0
        cross_pass = 0

        # Maturity date > origination date
        cross_checks += 1
        if _is_valid_date(row.get("LN_ORIG_DT")) and _is_valid_date(row.get("LN_MAT_DT")):
            orig = datetime.strptime(str(row["LN_ORIG_DT"]), "%m/%d/%Y")
            mat = datetime.strptime(str(row["LN_MAT_DT"]), "%m/%d/%Y")
            if mat > orig:
                cross_pass += 1

        # First payment date > origination date
        cross_checks += 1
        if _is_valid_date(row.get("LN_ORIG_DT")) and _is_valid_date(row.get("LN_1ST_PMT_DT")):
            orig = datetime.strptime(str(row["LN_ORIG_DT"]), "%m/%d/%Y")
            first_pmt = datetime.strptime(str(row["LN_1ST_PMT_DT"]), "%m/%d/%Y")
            if first_pmt > orig:
                cross_pass += 1

        # Borrower name consistency (denormalized fields match master)
        cross_checks += 1
        borr_id = row.get("BORR_ID")
        if borr_id in borr_lookup:
            master = borr_lookup[borr_id]
            loan_first = str(row.get("BORR_FST_NM", "")).strip()
            loan_last = str(row.get("BORR_LST_NM", "")).strip()
            if loan_first == master["first"] and loan_last == master["last"]:
                cross_pass += 1
        else:
            # No master record — flag as inconsistency
            pass

        # LTV plausibility: original_amount / appraised_value ~ ltv_percent
        cross_checks += 1
        appraised = _parse_amount(row.get("PROP_APRS_VAL"))
        if not np.isnan(orig_amt) and not np.isnan(appraised) and appraised > 0 and not np.isnan(ltv):
            computed_ltv = (orig_amt / appraised) * 100
            if abs(computed_ltv - ltv) < 5:  # within 5 percentage points
                cross_pass += 1

        feats["cross_field_score"] = cross_pass / cross_checks if cross_checks else 1.0

        results.append(feats)

    return pd.DataFrame(results)


# --------------------------------------------------------------------------- #
# Payment features
# --------------------------------------------------------------------------- #

def engineer_payment_features(df):
    """
    Compute quality features for payment records (CDW_PMT_HIST).

    Parameters
    ----------
    df : pd.DataFrame with columns matching CDW_PMT_HIST.

    Returns
    -------
    pd.DataFrame with quality feature columns + record_id.
    """
    results = []

    required_fields = [
        "PMT_SEQ_NBR", "LN_ACCT_NBR", "PMT_DT", "PMT_AMT",
        "PMT_TYP_CD", "PMT_STAT_CD",
    ]

    all_fields = [
        "PMT_SEQ_NBR", "LN_ACCT_NBR", "PMT_DT", "PMT_AMT",
        "PMT_PRIN_AMT", "PMT_INT_AMT", "PMT_ESCROW_AMT", "PMT_LATE_FEE",
        "PMT_TYP_CD", "PMT_STAT_CD", "PMT_RECV_DT", "PMT_PROC_DT",
    ]

    for _, row in df.iterrows():
        feats = {}
        feats["record_id"] = row.get("PMT_SEQ_NBR", "")
        feats["record_type"] = "payment"

        # 1. Completeness
        filled = sum(
            1 for f in all_fields
            if pd.notna(row.get(f)) and str(row.get(f, "")).strip() != ""
        )
        feats["completeness"] = filled / len(all_fields)

        required_filled = sum(
            1 for f in required_fields
            if pd.notna(row.get(f)) and str(row.get(f, "")).strip() != ""
        )
        feats["required_completeness"] = required_filled / len(required_fields)

        # 2. Format consistency
        format_checks = 0
        format_pass = 0

        for date_col in ["PMT_DT", "PMT_RECV_DT", "PMT_PROC_DT", "PMT_CRET_DT", "PMT_UPDT_DT"]:
            format_checks += 1
            if _is_valid_date(row.get(date_col)):
                format_pass += 1

        for amt_col in ["PMT_AMT", "PMT_PRIN_AMT", "PMT_INT_AMT", "PMT_ESCROW_AMT", "PMT_LATE_FEE"]:
            format_checks += 1
            val = str(row.get(amt_col, ""))
            if val and AMOUNT_PATTERN.match(val):
                format_pass += 1

        format_checks += 1
        if str(row.get("PMT_TYP_CD", "")).upper() in VALID_PMT_TYPE:
            format_pass += 1

        format_checks += 1
        if str(row.get("PMT_STAT_CD", "")).upper() in VALID_PMT_STATUS:
            format_pass += 1

        feats["format_consistency"] = format_pass / format_checks if format_checks else 1.0

        # 3. Value range
        range_checks = 0
        range_pass = 0

        total = _parse_amount(row.get("PMT_AMT"))
        range_checks += 1
        if not np.isnan(total) and total > 0:
            range_pass += 1

        late_fee = _parse_amount(row.get("PMT_LATE_FEE"))
        range_checks += 1
        if not np.isnan(late_fee) and 0 <= late_fee <= 5000:
            range_pass += 1

        feats["value_range_score"] = range_pass / range_checks if range_checks else 1.0

        # 4. Cross-field validation
        cross_checks = 0
        cross_pass = 0

        # Component amounts should sum to ~total
        principal = _parse_amount(row.get("PMT_PRIN_AMT"))
        interest = _parse_amount(row.get("PMT_INT_AMT"))
        escrow = _parse_amount(row.get("PMT_ESCROW_AMT"))
        late = _parse_amount(row.get("PMT_LATE_FEE"))

        cross_checks += 1
        components = [x for x in [principal, interest, escrow, late] if not np.isnan(x)]
        if components and not np.isnan(total):
            component_sum = sum(components)
            if abs(component_sum - total) < 0.02:  # within 2 cents
                cross_pass += 1

        # Received date <= processed date
        cross_checks += 1
        if _is_valid_date(row.get("PMT_RECV_DT")) and _is_valid_date(row.get("PMT_PROC_DT")):
            recv = datetime.strptime(str(row["PMT_RECV_DT"]), "%m/%d/%Y")
            proc = datetime.strptime(str(row["PMT_PROC_DT"]), "%m/%d/%Y")
            if proc >= recv:
                cross_pass += 1

        # Payment date should be close to received date (within 30 days)
        cross_checks += 1
        if _is_valid_date(row.get("PMT_DT")) and _is_valid_date(row.get("PMT_RECV_DT")):
            pmt_date = datetime.strptime(str(row["PMT_DT"]), "%m/%d/%Y")
            recv = datetime.strptime(str(row["PMT_RECV_DT"]), "%m/%d/%Y")
            if abs((pmt_date - recv).days) <= 30:
                cross_pass += 1

        feats["cross_field_score"] = cross_pass / cross_checks if cross_checks else 1.0

        results.append(feats)

    return pd.DataFrame(results)
