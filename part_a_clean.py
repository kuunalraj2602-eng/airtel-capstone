import sys
import os
sys.path.insert(0, os.path.abspath("libs"))

import json
import re
import pandas as pd
import numpy as np
from schema_check import check_table

NULL_TOKENS = {"", "n/a", "na", "null", "none", "nan", "not available"}

def is_null_like(val):
    if pd.isna(val):
        return True
    return str(val).strip().lower() in NULL_TOKENS

def clean_phone(val):
    if is_null_like(val):
        return np.nan
    digits = re.sub(r"\D", "", str(val))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if len(digits) == 10:
        return f"+91 {digits[:5]} {digits[5:]}"
    return np.nan

def clean_contract(val):
    if is_null_like(val):
        return np.nan
    s = str(val).strip().lower().replace("_", "-").replace(" ", "-")
    if s in {"month-to-month", "mnth-to-month", "mtm", "monthly"}:
        return "month-to-month"
    if s in {"one-year", "1-year", "1yr", "yearly", "annual"}:
        return "one-year"
    if s in {"two-year", "2-year", "2yr"}:
        return "two-year"
    return np.nan

def clean_bool_int(val):
    if is_null_like(val):
        return np.nan
    s = str(val).strip().lower()
    if s in {"1", "1.0", "true", "yes", "y"}:
        return 1
    if s in {"0", "0.0", "false", "no", "n"}:
        return 0
    return np.nan

def parse_iso_date(val):
    if is_null_like(val):
        return np.nan
    s = str(val).strip()
    dt = pd.to_datetime(s, errors="coerce", format="mixed")
    if pd.isna(dt) or dt.year < 2000 or dt.year > 2026:
        return np.nan
    return dt.strftime("%Y-%m-%d")

def parse_iso_timestamp(val):
    if is_null_like(val):
        return np.nan
    s = str(val).strip()
    dt = pd.to_datetime(s, errors="coerce", format="mixed")
    if pd.isna(dt) or dt.year < 2000 or dt.year > 2026:
        return np.nan
    return dt.strftime("%Y-%m-%dT%H:%M:%S")

def run_cleaning():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    audit = []

    def log_step(table, step, before_n, after_n, reason):
        audit.append({
            "table": table,
            "step": step,
            "rows_before": before_n,
            "rows_after": after_n,
            "rows_removed": before_n - after_n,
            "reason": reason,
        })

    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    usage = pd.read_csv("data/monthly_usage.csv")
    valid_plans = set(plans["plan_id"].dropna())
    valid_agents = set(agents["agent_id"].dropna())
    plan_price_map = dict(zip(plans["plan_id"], plans["monthly_price_inr"]))

    subs = pd.read_csv("data/raw_subscribers.csv", dtype=str)
    log_step("subscribers", "load_raw", len(subs), len(subs), "Initial raw rows loaded")

    for col in subs.columns:
        subs[col] = subs[col].apply(lambda x: np.nan if is_null_like(x) else str(x).strip())

    # Standardize text & formats
    subs["name"] = subs["name"].apply(lambda x: " ".join(x.split()).title() if pd.notna(x) else np.nan)
    subs["city"] = subs["city"].apply(lambda x: " ".join(x.split()).title() if pd.notna(x) else np.nan)
    subs["phone"] = subs["phone"].apply(clean_phone)
    subs["contract"] = subs["contract"].apply(clean_contract)
    subs["signup_date"] = subs["signup_date"].apply(parse_iso_date)
    subs["last_updated"] = subs["last_updated"].apply(parse_iso_date)
    subs["autopay"] = subs["autopay"].apply(clean_bool_int)
    subs["churned"] = subs["churned"].apply(clean_bool_int)
    subs["tenure_months"] = pd.to_numeric(subs["tenure_months"], errors="coerce")
    subs["monthly_charges_inr"] = pd.to_numeric(subs["monthly_charges_inr"], errors="coerce")
    subs["total_billed_inr"] = pd.to_numeric(subs["total_billed_inr"], errors="coerce")
    subs["support_calls_30d"] = pd.to_numeric(subs["support_calls_30d"], errors="coerce")
    subs["retention_offer_declined"] = pd.to_numeric(subs["retention_offer_declined"], errors="coerce").fillna(0).astype(int)

    # 1. Drop exact duplicates
    n0 = len(subs)
    subs = subs.drop_duplicates()
    log_step("subscribers", "drop_exact_duplicates", n0, len(subs), "Removed exact duplicate rows")

    # 2. Deduplicate by subscriber_id keeping latest last_updated
    n0 = len(subs)
    subs = subs.sort_values(["subscriber_id", "last_updated"], ascending=[True, True], na_position="first")
    subs = subs.drop_duplicates(subset=["subscriber_id"], keep="last").reset_index(drop=True)
    log_step("subscribers", "dedup_latest_subscriber", n0, len(subs), "Kept latest last_updated for duplicate subscriber_id")

    # 3. Drop rows with missing or unknown plan_id
    n0 = len(subs)
    subs = subs[subs["plan_id"].isin(valid_plans)].reset_index(drop=True)
    log_step("subscribers", "valid_plan_fk", n0, len(subs), "Dropped missing or unknown plan_id")

    # 4. Impute invalid/missing numeric values with bookkeeping flags
    bad_tenure = subs["tenure_months"].isna() | (subs["tenure_months"] < 0) | (subs["tenure_months"] > 240)
    subs["tenure_months_imputed"] = bad_tenure.astype(int)
    subs.loc[bad_tenure, "tenure_months"] = np.nan
    subs["tenure_months"] = subs["tenure_months"].fillna(subs["tenure_months"].median()).round().astype(int)
    log_step("subscribers", "impute_tenure_months", len(subs), len(subs), f"Imputed {bad_tenure.sum()} missing/out-of-range tenure_months with median")

    bad_charges = subs["monthly_charges_inr"].isna() | (subs["monthly_charges_inr"] <= 0) | (subs["monthly_charges_inr"] > 50000)
    subs["monthly_charges_inr_imputed"] = bad_charges.astype(int)
    subs.loc[bad_charges, "monthly_charges_inr"] = subs.loc[bad_charges, "plan_id"].map(plan_price_map)
    subs["monthly_charges_inr"] = subs["monthly_charges_inr"].round(2)
    log_step("subscribers", "impute_monthly_charges", len(subs), len(subs), f"Imputed {bad_charges.sum()} missing/negative monthly_charges_inr from plan price")

    bad_calls = subs["support_calls_30d"].isna() | (subs["support_calls_30d"] < 0)
    subs["support_calls_30d_imputed"] = bad_calls.astype(int)
    subs.loc[bad_calls, "support_calls_30d"] = 0
    subs["support_calls_30d"] = subs["support_calls_30d"].astype(int)
    log_step("subscribers", "impute_support_calls", len(subs), len(subs), f"Imputed {bad_calls.sum()} missing support_calls_30d with 0")

    bad_billed = subs["total_billed_inr"].isna() | (subs["total_billed_inr"] < 0)
    subs.loc[bad_billed, "total_billed_inr"] = subs.loc[bad_billed, "monthly_charges_inr"] * subs.loc[bad_billed, "tenure_months"]
    subs["total_billed_inr"] = subs["total_billed_inr"].round(2)

    subs["autopay"] = subs["autopay"].astype(int)
    subs["churned"] = subs["churned"].astype(int)

    # 5. Clean tickets
    with open("data/raw_tickets.json", encoding="utf-8") as f:
        tickets = pd.DataFrame(json.load(f))
    log_step("tickets", "load_raw", len(tickets), len(tickets), "Initial raw tickets loaded")

    for col in tickets.columns:
        tickets[col] = tickets[col].apply(lambda x: np.nan if is_null_like(x) else str(x).strip())

    tickets["city"] = tickets["city"].apply(lambda x: " ".join(x.split()).title() if pd.notna(x) else np.nan)
    tickets["category"] = tickets["category"].str.lower()
    tickets["channel"] = tickets["channel"].str.lower()
    tickets["priority"] = tickets["priority"].str.lower()
    tickets["created_at"] = tickets["created_at"].apply(parse_iso_timestamp)
    tickets["resolution_hours"] = pd.to_numeric(tickets["resolution_hours"], errors="coerce")

    n0 = len(tickets)
    tickets = tickets.drop_duplicates(subset=["ticket_id"], keep="first")
    log_step("tickets", "dedup_ticket_id", n0, len(tickets), "Removed duplicate ticket_id rows")

    valid_subs = set(subs["subscriber_id"])
    n0 = len(tickets)
    tickets = tickets[tickets["subscriber_id"].isin(valid_subs)].reset_index(drop=True)
    log_step("tickets", "valid_subscriber_fk", n0, len(tickets), "Dropped tickets for removed subscribers")

    tickets.loc[~tickets["agent_id"].isin(valid_agents), "agent_id"] = np.nan

    # 6. Filter monthly_usage
    n0 = len(usage)
    usage = usage[usage["subscriber_id"].isin(valid_subs)].reset_index(drop=True)
    log_step("monthly_usage", "valid_subscriber_fk", n0, len(usage), "Filtered monthly_usage to clean subscribers")

    ref = {"plans": plans, "agents": agents, "subscribers": subs}
    for tbl_name, df in [("plans", plans), ("agents", agents), ("subscribers", subs), ("tickets", tickets)]:
        errs = check_table(df, tbl_name, ref)
        if errs:
            raise ValueError(f"Schema validation failed: {errs}")

    plans.to_csv("data/clean/plans.csv", index=False)
    agents.to_csv("data/clean/agents.csv", index=False)
    subs.to_csv("data/clean/subscribers.csv", index=False)
    tickets.to_csv("data/clean/tickets.csv", index=False)
    usage.to_csv("data/clean/monthly_usage.csv", index=False)
    pd.DataFrame(audit).to_csv("outputs/cleaning_audit.csv", index=False)

    print("Schema validation passed! Clean rows:")
    print(f"  subscribers: {len(subs)}")
    print(f"  tickets:     {len(tickets)}")
    print(f"  usage:       {len(usage)}")

if __name__ == "__main__":
    run_cleaning()
