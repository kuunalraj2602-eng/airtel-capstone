import sys
import os
sys.path.insert(0, os.path.abspath("libs"))

import time
import shutil
import sqlite3
import numpy as np
import pandas as pd
import duckdb

# Note: SQLite rounds halfway from zero while pandas/numpy round to the nearest even digit,
# so values ending in .xx5 can differ by 0.01 (e.g., -15.63 vs -15.62).

def compare_frames(df_sql, df_other):
    if df_sql.shape != df_other.shape:
        return False
    for col in df_sql.columns:
        s1 = df_sql[col]
        s2 = df_other[col]
        if pd.api.types.is_numeric_dtype(s1) and pd.api.types.is_numeric_dtype(s2):
            v1 = s1.fillna(0).to_numpy(dtype=float)
            v2 = s2.fillna(0).to_numpy(dtype=float)
            ok = (np.abs(v1 - v2) <= 0.02) | np.isclose(v1, v2, atol=0.02, rtol=0)
            if not np.all(ok):
                return False
        else:
            if not (s1.fillna("").astype(str).values == s2.fillna("").astype(str).values).all():
                return False
    return True

def main():
    os.makedirs("outputs", exist_ok=True)
    # Copy q09 output to subscriber_features.csv
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = sqlite3.connect("data/care.db")
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)
    con.close()

    # Unpaged q01 count
    q01_all = subs[
        subs["city"].isin(["Delhi", "Pune"])
        & subs["monthly_charges_inr"].between(600, 900)
        & subs["name"].str.startswith("A")
    ]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{len(q01_all)}\n")

    reconcile_rows = []
    timing_rows = []

    # Pandas q02
    sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
    pd_q02 = (
        plans.merge(subs, on="plan_id", how="inner")
        .groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", lambda x: round(x.mean(), 2)),
            churn_rate_pct=("churned", lambda x: round(x.mean() * 100.0, 2)),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    reconcile_rows.append({"query": "q02_plan_summary", "engine": "pandas", "rows_sql": len(sql_q02), "rows_other": len(pd_q02), "match": compare_frames(sql_q02, pd_q02)})

    # Pandas q03
    sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
    pd_q03 = (
        plans.merge(subs, on="plan_id", how="left")
        .groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    reconcile_rows.append({"query": "q03_plan_leftjoin", "engine": "pandas", "rows_sql": len(sql_q03), "rows_other": len(pd_q03), "match": compare_frames(sql_q03, pd_q03)})

    # Pandas q07
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    t0 = time.perf_counter()
    s_sorted = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    s_sorted["row_num"] = s_sorted.groupby("city").cumcount() + 1
    s_sorted["rnk"] = s_sorted.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    s_sorted["dense_rnk"] = s_sorted.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    s_sorted["city_avg_charges"] = s_sorted.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    pd_q07 = s_sorted[s_sorted["row_num"] <= 3][["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges"]].reset_index(drop=True)
    t_pd_q07 = time.perf_counter() - t0
    reconcile_rows.append({"query": "q07_top_per_city", "engine": "pandas", "rows_sql": len(sql_q07), "rows_other": len(pd_q07), "match": compare_frames(sql_q07, pd_q07)})

    # Pandas q08
    sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")
    t0 = time.perf_counter()
    u_sorted = usage.sort_values(["subscriber_id", "month"]).copy()
    u_sorted["prev_gb"] = u_sorted.groupby("subscriber_id")["data_gb"].shift(1)
    u_sorted["rolling_3m"] = u_sorted.groupby("subscriber_id")["data_gb"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    oct_df = u_sorted[u_sorted["month"] == "2026-10"].copy()
    oct_df["usage_change_pct"] = (((oct_df["data_gb"] - oct_df["prev_gb"]) / oct_df["prev_gb"]) * 100.0).round(2)
    oct_df["usage_3m_avg_gb"] = oct_df["rolling_3m"].round(2)
    pd_q08 = oct_df[["subscriber_id", "data_gb", "prev_gb", "usage_change_pct", "usage_3m_avg_gb"]].rename(columns={"data_gb": "usage_oct_gb", "prev_gb": "usage_sep_gb"}).sort_values("subscriber_id").reset_index(drop=True)
    t_pd_q08 = time.perf_counter() - t0
    reconcile_rows.append({"query": "q08_usage_trend", "engine": "pandas", "rows_sql": len(sql_q08), "rows_other": len(pd_q08), "match": compare_frames(sql_q08, pd_q08)})

    # DuckDB q07 and q08 + timings
    ddb = duckdb.connect(":memory:")
    ddb.register("subscribers", subs)
    ddb.register("monthly_usage", usage)

    q07_sql = """
    WITH ranked AS (
        SELECT city, subscriber_id, monthly_charges_inr,
               ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
               RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
               DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
               ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges
        FROM subscribers
    )
    SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges
    FROM ranked WHERE row_num <= 3 ORDER BY city ASC, row_num ASC
    """
    t0 = time.perf_counter()
    ddb_q07 = ddb.execute(q07_sql).df()
    t_ddb_q07 = time.perf_counter() - t0
    reconcile_rows.append({"query": "q07_top_per_city", "engine": "duckdb", "rows_sql": len(sql_q07), "rows_other": len(ddb_q07), "match": compare_frames(sql_q07, ddb_q07)})

    q08_sql = """
    WITH monthly_calc AS (
        SELECT subscriber_id, month, data_gb,
               LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
               AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m
        FROM monthly_usage
    )
    SELECT subscriber_id, data_gb AS usage_oct_gb, prev_gb AS usage_sep_gb,
           ROUND(((data_gb - prev_gb) / prev_gb) * 100.0, 2) AS usage_change_pct,
           ROUND(rolling_3m, 2) AS usage_3m_avg_gb
    FROM monthly_calc WHERE month = '2026-10' ORDER BY subscriber_id ASC
    """
    t0 = time.perf_counter()
    ddb_q08 = ddb.execute(q08_sql).df()
    t_ddb_q08 = time.perf_counter() - t0
    reconcile_rows.append({"query": "q08_usage_trend", "engine": "duckdb", "rows_sql": len(sql_q08), "rows_other": len(ddb_q08), "match": compare_frames(sql_q08, ddb_q08)})
    ddb.close()

    # SQLite timings for q07 and q08
    con = sqlite3.connect("data/care.db")
    t0 = time.perf_counter()
    con.execute(q07_sql).fetchall()
    t_sql_q07 = time.perf_counter() - t0

    t0 = time.perf_counter()
    con.execute(q08_sql).fetchall()
    t_sql_q08 = time.perf_counter() - t0
    con.close()

    for eng, q, sec in [
        ("sqlite", "q07_top_per_city", t_sql_q07),
        ("pandas", "q07_top_per_city", t_pd_q07),
        ("duckdb", "q07_top_per_city", t_ddb_q07),
        ("sqlite", "q08_usage_trend", t_sql_q08),
        ("pandas", "q08_usage_trend", t_pd_q08),
        ("duckdb", "q08_usage_trend", t_ddb_q08),
    ]:
        timing_rows.append({"engine": eng, "query": q, "seconds": round(sec, 6)})

    rec_df = pd.DataFrame(reconcile_rows)
    rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    pd.DataFrame(timing_rows).to_csv("outputs/engine_comparison.csv", index=False)
    print(rec_df)

if __name__ == "__main__":
    main()
