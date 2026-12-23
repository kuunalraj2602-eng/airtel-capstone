import sys
import os
sys.path.insert(0, os.path.abspath("libs"))

import shutil
import tempfile
import sqlite3
import pandas as pd

def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    db_path = "data/care.db"

    tmp_fd, tmp_db = tempfile.mkstemp(suffix=".db")
    os.close(tmp_fd)

    try:
        con = sqlite3.connect(tmp_db)
        con.execute("PRAGMA foreign_keys = ON")

        with open("schema.sql", encoding="utf-8") as f:
            con.executescript(f.read())

        tables = ["plans", "agents", "subscribers", "tickets", "monthly_usage"]
        db_counts = []
        for tbl in tables:
            df = pd.read_csv(f"data/clean/{tbl}.csv")
            keep_cols = [c for c in df.columns if not c.endswith("_imputed")]
            df = df[keep_cols]
            df.to_sql(tbl, con, if_exists="append", index=False)
            cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            db_counts.append({"table": tbl, "rows": cnt})
            print(f"{tbl}: {cnt}")

        con.commit()
        pd.DataFrame(db_counts).to_csv("outputs/db_counts.csv", index=False)

        tests = [
            ("fk_unknown_plan", "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, total_billed_inr, autopay, last_updated, retention_offer_declined, churned) VALUES ('S9991', 'Test User', '+91 90000 00001', 'Delhi', 'P99', 'month-to-month', 5, 499, 2495, 1, '2026-10-31', 0, 0)"),
            ("pk_duplicate", "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, total_billed_inr, autopay, last_updated, retention_offer_declined, churned) VALUES ('S0001', 'Test User', '+91 90000 00002', 'Delhi', 'P01', 'month-to-month', 5, 499, 2495, 1, '2026-10-31', 0, 0)"),
            ("unique_phone", "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, total_billed_inr, autopay, last_updated, retention_offer_declined, churned) VALUES ('S9992', 'Test User', (SELECT phone FROM subscribers LIMIT 1), 'Delhi', 'P01', 'month-to-month', 5, 499, 2495, 1, '2026-10-31', 0, 0)"),
            ("not_null_name", "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, total_billed_inr, autopay, last_updated, retention_offer_declined, churned) VALUES ('S9993', NULL, '+91 90000 00003', 'Delhi', 'P01', 'month-to-month', 5, 499, 2495, 1, '2026-10-31', 0, 0)"),
            ("fk_unknown_subscriber", "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, text) VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'call', 'low', 'Delhi', 'A01', 'Test ticket')"),
        ]

        results = []
        for name, sql in tests:
            con.execute("BEGIN")
            try:
                con.execute(sql)
                con.execute("ROLLBACK")
                results.append({"test": name, "raised": False, "message": "No error raised"})
            except sqlite3.IntegrityError as e:
                con.execute("ROLLBACK")
                results.append({"test": name, "raised": True, "message": str(e)})

        con.execute("BEGIN")
        con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, total_billed_inr, autopay, last_updated, retention_offer_declined, churned) VALUES ('S9994', 'Default User', '+91 90000 00004', 'Delhi', 'P01', 'month-to-month', 5, 499, 2495, 1, '2026-10-31', 0, 0)")
        row = con.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9994'").fetchone()
        con.execute("ROLLBACK")
        results.append({"test": "defaults", "raised": False, "message": f"country={row[0]};support_calls_30d={row[1]}"})

        pd.DataFrame(results).to_csv("outputs/constraint_tests.csv", index=False)
        con.close()

        shutil.copyfile(tmp_db, db_path)
        print("Database and constraint tests completed!")
    finally:
        if os.path.exists(tmp_db):
            os.remove(tmp_db)

if __name__ == "__main__":
    main()
