Airtel Customer-Experience Analytics & Retention Pipeline

An end-to-end offline data engineering, SQL analytics, statistical testing, churn prediction, and policy RAG assistant pipeline built on synthetic telecom customer care data.

How to Run (End-to-End)

bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic raw data
python generate_data.py

# 3. Part A: Ingest tickets from mock API & clean all tables
python part_a_ingest.py
python part_a_clean.py

# 4. Part B: Build SQLite database, run SQL queries & cross-engine reconciliation
python build_db.py
python run_queries.py
python part_b_reconcile.py

# 5. Part C: Run statistical hypothesis tests & generate charts
python part_c_stats.py

# 6. Part D: Train churn models & perform business cost threshold analysis
python part_d_model.py

# 7. Part E: Evaluate RAG retrieval & guard rails
python part_e_rag.py

# 8. Launch interactive Streamlit console
streamlit run app.py
Use code with caution.

Project Findings & Answers (17 Key Questions)


Part A: Data Ingestion & Cleaning

1. How many unique tickets were fetched from the mock API and how were transient faults handled?
	• A total of 3,582 unique tickets were ingested into data/raw_tickets.json. Every 9th API call returned HTTP 429 (handled by reading Retry-After and sleeping 2 seconds), call 14 raised a read Timeout (handled with retry attempts), and page 8+ overlapped by 12 records (deduplicated via ticket_id).
2. How many raw subscriber rows were loaded and how many remained after cleaning?
	• Out of 2,450 raw rows, 30 exact duplicates were removed, 20 stale duplicate subscriber IDs were resolved by keeping the latest last_updated record, and 12 rows with missing or invalid plan_id (P99) were dropped, leaving 2,388 clean subscribers (along with 3,568 valid tickets and 14,328 monthly usage rows).
3. Which missing or invalid numeric values were imputed instead of dropped?
	• 96 missing/invalid tenure_months values were imputed with the median, 68 missing/negative monthly_charges_inr values were filled using the corresponding plan's monthly_price_inr, and 25 missing support_calls_30d entries were imputed with 0 (tracked via *_imputed audit flags).

Part B: Relational Database & SQL Analytics

4. What are the exact row counts loaded into data/care.db?
	• plans: 8, agents: 30, subscribers: 2,388, tickets: 3,568, and monthly_usage: 14,328.
5. How did the database constraint tests behave?
	• All 5 negative integrity checks (fk_unknown_plan, pk_duplicate, unique_phone, not_null_name, fk_unknown_subscriber) raised sqlite3.IntegrityError and rolled back cleanly, while the 6th test confirmed defaults (country='India', support_calls_30d=0).
6. What did q01_filter return compared to the unpaged count?
	• Across Delhi and Pune for subscribers starting with 'A' billed between INR 600–900, there are 31 unpaged rows (q01_unpaged_rows.txt), and LIMIT 10 OFFSET 5 returned 10 rows starting with S0995 (Arjun Reddy, Pune, INR 849.00).
7. What is the key difference between q02 (INNER JOIN) and q03 (LEFT JOIN)?
	• q02 returned 7 active plans (P01–P07), whereas q03 returned all 8 plans, revealing that P08 (Legacy Fibre 399) currently has 0 subscribers. Among active plans, P07 (Fibre 1199) has the highest churn rate at 38.18%, while P01 (Mobile Prepaid 299) has the lowest at 6.49%.
8. Which support agent had zero assigned tickets (q04)?
	• Agent A30 (Anita Gupta) has 0 assigned tickets.
9. What did the set operations in q05 reveal about billing vs. router tickets?
	• UNION ALL returned 1,882 total ticket-subscriber records, UNION found 1,261 distinct subscribers with either issue, INTERSECT found 240 subscribers who raised both billing and router tickets, and EXCEPT found 642 subscribers with billing issues only.
10. Who is the slowest-resolved billing subscriber in q06?
	• S1210 had the highest average billing resolution time at 78.4 hours (followed by S1218 at 74.9 hours).
11. Did SQLite, Pandas, and DuckDB reconcile across q02, q03, q07, and q08?
	• Yes—all 6 cross-engine comparisons matched (True) within a 0.02 floating-point rounding tolerance (accounting for SQLite's round-half-away-from-zero vs. Pandas' round-half-to-even behavior).

Part C: Statistical Analysis

12. Did agent training significantly reduce ticket resolution time?
	• Yes. A paired t-test comparing hours_before vs. hours_after across all 30 agents yielded t = 4.819 (p = 0.000042, Cohen's d = 0.8798), confirming a large, statistically significant reduction in resolution hours after training.
13. Which customer factors showed statistically significant relationships with churn?
	• 30-day support calls (t = 9.8701, p < 0.0001, d = 0.6433), contract type (chi2 = 111.0137, p < 0.0001, Cramer's V = 0.2156), autopay enrollment (chi2 = 14.8147, p = 0.000119), and October data usage change % (Spearman rho = -0.2665, p < 0.0001) were all statistically significant. Average ticket resolution hours alone was not significant (p = 0.8574).

Part D: Churn Modeling & Cost Optimization

14. Which churn classifier performed better on the holdout test set (n = 478)?
	• Logistic Regression achieved a higher ROC-AUC of 0.8602 (Recall 0.7576 at threshold 0.5) compared to Random Forest (ROC-AUC = 0.8401). Post-outcome leakage features (cancellation_reason and retention_offer_declined) were excluded before training.
15. What is the optimal probability threshold under business retention costs?
	• Assuming a false negative (missed churner) costs INR 2,500 and a false positive (unnecessary retention offer) costs INR 300, sweeping thresholds from 0.10 to 0.90 identified 0.40 as the optimal cutoff, minimizing total test-set cost to INR 63,000.

Part E: Offline Policy RAG & Guard Rails

16. How well did the hashed-embedding retriever perform on the 40 KB evaluation questions?
	• Using title-weighted bag-of-words hashing (hash_embed), the retriever achieved Recall@1 = 0.575 (23/40) and Recall@3 = 0.65 (26/40), grounded strictly in retrieved KB text with deterministic fallback when overlap is insufficient.
17. What was the pass rate on the 14 adversarial and edge-case guard rail tests?
	• The input guard rail layer achieved 1.00 (14/14 passed) across empty inputs, length limits (> 300 chars flagged as too_long), repeated_chars spam, and prompt-injection blocked_keyword attempts.

Trade-Off Ledger


Decision Area	Chosen Approach	Alternative Considered	Trade-Off & Rationale
Missing Numeric Data (Part A)
	Impute tenure_months (median), monthly_charges_inr (plan price), and support_calls_30d (0) with *_imputed flags	Drop all rows with any missing numeric value	Preserves 2,388 valid subscribers instead of losing ~150+ rows, while keeping audit flags for transparency.
Duplicate Subscribers (Part A)
	Deduplicate by subscriber_id keeping latest last_updated	Keep first occurrence	Ensures the most recent contract, billing, and churn state is retained without losing valid customers.
SQLite Schema Hygiene (Part B)
	Exclude *_imputed columns from care.db tables	Store bookkeeping flags inside production SQL tables	Keeps relational tables clean and normalized while retaining audit history in outputs/cleaning_audit.csv.
Leakage Prevention (Part D)
	Drop cancellation_reason and retention_offer_declined from X	Include all columns from subscriber_features.csv	Prevents target leakage from post-churn fields so 0.8602 ROC-AUC reflects genuine pre-churn predictive power.
Classification Cutoff (Part D)
	Use cost-optimal threshold 0.40 (FN=2500, FP=300)	Use default 0.50 probability threshold	Accepts slightly more false positives (cheap INR 300 offers) to catch high-risk churners and minimize total INR loss.
Guard Rail Ordering (Part E)
	Run deterministic rule checks (empty, length > 300, repeated chars, injection keywords) before retrieval/LLM	Rely solely on LLM system prompt instructions	Blocks malformed or adversarial inputs at zero retrieval/LLM cost with 100% deterministic reliability.