import sys
import os
sys.path.insert(0, os.path.abspath("libs"))

import pandas as pd
import streamlit as st
from part_e_rag import ask_assistant

st.set_page_config(page_title="Airtel Care Console", layout="wide")
st.title("Airtel Customer Care & Retention Console")

tab1, tab2 = st.tabs(["Policy Assistant (RAG)", "High-Risk Churn Queue"])

with tab1:
    st.subheader("Ask a Customer Policy Question")
    q = st.text_input("Enter question:", "How do I activate international roaming?")
    if st.button("Ask"):
        res = ask_assistant(q)
        st.write("**Decision:**", res["decision"])
        st.write("**Answer:**", res["answer"])
        if res["top_article_id"]:
            st.caption(f"Matched Article: {res['top_article_id']} (score: {res['top_score']})")

with tab2:
    st.subheader("Priority Retention Queue")
    if os.path.exists("outputs/churn_predictions.csv") and os.path.exists("outputs/subscriber_features.csv"):
        preds = pd.read_csv("outputs/churn_predictions.csv")
        feats = pd.read_csv("outputs/subscriber_features.csv")
        merged = preds.merge(feats[["subscriber_id", "contract", "monthly_charges_inr", "support_calls_30d", "tickets_90d"]], on="subscriber_id")
        high_risk = merged[merged["predicted_churn"] == 1].sort_values("churn_prob", ascending=False)
        st.write(f"Total High-Risk Subscribers Flagged: {len(high_risk)}")
        st.dataframe(high_risk.head(25), use_container_width=True)
    else:
        st.info("Run part_d_model.py first to generate churn predictions.")

