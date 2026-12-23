import sys
import os
sys.path.insert(0, os.path.abspath("libs"))

import sqlite3
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("outputs", exist_ok=True)

con = sqlite3.connect("data/care.db")
subs = pd.read_sql_query("SELECT * FROM subscribers", con)
agents = pd.read_sql_query("SELECT * FROM agents", con)
con.close()

features = pd.read_csv("outputs/subscriber_features.csv")
rows = []

# 1. agent before vs after
t, p = stats.ttest_rel(agents["hours_before"], agents["hours_after"])
diff = agents["hours_before"] - agents["hours_after"]
d = diff.mean() / diff.std(ddof=1)
rows.append(["agent_training_paired_ttest", "hours_before_vs_after", round(float(t), 4), round(float(p), 6), round(float(d), 4), bool(p < 0.05)])

# 2. support calls vs churn
c1 = subs[subs["churned"] == 1]["support_calls_30d"]
c0 = subs[subs["churned"] == 0]["support_calls_30d"]
t, p = stats.ttest_ind(c1, c0, equal_var=False)
sd = np.sqrt((c1.var(ddof=1) + c0.var(ddof=1)) / 2)
d = (c1.mean() - c0.mean()) / sd
rows.append(["support_calls_churn_welch_ttest", "support_calls_30d", round(float(t), 4), round(float(p), 6), round(float(d), 4), bool(p < 0.05)])

# 3. resolution hours vs churn
df_res = features.dropna(subset=["avg_resolution_hours"])
r1 = df_res[df_res["churned"] == 1]["avg_resolution_hours"]
r0 = df_res[df_res["churned"] == 0]["avg_resolution_hours"]
t, p = stats.ttest_ind(r1, r0, equal_var=False)
sd = np.sqrt((r1.var(ddof=1) + r0.var(ddof=1)) / 2)
d = (r1.mean() - r0.mean()) / sd
rows.append(["resolution_hours_churn_welch_ttest", "avg_resolution_hours", round(float(t), 4), round(float(p), 6), round(float(d), 4), bool(p < 0.05)])

# 4. contract vs churn
ct1 = pd.crosstab(subs["contract"], subs["churned"])
chi, p, _, _ = stats.chi2_contingency(ct1)
v = np.sqrt(chi / (len(subs) * (min(ct1.shape) - 1)))
rows.append(["contract_vs_churn_chi2", "contract_type", round(float(chi), 4), round(float(p), 6), round(float(v), 4), bool(p < 0.05)])

# 5. autopay vs churn
ct2 = pd.crosstab(subs["autopay"], subs["churned"])
chi, p, _, _ = stats.chi2_contingency(ct2)
v = np.sqrt(chi / (len(subs) * (min(ct2.shape) - 1)))
rows.append(["autopay_vs_churn_chi2", "autopay", round(float(chi), 4), round(float(p), 6), round(float(v), 4), bool(p < 0.05)])

# 6. usage change vs churn
df_u = features.dropna(subset=["usage_change_pct"])
rho, p = stats.spearmanr(df_u["usage_change_pct"], df_u["churned"])
rows.append(["usage_change_churn_spearman", "usage_change_pct", round(float(rho), 4), round(float(p), 6), round(float(rho), 4), bool(p < 0.05)])

out = pd.DataFrame(rows, columns=["test_name", "metric", "statistic", "p_value", "effect_size", "significant_0_05"])
out.to_csv("outputs/stats_summary.csv", index=False)
print(out)

# charts
plt.figure(figsize=(7, 4))
g1 = subs.groupby("contract")["churned"].mean().mul(100).reset_index()
sns.barplot(data=g1, x="contract", y="churned")
plt.title("Churn Rate by Contract")
plt.ylabel("Churn %")
plt.tight_layout()
plt.savefig("outputs/chart_churn_by_contract.png")
plt.close()

plt.figure(figsize=(7, 4))
g2 = agents.melt(id_vars=["agent_id"], value_vars=["hours_before", "hours_after"], var_name="stage", value_name="hours")
sns.boxplot(data=g2, x="stage", y="hours")
plt.title("Agent Hours Before vs After")
plt.tight_layout()
plt.savefig("outputs/chart_agent_training.png")
plt.close()

plt.figure(figsize=(7, 4))
sns.boxplot(data=subs, x="churned", y="support_calls_30d")
plt.title("Support Calls vs Churn")
plt.tight_layout()
plt.savefig("outputs/chart_support_calls_churn.png")
plt.close()

print("done")
