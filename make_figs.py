"""Regenerate the figures that the clean analysis requires."""
import json, warnings, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import shap

from common import load, SET_A, SET_B, SEED

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams.update({"font.size": 11, "figure.dpi": 300, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})

df = load(verbose=False)
main = json.load(open("results_main.json"))

# ---------- Figure: correlation matrix of the CLEAN feature set ----------
cols = SET_B + ["kWhDelivered"]
corr = df[cols].corr()
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=45, ha="right")
ax.set_yticks(range(len(cols)))
ax.set_yticklabels(cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        v = corr.iloc[i, j]
        ax.text(j, i, "%.2f" % v, ha="center", va="center",
                color="white" if abs(v) > 0.55 else "black", fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson $r$")
ax.set_title("Correlation matrix of the leakage-free feature set")
fig.savefig("fig_conmat_clean.png")
plt.close(fig)
print("wrote fig_conmat_clean.png")

# ---------- Figure: ablation, Set A vs Set B ----------
names = ["Linear Regression", "SVM", "KNN", "Decision Tree",
         "Random Forest", "XGBoost", "GBM", "LightGBM"]
a = [main["A_random"]["metrics"][n]["rmse"] for n in names]
b = [main["B_random"]["metrics"][n]["rmse"] for n in names]
x = np.arange(len(names)); w = 0.38
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x - w / 2, a, w, label="Set A: user-declared + calendar (7 features)", color="#b0b7c3")
ax.bar(x + w / 2, b, w, label="Set B: + causal behavioural history (13 features)", color="#2b6cb0")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right")
ax.set_ylabel("Test RMSE (kWh)")
ax.set_ylim(0, max(a) * 1.42)          # headroom so the legend clears the bars
ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
for xi, (va, vb) in enumerate(zip(a, b)):
    ax.text(xi - w / 2, va + 0.15, "%.2f" % va, ha="center", fontsize=7.5, color="#4a5568")
    ax.text(xi + w / 2, vb + 0.15, "%.2f" % vb, ha="center", fontsize=7.5, color="#2b6cb0")
ax.set_title("Effect of causally constructed behavioural history on prediction error")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig("fig_ablation.png")
plt.close(fig)
print("wrote fig_ablation.png")

# ---------- Figure: SHAP summary for the best model ----------
X = df[SET_B].astype(float); y = df["kWhDelivered"].astype(float)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
bp = main["B_random"]["best_params"]["Random Forest"]
m = RandomForestRegressor(random_state=SEED, n_jobs=-1, **bp).fit(Xtr, ytr)
sv = shap.TreeExplainer(m).shap_values(Xte)
plt.figure()
shap.summary_plot(sv, Xte, show=False, max_display=13)
plt.title("SHAP summary, Random Forest (test partition)")
plt.savefig("fig_shap_summary.png", bbox_inches="tight")
plt.close()
print("wrote fig_shap_summary.png")

# ---------- Figure: predicted vs actual ----------
pred = m.predict(Xte)
fig, ax = plt.subplots(figsize=(5.5, 5.2))
ax.scatter(yte, pred, s=8, alpha=0.35, color="#2b6cb0", edgecolors="none")
lim = [0, max(yte.max(), pred.max()) * 1.02]
ax.plot(lim, lim, "k--", lw=1, label="perfect prediction")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Actual delivered energy (kWh)")
ax.set_ylabel("Predicted delivered energy (kWh)")
ax.set_title("Random Forest, held-out test partition")
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.savefig("fig_pred_vs_actual.png")
plt.close(fig)
print("wrote fig_pred_vs_actual.png")
