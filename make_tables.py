"""Assemble every LaTeX table body from the result JSONs."""
import json, sys
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
sys.stdout.reconfigure(encoding='utf-8')

main = json.load(open("results_main.json"))
stats = json.load(open("results_stats.json"))
deep = json.load(open("results_deep.json"))
expl = json.load(open("results_explain.json"))

ORDER = ["CNN (Deep Learning)", "LSTM", "Linear Regression", "SVM", "KNN",
         "Decision Tree", "Random Forest", "XGBoost", "GBM", "LightGBM"]


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * p[idx])
        adj[idx] = min(run, 1.0)
    return adj


def held(setting, name):
    if name in deep and setting == "B_random":
        d = deep[name]
        return d["rmse"], d["mae"], d["r2"], d["smape"]
    m = main[setting]["metrics"].get(name)
    return (m["rmse"], m["mae"], m["r2"], m["smape"]) if m else None


out = []
A = out.append

A("%" + "=" * 74)
A("% TABLE tab5 : held-out test performance, SET B (13 features), random 80/20")
A("%" + "=" * 74)
for n in ORDER:
    v = held("B_random", n)
    if v:
        A("%s & %.2f & %.2f & %.3f & %.2f \\\\" % (n, v[0], v[1], v[2], v[3]))

A("")
A("%" + "=" * 74)
A("% TABLE tab:ablation : SET A vs SET B (why behavioural history matters)")
A("%" + "=" * 74)
for n in ORDER:
    a = held("A_random", n)
    b = held("B_random", n)
    if a and b:
        A("%s & %.2f & %.3f & %.2f & %.3f & %.1f\\%% \\\\"
          % (n, a[0], a[2], b[0], b[2], 100 * (a[0] - b[0]) / a[0]))

A("")
A("%" + "=" * 74)
A("% TABLE tab:cv : 5x2 cross-validation, mean +- sd")
A("%" + "=" * 74)
folds = dict(stats["folds"])
for n in deep:
    if "cv_folds" in deep[n]:
        folds[n] = deep[n]["cv_folds"]
for n in ORDER:
    s = stats["summary"].get(n)
    if s:
        A("%s & %.3f $\\pm$ %.3f & %.3f $\\pm$ %.3f & %.4f $\\pm$ %.4f & %.2f $\\pm$ %.2f \\\\"
          % (n, s["rmse"][0], s["rmse"][1], s["mae"][0], s["mae"][1],
             s["r2"][0], s["r2"][1], s["smape"][0], s["smape"][1]))
    elif n in folds:
        f = np.array(folds[n])
        A("%s & %.3f $\\pm$ %.3f & --- & --- & --- \\\\" % (n, f.mean(), f.std(ddof=1)))

A("")
A("%" + "=" * 74)
A("% FRIEDMAN + WILCOXON over ALL models that have 5x2 folds")
A("%" + "=" * 74)
names = [n for n in ORDER if n in folds]
mat = np.array([folds[n] for n in names])
chi2, p = friedmanchisquare(*mat)
ranks = np.array([rankdata(mat[:, j]) for j in range(mat.shape[1])]).mean(axis=0)
A("%% models compared: %d ; folds: %d" % (len(names), mat.shape[1]))
A("%% Friedman chi2 = %.3f ; df = %d ; p = %.4e" % (chi2, len(names) - 1, p))
for n, r in sorted(zip(names, ranks), key=lambda t: t[1]):
    A("%%   mean rank %-22s %.2f" % (n, r))

best = names[int(np.argmin(mat.mean(axis=1)))]
others = [n for n in names if n != best]
raw, ws, dl = [], [], []
for o in others:
    a, b = np.array(folds[best]), np.array(folds[o])
    try:
        w, pv = wilcoxon(a, b)
    except ValueError:
        w, pv = float("nan"), 1.0
    ws.append(w); raw.append(pv); dl.append(float((a - b).mean()))
adj = holm(raw)
A("")
A("%% TABLE tab:stats  (best model = %s)" % best)
for o, d, w, rp, ap in zip(others, dl, ws, raw, adj):
    A("%s vs.\\ %s & %.3f & %.1f & %.4f & %.4f & %s \\\\"
      % (best, o, d, w, rp, ap, "yes" if ap < 0.05 else "no"))

A("")
A("%" + "=" * 74)
A("%% TABLE tab:importance : permutation importance + mean |SHAP| (%s)" % expl["model"])
A("%" + "=" * 74)
for feat, v in sorted(expl["table"].items(), key=lambda kv: kv[1]["rank"]):
    A("%s & %.4f $\\pm$ %.4f & %.4f & %d \\\\"
      % (feat.replace("_", "\\_"), v["perm_dRMSE"], v["perm_sd"],
         v["mean_abs_shap"], int(v["rank"])))

A("")
A("%" + "=" * 74)
A("% TABLE tab:cost : computational cost")
A("%" + "=" * 74)
cost = main["B_random"]["cost"]
for n in ORDER:
    if n in cost:
        c = cost[n]
        A("%s & %.2f & %.3f & %.1f \\\\" % (n, c["fit_s"], c["pred_ms_per_1k"], c["peak_mb"]))
    elif n in deep:
        d = deep[n]
        A("%s & %.2f & %.3f & %.1f \\\\" % (n, d["fit_s"], d["pred_ms_per_1k"], d["peak_mb"]))

A("")
A("%" + "=" * 74)
A("% TABLE tab:hyper : selected hyperparameters (SET B, inner 5-fold grid search)")
A("%" + "=" * 74)
for n in ORDER:
    bp = main["B_random"]["best_params"].get(n)
    if bp is not None:
        s = ", ".join("%s = %s" % (k.replace("_", "\\_"), v) for k, v in sorted(bp.items()))
        A("%% %-20s %s" % (n, s if s else "no tunable hyperparameters"))
for n, d in deep.items():
    A("%% %-20s trainable parameters = %d, epochs run = %d" % (n, d["params"], d["epochs_run"]))

A("")
A("%" + "=" * 74)
A("% CHRONOLOGICAL SPLIT (robustness)")
A("%" + "=" * 74)
for n in ORDER:
    v = held("B_chrono", n)
    if v:
        A("%% %-20s RMSE=%.3f  R2=%.4f" % (n, v[0], v[2]))

txt = "\n".join(out)
open("latex_tables.txt", "w", encoding="utf-8").write(txt)
print(txt)
