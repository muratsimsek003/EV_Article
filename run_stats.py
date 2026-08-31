"""5x2 cross-validation + Friedman omnibus + Holm-corrected pairwise Wilcoxon."""
import json, itertools, warnings, sys
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from common import load, smape, SET_B, SEED

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding='utf-8')

CTOR = {
    "Linear Regression": (LinearRegression, True),
    "SVM": (SVR, True),
    "KNN": (KNeighborsRegressor, True),
    "Decision Tree": (DecisionTreeRegressor, False),
    "Random Forest": (RandomForestRegressor, False),
    "XGBoost": (XGBRegressor, False),
    "GBM": (GradientBoostingRegressor, False),
    "LightGBM": (LGBMRegressor, False),
}
EXTRA = {
    "Decision Tree": dict(random_state=SEED),
    "Random Forest": dict(random_state=SEED, n_jobs=-1),
    "XGBoost": dict(random_state=SEED, verbosity=0, n_jobs=-1),
    "GBM": dict(random_state=SEED),
    "LightGBM": dict(random_state=SEED, verbose=-1, n_jobs=-1),
}


def build(name, params):
    cls, scale = CTOR[name]
    est = cls(**{**EXTRA.get(name, {}), **params})
    steps = ([("scaler", StandardScaler())] if scale else []) + [("model", est)]
    return Pipeline(steps)


def holm(pvals):
    """Holm-Bonferroni step-down adjustment."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        val = (m - i) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


if __name__ == "__main__":
    main = json.load(open("results_main.json"))
    best_params = main["B_random"]["best_params"]

    df = load(verbose=False)
    X = df[SET_B].astype(float).values
    y = df["kWhDelivered"].astype(float).values

    names = list(CTOR.keys())
    fold_rmse = {n: [] for n in names}
    fold_all = {n: {"rmse": [], "mae": [], "r2": [], "smape": []} for n in names}

    print("=== 5x2 CROSS-VALIDATION (10 folds) ===")
    for rep in range(5):
        kf = KFold(n_splits=2, shuffle=True, random_state=SEED + rep)
        for tr, te in kf.split(X):
            for n in names:
                p = build(n, best_params.get(n, {}))
                p.fit(X[tr], y[tr])
                pred = p.predict(X[te])
                fold_all[n]["rmse"].append(np.sqrt(mean_squared_error(y[te], pred)))
                fold_all[n]["mae"].append(mean_absolute_error(y[te], pred))
                fold_all[n]["r2"].append(r2_score(y[te], pred))
                fold_all[n]["smape"].append(smape(y[te], pred))
        print("  repetition %d done" % (rep + 1))

    summary = {}
    print()
    print("%-18s %-16s %-15s %-16s %-15s" % ("Model", "RMSE", "MAE", "R2", "SMAPE"))
    for n in names:
        d = fold_all[n]
        summary[n] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in d.items()}
        print("%-18s %6.3f +- %-6.3f %5.3f +- %-6.3f %6.4f +- %-6.4f %6.2f +- %-6.2f" % (
            n, *summary[n]["rmse"], *summary[n]["mae"], *summary[n]["r2"], *summary[n]["smape"]))

    # ---- Friedman omnibus over fold-wise RMSE ----
    mat = np.array([fold_all[n]["rmse"] for n in names])  # models x folds
    stat, p = friedmanchisquare(*mat)
    ranks = np.array([rankdata(mat[:, j]) for j in range(mat.shape[1])]).mean(axis=0)
    print()
    print("=== FRIEDMAN OMNIBUS (fold-wise RMSE ranks) ===")
    print("chi2 = %.3f   df = %d   p = %.3e   -> %s at alpha=0.05"
          % (stat, len(names) - 1, p, "REJECT H0" if p < 0.05 else "fail to reject H0"))
    print("mean ranks:", {n: round(r, 2) for n, r in zip(names, ranks)})

    # ---- pairwise Wilcoxon among the top models + vs. the weak ones ----
    order = sorted(names, key=lambda n: summary[n]["rmse"][0])
    best = order[0]
    pairs = [(best, o) for o in order[1:]]
    raw_p, stats_w, deltas = [], [], []
    for a, b in pairs:
        wa, wb = np.array(fold_all[a]["rmse"]), np.array(fold_all[b]["rmse"])
        try:
            w, pv = wilcoxon(wa, wb)
        except ValueError:
            w, pv = np.nan, 1.0
        stats_w.append(w); raw_p.append(pv); deltas.append(float(np.mean(wa - wb)))
    adj = holm(np.array(raw_p))

    print()
    print("=== PAIRWISE WILCOXON vs. BEST MODEL (%s), HOLM-CORRECTED ===" % best)
    print("%-42s %10s %8s %10s %10s %s" % ("Comparison", "meanDelta", "W", "raw p", "Holm p", "sig"))
    pairtab = []
    for (a, b), d, w, rp, ap in zip(pairs, deltas, stats_w, raw_p, adj):
        print("%-42s %10.4f %8.1f %10.4f %10.4f %s"
              % ("%s vs. %s" % (a, b), d, w, rp, ap, "yes" if ap < 0.05 else "NO"))
        pairtab.append(dict(a=a, b=b, delta=d, W=float(w), p_raw=float(rp), p_holm=float(ap),
                            significant=bool(ap < 0.05)))

    json.dump(dict(summary=summary, folds={n: fold_all[n]["rmse"] for n in names},
                   friedman=dict(chi2=float(stat), df=len(names) - 1, p=float(p),
                                 mean_ranks={n: float(r) for n, r in zip(names, ranks)}),
                   pairwise=pairtab, best=best),
              open("results_stats.json", "w"), indent=1)
    print("\nwrote results_stats.json")
