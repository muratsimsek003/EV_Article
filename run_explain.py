"""Permutation importance + TreeSHAP for the best model on the clean feature set."""
import json, warnings, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import shap

from common import load, SET_B, SEED

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding='utf-8')

CTOR = {"Decision Tree": DecisionTreeRegressor, "Random Forest": RandomForestRegressor,
        "XGBoost": XGBRegressor, "GBM": GradientBoostingRegressor, "LightGBM": LGBMRegressor}
EXTRA = {"Decision Tree": dict(random_state=SEED),
         "Random Forest": dict(random_state=SEED, n_jobs=-1),
         "XGBoost": dict(random_state=SEED, verbosity=0, n_jobs=-1),
         "GBM": dict(random_state=SEED),
         "LightGBM": dict(random_state=SEED, verbose=-1, n_jobs=-1)}

if __name__ == "__main__":
    main = json.load(open("results_main.json"))
    stats = json.load(open("results_stats.json"))
    best = stats["best"]
    if best not in CTOR:
        # explainability here is tree-specific; fall back to the best tree model
        best = min((n for n in CTOR), key=lambda n: main["B_random"]["metrics"][n]["rmse"])
    params = main["B_random"]["best_params"].get(best, {})
    print("explaining:", best, "with", params)

    df = load(verbose=False)
    X = df[SET_B].astype(float)
    y = df["kWhDelivered"].astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)

    model = CTOR[best](**{**EXTRA.get(best, {}), **params})
    model.fit(Xtr, ytr)

    print("\n=== PERMUTATION IMPORTANCE (test set, 30 repeats, delta RMSE in kWh) ===")
    r = permutation_importance(model, Xte, yte, n_repeats=30, random_state=SEED,
                               scoring="neg_root_mean_squared_error", n_jobs=-1)
    perm = pd.Series(r.importances_mean, index=X.columns)
    perm_sd = pd.Series(r.importances_std, index=X.columns)

    print("\n=== TreeSHAP (mean |SHAP| over the test partition, kWh) ===")
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(Xte)
    mshap = pd.Series(np.abs(sv).mean(axis=0), index=X.columns)

    tab = pd.DataFrame({"perm_dRMSE": perm, "perm_sd": perm_sd, "mean_abs_shap": mshap})
    tab = tab.sort_values("mean_abs_shap", ascending=False)
    tab["rank"] = range(1, len(tab) + 1)
    print()
    print(tab.to_string(float_format=lambda v: "%8.4f" % v))

    json.dump(dict(model=best, params=params,
                   table={k: {kk: float(vv) for kk, vv in v.items()}
                          for k, v in tab.to_dict("index").items()}),
              open("results_explain.json", "w"), indent=1)
    print("\nwrote results_explain.json")
