"""Clean, leakage-free comparison of regression models on ACN-Data.

Every model sees the SAME feature matrix, the SAME split and the SAME metric
definitions. Scaling lives inside a Pipeline so it is refitted on each CV fold.
"""
import json, time, tracemalloc, warnings, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from common import load, smape, SET_A, SET_B, SEED, leakage_audit

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding='utf-8')


def build_models():
    """(name, estimator, param_grid, needs_scaling)"""
    return [
        ("Linear Regression", LinearRegression(), {}, True),
        ("SVM", SVR(), {
            "model__kernel": ["rbf"], "model__C": [1, 10, 100],
            "model__epsilon": [0.1, 0.5], "model__gamma": ["scale"]}, True),
        ("KNN", KNeighborsRegressor(), {
            "model__n_neighbors": [3, 5, 7, 9, 11, 15],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]}, True),
        ("Decision Tree", DecisionTreeRegressor(random_state=SEED), {
            "model__max_depth": [3, 5, 7, 10, 15, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4]}, False),
        ("Random Forest", RandomForestRegressor(random_state=SEED, n_jobs=-1), {
            "model__n_estimators": [100, 300],
            "model__max_depth": [10, 20, None],
            "model__max_features": [0.33, "sqrt", 1.0],
            "model__min_samples_leaf": [1, 2, 4]}, False),
        ("XGBoost", XGBRegressor(random_state=SEED, verbosity=0, n_jobs=-1), {
            "model__n_estimators": [100, 300],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [3, 5, 7],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0]}, False),
        ("GBM", GradientBoostingRegressor(random_state=SEED), {
            "model__n_estimators": [100, 300],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [3, 5],
            "model__subsample": [0.8, 1.0]}, False),
        ("LightGBM", LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=-1), {
            "model__num_leaves": [15, 31, 63],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__n_estimators": [100, 300],
            "model__min_child_samples": [5, 10, 20]}, False),
    ]


def make_pipe(est, needs_scaling):
    steps = []
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", est))
    return Pipeline(steps)


def evaluate(y_true, y_pred):
    return dict(
        rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
        mae=float(mean_absolute_error(y_true, y_pred)),
        r2=float(r2_score(y_true, y_pred)),
        smape=smape(y_true, y_pred),
    )


def run_setting(df, feats, tag, split="random"):
    X = df[feats].astype(float)
    y = df["kWhDelivered"].astype(float)

    audit = leakage_audit(df, feats)
    print("\n%s\n=== %s | %d features | split=%s ===" % ("=" * 78, tag, len(feats), split))
    print("leakage audit:", audit if audit else "clean (no feature correlates >0.999 with target)")

    if split == "random":
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    else:  # chronological
        cut = int(len(X) * 0.8)
        Xtr, Xte, ytr, yte = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    print("train=%d  test=%d" % (len(Xtr), len(Xte)))

    inner = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, best_params, fold_rmse, cost = {}, {}, {}, {}

    for name, est, grid, scale in build_models():
        pipe = make_pipe(est, scale)
        t0 = time.perf_counter()
        if grid:
            gs = GridSearchCV(pipe, grid, cv=inner, scoring="neg_root_mean_squared_error",
                              n_jobs=-1, refit=True)
            gs.fit(Xtr, ytr)
            best, bp = gs.best_estimator_, gs.best_params_
        else:
            pipe.fit(Xtr, ytr)
            best, bp = pipe, {}
        tune_s = time.perf_counter() - t0

        # clean timing + memory on a single refit of the chosen configuration
        fresh = make_pipe(type(est)(**est.get_params()), scale).set_params(
            **{k: v for k, v in bp.items()})
        tracemalloc.start()
        t0 = time.perf_counter()
        fresh.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        t0 = time.perf_counter()
        yp = fresh.predict(Xte)
        pred_s = time.perf_counter() - t0

        rows[name] = evaluate(yte, yp)
        best_params[name] = {k.replace("model__", ""): v for k, v in bp.items()}
        cost[name] = dict(tune_s=tune_s, fit_s=fit_s,
                          pred_ms_per_1k=1000 * pred_s / len(Xte) * 1000,
                          peak_mb=peak / 1e6)
        print("  %-18s RMSE=%7.3f  MAE=%6.3f  R2=%7.4f  SMAPE=%6.2f  fit=%6.2fs"
              % (name, rows[name]["rmse"], rows[name]["mae"], rows[name]["r2"],
                 rows[name]["smape"], fit_s))

    return dict(tag=tag, split=split, n_train=len(Xtr), n_test=len(Xte),
                features=feats, metrics=rows, best_params=best_params, cost=cost)


if __name__ == "__main__":
    df = load()
    out = {}
    out["A_random"] = run_setting(df, SET_A, "SET A - user-declared + calendar only", "random")
    out["B_random"] = run_setting(df, SET_B, "SET B - + causal behavioural history", "random")
    out["B_chrono"] = run_setting(df, SET_B, "SET B - chronological split (robustness)", "chrono")
    with open("results_main.json", "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("\nwrote results_main.json")
