"""Replicate the notebook pipeline exactly, then test the leakage hypothesis."""
import numpy as np, pandas as pd, sys
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv("EV_Article/df_merged.csv")
print("raw shape:", df.shape)

# --- notebook cell 12 ---
df.drop(['doneChargingTime', "_id", "clusterID", "sessionID", "siteID", "spaceID",
         "stationID", "timezone", "userID_x", "modifiedAt", "requestedDeparture",
         "paymentRequired", "userID_y"], axis=1, inplace=True)
print("after drop:", df.shape, list(df.columns))

# --- notebook cell 16 ---
df.dropna(inplace=True)
print("after dropna:", df.shape)

# --- notebook cell 30: feature engineering ---
df["connectionTime"] = pd.to_datetime(df["connectionTime"], format='mixed')
df["disconnectTime"] = pd.to_datetime(df["disconnectTime"], format='mixed')
df["Hour"] = df["connectionTime"].dt.hour
df["Month"] = df["connectionTime"].dt.month
df["Year"] = df["connectionTime"].dt.year
df["ChargingDuration"] = (df["disconnectTime"] - df["connectionTime"]).dt.total_seconds() / 3600
df["ChargingRate(kW)"] = df["kWhDelivered"] / df["ChargingDuration"]
df["Duration_Hour"] = df["ChargingDuration"] * df["Hour"]
df["Duration_Rate"] = df["ChargingDuration"] * df["ChargingRate(kW)"]
df["Hour_Rate"] = df["Hour"] * df["ChargingRate(kW)"]

# --- cell 35 & 37 ---
df.drop("Duration_Rate", axis=1, inplace=True)
df.drop(["connectionTime", "disconnectTime", "milesRequested"], axis=1, inplace=True)

print()
print("=== FINAL FEATURE SET FED TO THE ML MODELS ===")
X = df.drop("kWhDelivered", axis=1)
y = df["kWhDelivered"]
print("n features =", X.shape[1], "| n samples =", X.shape[0])
for c in X.columns:
    print("   -", c)

print()
print("=== LEAKAGE TEST 1: can the target be reconstructed exactly? ===")
recon = df["ChargingRate(kW)"] * df["ChargingDuration"]
err = (recon - y).abs()
print("max |ChargingRate(kW) * ChargingDuration  -  kWhDelivered| = %.3e" % err.max())
print("share of rows reproduced to within 1e-9 kWh: %.2f%%" % (100 * (err < 1e-9).mean()))
print("corr(ChargingRate(kW), kWhDelivered) = %.4f" % df["ChargingRate(kW)"].corr(y))

print()
print("=== LEAKAGE TEST 2: Random Forest with vs. without target-derived features ===")
leaky = ["ChargingRate(kW)", "Hour_Rate"]


def run(cols, name):
    Xs = X[cols]
    Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.33, random_state=42)
    m = RandomForestRegressor(random_state=42)
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    rmse = np.sqrt(mean_squared_error(yte, p))
    print("%-46s RMSE=%7.3f  MAE=%6.3f  R2=%7.4f" % (
        name, rmse, mean_absolute_error(yte, p), r2_score(yte, p)))
    return m, Xs.columns


m_all, cols_all = run(list(X.columns), "ALL 10 features (as in the notebook)")
run([c for c in X.columns if c not in leaky], "without ChargingRate(kW) & Hour_Rate")
run([c for c in X.columns if c not in leaky + ["ChargingDuration", "Duration_Hour"]],
    "only ex-ante features (known at plug-in)")
run(["WhPerMile", "kWhRequested", "minutesAvailable"], "the 3 clean user-declared features")

print()
print("=== FEATURE IMPORTANCE OF THE NOTEBOOK'S OWN MODEL ===")
imp = pd.Series(m_all.feature_importances_, index=cols_all).sort_values(ascending=False)
for k, v in imp.items():
    print("   %-22s %.4f" % (k, v))

print()
print("=== SMAPE CONVENTION CHECK ===")


def smape_paper(y_true, y_pred, epsilon=1e-6):
    y_pred = np.asarray(y_pred).ravel()
    den = (np.abs(y_true) + np.abs(y_pred)) / 2.0 + epsilon
    return 100 - (100 * np.mean(np.abs(y_true - y_pred) / den))


Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.33, random_state=42)
m = RandomForestRegressor(random_state=42).fit(Xtr, ytr)
p = m.predict(Xte)
v = smape_paper(yte.values, p)
print("notebook smape() returns          : %.2f" % v)
print("true SMAPE (= 100 - that value)   : %.2f" % (100 - v))
print("value printed in Table 5 for RF   : 3.96")
