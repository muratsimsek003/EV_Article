import numpy as np, pandas as pd, sys
sys.stdout.reconfigure(encoding='utf-8')
pd.set_option('display.width', 200)

df = pd.read_csv("EV_Article/df_merged.csv")
df.drop(['doneChargingTime', "_id", "clusterID", "sessionID", "siteID", "spaceID",
         "stationID", "timezone", "userID_x", "modifiedAt", "requestedDeparture",
         "paymentRequired", "userID_y"], axis=1, inplace=True)
df.dropna(inplace=True)
df["connectionTime"] = pd.to_datetime(df["connectionTime"], format='mixed')
df["disconnectTime"] = pd.to_datetime(df["disconnectTime"], format='mixed')

print("=== TARGET DISTRIBUTION: kWhDelivered ===")
print(df["kWhDelivered"].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).to_string())
print("skew = %.3f  |  variance = %.2f  |  std = %.3f" % (
    df["kWhDelivered"].skew(), df["kWhDelivered"].var(), df["kWhDelivered"].std()))

print()
print("=== EX-ANTE FEATURE DISTRIBUTIONS ===")
for c in ["WhPerMile", "kWhRequested", "milesRequested", "minutesAvailable"]:
    s = df[c]
    top = s.value_counts(normalize=True).head(3)
    print("%-18s nunique=%5d  std=%9.2f   top values: %s" % (
        c, s.nunique(), s.std(),
        ", ".join("%.4g (%.1f%%)" % (v, p * 100) for v, p in top.items())))

print()
print("=== CORRELATION WITH TARGET (ex-ante features only) ===")
df["Hour"] = df["connectionTime"].dt.hour
df["Month"] = df["connectionTime"].dt.month
df["Year"] = df["connectionTime"].dt.year
df["DayOfWeek"] = df["connectionTime"].dt.dayofweek
exante = ["WhPerMile", "kWhRequested", "milesRequested", "minutesAvailable",
          "Hour", "Month", "Year", "DayOfWeek"]
cor = df[exante + ["kWhDelivered"]].corr()["kWhDelivered"].drop("kWhDelivered")
print(cor.sort_values(key=abs, ascending=False).to_string())

print()
print("=== IDENTITY CHECK: is milesRequested redundant? ===")
implied = df["milesRequested"] * df["WhPerMile"] / 1000.0
print("max |milesRequested*WhPerMile/1000 - kWhRequested| = %.4f" % (implied - df["kWhRequested"]).abs().max())
print("share matching within 0.01 kWh: %.1f%%" % (100 * ((implied - df["kWhRequested"]).abs() < 0.01).mean()))

print()
print("=== HOW OFTEN DO DRIVERS GET WHAT THEY ASKED FOR? ===")
ratio = df["kWhDelivered"] / df["kWhRequested"].replace(0, np.nan)
print(ratio.describe(percentiles=[.05, .25, .5, .75, .95]).to_string())

print()
print("=== SESSION DURATION (ex-post) ===")
dur = (df["disconnectTime"] - df["connectionTime"]).dt.total_seconds() / 3600
print(dur.describe(percentiles=[.05, .5, .95]).to_string())
print("corr(duration, kWhDelivered) = %.4f" % dur.corr(df["kWhDelivered"]))

print()
print("=== DATE RANGE (for the data availability statement) ===")
print("from", df["connectionTime"].min(), "to", df["connectionTime"].max())
print("n =", len(df))
