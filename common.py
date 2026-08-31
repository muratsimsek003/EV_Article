"""Shared data preparation for the clean (leakage-free) EV experiments."""
import numpy as np
import pandas as pd

RAW = "EV_Article/df_merged.csv"
SEED = 42

# Identifier / constant / post-session fields removed from the MODEL INPUT.
# userID_x and stationID are kept in the frame (not as model inputs) because the
# causal history features are grouped by them.
DROP_COLS = ['doneChargingTime', "_id", "clusterID", "sessionID", "siteID", "spaceID",
             "timezone", "modifiedAt", "requestedDeparture", "paymentRequired", "userID_y"]

SET_A = ["WhPerMile", "kWhRequested", "minutesAvailable",
         "Hour", "Month", "Year", "DayOfWeek"]

HIST = ["user_prev_mean", "user_prev_last", "user_prev_std", "user_prev_count",
        "stn_prev_mean", "hour_prev_mean"]

SET_B = SET_A + HIST


def smape(y_true, y_pred):
    """Symmetric MAPE as an ERROR in percent (Eq. 18 of the manuscript).

    The original notebook returned 100 minus this value, i.e. an accuracy.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    den = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    den = np.where(den == 0, np.nan, den)
    return float(100.0 * np.nanmean(np.abs(y_true - y_pred) / den))


def load(verbose=True):
    df = pd.read_csv(RAW)
    n_raw = len(df)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df = df.dropna(subset=["WhPerMile", "kWhRequested", "milesRequested",
                           "minutesAvailable", "kWhDelivered"])
    n_clean = len(df)

    df["connectionTime"] = pd.to_datetime(df["connectionTime"], format='mixed', utc=True)
    df["disconnectTime"] = pd.to_datetime(df["disconnectTime"], format='mixed', utc=True)
    # chronological order is required for the causal history features
    df = df.sort_values("connectionTime").reset_index(drop=True)

    df["Hour"] = df["connectionTime"].dt.hour
    df["Month"] = df["connectionTime"].dt.month
    df["Year"] = df["connectionTime"].dt.year
    df["DayOfWeek"] = df["connectionTime"].dt.dayofweek

    # ---- causal behavioural history: strictly prior sessions only ----
    y = df["kWhDelivered"]
    gu = df.groupby("userID_x")["kWhDelivered"]
    df["user_prev_mean"] = gu.transform(lambda s: s.shift(1).expanding().mean())
    df["user_prev_last"] = gu.transform(lambda s: s.shift(1))
    df["user_prev_std"] = gu.transform(lambda s: s.shift(1).expanding().std())
    df["user_prev_count"] = gu.transform(lambda s: s.shift(1).expanding().count())
    df["stn_prev_mean"] = df.groupby("stationID")["kWhDelivered"].transform(
        lambda s: s.shift(1).expanding().mean())
    df["hour_prev_mean"] = df.groupby("Hour")["kWhDelivered"].transform(
        lambda s: s.shift(1).expanding().mean())

    # Cold start: fall back to the expanding global mean over STRICTLY PRIOR
    # sessions. Using the overall mean would leak future information backwards.
    global_prev = y.shift(1).expanding().mean()
    for c in ["user_prev_mean", "user_prev_last", "stn_prev_mean", "hour_prev_mean"]:
        df[c] = df[c].fillna(global_prev)
    df["user_prev_std"] = df["user_prev_std"].fillna(0.0)
    df["user_prev_count"] = df["user_prev_count"].fillna(0.0)
    # the very first session in the whole log has no prior of any kind
    df[SET_B] = df[SET_B].fillna(0.0)

    if verbose:
        print("raw sessions            : %d" % n_raw)
        print("after listwise deletion : %d  (%d removed, %.2f%%)"
              % (n_clean, n_raw - n_clean, 100 * (n_raw - n_clean) / n_raw))
        print("date range              : %s -> %s"
              % (df["connectionTime"].min().date(), df["connectionTime"].max().date()))
        print("unique users            : %d" % df["userID_x"].nunique())
        print("unique stations         : %d" % df["stationID"].nunique())
        assert df[SET_B].isna().sum().sum() == 0, "NaNs remain in the feature matrix"
    return df


def leakage_audit(df, feature_cols):
    """Assert that no feature is a deterministic function of the target."""
    y = df["kWhDelivered"].values
    bad = []
    for c in feature_cols:
        x = df[c].values.astype(float)
        if np.corrcoef(x, y)[0, 1] > 0.999:
            bad.append((c, "corr>0.999"))
    return bad
