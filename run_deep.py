"""CNN and LSTM baselines on exactly the same feature matrix as the classical models.

Both networks receive the identical SET_B design matrix used by every other model,
so the comparison is like-for-like. The CNN reads it as a (d, 1) signal, the LSTM
as a sequence of d single-feature steps. This is deliberate: it isolates the effect
of the architectural inductive bias, which is the point under discussion.
"""
import os, json, time, tracemalloc, warnings, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from common import load, smape, SET_B, SEED

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding='utf-8')

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, LSTM, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

tf.get_logger().setLevel("ERROR")


def set_seed(s=SEED):
    np.random.seed(s)
    tf.random.set_seed(s)


def make_cnn(d, filters=64, kernel=3, dense=50, lr=1e-3):
    m = Sequential([
        Input(shape=(d, 1)),
        Conv1D(filters=filters, kernel_size=kernel, activation="relu"),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(dense, activation="relu"),
        Dense(1),
    ])
    m.compile(optimizer=Adam(learning_rate=lr), loss="mse")
    return m


def make_lstm(d, units=64, dropout=0.2, lr=1e-3):
    m = Sequential([
        Input(shape=(d, 1)),
        LSTM(units, activation="tanh"),
        Dropout(dropout),
        Dense(1, activation="linear"),
    ])
    m.compile(optimizer=Adam(learning_rate=lr), loss="mse")
    return m


def fit_eval(builder, Xtr, ytr, Xte, yte, epochs, batch, tag):
    set_seed()
    d = Xtr.shape[1]
    Xtr3 = Xtr.reshape(-1, d, 1)
    Xte3 = Xte.reshape(-1, d, 1)
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

    tracemalloc.start()
    t0 = time.perf_counter()
    m = builder(d)
    m.fit(Xtr3, ytr, epochs=epochs, batch_size=batch, validation_split=0.2,
          callbacks=[es], verbose=0)
    fit_s = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    t0 = time.perf_counter()
    pred = m.predict(Xte3, verbose=0).ravel()
    pred_s = time.perf_counter() - t0

    res = dict(rmse=float(np.sqrt(mean_squared_error(yte, pred))),
               mae=float(mean_absolute_error(yte, pred)),
               r2=float(r2_score(yte, pred)),
               smape=smape(yte, pred),
               fit_s=fit_s, pred_ms_per_1k=1000 * pred_s / len(yte) * 1000,
               peak_mb=peak / 1e6, params=int(m.count_params()),
               epochs_run=len(m.history.history["loss"]))
    print("  %-8s RMSE=%7.3f  MAE=%6.3f  R2=%7.4f  SMAPE=%6.2f  params=%d  epochs=%d  fit=%.1fs"
          % (tag, res["rmse"], res["mae"], res["r2"], res["smape"],
             res["params"], res["epochs_run"], fit_s))
    return res, m


if __name__ == "__main__":
    df = load(verbose=False)
    X = df[SET_B].astype(float).values
    y = df["kWhDelivered"].astype(float).values

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    print("=== DEEP MODELS on SET B (%d features), 80/20 random split ===" % X.shape[1])
    out = {}
    out["CNN (Deep Learning)"], _ = fit_eval(make_cnn, Xtr_s, ytr, Xte_s, yte, 50, 32, "CNN")
    out["LSTM"], _ = fit_eval(make_lstm, Xtr_s, ytr, Xte_s, yte, 50, 16, "LSTM")

    # ---- 5x2 CV for the significance analysis ----
    print("\n=== 5x2 CV for deep models ===")
    folds = {"CNN (Deep Learning)": [], "LSTM": []}
    for rep in range(5):
        kf = KFold(n_splits=2, shuffle=True, random_state=SEED + rep)
        for tr, te in kf.split(X):
            s = StandardScaler().fit(X[tr])
            a, b = s.transform(X[tr]), s.transform(X[te])
            for tag, builder, ep, bs in [("CNN (Deep Learning)", make_cnn, 50, 32),
                                         ("LSTM", make_lstm, 50, 16)]:
                set_seed()
                d = a.shape[1]
                m = builder(d)
                m.fit(a.reshape(-1, d, 1), y[tr], epochs=ep, batch_size=bs,
                      validation_split=0.2, verbose=0,
                      callbacks=[EarlyStopping(monitor="val_loss", patience=10,
                                               restore_best_weights=True)])
                p = m.predict(b.reshape(-1, d, 1), verbose=0).ravel()
                folds[tag].append(float(np.sqrt(mean_squared_error(y[te], p))))
        print("  repetition %d done" % (rep + 1))

    for k, v in folds.items():
        print("  %-20s 5x2 RMSE = %.3f +- %.3f" % (k, np.mean(v), np.std(v, ddof=1)))
        out[k]["cv_rmse_mean"] = float(np.mean(v))
        out[k]["cv_rmse_std"] = float(np.std(v, ddof=1))
        out[k]["cv_folds"] = v

    json.dump(out, open("results_deep.json", "w"), indent=1)
    print("\nwrote results_deep.json")
