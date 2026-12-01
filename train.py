"""Train and evaluate the fraud models on PaySim. Run: python train.py  (about 1 minute on an 8-core CPU).

Split is by time, not random: rows are in simulated-hour order, the first 70% train, the next 10% pick the
early-stopping point and the alert threshold, and the last 20% are only touched once for the final numbers.
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import features as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
MODEL = ROOT / "model"
SEED = 42


def load() -> pd.DataFrame:
    pq = DATA / "paysim.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    df = pd.read_csv(DATA / "paysim.csv", dtype={"type": "category", "isFraud": "int8", "isFlaggedFraud": "int8"})
    df.to_parquet(pq)
    return df


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i])


def report(name, y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "model": name, "threshold": round(thr, 6), "threshold_exact": float(thr),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    t0 = time.time()
    df = load()
    print(f"loaded {len(df):,} rows in {time.time()-t0:.0f}s, fraud rate {df.isFraud.mean():.5f}")
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    n = len(df)
    i_tr, i_va = int(n * 0.7), int(n * 0.8)
    X = F.build(df)
    y = df["isFraud"].to_numpy()
    parts = {"train": slice(0, i_tr), "val": slice(i_tr, i_va), "test": slice(i_va, n)}
    split_info = {k: {"rows": int(len(y[s])), "fraud": int(y[s].sum()),
                      "steps": [int(df.step.iloc[s].min()), int(df.step.iloc[s].max())]} for k, s in parts.items()}
    print(json.dumps(split_info))
    tr, va, te = parts["train"], parts["val"], parts["test"]
    results, curves = [], {}

    # 0) One-line rule: the sender moves out exactly their whole balance on a TRANSFER / CASH_OUT
    rule = ((df["amount"] == df["oldbalanceOrg"]) & df["type"].isin(["TRANSFER", "CASH_OUT"])).to_numpy().astype(float)
    r = report("Rule: sender sends exactly their whole balance", y[te], rule[te], 0.5)
    results.append(r)
    print(r)

    # 1) Logistic regression baseline (balanced class weights, log-scaled money columns)
    t = time.time()
    lr = make_pipeline(FunctionTransformer(signed_log), StandardScaler(),
                       LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0))
    lr.fit(X[F.PRE].iloc[tr], y[tr])
    p_va = lr.predict_proba(X[F.PRE].iloc[va])[:, 1]
    p_te = lr.predict_proba(X[F.PRE].iloc[te])[:, 1]
    r = report("Logistic regression (baseline)", y[te], p_te, best_f1_threshold(y[va], p_va))
    r["train_seconds"] = round(time.time() - t, 1)
    results.append(r); curves[r["model"]] = p_te
    print(r)

    # 2) LightGBM, full features and 3) without balance columns
    pos = y[tr].sum()
    spw = float((len(y[tr]) - pos) / pos)
    for name, cols in [("LightGBM", F.PRE), ("LightGBM, no balance columns", F.NO_BALANCE),
                       ("LightGBM + after-transaction balances (leaky)", F.FULL)]:
        t = time.time()
        params = dict(objective="binary", metric="average_precision", learning_rate=0.05, num_leaves=31, min_child_samples=100,
                      # max_delta_step caps each leaf's step. Without it, leaves that are almost pure fraud get huge
                      # values (tiny hessian), the first tree already outputs p=1.0 and early stopping quits after 1-2 trees.
                      max_delta_step=1.0, reg_lambda=1.0, min_sum_hessian_in_leaf=1.0,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.9, scale_pos_weight=spw ** 0.5,
                      n_estimators=1500, random_state=SEED, verbose=-1, n_jobs=8)
        m = lgb.LGBMClassifier(**params)
        m.fit(X[cols].iloc[tr], y[tr], eval_set=[(X[cols].iloc[va], y[va])],
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
        p_va = m.predict_proba(X[cols].iloc[va])[:, 1]
        p_te = m.predict_proba(X[cols].iloc[te])[:, 1]
        r = report(name, y[te], p_te, best_f1_threshold(y[va], p_va))
        r["trees"] = int(m.best_iteration_ or m.n_estimators)
        r["features"] = cols
        r["train_seconds"] = round(time.time() - t, 1)
        r["scale_pos_weight"] = round(spw ** 0.5, 2)
        results.append(r); curves[r["model"]] = p_te
        print(r)
        if name == "LightGBM":
            best, best_cols, best_thr = m, cols, r["threshold_exact"]  # unrounded: many scores tie exactly at it
            imp = dict(zip(cols, m.booster_.feature_importance("gain").tolist()))

    r_lr = results[1]; r_lr["features"] = F.PRE
    out = {"dataset": "PaySim (synthetic mobile-money log, 6,362,620 rows)", "split": split_info, "results": results,
           "lightgbm_gain_importance": {k: round(v, 1) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])},
           "total_seconds": round(time.time() - t0, 1)}
    (REPORTS / "metrics.json").write_text(json.dumps(out, indent=2))

    # PR curve
    plt.figure(figsize=(6, 4.5))
    for name, p in curves.items():
        pr, rc, _ = precision_recall_curve(y[te], p)
        plt.plot(rc, pr, label=f"{name} (PR-AUC {average_precision_score(y[te], p):.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Held-out test set (last 20% of rows by time)")
    plt.legend(fontsize=8, loc="lower left"); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(REPORTS / "pr_curve.png", dpi=150)

    # Export model + demo transactions
    best.booster_.save_model(str(MODEL / "lgbm.txt"))
    dump = best.booster_.dump_model()
    # Several scores tie exactly at the threshold, and the JavaScript scorer differs from LightGBM by ~1e-8, so the
    # exported cut-off sits 1e-6 below it. check_export.py confirms the test-set confusion matrix does not change.
    MODEL.joinpath("lgbm.json").write_text(json.dumps(slim_dump(dump, best_cols, best_thr - 1e-6)))
    export_samples(df.iloc[te], X[best_cols].iloc[te], y[te], best, best_thr, best_cols)
    print("done in", round(time.time() - t0), "s")


def slim_dump(d, cols, thr):
    """Compact tree format for the browser.
    split: [feature, threshold, default_left, left, right, rows_reaching_node]; leaf: [value, rows_reaching_leaf].
    The row counts let the browser compute TreeSHAP explanations, the same ones LightGBM's pred_contrib gives."""
    def node(n):
        if "leaf_value" in n:
            return [round(n["leaf_value"], 9), int(n["leaf_count"])]
        assert n["decision_type"] == "<=", n["decision_type"]
        return [n["split_feature"], n["threshold"], 1 if n["default_left"] else 0,
                node(n["left_child"]), node(n["right_child"]), int(n["internal_count"])]
    return {"features": cols, "threshold": thr, "trees": [{"root": node(t["tree_structure"])} for t in d["tree_info"]]}


def export_samples(raw, X, y, model, thr, cols):
    p = model.predict_proba(X)[:, 1]
    rng = np.random.default_rng(SEED)
    pred = p >= thr
    groups = {"caught fraud": np.where((y == 1) & pred)[0], "missed fraud": np.where((y == 1) & ~pred)[0],
              "false alarm": np.where((y == 0) & pred)[0], "normal": np.where((y == 0) & ~pred)[0]}
    take = {"caught fraud": 8, "missed fraud": 4, "false alarm": 4, "normal": 8}
    rows = []
    for g, idx in groups.items():
        if len(idx) == 0:
            continue
        for i in rng.choice(idx, size=min(take[g], len(idx)), replace=False):
            r = raw.iloc[i]
            contrib = model.booster_.predict(X.iloc[[i]], pred_contrib=True)  # TreeSHAP, last column = bias
            rows.append({
                "group": g, "label": int(y[i]), "score": round(float(p[i]), 6),
                "tx": {"step": int(r.step), "type": str(r.type), "amount": float(r.amount),
                       "oldbalanceOrg": float(r.oldbalanceOrg), "newbalanceOrig": float(r.newbalanceOrig),
                       "oldbalanceDest": float(r.oldbalanceDest), "newbalanceDest": float(r.newbalanceDest),
                       "nameDest": str(r.nameDest)[0] + "…"},
                "shap": {c: round(float(v), 4) for c, v in zip(cols, contrib[0][:-1])},
                "bias": round(float(contrib[0][-1]), 4),
            })
    # also a batch of random rows to check the browser re-implementation scores the same
    chk = rng.choice(len(X), size=2000, replace=False)
    check = {"X": np.round(X.iloc[chk].to_numpy(dtype=float), 6).tolist(),
             "p": [round(float(v), 8) for v in p[chk]]}
    (MODEL / "samples.json").write_text(json.dumps(rows))
    (MODEL / "parity_check.json").write_text(json.dumps(check))


if __name__ == "__main__":
    main()
