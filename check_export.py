"""Re-score the whole test set with the exported model file and cut-off, and compare with reports/metrics.json.
Run: python check_export.py
"""
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

import features as F

ROOT = Path(__file__).parent
df = pd.read_parquet(ROOT / "data" / "paysim.parquet").sort_values("step", kind="stable").reset_index(drop=True)
te = df.iloc[int(len(df) * 0.8):]
exp = json.loads((ROOT / "model" / "lgbm.json").read_text())
p = lgb.Booster(model_file=str(ROOT / "model" / "lgbm.txt")).predict(F.build(te)[exp["features"]])
y = te["isFraud"].to_numpy()
pred = p >= exp["threshold"]
got = {"tn": int(((y == 0) & ~pred).sum()), "fp": int(((y == 0) & pred).sum()),
       "fn": int(((y == 1) & ~pred).sum()), "tp": int(((y == 1) & pred).sum())}
want = next(r for r in json.loads((ROOT / "reports" / "metrics.json").read_text())["results"] if r["model"] == "LightGBM")["confusion"]
gap = sorted(set(p[(p >= exp["threshold"]) & (p < exp["threshold"] + 2e-6)].round(9)))
print("exported model on test set:", got)
print("metrics.json:               ", want)
print("distinct scores just above the cut-off (tied at the original threshold):", gap)
assert got == want, "export does not reproduce the reported numbers"
print("OK")
