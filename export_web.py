"""Copy the trained model, metrics and demo transactions into web/data so the static site can use them.
Run after train.py:  python export_web.py
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "web" / "data"
OUT.mkdir(parents=True, exist_ok=True)

shutil.copy(ROOT / "model" / "lgbm.json", OUT / "model.json")
shutil.copy(ROOT / "model" / "samples.json", OUT / "samples.json")
shutil.copy(ROOT / "reports" / "pr_curve.png", ROOT / "web" / "pr_curve.png")
m = json.loads((ROOT / "reports" / "metrics.json").read_text())
(OUT / "metrics.json").write_text(json.dumps(m))
print("wrote", *sorted(p.name for p in OUT.iterdir()))
