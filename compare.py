"""Tüm modellerin results.json dosyalarını tek tabloda toplar -> comparison.json + comparison.csv

    python compare.py runs [kaggle_ciktilari ...]
"""
import json
import sys
from pathlib import Path

import pandas as pd

roots = [Path(p) for p in sys.argv[1:]] or [Path(__file__).resolve().parent / "runs"]
results = [json.loads(f.read_text(encoding="utf-8")) for r in roots for f in sorted(r.rglob("results.json"))]
if not results:
    sys.exit(f"results.json bulunamadı: {roots}")

supports = {json.dumps({c: v["support"] for c, v in r["test"]["per_class"].items()}) for r in results}
assert len(supports) == 1, "Modeller farklı test setlerinde değerlendirilmiş; kıyaslanamaz"

table = pd.DataFrame([{
    "Model": r["title"], "Mimari": r["arch"], "Param (M)": round(r["params_m"], 2),
    "Accuracy": r["test"]["accuracy"], "Macro-F1": r["test"]["macro_f1"],
    "Precision": r["test"]["macro_precision"], "Recall": r["test"]["macro_recall"],
    "ms/görüntü": r["inference"]["bs1"]["ms_per_image"], "FPS (b32)": r["inference"]["bs32"]["fps"],
    "Cihaz": r["inference"]["device"],
} for r in results]).sort_values("Macro-F1", ascending=False).round(4)
if table["Cihaz"].nunique() > 1:
    print("UYARI: hız ölçümleri farklı cihazlarda yapılmış; kıyas için hepsini aynı GPU'da --eval-only çalıştırın.\n")
print(table.to_string(index=False))
table.to_csv(roots[0] / "comparison.csv", index=False, encoding="utf-8-sig")
(roots[0] / "comparison.json").write_text(
    json.dumps({"table": table.to_dict("records"), "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
