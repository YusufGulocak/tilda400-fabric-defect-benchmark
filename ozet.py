"""Tüm sonuçları tek kısa tabloda özetler (results.json'ları tek tek açmaya gerek kalmaz).

    python ozet.py              # final tablo + sızıntı deneyi
    python ozet.py --cm vit     # bir modelin seed'lerinin confusion matrix'i
    python ozet.py --csv        # tabloları ozet_final.csv / ozet_sinif.csv olarak da yazar

Taranan klasörler: runs_final (lokal), runs_final_colab (Drive'dan indirilen), runs_leak.
runs/ ve runs_seed1/ ön denemedir, bilerek taranmaz.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ORDER = ["cnn_scratch", "cnn_transfer", "vit", "hybrid", "vim"]
SHORT = {"good": "saglam", "hole": "delik", "objects": "cisim", "oil spot": "yag", "thread error": "iplik"}


def collect() -> pd.DataFrame:
    rows = []
    for root, proto in (("runs_final", "final"), ("runs_final_colab", "final"), ("runs_leak", "leak")):
        for p in (HERE / root).rglob("results.json"):
            r = json.loads(p.read_text(encoding="utf-8"))
            if proto == "leak":  # runs_leak/<bolme>/seed<N>/<model>/results.json
                proto_name = f"sizinti_{p.parents[2].name}"
            else:
                proto_name = "final"
            t, inf = r["test"], r["inference"]
            rows.append({
                "protokol": proto_name, "model": r["model"], "seed": r["hparams"]["seed"],
                "epochs": r["hparams"]["epochs"], "patience": r["hparams"]["patience"],
                "best_ep": r["best_epoch"], "val_f1": r["val_macro_f1"],
                "f1": t["macro_f1"], "acc": t["accuracy"], "prec": t["macro_precision"], "rec": t["macro_recall"],
                **{f"f1_{SHORT[c]}": v["f1"] for c, v in t["per_class"].items()},
                "ms_b1": inf["bs1"]["ms_per_image"], "fps_b32": inf["bs32"]["fps"], "gpu": inf["device"],
                "params_m": r["params_m"], "cm": t["confusion_matrix"], "path": str(p.relative_to(HERE)),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("Hiç results.json bulunamadı")
    dup = df.duplicated(["protokol", "model", "seed"], keep=False)
    if dup.any():
        print("UYARI: aynı protokol/model/seed birden fazla yerde:", df.loc[dup, "path"].tolist())
    return df


def ms(s: pd.Series, d: int = 3) -> str:
    return f"{s.mean():.{d}f} ± {s.std():.{d}f}" if len(s) > 1 else f"{s.iloc[0]:.{d}f}"


def summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out, cls = [], []
    for (proto, model), g in df.groupby(["protokol", "model"], sort=False):
        g = g.sort_values("seed")
        gpus = g["gpu"].unique()
        out.append({
            "protokol": proto, "model": model, "seed": ",".join(map(str, g["seed"])),
            "Macro-F1": ms(g["f1"]), "Acc": ms(g["acc"]), "Prec": ms(g["prec"]), "Rec": ms(g["rec"]),
            "val_F1": ms(g["val_f1"]), "best_ep": ",".join(map(str, g["best_ep"])),
            "ms_b1": f"{g['ms_b1'].median():.2f}", "FPS_b32": f"{g['fps_b32'].median():.0f}",
            "GPU": gpus[0].replace("NVIDIA GeForce ", "") if len(gpus) == 1 else "KARISIK",
            "M_param": f"{g['params_m'].iloc[0]:.1f}",
        })
        cls.append({"protokol": proto, "model": model,
                    **{k[3:]: round(g[k].mean(), 3) for k in g.columns if k.startswith("f1_")}})
    key = lambda s: s.map(lambda m: ORDER.index(m) if m in ORDER else 99)
    out = pd.DataFrame(out).sort_values(["protokol", "model"], key=lambda s: key(s) if s.name == "model" else s)
    cls = pd.DataFrame(cls).sort_values(["protokol", "model"], key=lambda s: key(s) if s.name == "model" else s)
    return out, cls


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cm", help="confusion matrix gösterilecek model (final protokol)")
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 30)

    df = collect()
    bad = df[(df["protokol"] == "final") & ((df["epochs"] != 40) | (df["patience"] != 40))]
    if len(bad):  # seed1/cnn_transfer patience 8 ile koştu ama 40 epoch'u tamamladı: geçerli
        print("Not: patience != 40 olan final koşular (40 epoch tamamlandıysa geçerli):",
              ", ".join(f"{r.model}/seed{r.seed}" for r in bad.itertuples()))
    out, cls = summary(df)
    print("\n== Test sonuçları (ortalama ± std, seed'ler arası) ==")
    print(out.to_string(index=False))
    print("\n== Sınıf bazında ortalama F1 ==")
    print(cls.to_string(index=False))
    if (out["GPU"] == "KARISIK").any() or out["GPU"].nunique() > 1:
        print("\nUYARI: hız sütunları farklı GPU'lardan; kıyas yalnızca aynı T4 ölçümüyle yapılmalı.")

    if a.cm:
        for r in df[(df["protokol"] == "final") & (df["model"] == a.cm)].sort_values("seed").itertuples():
            print(f"\n{a.cm} seed {r.seed} (satır gerçek, sütun tahmin):")
            print(pd.DataFrame(r.cm, index=list(SHORT.values()), columns=list(SHORT.values())).to_string())
    if a.csv:
        out.to_csv(HERE / "ozet_final.csv", index=False)
        cls.to_csv(HERE / "ozet_sinif.csv", index=False)
        print("\nYazıldı: ozet_final.csv, ozet_sinif.csv")


if __name__ == "__main__":
    main()
