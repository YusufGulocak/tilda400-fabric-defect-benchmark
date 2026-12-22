"""Sızıntı deneyi için iki KARŞILAŞTIRMA bölmesi üretir (asıl deneylerde kullanılmaz).

    python make_leak_splits.py      ->  leak_splits/random.csv, leak_splits/id.csv

  random : patch düzeyinde rastgele bölme (etiket x kumaş tabakalı). Aynı görüntünün komşu
           patch'leri train ve test'e dağılır; literatürde sık görülen yöntem.
  id     : yalnızca görüntü ID'sine göre gruplu bölme. Aynı ID'nin patch'leri ayrı tutulur, ama
           aynı kumaşın yeniden çekimleri (farklı ID) ayrı bölmelere düşebilir.
  (asıl) : tilda_splits.csv - ID + yeniden çekim grupları (111 bağımsız grup).

Oranlar asıl bölmeyle aynıdır (%70 / %15 / %15). tilda_data.load_splits() sızıntıyı 'group_id' ve
'image_id' sütunlarıyla denetler; bu dosyalarda o sütunlar bölmenin KENDİ grup birimini taşır
(random: patch, id: görüntü), böylece eğitim kodu değişmeden çalışır. Gerçek kimlikler
'true_image_id' ve 'true_group_id' sütunlarında durur ve sızıntı ölçümü onlarla yapılır.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from make_splits import N_FOLDS, N_HOLDOUT, choose_splits
from tilda_data import HERE, SPLITS, load_splits


def random_split(df: pd.DataFrame, seed: int) -> np.ndarray:
    strata = df["label_idx"].astype(str) + "_" + (df["true_image_id"] >= 200).astype(str)
    frac = N_HOLDOUT / N_FOLDS
    idx = np.arange(len(df))
    rest, test = train_test_split(idx, test_size=frac, stratify=strata, random_state=seed)
    train, val = train_test_split(rest, test_size=frac / (1 - frac), stratify=strata.iloc[rest],
                                  random_state=seed)
    out = np.empty(len(df), object)
    out[train], out[val], out[test] = "train", "val", "test"
    return out


def leak_report(name: str, df: pd.DataFrame) -> None:
    """Test patch'lerinden kaçının görüntüsü / kumaş grubu train'de de var."""
    tr = df[df["split"] == "train"]
    te = df[df["split"] == "test"]
    img = te["true_image_id"].isin(tr["true_image_id"]).mean()
    grp = te["true_group_id"].isin(tr["true_group_id"]).mean()
    counts = pd.crosstab(df["label"], df["split"])[list(SPLITS)]
    print(f"\n== {name}: test patch'lerinin %{100 * img:.1f}'inin görüntüsü, "
          f"%{100 * grp:.1f}'inin kumaş grubu train'de de var\n{counts}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE / "leak_splits")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    base = load_splits().rename(columns={"image_id": "true_image_id", "group_id": "true_group_id"})
    base = base.drop(columns="split")
    leak_report("asıl bölme (karşılaştırma için)",
                load_splits().rename(columns={"image_id": "true_image_id", "group_id": "true_group_id"}))

    # 1) rastgele patch bölmesi: her patch kendi grubudur
    r = base.copy()
    r["image_id"] = r["group_id"] = np.arange(len(r))
    r["split"] = random_split(r, a.seed)

    # 2) yalnızca ID'ye göre gruplu bölme (asıl bölmeyle aynı seçim yöntemi, yeniden çekimler hariç)
    i = base.copy()
    i["image_id"] = i["group_id"] = i["true_image_id"]
    i["split"] = choose_splits(i, a.seed)

    for name, df in (("random", r), ("id", i)):
        path = out / f"{name}.csv"
        df.to_csv(path, index=False, lineterminator="\n")
        load_splits(path)  # eğitim kodunun kabul ettiğini doğrula
        leak_report(name, df)
        print("Yazıldı:", path)


if __name__ == "__main__":
    main()
