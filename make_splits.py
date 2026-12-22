"""TILDA-400 klasör yapısını kontrol eder ve sızıntısız tilda_splits.csv üretir.

    python make_splits.py [--data-root "archive (2)"]

Gruplama iki adımlıdır:
  1. Dosya adındaki görüntü ID'si (NNN_patchC-R.png -> NNN). Aynı ID hem 'good' hem kusur
     klasöründe geçer; bu yüzden grup anahtarı etiketi İÇERMEZ.
  2. tilda_recapture_pairs.csv (find_recaptures.py üretir): aynı kumaş parçasının farklı ID
     altındaki yeniden çekimleri aynı grupta birleştirilir.
"""
from __future__ import annotations

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from tilda_data import CLASS_TO_IDX, CLASSES, HERE, SPLITS, assert_no_leakage, find_data_root

NAME_RE = re.compile(r"^(\d{3})_patch([0-7])-([0-7])\.png$")
N_FOLDS, N_HOLDOUT = 20, 3  # 3 fold test, 3 fold val, 14 fold train -> ~%70 / %15 / %15
N_SHUFFLES = 50


def scan(root: Path) -> pd.DataFrame:
    extra = sorted(p.name for p in root.iterdir() if p.name not in CLASSES)
    if extra:
        print(f"UYARI: yok sayılan öğeler: {extra}")
    rows, bad = [], []
    for label in CLASSES:
        for p in sorted((root / label).iterdir()):
            m = NAME_RE.match(p.name)
            if not m:
                bad.append(f"{label}/{p.name}")
                continue
            img, col, row = map(int, m.groups())  # addaki sıra sütun-satır (dikiş testiyle doğrulandı)
            rows.append((f"{label}/{p.name}", label, CLASS_TO_IDX[label], img, row, col))
    assert not bad, f"Ad kalıbına uymayan {len(bad)} dosya: {bad[:5]}"
    df = pd.DataFrame(rows, columns=["filepath", "label", "label_idx", "image_id", "row", "col"])
    assert not df.duplicated(["image_id", "row", "col"]).any(), "Aynı patch iki sınıfta birden var"
    assert (df.groupby("image_id").size() == 64).all(), "64 patch'i tam olmayan görüntü var"
    return df


def merge_groups(image_ids, pairs) -> dict[int, int]:
    """Union-find: bağlı ID'ler, kümedeki en küçük ID'yi grup kimliği olarak alır."""
    parent = {int(i): int(i) for i in image_ids}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in parent}


def choose_splits(df: pd.DataFrame, seed: int) -> np.ndarray:
    """Büyük gruplar bölünemediği için fold'lar eşit çıkmaz. Farklı karıştırmalarla üretilen
    StratifiedGroupKFold fold'ları arasından, her sınıfın ve her kumaşın test/val payı hedefe en
    yakın olan seçilir. Yalnızca etiket ve kumaş sayıları kullanılır, model sonucu kullanılmaz."""
    fabric = (df["image_id"] >= 200).astype(int)         # 0-199 koyu, 200-399 açık kumaş ağırlıklı
    strata = df["label_idx"] + len(CLASSES) * fabric
    target, best = N_HOLDOUT / N_FOLDS, (np.inf,)
    for s in range(seed, seed + N_SHUFFLES):
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=s)
        fold = np.empty(len(df), int)
        for k, (_, te) in enumerate(sgkf.split(df, strata, df["group_id"])):
            fold[te] = k
        share = np.hstack([pd.crosstab(fold, c).to_numpy() / np.bincount(c) for c in (df["label_idx"], fabric)])
        sets = sorted(((c, np.abs(share[list(c)].sum(0) - target).max())
                       for c in combinations(range(N_FOLDS), N_HOLDOUT)), key=lambda x: x[1])[:200]
        for (t, dt), (v, dv) in combinations(sets, 2):
            if max(dt, dv) < best[0] and not set(t) & set(v):
                best = (max(dt, dv), fold, t, v)
    dev, fold, test, val = best
    print(f"Hedef pay %{100 * target:.1f}; en büyük sapma {100 * dev:.1f} puan")
    return np.where(np.isin(fold, test), "test", np.where(np.isin(fold, val), "val", "train"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--pairs", default=HERE / "tilda_recapture_pairs.csv")
    ap.add_argument("--out", default=HERE / "tilda_splits.csv")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    root = find_data_root(a.data_root)
    df = scan(root)
    print(f"DATA_ROOT: {root}\n{len(df)} patch, {df.image_id.nunique()} görüntü")

    pairs = pd.read_csv(a.pairs)[["id_a", "id_b"]].to_numpy()
    df["group_id"] = df["image_id"].map(merge_groups(df["image_id"].unique(), pairs))
    print(f"{len(pairs)} yeniden çekim çifti birleştirildi -> {df.group_id.nunique()} bağımsız grup")

    df["split"] = choose_splits(df, a.seed)

    assert_no_leakage(df)
    split_of = df.drop_duplicates("image_id").set_index("image_id")["split"]
    assert all(split_of[x] == split_of[y] for x, y in pairs), "Yeniden çekim çifti bölünmüş"
    print("Sızıntı kontrolü: split'ler arasında 0 ortak grup, 0 ortak görüntü")

    df.sort_values(["image_id", "row", "col"]).to_csv(a.out, index=False, lineterminator="\n")
    table = pd.crosstab(df["label"], df["split"])[list(SPLITS)]
    print("\nPatch sayısı:\n", table, "\n\nSınıf içi pay (%):\n",
          (100 * table.div(table.sum(axis=1), axis=0)).round(1))
    print("\nAçık kumaş (ID>=200) payı:",
          (df["image_id"] >= 200).groupby(df["split"]).mean().round(2).to_dict())
    print("Görüntü (grup) sayısı:",
          {s: (d.image_id.nunique(), d.group_id.nunique()) for s, d in df.groupby("split")})
    print("Yazıldı:", a.out)


if __name__ == "__main__":
    main()
