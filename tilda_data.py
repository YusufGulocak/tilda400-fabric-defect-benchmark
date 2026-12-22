"""TILDA-400 ortak veri katmanı: 5 modelin tamamı bu dosyayı kullanır (Windows + Kaggle).

    from tilda_data import get_dataloaders, build_criterion
    loaders, info = get_dataloaders(batch_size=32)          # DATA_ROOT otomatik bulunur
    criterion = build_criterion("weighted_ce", info["train_counts"]).to(device)

Kaggle'da bu dosyayı ve tilda_splits.csv'yi bir Dataset olarak ekleyip
splits_csv=... ile CSV'nin yolunu verin.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

# Sıra sabittir: sınıf indeksleri tüm modellerde ve raporlarda aynı olmalı.
CLASSES = ["good", "hole", "objects", "oil spot", "thread error"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
SPLITS = ("train", "val", "test")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

HERE = Path(__file__).resolve().parent
KAGGLE_INPUT = Path("/kaggle/input")


# --------------------------------------------------------------------------- yollar
def _is_data_root(p: Path) -> bool:
    return all((p / c).is_dir() for c in CLASSES)


def find_data_root(explicit: str | Path | None = None) -> Path:
    """Öncelik: argüman > TILDA_DATA_ROOT ortam değişkeni > otomatik arama."""
    given = explicit or os.environ.get("TILDA_DATA_ROOT")
    if given:
        if not _is_data_root(Path(given)):
            raise FileNotFoundError(f"{given} altında beklenen sınıf klasörleri yok: {CLASSES}")
        return Path(given)
    if KAGGLE_INPUT.is_dir():
        for d, subdirs, _ in os.walk(KAGGLE_INPUT):
            if set(CLASSES) <= set(subdirs):
                return Path(d)
    for p in [HERE, *sorted(q for q in HERE.iterdir() if q.is_dir())]:
        if _is_data_root(p):
            return p
    raise FileNotFoundError("Veri seti bulunamadı; data_root verin veya TILDA_DATA_ROOT tanımlayın.")


# --------------------------------------------------------------------------- split
def assert_no_leakage(df: pd.DataFrame) -> None:
    """Hiçbir grup, kaynak görüntü veya dosya birden fazla split'te olamaz."""
    assert set(df["split"]) == set(SPLITS), f"Beklenmeyen split değerleri: {set(df['split'])}"
    assert df["filepath"].is_unique, "Aynı dosya birden fazla kez listelenmiş"
    for col in ("group_id", "image_id"):
        sets = {s: set(df.loc[df["split"] == s, col]) for s in SPLITS}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            common = sets[a] & sets[b]
            assert not common, f"SIZINTI: {a}/{b} ortak {col}: {sorted(common)[:10]}"


def load_splits(csv_path: str | Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path or HERE / "tilda_splits.csv")
    assert_no_leakage(df)
    assert (df["label"].map(CLASS_TO_IDX) == df["label_idx"]).all(), "label / label_idx uyumsuz"
    return df


# --------------------------------------------------------------------------- transform
def build_transforms(train: bool, img_size: int = 224, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Augmentation yalnızca train'de. RandomErasing ve agresif kırpma bilerek yok:
    ilki sahte kusur üretir, ikincisi kusuru kadraj dışında bırakıp etiketi bozar."""
    aug = [
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.95, 1.1),
                        interpolation=InterpolationMode.BILINEAR, fill=127),
        v2.ColorJitter(brightness=0.2, contrast=0.2),
    ]
    return v2.Compose([
        *(aug if train else []),
        v2.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std),
    ])


# --------------------------------------------------------------------------- dataset
class TildaDataset(Dataset):
    """cache=True: patch'ler bir kez okunup uint8 tensör olarak RAM'de tutulur
    (tüm set ~315 MB; tensör olduğu için worker'lar arasında paylaşılır)."""

    def __init__(self, df: pd.DataFrame, data_root: str | Path, transform, cache: bool = True):
        self.root = Path(data_root)
        self.paths = df["filepath"].tolist()
        self.targets = torch.tensor(df["label_idx"].to_numpy(), dtype=torch.long)
        self.transform = transform
        self.cache = torch.stack([self._read(p) for p in self.paths]) if cache else None

    def _read(self, rel: str) -> torch.Tensor:
        with Image.open(self.root / rel) as im:
            return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        x = self.cache[i] if self.cache is not None else self._read(self.paths[i])
        return self.transform(x), self.targets[i]


def get_dataloaders(
    batch_size: int = 32,
    img_size: int = 224,
    data_root: str | Path | None = None,
    splits_csv: str | Path | None = None,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
    num_workers: int = 4,
    cache: bool = True,
    seed: int = 42,
):
    """({'train','val','test'} DataLoader, info) döndürür."""
    root, df = find_data_root(data_root), load_splits(splits_csv)
    loaders = {}
    for s in SPLITS:
        train = s == "train"
        ds = TildaDataset(df[df["split"] == s], root,
                          build_transforms(train, img_size, mean, std), cache)
        # Worker yalnızca train'de: Windows'ta her worker torch'u baştan yükler, üç loader birden
        # worker açınca sanal bellek tükeniyor (WinError 1455). Val/test yalnızca resize + normalize.
        workers = num_workers if train else 0
        loaders[s] = DataLoader(
            ds, batch_size=batch_size, shuffle=train, drop_last=train,
            num_workers=workers, persistent_workers=workers > 0,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed),
        )
    counts = torch.bincount(loaders["train"].dataset.targets, minlength=len(CLASSES))
    return loaders, {"classes": CLASSES, "train_counts": counts, "data_root": root}


# --------------------------------------------------------------------------- loss
def class_weights(train_counts: torch.Tensor, power: float = 0.5) -> torch.Tensor:
    """(1/frekans)^power, örnek ağırlıklı ortalaması 1. power=1 tam ters frekanstır; burada
    'good' ile 'hole' arasında ~70 kat fark yarattığından varsayılan karekök."""
    n = train_counts.float()
    w = (n.sum() / n) ** power
    return w * n.sum() / (w * n).sum()


class FocalLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits.float(), dim=1)       # float32: AMP altında kararlı
        logpt = logp.gather(1, target[:, None]).squeeze(1)
        loss = -((1 - logpt.exp()) ** self.gamma) * logpt
        if self.weight is None:
            return loss.mean()
        w = self.weight[target]
        return (w * loss).sum() / w.sum()


def build_criterion(kind: str, train_counts: torch.Tensor, power: float = 0.5, gamma: float = 2.0):
    """Yalnızca train loss'u içindir; ağırlıklar sadece train sayımlarından gelir."""
    w = class_weights(train_counts, power)
    if kind == "weighted_ce":
        return nn.CrossEntropyLoss(weight=w)
    if kind == "focal":
        return FocalLoss(w, gamma)
    raise ValueError(f"Bilinmeyen loss: {kind}")


if __name__ == "__main__":  # duman testi
    loaders, info = get_dataloaders()
    print("DATA_ROOT:", info["data_root"])
    print("train sayımları:", dict(zip(CLASSES, info["train_counts"].tolist())))
    print("sınıf ağırlıkları:", class_weights(info["train_counts"]).numpy().round(3))
    for s, dl in loaders.items():
        x, y = next(iter(dl))
        print(f"{s:5s} n={len(dl.dataset):5d} batch={tuple(x.shape)} {x.dtype} "
              f"ort={x.mean():.3f} std={x.std():.3f} y={y[:8].tolist()}")
    logits = torch.randn(len(y), len(CLASSES))
    for k in ("weighted_ce", "focal"):
        print(k, round(build_criterion(k, info["train_counts"])(logits, y).item(), 4))
