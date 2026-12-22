"""Farklı ID'ler altında yeniden çekilmiş aynı kumaş parçalarını bulur -> tilda_recapture_pairs.csv

Aşama 1 (açı): 64 patch'ten birleştirilen görüntüler 0-360° döndürülerek faz korelasyonuyla
karşılaştırılır; her çift için en iyi dönme açısı bulunur.
Aşama 2 (doğrulama): tüm çiftler o açıda, 2 kat çözünürlükte hizalanır ve örtüşen alanda, kusurlar
maskelenerek, doku korelasyonu (NCC) ölçülür. Kontrol grubu, rastgele açıyla hizalanan çiftlerdir.
Bir kez çalıştırmak yeterli (CUDA önerilir); çıktısı make_splits.py girdisidir.
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from make_splits import scan
from tilda_data import HERE, find_data_root

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N, M = 128, 256   # aşama 1 ve 2 çözünürlükleri (kaynak görüntü 512 px)
STEP_DEG = 2.5
FINE = np.arange(-2, 2.1, 0.5)
MIN_OVERLAP = 0.08


def load_images(df: pd.DataFrame, root) -> np.ndarray:
    out = np.zeros((df.image_id.max() + 1, 512, 512), np.float32)
    for r in df.itertuples():
        with Image.open(root / r.filepath) as im:
            out[r.image_id, r.row * 64:r.row * 64 + 64, r.col * 64:r.col * 64 + 64] = im.convert("L")
    return out


def bandpass(imgs: np.ndarray, lo: float, hi: float, size: int) -> np.ndarray:
    """Aydınlatmayı ve ortak arka planı atar, kumaş dokusunu bırakır."""
    med = np.median(imgs, axis=0)
    return np.stack([cv2.resize(cv2.GaussianBlur(im - med, (0, 0), lo) - cv2.GaussianBlur(im - med, (0, 0), hi),
                                (size, size), interpolation=cv2.INTER_AREA) for im in imgs])


def radial_window(n: int) -> torch.Tensor:
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
    w = np.clip((1 - np.hypot(xx, yy) / (n / 2)) / 0.25, 0, 1)
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def rotate(x: torch.Tensor, deg: torch.Tensor) -> torch.Tensor:
    """x: (B, H, H), deg: (B,)"""
    t = torch.deg2rad(deg.float())
    c, s, z = torch.cos(t), torch.sin(t), torch.zeros_like(t)
    theta = torch.stack([torch.stack([c, -s, z], 1), torch.stack([s, c, z], 1)], 1)
    grid = F.affine_grid(theta, (len(x), 1, *x.shape[1:]), align_corners=False)
    return F.grid_sample(x[:, None], grid, align_corners=False)[:, 0]


@torch.inference_mode()
def best_angles(imgs: np.ndarray) -> np.ndarray:
    x = bandpass(imgs, 2, 20, N)
    x = torch.tensor(np.clip(x / x.std((1, 2), keepdims=True), -3, 3), device=DEVICE)
    w, n = radial_window(N), len(x)

    def spectrum(im):
        f = torch.fft.rfft2(im * w)
        f = f / (f.abs() + 0.1 * f.abs().mean())
        return f - f.mean(0)  # sabit kamera desenini çıkar

    ref = spectrum(x)
    best, ang_of = torch.zeros(n, n, device=DEVICE), torch.zeros(n, n, device=DEVICE)
    for ang in np.arange(0, 360, STEP_DEG):
        rot = spectrum(rotate(x, torch.full((n,), float(ang), device=DEVICE))).conj()
        z = []
        for i in range(0, n, 20):
            c = torch.fft.irfft2(ref[i:i + 20, None] * rot[None], s=(N, N)).flatten(2)
            z.append(c.amax(2) / c.std(2))
        z = torch.cat(z)
        ang_of = torch.where(z > best, float(ang), ang_of)
        best = torch.maximum(best, z)
    return ang_of.cpu().numpy()


class Verifier:
    def __init__(self, imgs: np.ndarray):
        f = bandpass(imgs, 1.5, 12, M)
        s = 1.4826 * np.median(np.abs(f - np.median(f, (1, 2), keepdims=True)), (1, 2), keepdims=True)
        ok = np.stack([1 - cv2.dilate(b.astype(np.uint8), np.ones((9, 9))) for b in np.abs(f) > 4.5 * s])
        f = f / s * ok                                  # kusurları maskele: eşleşme dokudan gelmeli
        self.f = torch.tensor(f - f.mean(0) * ok, dtype=torch.float32, device=DEVICE)
        self.ok = torch.tensor(ok, dtype=torch.float32, device=DEVICE)
        self.w = radial_window(M)
        self.r = torch.arange(M, device=DEVICE)

    @torch.inference_mode()
    def __call__(self, i, j, angle, batch: int = 64) -> np.ndarray:
        i, j = (torch.as_tensor(np.array(v), dtype=torch.long, device=DEVICE) for v in (i, j))
        angle = torch.as_tensor(np.array(angle), dtype=torch.float32, device=DEVICE)
        return np.concatenate([
            torch.stack([self._ncc(i[k:k + batch], j[k:k + batch], angle[k:k + batch] + float(d)) for d in FINE])
            .amax(0).cpu().numpy() for k in range(0, len(i), batch)])

    def _ncc(self, i, j, ang):
        a, b = self.f[i], rotate(self.f[j], ang)
        c = torch.fft.rfft2(a * self.w) * torch.fft.rfft2(b * self.w).conj()
        c = c / (c.abs() + 0.1 * c.abs().mean((1, 2), keepdim=True))
        pk = torch.fft.irfft2(c, s=(M, M)).flatten(1).argmax(1)
        dy, dx = pk // M, pk % M
        dy, dx = dy - M * (dy > M // 2), dx - M * (dx > M // 2)
        ry, rx = self.r[None] - dy[:, None], self.r[None] - dx[:, None]   # b'deki karşılık gelen konum
        inside = ((ry >= 0) & (ry < M))[:, :, None] & ((rx >= 0) & (rx < M))[:, None, :]
        bi = torch.arange(len(i), device=DEVICE)[:, None, None]
        iy, ix = (ry % M)[:, :, None], (rx % M)[:, None, :]
        m = (inside & (self.ok[i] > 0) & (rotate(self.ok[j], ang)[bi, iy, ix] > 0.99)).float()
        b, n = b[bi, iy, ix], m.sum((1, 2)).clamp(min=1)

        def mean(v):
            return (v * m).sum((1, 2)) / n

        ma, mb = mean(a), mean(b)
        r = (mean(a * b) - ma * mb) / ((mean(a * a) - ma ** 2) * (mean(b * b) - mb ** 2)).clamp(min=1e-12).sqrt()
        return torch.where(n >= MIN_OVERLAP * M * M, r, torch.full_like(r, -1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--threshold", type=float, default=0.12)
    a = ap.parse_args()
    root, t0 = find_data_root(a.data_root), time.time()
    imgs = load_images(scan(root), root)
    print(f"Görüntüler yüklendi ({time.time() - t0:.0f} sn), açı taraması ({DEVICE})...", flush=True)
    i, j = np.triu_indices(len(imgs), 1)
    res = pd.DataFrame({"id_a": i, "id_b": j, "angle": best_angles(imgs)[i, j]})
    print(f"{len(res)} çift doğrulanıyor ({time.time() - t0:.0f} sn)...", flush=True)
    verify = Verifier(imgs)
    res["ncc"] = verify(res.id_a, res.id_b, res.angle).round(3)
    null = verify(res.id_a, res.id_b, np.random.default_rng(0).uniform(30, 150, len(res)))
    print("Kontrol grubu NCC  %50/%99/%99.9/%99.99:", np.percentile(null, [50, 99, 99.9, 99.99]).round(3))
    bins = [.08, .09, .10, .11, .12, .13, .14, .15, .17, .2, .25, .3, .5, 1.01]
    print(pd.DataFrame({"eşik": bins[:-1], "çift": np.histogram(res.ncc, bins)[0],
                        "kontrol": np.histogram(null, bins)[0]}).to_string(index=False))
    keep = res[res.ncc >= a.threshold]
    keep.to_csv(HERE / "tilda_recapture_pairs.csv", index=False)
    res[res.ncc >= 0.08].sort_values("ncc", ascending=False).to_csv(HERE / "recapture_candidates.csv", index=False)
    print(f"Eşik {a.threshold}: {len(keep)} yeniden çekim çifti yazıldı ({time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    main()
