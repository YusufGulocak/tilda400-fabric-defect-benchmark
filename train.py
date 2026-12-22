"""5 modelin ortak eğitim + test betiği. Çıktılar: <out>/<model>/{best.pt, history.csv, results.json}

    python train.py --model cnn_scratch                 # 1) sıfırdan CNN   (lokal)
    python train.py --model cnn_transfer                # 2) transfer CNN   (lokal)
    python train.py --model vit                         # 3) ViT            (Kaggle)
    python train.py --model hybrid                      # 4) ViT+CNN hibrit (Kaggle)
    python train.py --model cnn_scratch --eval-only     # kayıtlı ağırlığı test et / hız ölç

Protokol tüm modellerde aynıdır: split, augmentation, loss, optimizer, epoch üst sınırı, erken
durdurma. Model seçimi yalnızca val_macro_f1 ile yapılır; test seti sadece en sonda kullanılır.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from tilda_data import CLASSES, HERE, build_criterion, get_dataloaders

# 1 ve 2 bilerek aynı mimari: aralarındaki fark doğrudan ön eğitimin etkisidir.
MODELS = {
    "cnn_scratch":  dict(title="CNN (sıfırdan)",     arch="efficientnet_b0",       pretrained=False, lr=1e-3, batch_size=32),
    "cnn_transfer": dict(title="CNN (transfer)",     arch="efficientnet_b0",       pretrained=True,  lr=3e-4, batch_size=32),
    "vit":          dict(title="Vision Transformer", arch="vit_tiny_patch16_224",  pretrained=True,  lr=1e-4, batch_size=64),
    "hybrid":       dict(title="ViT + CNN hibrit",   arch="coatnet_0_rw_224",      pretrained=True,  lr=1e-4, batch_size=32),
}


def create_model(key: str, load_pretrained: bool = True):
    cfg = MODELS[key]
    return timm.create_model(cfg["arch"], pretrained=cfg["pretrained"] and load_pretrained,
                             num_classes=len(CLASSES))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    idx = list(range(len(CLASSES)))
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=idx, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f.mean()),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "per_class": {c: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(n[i]))
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y, pred, labels=idx).tolist(),  # satır: gerçek, sütun: tahmin
    }


@torch.inference_mode()
def predict(model, loader, device, amp: bool):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(x.to(device, non_blocking=True))
        ps.append(out.argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


@torch.inference_mode()
def measure_speed(model, device, amp: bool, img_size: int, runs: int = 200) -> dict:
    """Yalnızca ileri geçiş. Farklı GPU'lardaki ölçümler birbiriyle kıyaslanamaz."""
    model.eval()
    out = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "amp": amp}
    for bs, n in ((1, runs), (32, max(10, runs // 5))):
        x, times = torch.randn(bs, 3, img_size, img_size, device=device), []
        for i in range(n + 20):  # ilk 20 tur ısınma
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= 20:
                times.append(time.perf_counter() - t)
        med = float(np.median(times))
        out[f"bs{bs}"] = {"ms_per_image": 1000 * med / bs, "fps": bs / med}
    return out


def train(model, loaders, criterion, a, device, amp: bool, out: Path, meta: dict) -> None:
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr)
    steps = len(loaders["train"])
    warm, total = a.warmup_epochs * steps, a.epochs * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
        (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    best, bad, history = -1.0, 0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, loss_sum, n = time.time(), torch.zeros((), device=device), 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scale = scaler.get_scale()
            scaler.update()
            if scaler.get_scale() >= scale:  # AMP taşması yüzünden atlanan adımda lr ilerlemesin
                sched.step()
            loss_sum += loss.detach() * len(y)
            n += len(y)
        train_loss = loss_sum.item() / n
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Epoch {epoch}: loss sonlu değil ({train_loss})")

        m = compute_metrics(*predict(model, loaders["val"], device, amp))
        history.append(dict(epoch=epoch, train_loss=train_loss, val_macro_f1=m["macro_f1"],
                            val_accuracy=m["accuracy"], seconds=time.time() - t0))
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        improved = m["macro_f1"] > best
        if improved:
            best, bad = m["macro_f1"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_macro_f1": best, **meta}, out / "best.pt")
        else:
            bad += 1
        print(f"epoch {epoch:3d}/{a.epochs}  loss {train_loss:.4f}  val_macro_f1 {m['macro_f1']:.4f}  "
              f"val_acc {m['accuracy']:.4f}  {time.time() - t0:.0f} sn{'  *' if improved else ''}", flush=True)
        if bad >= a.patience:
            print(f"Erken durdurma: {a.patience} epoch boyunca iyileşme yok")
            break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--data-root")
    ap.add_argument("--splits-csv")
    ap.add_argument("--out", default="/kaggle/working" if Path("/kaggle/working").is_dir() else str(HERE / "runs"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--loss", default="weighted_ce", choices=["weighted_ce", "focal"])
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    cfg = MODELS[a.model]
    a.batch_size, a.lr = a.batch_size or cfg["batch_size"], a.lr or cfg["lr"]

    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    out = Path(a.out) / a.model
    out.mkdir(parents=True, exist_ok=True)

    model = create_model(a.model, load_pretrained=not a.eval_only).to(device)
    norm = timm.data.resolve_model_data_config(model)  # ön eğitimdeki normalize değerleri
    loaders, info = get_dataloaders(a.batch_size, a.img_size, a.data_root, a.splits_csv,
                                    norm["mean"], norm["std"], a.workers, seed=a.seed)
    print(f"{cfg['title']} ({cfg['arch']}) | {device} | batch {a.batch_size} | lr {a.lr} | loss {a.loss}")

    if not a.eval_only:
        criterion = build_criterion(a.loss, info["train_counts"]).to(device)
        hp = dict(epochs=a.epochs, patience=a.patience, warmup_epochs=a.warmup_epochs, batch_size=a.batch_size,
                  lr=a.lr, weight_decay=a.weight_decay, loss=a.loss, img_size=a.img_size, seed=a.seed)
        train(model, loaders, criterion, a, device, amp, out, {"arch": cfg["arch"], "hparams": hp})

    ckpt = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    res = {
        "model": a.model, "title": cfg["title"], "arch": cfg["arch"], "pretrained": cfg["pretrained"],
        "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
        "best_epoch": ckpt["epoch"], "val_macro_f1": ckpt["val_macro_f1"], "hparams": ckpt["hparams"],
        "classes": CLASSES,
        "test": compute_metrics(*predict(model, loaders["test"], device, amp)),
        "inference": measure_speed(model, device, amp, a.img_size),
    }
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    t, s = res["test"], res["inference"]
    print(f"\nTEST  acc {t['accuracy']:.4f}  macro_f1 {t['macro_f1']:.4f}  precision {t['macro_precision']:.4f}  "
          f"recall {t['macro_recall']:.4f}\nHIZ   {s['bs1']['ms_per_image']:.2f} ms/görüntü (batch 1), "
          f"{s['bs32']['fps']:.0f} FPS (batch 32), {s['device']}")
    print(pd.DataFrame(t["confusion_matrix"], index=CLASSES, columns=CLASSES))


if __name__ == "__main__":
    main()
