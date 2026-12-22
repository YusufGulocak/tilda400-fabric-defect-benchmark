"""Final modellerin test tahminlerini (logit) kaydeder: güven aralığı ve grafikler bunları kullanır.

    python tahmin_kaydet.py             ->  preds/<model>_seed<N>.npz  (logits, y, group_id, image_id)

Eğitim kodu değişmez: model train.create_model ile kurulur, best.pt yüklenir, test seti yalnızca
resize + normalize ile okunur. Yeniden hesaplanan confusion matrix results.json'dakiyle karşılaştırılır.
Vim Windows'ta CUDA çekirdeği olmadan saf PyTorch taramasıyla (vim_tiny.USE_REFERENCE_SCAN) çalışır.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

import train
import train_vim  # noqa: F401  (MODELS'e vim'i ekler)
import vim_tiny
from tilda_data import CLASSES, HERE, TildaDataset, build_transforms, find_data_root, load_splits

RUNS = {"cnn_scratch": "runs_final", "cnn_transfer": "runs_final",
        "vit": "runs_final_colab", "hybrid": "runs_final_colab", "vim": "runs_final_colab"}


def main() -> None:
    vim_tiny.USE_REFERENCE_SCAN = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = HERE / "preds"
    out.mkdir(exist_ok=True)
    df = load_splits()
    test = df[df["split"] == "test"].reset_index(drop=True)
    root = find_data_root()

    for key, base in RUNS.items():
        for seed in (42, 1, 2):
            dst = out / f"{key}_seed{seed}.npz"
            run = HERE / base / f"seed{seed}" / key
            ref = json.loads((run / "results.json").read_text(encoding="utf-8"))["test"]["confusion_matrix"]
            if dst.is_file():
                print(f"{dst.name} var, atlanıyor")
                continue
            t0 = time.time()
            model = train.create_model(key, load_pretrained=False).to(device)
            model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True)["model"])
            model.eval()
            norm = timm.data.resolve_model_data_config(model)
            ds = TildaDataset(test, root, build_transforms(False, 224, norm["mean"], norm["std"]))
            logits = []
            with torch.inference_mode():
                for x, _ in DataLoader(ds, batch_size=32 if key == "vim" else 64):
                    with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                        logits.append(model(x.to(device)).float().cpu())
            logits = torch.cat(logits).numpy()
            y = test["label_idx"].to_numpy()
            cm = confusion_matrix(y, logits.argmax(1), labels=range(len(CLASSES)))
            diff = int(np.abs(cm - np.array(ref)).sum()) // 2
            np.savez_compressed(dst, logits=logits, y=y, group_id=test["group_id"].to_numpy(),
                                image_id=test["image_id"].to_numpy())
            print(f"{key:12s} seed {seed:2d}: {len(y)} patch, kayıtlı CM'den farklı tahmin {diff}, "
                  f"{time.time() - t0:.0f} sn", flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
