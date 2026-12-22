"""Vision Mamba'yı diğer 4 modelle AYNI protokolle eğitir: train.py'yi değiştirmeden modeli listeye ekler.

    python train_vim.py --model vim [train.py'nin tüm argümanları]
"""
import train
import vim_tiny  # noqa: F401  (modeli timm'e kaydeder)

train.MODELS["vim"] = dict(title="Vision Mamba (Vim)", arch="vim_tiny_patch16_224", pretrained=True,
                           lr=1e-4, batch_size=32)

if __name__ == "__main__":
    train.main()
