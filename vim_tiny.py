"""Vision Mamba (Vim-Tiny): saf çift yönlü Mamba mimarisi (Zhu vd., 2024, arXiv:2401.09417).

Resmi uygulamanın (github.com/hustvl/Vim) eğitimde kullanılan yolunun sadeleştirilmiş hali:
vim_tiny_patch16_224_bimambav2_..._with_midclstok_div2. Parametre adları resmi ağırlıkla birebir
aynıdır ve ağırlık strict=True ile yüklenir. NVIDIA MambaVision ile ilgisi yoktur.

Resmi repo, mamba-ssm'in değiştirilmiş eski bir kopyasına bağlıdır; burada yalnızca mamba-ssm'in
derlenmiş `selective_scan_cuda` çekirdeği kullanılır (build_selective_scan.py). causal-conv1d yalnızca
bir hızlandırmadır; aynı işlem burada nn.Conv1d ile yapılır.
"""
from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.layers import trunc_normal_
from timm.models import register_model
from torch.utils.checkpoint import checkpoint

try:
    import selective_scan_cuda
except ImportError:
    selective_scan_cuda = None

HF_REPO, HF_FILE = "hustvl/Vim-tiny-midclstok", "vim_t_midclstok_76p1acc.pth"
HF_REVISION = "07c00e0e4ea2973d8e343afdd807128a57bc9fd5"

# True: saf PyTorch taraması (yavaş; yalnızca doğrulama içindir, eğitim/hız ölçümünde kullanmayın)
USE_REFERENCE_SCAN = False


# --------------------------------------------------------------------------- selective scan
class _SelectiveScanCuda(torch.autograd.Function):
    """mamba_ssm.ops.selective_scan_interface.SelectiveScanFn'in burada gereken hali."""

    @staticmethod
    def forward(ctx, u, delta, A, B, C, D, z, delta_bias):
        u, delta, B, C, D, z = (t.contiguous() for t in (u, delta, B[:, None], C[:, None], D, z))
        out, x, out_z = selective_scan_cuda.fwd(u, delta, A, B, C, D, z, delta_bias, True)
        ctx.save_for_backward(u, delta, A, B, C, D, z, delta_bias, x, out)
        return out_z

    @staticmethod
    def backward(ctx, dout):
        u, delta, A, B, C, D, z, delta_bias, x, out = ctx.saved_tensors
        du, ddelta, dA, dB, dC, dD, dbias, dz, *_ = selective_scan_cuda.bwd(
            u, delta, A, B, C, D, z, delta_bias, dout.contiguous(), x, out, None, True, False)
        return du, ddelta, dA, dB.squeeze(1), dC.squeeze(1), dD, dz, dbias


def selective_scan_reference(u, delta, A, B, C, D, z, delta_bias):
    """Aynı özyineleme, saf PyTorch: h_t = exp(ΔA) h_{t-1} + ΔB u_t ;  y_t = C h_t + D u_t"""
    delta = F.softplus(delta + delta_bias[:, None])
    dA = torch.exp(delta[..., None] * A[:, None])                        # (b, d, l, n)
    dBu = (delta * u)[..., None] * B.transpose(1, 2)[:, None]
    h, ys = u.new_zeros(u.shape[0], u.shape[1], A.shape[1]), []
    for t in range(u.shape[2]):
        h = dA[:, :, t] * h + dBu[:, :, t]
        ys.append((h * C[:, None, :, t]).sum(-1))
    return (torch.stack(ys, 2) + u * D[:, None]) * F.silu(z)


def selective_scan(*args):
    if USE_REFERENCE_SCAN:
        return selective_scan_reference(*args)
    if selective_scan_cuda is None:
        raise RuntimeError("selective_scan_cuda kurulu değil: önce build_selective_scan.py çalıştırılmalı")
    return _SelectiveScanCuda.apply(*args)


# --------------------------------------------------------------------------- model
class BiMamba(nn.Module):
    """Vim'in 'bimamba v2' karıştırıcısı: aynı dizi ileri ve geri yönde, ayrı SSM'lerle taranır."""

    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_state, self.d_inner, self.dt_rank = d_state, expand * dim, math.ceil(dim / 16)
        self.in_proj = nn.Linear(dim, 2 * self.d_inner, bias=False)
        self.out_proj = nn.Linear(self.d_inner, dim, bias=False)
        for s in ("", "_b"):  # "": ileri yön, "_b": geri yön
            d = self.d_inner
            setattr(self, f"conv1d{s}", nn.Conv1d(d, d, d_conv, groups=d, padding=d_conv - 1))
            setattr(self, f"x_proj{s}", nn.Linear(d, self.dt_rank + 2 * d_state, bias=False))
            setattr(self, f"dt_proj{s}", self._init_dt(nn.Linear(self.dt_rank, d)))
            a = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d, 1)
            setattr(self, "A_log" if not s else "A_b_log", nn.Parameter(a.log()))
            setattr(self, f"D{s}", nn.Parameter(torch.ones(d)))

    def _init_dt(self, proj: nn.Linear, dt_min: float = 1e-3, dt_max: float = 0.1) -> nn.Linear:
        std = self.dt_rank ** -0.5
        nn.init.uniform_(proj.weight, -std, std)
        dt = torch.exp(torch.rand(self.d_inner) * math.log(dt_max / dt_min) + math.log(dt_min)).clamp(min=1e-4)
        with torch.no_grad():
            proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # softplus'ın tersi
        return proj

    def _ssm(self, xz: torch.Tensor, s: str) -> torch.Tensor:
        x, z = xz.chunk(2, dim=1)                                        # (b, d, l)
        x = F.silu(getattr(self, f"conv1d{s}")(x)[..., :x.shape[-1]])
        dt, B, C = getattr(self, f"x_proj{s}")(x.transpose(1, 2)).split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt_proj = getattr(self, f"dt_proj{s}")
        delta = F.linear(dt, dt_proj.weight).transpose(1, 2)             # bias taramanın içinde eklenir
        A = -torch.exp(self.A_b_log if s else self.A_log)
        return selective_scan(x, delta, A, B.transpose(1, 2), C.transpose(1, 2),
                              getattr(self, f"D{s}"), z, dt_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xz = self.in_proj(x).transpose(1, 2)
        # Durum uzayı hesabı float32'de: resmi Vim AMP'siz eğitilmiştir, fp16'da NaN riski vardır.
        with torch.amp.autocast(x.device.type, enabled=False):
            xz = xz.float()
            y = (self._ssm(xz, "") + self._ssm(xz.flip(-1), "_b").flip(-1)) / 2
        return self.out_proj(y.transpose(1, 2))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.mixer, self.norm = BiMamba(dim), RMSNorm(dim)

    def forward(self, x):
        return x + self.mixer(self.norm(x)).float()  # artık bağlantı float32


class PatchEmbed(nn.Module):
    def __init__(self, dim: int, patch: int = 16):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionMamba(nn.Module):
    def __init__(self, num_classes: int = 1000, dim: int = 192, depth: int = 24, img_size: int = 224,
                 grad_checkpointing: bool = True):
        super().__init__()
        self.grad_checkpointing = grad_checkpointing  # tarama ara değerleri büyük: batch 32'de ~15 GB
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, (img_size // 16) ** 2 + 1, dim))
        self.layers = nn.ModuleList(Block(dim) for _ in range(depth))
        self.norm_f = RMSNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        for p in (self.cls_token, self.pos_embed, self.head.weight):
            trunc_normal_(p, std=0.02)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            for layer in self.layers:
                layer.mixer.out_proj.weight /= math.sqrt(depth)

    def forward(self, x):
        x = self.patch_embed(x).float()
        mid = x.shape[1] // 2                          # cls token dizinin ortasında
        x = torch.cat([x[:, :mid], self.cls_token.expand(len(x), -1, -1), x[:, mid:]], 1) + self.pos_embed
        for layer in self.layers:
            if self.grad_checkpointing and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return self.head(self.norm_f(x)[:, mid])


def load_official_weights(model: VisionMamba, path: str | None = None) -> None:
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(HF_REPO, HF_FILE, revision=HF_REVISION)
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    if model.head.out_features != state["head.bias"].numel():  # farklı sınıf sayısı: head sıfırdan
        state["head.weight"], state["head.bias"] = model.head.weight.data, model.head.bias.data
    model.load_state_dict(state, strict=True)


@register_model
def vim_tiny_patch16_224(pretrained: bool = False, num_classes: int = 1000, **_):
    model = VisionMamba(num_classes=num_classes)
    model.pretrained_cfg = dict(input_size=(3, 224, 224), mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD,
                                interpolation="bicubic", crop_pct=0.9, num_classes=num_classes)
    if pretrained:
        load_official_weights(model)
    return model
