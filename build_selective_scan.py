"""mamba-ssm'in selective_scan CUDA çekirdeğini derler ve saf PyTorch sonucuyla doğrular (Linux / Colab).

    python build_selective_scan.py --out <kod klasörü> [--cache <kalıcı klasör>]

Neden 'pip install mamba-ssm' değil: 2.3.2.post1'in PyTorch 2.14 için hazır paketi yok ve setup.py'si
C++17 ile derliyor, oysa PyTorch 2.14 başlıkları C++20 istiyor. Burada resmi kaynak kod değiştirilmeden,
doğru standartla ve yalnızca gereken GPU mimarileri için derlenir. causal-conv1d gerekmez (bkz. vim_tiny.py).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import torch

URL = "https://files.pythonhosted.org/packages/af/48/aa7bec0efc7453fa0512276c0069c854bf684219050294266534bfef34bb/mamba_ssm-2.3.2.post1.tar.gz"
SHA256 = "104cc47e9101e5401a675fa2b784f2952b9b037f3b1dd83b5ac544394e95d028"
ARCHS = "7.5;8.0"  # T4 (7.5); 8.0 kodu L4 ve A100'de de çalışır

SETUP = '''
import torch.utils.cpp_extension as ce
from pathlib import Path
from setuptools import setup

_check = ce._check_cuda_version
def check(*a, **k):
    try:
        _check(*a, **k)
    except RuntimeError as e:  # nihai karar verify() adımında: sonuç yanlışsa orada durur
        print("UYARI: nvcc ile PyTorch'un CUDA ana sürümü farklı:", e)
ce._check_cuda_version = check

src = Path("csrc/selective_scan")
setup(
    name="selective_scan_cuda", version="0", packages=[], py_modules=[],
    ext_modules=[ce.CUDAExtension(
        "selective_scan_cuda",
        sorted(str(p) for p in src.iterdir() if p.suffix in (".cpp", ".cu")),
        include_dirs=[str(src.resolve())],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math",
                     "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                     "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                     "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_BFLOAT162_CONVERSIONS__"],
        })],
    cmdclass={"build_ext": ce.BuildExtension},
)
'''


def build(work: Path) -> Path:
    if shutil.which("nvcc") is None and Path("/usr/local/cuda/bin/nvcc").is_file():
        os.environ["PATH"] += ":/usr/local/cuda/bin"
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    assert shutil.which("nvcc"), "nvcc bulunamadı: CUDA derleyicisi olmadan çekirdek derlenemez"
    print(subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-2])
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    archive = work / "mamba_ssm.tar.gz"
    urllib.request.urlretrieve(URL, archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == SHA256, "İndirilen kaynak bozuk"
    with tarfile.open(archive) as t:
        t.extractall(work, filter="data")
    src = work / "kernel"  # yalnızca csrc: deponun pyproject.toml'u setuptools'un paket taramasını bozuyor
    src.mkdir()
    shutil.move(next(work.glob("mamba_ssm-*")) / "csrc", src / "csrc")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja", "setuptools"], check=True)
    (src / "setup_scan.py").write_text(SETUP, encoding="utf-8")
    print("Derleniyor, birkaç dakika sürebilir...", flush=True)
    r = subprocess.run([sys.executable, "setup_scan.py", "build_ext", "--inplace"], cwd=src, text=True,
                       env={**os.environ, "TORCH_CUDA_ARCH_LIST": ARCHS},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode:
        errors = [x for x in r.stdout.splitlines() if "error" in x.lower()][:15]
        sys.exit("DERLEME HATASI\n" + "\n".join(errors) + "\n--- son satırlar ---\n" + r.stdout[-3000:])
    return next(src.glob("selective_scan_cuda*.so"))


def verify() -> None:
    """Çekirdeğin çıktısı ve tüm gradyanları saf PyTorch taramasıyla aynı olmalı."""
    import vim_tiny as v
    assert v.selective_scan_cuda is not None, "Derlenen modül yüklenemedi"
    torch.manual_seed(0)
    b, d, n, l = 2, 384, 16, 197
    shapes = dict(u=(b, d, l), delta=(b, d, l), A=(d, n), B=(b, n, l), C=(b, n, l), D=(d,), z=(b, d, l), bias=(d,))
    args = [torch.randn(s, device="cuda") for s in shapes.values()]
    args[2] = -torch.arange(1, n + 1, device="cuda").float().repeat(d, 1)
    args[7] -= 4  # gerçekçi küçük adım boyu
    out = []
    for fn in (v._SelectiveScanCuda.apply, v.selective_scan_reference):
        xs = [a.clone().requires_grad_() for a in args]
        y = fn(*xs)
        (y * torch.linspace(-1, 1, l, device="cuda")).sum().backward()
        out.append([y.detach(), *(x.grad for x in xs)])
    for name, p, q in zip(["çıktı", *(f"d{k}" for k in shapes)], *out):
        err = ((p - q).norm() / q.norm()).item()
        print(f"  {name:7s} göreli fark {err:.1e}")
        assert err < 1e-3, f"CUDA çekirdeği referansla uyuşmuyor: {name}"
    print("Çekirdek doğrulandı.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, help="derlenen .so burada saklanır; sonraki oturumda yeniden derlenmez")
    a = ap.parse_args()
    tag = f"py{sys.version_info.major}{sys.version_info.minor}_torch{torch.__version__}".replace("+", "_")
    cached = next((a.cache / tag).glob("*.so"), None) if a.cache and (a.cache / tag).is_dir() else None
    so = cached or build(Path("/tmp/selective_scan_build"))
    print("Önbellekten alındı:" if cached else "Derlendi:", so.name)
    shutil.copy2(so, a.out / so.name)
    sys.path.insert(0, str(a.out))
    verify()
    if a.cache and not cached:
        (a.cache / tag).mkdir(parents=True, exist_ok=True)
        shutil.copy2(so, a.cache / tag / so.name)


if __name__ == "__main__":
    main()
