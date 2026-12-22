"""Tez için güven aralıkları, tablolar ve grafikler.

    python analiz.py      ->  sonuclar/  (tablolar .csv/.md, grafikler .png + .pdf)

Girdi: preds/*.npz (tahmin_kaydet.py), runs_final*/ ve runs_leak/ altındaki results.json/history.csv,
runs_final_colab/hiz_testi_T4.json. Eğitim ya da test yeniden çalıştırılmaz.

Güven aralığı: test setindeki bağımsız kumaş grupları (17 grup) yerine konarak yeniden örneklenir
(grup bootstrap, 5000 tekrar). Patch'ler bağımsız olmadığı için patch düzeyinde bootstrap aralığı
olduğundan dar gösterirdi. Her tekrarda modelin 3 seed'inin Macro-F1 ortalaması alınır; model
farkları aynı örneklemle (eşleştirilmiş) hesaplanır. O tekrarda testte bulunmayan sınıf ortalamaya
katılmaz.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "sonuclar"
SEEDS = (42, 1, 2)
MODELS = ["cnn_scratch", "cnn_transfer", "vit", "hybrid", "vim"]
NAMES = {"cnn_scratch": "CNN (sıfırdan)", "cnn_transfer": "CNN (transfer)", "vit": "ViT-Tiny",
         "hybrid": "Hibrit (CoAtNet-0)", "vim": "Vim-Tiny"}
CLASSES = ["sağlam", "delik", "yabancı cisim", "yağ lekesi", "iplik hatası"]
RUNS = {"cnn_scratch": "runs_final", "cnn_transfer": "runs_final",
        "vit": "runs_final_colab", "hybrid": "runs_final_colab", "vim": "runs_final_colab"}
N_BOOT, RNG = 5000, np.random.default_rng(0)

# dataviz referans paleti (açık zemin), doğrulayıcıdan geçti; ilk beş kategorik slot sabit sırada
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BLUE, INK, INK2, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "figure.dpi": 150, "savefig.bbox": "tight", "text.color": INK,
})


# --------------------------------------------------------------------------- veri
def load_preds() -> dict:
    p = {}
    for m in MODELS:
        for s in SEEDS:
            d = np.load(HERE / "preds" / f"{m}_seed{s}.npz")
            p[m, s] = d["logits"].argmax(1)
            y, g = d["y"], d["group_id"]
    return {"pred": p, "y": y, "group": g}


def results(base: str, model: str, seed: int) -> dict:
    return json.loads((HERE / base / f"seed{seed}" / model / "results.json").read_text(encoding="utf-8"))


def macro_f1(y: np.ndarray, p: np.ndarray, k: int = 5) -> float:
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp, sup, pred = np.diag(cm), cm.sum(1), cm.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(sup + pred > 0, 2 * tp / (sup + pred), 0.0)
    return float(f1[sup > 0].mean())


# --------------------------------------------------------------------------- bootstrap
def bootstrap(d: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    y, g = d["y"], d["group"]
    groups = np.unique(g)
    idx_of = {k: np.flatnonzero(g == k) for k in groups}
    point = {m: np.mean([macro_f1(y, d["pred"][m, s]) for s in SEEDS]) for m in MODELS}
    boot = {m: np.empty(N_BOOT) for m in MODELS}
    for b in range(N_BOOT):
        idx = np.concatenate([idx_of[k] for k in RNG.choice(groups, len(groups))])
        for m in MODELS:
            boot[m][b] = np.mean([macro_f1(y[idx], d["pred"][m, s][idx]) for s in SEEDS])
    ci = pd.DataFrame([{"model": m, "Macro-F1": point[m], "CI_alt": np.percentile(boot[m], 2.5),
                        "CI_ust": np.percentile(boot[m], 97.5)} for m in MODELS])
    diffs = []
    for i, a in enumerate(MODELS):
        for b_ in MODELS[i + 1:]:
            dlt = boot[a] - boot[b_]
            diffs.append({"A": a, "B": b_, "fark (A-B)": point[a] - point[b_],
                          "CI_alt": np.percentile(dlt, 2.5), "CI_ust": np.percentile(dlt, 97.5),
                          "P(A>B)": float((dlt > 0).mean())})
    print(f"Test: {len(y)} patch, {len(groups)} bağımsız kumaş grubu, {N_BOOT} bootstrap tekrarı")
    return ci, pd.DataFrame(diffs)


# --------------------------------------------------------------------------- tablolar
def main_table(ci: pd.DataFrame) -> pd.DataFrame:
    speed = json.loads((HERE / "runs_final_colab" / "hiz_testi_T4.json").read_text(encoding="utf-8"))
    sp = {r["model"]: r for r in speed["median"]}
    rows = []
    for m in MODELS:
        rs = [results(RUNS[m], m, s) for s in SEEDS]
        t = pd.DataFrame([r["test"] for r in rs])
        c = ci.set_index("model").loc[m]
        rows.append({
            "Model": NAMES[m], "Parametre (M)": round(rs[0]["params_m"], 1),
            "Macro-F1": f"{t.macro_f1.mean():.3f} ± {t.macro_f1.std():.3f}",
            "Macro-F1 %95 GA": f"[{c.CI_alt:.3f}, {c.CI_ust:.3f}]",
            "Accuracy": f"{t.accuracy.mean():.3f} ± {t.accuracy.std():.3f}",
            "Precision": f"{t.macro_precision.mean():.3f} ± {t.macro_precision.std():.3f}",
            "Recall": f"{t.macro_recall.mean():.3f} ± {t.macro_recall.std():.3f}",
            "ms/görüntü (b1, T4)": round(sp[m]["ms_b1"], 2), "FPS (b32, T4)": round(sp[m]["fps_b32"]),
        })
    return pd.DataFrame(rows)


def class_table() -> pd.DataFrame:
    keys = ["good", "hole", "objects", "oil spot", "thread error"]
    rows = []
    for m in MODELS:
        rs = [results(RUNS[m], m, s)["test"]["per_class"] for s in SEEDS]
        rows.append({"Model": NAMES[m], **{c: np.mean([r[k]["f1"] for r in rs]) for c, k in zip(CLASSES, keys)}})
    return pd.DataFrame(rows).set_index("Model")


def leak_table() -> pd.DataFrame:
    rows = []
    for name, base in (("Rastgele patch", "runs_leak/random"), ("Yalnızca görüntü ID'si", "runs_leak/id"),
                       ("Kumaş grubu (bu çalışma)", "runs_final")):
        f = [results(base, "cnn_transfer", s)["test"] for s in SEEDS]
        rows.append({"Bölme": name, "f1": [x["macro_f1"] for x in f], "acc": [x["accuracy"] for x in f]})
    return pd.DataFrame(rows)


def save(df: pd.DataFrame, name: str, index: bool = False) -> None:
    df.to_csv(OUT / f"{name}.csv", index=index, encoding="utf-8-sig")
    (OUT / f"{name}.md").write_text(df.to_markdown(index=index, floatfmt=".3f"), encoding="utf-8")


def savefig(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)


def tr(x: float, d: int = 3) -> str:
    """Türkçe ondalık virgül."""
    return f"{x:.{d}f}".replace(".", ",")


TR_FMT = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def style(ax, xgrid: bool = False, ygrid: bool = False) -> None:
    ax.set_axisbelow(True)
    if xgrid and ax.get_xscale() == "linear":  # yalnızca sayısal eksen; kategori adlarına dokunma
        ax.xaxis.set_major_formatter(TR_FMT)
    if ygrid and ax.get_yscale() == "linear":
        ax.yaxis.set_major_formatter(TR_FMT)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, lw=0.8)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.tick_params(length=0)


# --------------------------------------------------------------------------- grafikler
def fig_models(ci: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    order = ci.sort_values("Macro-F1").reset_index(drop=True)
    for i, r in order.iterrows():
        seeds = [results(RUNS[r.model], r.model, s)["test"]["macro_f1"] for s in SEEDS]
        ax.barh(i, r["Macro-F1"], height=0.55, color=BLUE)
        ax.plot([r.CI_alt, r.CI_ust], [i, i], color=INK, lw=1.4)
        ax.scatter(seeds, [i] * 3, s=22, color="white", edgecolor=INK, lw=1, zorder=3)
        ax.text(max(r.CI_ust, *seeds) + 0.012, i, tr(r["Macro-F1"]), va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order.model])
    ax.set_xlim(0.4, 0.9)
    ax.set_xlabel("Test Macro-F1 (çubuk: 3 seed ortalaması, nokta: tek seed, çizgi: %95 grup bootstrap GA)")
    style(ax, xgrid=True)
    savefig(fig, "sekil1_model_macro_f1")


def fig_leak(lt: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for i, r in lt.iloc[::-1].reset_index(drop=True).iterrows():
        mean = np.mean(r.f1)
        ax.barh(i, mean, height=0.55, color=BLUE)
        ax.scatter(r.f1, [i] * 3, s=22, color="white", edgecolor=INK, lw=1, zorder=3)
        ax.text(max(r.f1) + 0.012, i, f"{tr(mean)}  (acc %{tr(100 * np.mean(r.acc), 1)})", va="center", fontsize=9)
    ax.axvline(0.883, color=INK2, lw=1, ls="--")
    ax.text(0.883, 2.45, "Zhang (2026), rastgele bölme: 0,883", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_yticks(range(3), list(lt["Bölme"][::-1]))
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Test Macro-F1, CNN (transfer), 3 seed")
    style(ax, xgrid=True)
    savefig(fig, "sekil2_bolme_sizintisi")


def fig_class(ct: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    im = ax.imshow(ct.values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            ax.text(j, i, tr(v, 2), ha="center", va="center", fontsize=9, color="white" if v > 0.6 else INK)
    ax.set_xticks(range(ct.shape[1]), ct.columns)
    ax.set_yticks(range(ct.shape[0]), ct.index)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("F1 (3 seed ortalaması)", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(TR_FMT)
    savefig(fig, "sekil3_sinif_f1")


def fig_cm() -> None:
    fig, grid = plt.subplots(2, 3, figsize=(10.5, 7.6))  # A4 sayfa genişliğinde okunur kalsın
    grid[1, 2].axis("off")
    axes = list(grid.flat)[:5]
    for ax, m in zip(axes, MODELS):
        cm = sum(np.array(results(RUNS[m], m, s)["test"]["confusion_matrix"]) for s in SEEDS)
        pct = cm / cm.sum(1, keepdims=True)
        ax.imshow(pct, cmap=BLUES, vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{100 * pct[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if pct[i, j] > 0.6 else INK)
        ax.set_title(NAMES[m], fontsize=10, color=INK)
        ax.set_xticks(range(5), CLASSES, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(5), CLASSES, fontsize=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("gerçek sınıf")
    axes[3].set_ylabel("gerçek sınıf")
    fig.tight_layout(h_pad=2.0)
    fig.supxlabel("tahmin edilen sınıf  (hücre: gerçek sınıfın yüzdesi, 3 seed toplamı)", color=INK2, fontsize=9,
                  y=-0.02)
    savefig(fig, "sekil4_confusion_matrix")


def fig_speed(ci: pd.DataFrame) -> None:
    speed = {r["model"]: r for r in json.loads(
        (HERE / "runs_final_colab" / "hiz_testi_T4.json").read_text(encoding="utf-8"))["median"]}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    c = ci.set_index("model")
    for m in MODELS:
        x, yv = speed[m]["fps_b32"], c.loc[m, "Macro-F1"]
        ax.plot([x, x], [c.loc[m, "CI_alt"], c.loc[m, "CI_ust"]], color=AXIS, lw=1.4, zorder=1)
        ax.scatter(x, yv, s=60, color=BLUE, edgecolor="white", lw=2, zorder=3)
        ax.annotate(f"{NAMES[m]} ({tr(speed[m]['params_m'], 1)}M)", (x, yv), xytext=(8, 4),
                    textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([250, 500, 1000, 2000, 3000]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Çıkarım hızı, batch 32, Tesla T4 (görüntü/sn, log ölçek)")
    ax.set_ylabel("Test Macro-F1 (%95 GA)")
    style(ax, xgrid=True, ygrid=True)
    savefig(fig, "sekil5_hiz_basari")


def fig_curves() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for m, col in zip(MODELS, SERIES):
        h = pd.concat([pd.read_csv(HERE / RUNS[m] / f"seed{s}" / m / "history.csv") for s in SEEDS])
        mean = h.groupby("epoch")["val_macro_f1"].mean()
        ax.plot(mean.index, mean.values, color=col, lw=2, label=NAMES[m])
    ax.set_xlabel("epoch")
    ax.set_ylabel("Val Macro-F1 (3 seed ortalaması)")
    ax.set_xlim(1, 40)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    style(ax, ygrid=True)
    savefig(fig, "sekil6_val_egrileri")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = load_preds()
    ci, diffs = bootstrap(d)
    for c in ("fark (A-B)", "CI_alt", "CI_ust"):
        diffs[c] = diffs[c].round(3)
    diffs["A"], diffs["B"] = diffs["A"].map(NAMES), diffs["B"].map(NAMES)
    mt, ct, lt = main_table(ci), class_table(), leak_table()
    save(mt, "tablo1_ana_sonuclar")
    save(ct.round(3), "tablo2_sinif_f1", index=True)
    save(diffs, "tablo3_model_farklari")
    lt_out = pd.DataFrame({"Bölme": lt["Bölme"],
                           "Macro-F1": [f"{np.mean(f):.3f} ± {np.std(f, ddof=1):.3f}" for f in lt.f1],
                           "Accuracy": [f"{np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}" for a in lt.acc]})
    save(lt_out, "tablo4_bolme_sizintisi")
    fig_models(ci)
    fig_leak(lt)
    fig_class(ct)
    fig_cm()
    fig_speed(ci)
    fig_curves()
    print(mt.to_string(index=False))
    print(diffs.to_string(index=False))
    print("Yazıldı:", OUT)


if __name__ == "__main__":
    main()
