"""
evaluate.py  -  YOUR job (Member 4): metrics, residuals, binned results, failure cases.

  python evaluate.py --ckpts checkpoints/baseline.pt checkpoints/physics.pt --split val
Run --split test ONLY ONCE, when the Lead says the model choice is final.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

META = ["overlap", "flux_ratio", "noise", "separation", "flux_a", "flux_b", "scale"]


# ------------------------------------------------------------------ metrics
def evaluate_one(blend, a, b, p1, p2, scale):
    """All arrays 2D and in NORMALISED units; `scale` converts back to real flux.
    Returns (metrics dict, swap-matched p_a, p_b)."""
    swapped = (np.abs(a - p2).mean() + np.abs(b - p1).mean()) < (np.abs(a - p1).mean() + np.abs(b - p2).mean())
    if swapped:                                   # fix swap ambiguity
        p1, p2 = p2, p1
    m = {"swapped": bool(swapped)}
    flux_true = {}
    for name, t, p in (("a", a, p1), ("b", b, p2)):
        ft, fp = t.sum() * scale, p.sum() * scale          # real brightness
        flux_true[name] = ft
        mse = ((t - p) ** 2).mean()
        m[f"flux_err_{name}"] = (fp - ft) / ft
        m[f"mae_{name}"] = np.abs(t - p).mean()
        m[f"psnr_{name}"] = 10 * np.log10(t.max() ** 2 / (mse + 1e-12))
        m[f"ssim_{name}"] = structural_similarity(t, p, data_range=max(t.max() - t.min(), 1e-6))
    faint, bright = ("a", "b") if flux_true["a"] < flux_true["b"] else ("b", "a")
    m["abs_flux_err_faint"] = abs(m[f"flux_err_{faint}"])
    m["abs_flux_err_bright"] = abs(m[f"flux_err_{bright}"])
    m["abs_flux_err_mean"] = (m["abs_flux_err_faint"] + m["abs_flux_err_bright"]) / 2
    m["mae"] = (m["mae_a"] + m["mae_b"]) / 2
    m["ssim"] = (m["ssim_a"] + m["ssim_b"]) / 2
    m["psnr"] = (m["psnr_a"] + m["psnr_b"]) / 2
    m["consistency"] = np.abs(blend - p1 - p2).mean()      # should be ~ noise level
    return m, p1, p2


def evaluate_set(d, preds):
    """d: dict from the .npz, preds: (N,2,H,W). Returns DataFrame (one row per example) + matched preds."""
    rows, matched = [], []
    for i in range(len(d["blend"])):
        m, p1, p2 = evaluate_one(d["blend"][i], d["a"][i], d["b"][i], preds[i, 0], preds[i, 1], d["scale"][i])
        rows.append(m); matched.append(np.stack([p1, p2]))
    df = pd.DataFrame(rows)
    for k in META:
        df[k] = d[k]
    df["flux_contrast"] = np.maximum(d["flux_a"], d["flux_b"]) / np.minimum(d["flux_a"], d["flux_b"])
    return df, np.stack(matched)


def naive_prediction(blend):
    """Dumb baseline to beat: split the blend 50/50."""
    h = np.clip(blend, 0, None) / 2
    return np.stack([h, h], axis=1)


# ------------------------------------------------------------------ plots
def show_result(blend, a, b, p1, p2, title=None):
    """Returns a Matplotlib figure. p1, p2 must already be swap-matched to a, b."""
    fig, ax = plt.subplots(2, 4, figsize=(14, 7))
    vmax = max(a.max(), b.max())
    lim = max(np.abs(a - p1).max(), np.abs(b - p2).max(), 1e-6)
    cons = blend - p1 - p2
    clim = max(np.abs(cons).max(), 1e-6)
    ax[0, 0].imshow(blend, cmap="gray", origin="lower"); ax[0, 0].set_title("Blend")
    ax[0, 1].imshow(a, cmap="gray", vmin=0, vmax=vmax, origin="lower"); ax[0, 1].set_title("True A")
    ax[0, 2].imshow(p1, cmap="gray", vmin=0, vmax=vmax, origin="lower"); ax[0, 2].set_title("Predicted A")
    im = ax[0, 3].imshow(a - p1, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower"); ax[0, 3].set_title("Residual A (true - pred)")
    ax[1, 0].imshow(cons, cmap="RdBu", vmin=-clim, vmax=clim, origin="lower"); ax[1, 0].set_title("Blend - (A+B)  (should be noise)")
    ax[1, 1].imshow(b, cmap="gray", vmin=0, vmax=vmax, origin="lower"); ax[1, 1].set_title("True B")
    ax[1, 2].imshow(p2, cmap="gray", vmin=0, vmax=vmax, origin="lower"); ax[1, 2].set_title("Predicted B")
    ax[1, 3].imshow(b - p2, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower"); ax[1, 3].set_title("Residual B (true - pred)")
    for x in ax.flat:
        x.set_xticks([]); x.set_yticks([])
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def binned(df, col, q=3, labels=("low", "mid", "high")):
    bins = pd.qcut(df[col], q, labels=list(labels))
    return df.groupby(bins, observed=True)[["abs_flux_err_mean", "abs_flux_err_faint", "mae", "ssim"]].mean()


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n_worst", type=int, default=6)
    args = ap.parse_args()
    if args.split == "test":
        print("!! TEST SET: run this only once, after model choices are final !!")

    from model import load_checkpoint, predict_batch
    d = dict(np.load(f"data/{args.split}.npz"))
    os.makedirs("results", exist_ok=True)

    runs = {"naive 50/50": naive_prediction(d["blend"])}
    for path in args.ckpts:
        model, cfg = load_checkpoint(path)
        runs[cfg["mode"]] = predict_batch(model, d["blend"])

    results, matched = {}, {}
    for name, preds in runs.items():
        results[name], matched[name] = evaluate_set(d, preds)
        results[name].to_csv(f"results/{args.split}_{name.split()[0]}_per_example.csv", index=False)

    # ---- comparison table: same examples, same metrics ----
    cols = ["abs_flux_err_mean", "abs_flux_err_faint", "abs_flux_err_bright", "mae", "ssim", "psnr", "consistency"]
    summary = pd.DataFrame({n: r[cols].mean() for n, r in results.items()}).T
    summary["median_abs_flux_err"] = [r["abs_flux_err_mean"].median() for r in results.values()]
    print(f"\n=== {args.split.upper()} summary ({len(d['blend'])} blends) ===")
    print(summary.round(4).to_string())
    summary.to_csv(f"results/{args.split}_summary.csv")

    # ---- binned by difficulty ----
    for col in ["overlap", "flux_contrast", "noise"]:
        tabs = {n: binned(r, col)["abs_flux_err_mean"] for n, r in results.items()}
        t = pd.DataFrame(tabs); print(f"\nMean |flux error| by {col}:\n{t.round(4).to_string()}")
        t.to_csv(f"results/{args.split}_by_{col}.csv")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axs, ["overlap", "flux_contrast", "noise"]):
        pd.DataFrame({n: binned(r, col)["abs_flux_err_mean"] for n, r in results.items()}).plot(kind="bar", ax=ax)
        ax.set_title(f"By {col}"); ax.set_ylabel("Mean |relative flux error|"); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(f"results/{args.split}_binned.png", dpi=130)

    # ---- predicted vs true flux scatter + error histogram (best model = last) ----
    name = list(results)[-1]; r = results[name]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ft = np.concatenate([d["flux_a"], d["flux_b"]])
    fp = ft * (1 + np.concatenate([r["flux_err_a"], r["flux_err_b"]]))
    axs[0].scatter(ft, fp, s=6, alpha=0.4); axs[0].plot([ft.min(), ft.max()], [ft.min(), ft.max()], "r--")
    axs[0].set_xscale("log"); axs[0].set_yscale("log"); axs[0].set_xlabel("True flux"); axs[0].set_ylabel("Predicted flux")
    axs[0].set_title(f"Flux: {name}")
    axs[1].hist(np.concatenate([r["flux_err_a"], r["flux_err_b"]]), bins=40, range=(-1, 1)); axs[1].axvline(0, color="r")
    axs[1].set_xlabel("Relative flux error"); axs[1].set_title("Error distribution")
    fig.tight_layout(); fig.savefig(f"results/{args.split}_flux_{name.split()[0]}.png", dpi=130)

    # ---- failure cases: the worst examples of the last model ----
    worst = r.sort_values("abs_flux_err_mean", ascending=False).head(args.n_worst)
    print(f"\nWorst {args.n_worst} examples ({name}):")
    print(worst[["abs_flux_err_mean", "overlap", "flux_contrast", "noise"]].round(3).to_string())
    for rank, i in enumerate(worst.index):
        f = show_result(d["blend"][i], d["a"][i], d["b"][i], matched[name][i, 0], matched[name][i, 1],
                        title=f"Worst #{rank + 1}: example {i}  |flux err|={worst.loc[i, 'abs_flux_err_mean']:.2f}  "
                              f"overlap={d['overlap'][i]:.2f}  contrast={r.loc[i, 'flux_contrast']:.1f}x")
        f.savefig(f"results/{args.split}_worst_{rank + 1}.png", dpi=110); plt.close(f)
    # a few typical examples too
    for i in range(3):
        f = show_result(d["blend"][i], d["a"][i], d["b"][i], matched[name][i, 0], matched[name][i, 1], title=f"Example {i}")
        f.savefig(f"results/{args.split}_example_{i}.png", dpi=110); plt.close(f)
    print("\nSaved tables and figures in results/")
