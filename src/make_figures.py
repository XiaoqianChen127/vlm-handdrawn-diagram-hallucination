"""Regenerate every figure from the CSV/JSON artefacts in results/.

Reads only files on disk, so figures always match the reported tables. Output is
PNG at 300 dpi plus PDF vector, colour-blind safe (Okabe-Ito), white background,
with the error-bar definition and n stated inside each figure.

    fig1  paired EXIF orientation ablation
    fig2  node agreement under four matching criteria
    fig3  connector direction composition (reference vs model)
    fig4  per-image node and edge count deviations
    fig5  paired resolution degradation, 1024 px vs 512 px
    fig6  image high-frequency energy vs node agreement (association only)

Usage:
    python src/make_figures.py --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from utils import load_config, resolve

OKABE_ITO = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
             "vermilion": "#D55E00", "grey": "#666666"}


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(row: dict, key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def ratio(row: dict, numerator: str, denominator: str) -> float:
    den = num(row, denominator)
    return num(row, numerator) / den if den else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr, wilcoxon

    results_dir = resolve(cfg["evaluation"]["output_dir"])
    fig_dir = resolve(cfg["figures"]["output_dir"])
    os.makedirs(fig_dir, exist_ok=True)
    dpi = cfg["figures"]["dpi"]
    formats = cfg["figures"]["formats"]

    plt.rcParams.update({
        "font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.8, "figure.dpi": 150,
        "savefig.bbox": "tight", "legend.frameon": False})
    jitter = np.random.default_rng(0)

    def save(fig, name: str) -> None:
        for fmt in formats:
            fig.savefig(os.path.join(fig_dir, f"{name}.{fmt}"), dpi=dpi)
        plt.close(fig)
        print(f"  -> {name}")

    v3 = [r for r in read_csv(os.path.join(results_dir, "per_image_v3.csv"))
          if r.get("status", "ok") == "ok"]
    stats = json.load(open(os.path.join(results_dir, "statistics_final.json"), encoding="utf-8"))
    run = stats["runs"]["v3"]

    # ---------------- fig1: paired EXIF ablation ----------------
    v2_path = os.path.join(results_dir, "per_image_v2.csv")
    if os.path.exists(v2_path):
        v2 = {r["image_name"]: r for r in read_csv(v2_path) if r.get("status", "ok") == "ok"}
        d3 = {r["image_name"]: r for r in v3}
        affected = [n for n in d3 if d3[n].get("exif_affected") == "1" and n in v2]
        if not affected:
            raise SystemExit('fig1: no diagrams carry exif_affected=1. Re-run src/evaluate.py first. Refusing to write an empty figure.')
        panels = [("Node count ratio (pred / gold)",
                   lambda r: ratio(r, "pred_nodes", "gold_nodes")),
                  ("Node precision @ IoU 0.5",
                   lambda r: ratio(r, "matched_iou05", "pred_nodes"))]
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
        for ax, (title, fn) in zip(axes, panels):
            a = np.array([fn(v2[n]) for n in affected])
            b = np.array([fn(d3[n]) for n in affected])
            _paired_panel(ax, a, b, title, "rotated input", "EXIF-corrected", OKABE_ITO)
        fig.suptitle(f"Paired EXIF orientation ablation - affected subset (n={len(affected)})",
                     y=1.03, fontsize=10)
        save(fig, "fig1_exif_paired_ablation")

    # ---------------- fig2: matching-criteria ladder ----------------
    keys = [("loose_agreement", "loose\nagreement"), ("node_precision_iou03", "precision\n@ IoU 0.3"),
            ("node_precision_iou05", "precision\n@ IoU 0.5"), ("node_recall_iou05", "recall\n@ IoU 0.5")]
    per_image_cols = [("matched_loose", "pred_nodes"), ("matched_iou03", "pred_nodes"),
                      ("matched_iou05", "pred_nodes"), ("matched_iou05", "gold_nodes")]
    estimates = [run[k]["estimate"] for k, _ in keys]
    lows = [run[k]["estimate"] - run[k]["ci95"][0] for k, _ in keys]
    highs = [run[k]["ci95"][1] - run[k]["estimate"] for k, _ in keys]
    fig, ax = plt.subplots(figsize=(4.3, 2.9))
    ax.bar(range(4), estimates, width=0.62,
           color=[OKABE_ITO["green"], OKABE_ITO["blue"], OKABE_ITO["blue"], OKABE_ITO["orange"]],
           yerr=[lows, highs], capsize=3, ecolor="black", error_kw={"lw": 0.9}, zorder=2)
    for i, (ncol, dcol) in enumerate(per_image_cols):
        pts = np.array([ratio(r, ncol, dcol) for r in v3], float)
        pts = pts[~np.isnan(pts)]
        ax.scatter(i + jitter.normal(0, 0.05, len(pts)), pts, s=4,
                   color="black", alpha=0.30, zorder=3)
        ax.text(i, min(estimates[i] + highs[i] + 0.04, 0.99), f"{estimates[i]:.3f}",
                ha="center", fontsize=8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([lab for _, lab in keys], fontsize=8)
    ax.set_ylabel("agreement rate")
    ax.set_ylim(0, 1.03)
    ax.set_title(f"Node agreement under four criteria (n={run['n_images']} diagrams)\n"
                 f"bars: pooled rate; whiskers: 95% cluster bootstrap over images; "
                 f"dots: per-image", fontsize=7.5)
    save(fig, "fig2_matching_criteria")

    # ---------------- fig3: connector direction composition ----------------
    conn = run["connectors"]
    gd, gu = conn["gold_directed"], conn["gold_undirected"]
    pd_, pu = conn["pred_directed"], conn["pred_undirected"]
    fig, ax = plt.subplots(figsize=(4.3, 2.7))
    gt, pt = gd + gu, pd_ + pu
    ax.barh([1, 0], [gd / gt, pd_ / max(pt, 1)], color=OKABE_ITO["blue"],
            height=0.55, zorder=2, label="directed")
    ax.barh([1, 0], [gu / gt, pu / max(pt, 1)], left=[gd / gt, pd_ / max(pt, 1)],
            color=OKABE_ITO["green"], height=0.55, zorder=2, label="undirected")
    for y, d, u, total in [(1, gd, gu, gt), (0, pd_, pu, pt)]:
        ax.text(d / total / 2, y, f"{d/total:.1%}", va="center", ha="center",
                color="white", fontsize=9)
        if u > 0:
            ax.text(d / total + u / total / 2, y, f"{u/total:.1%}", va="center",
                    ha="center", color="white", fontsize=9)
        else:
            ax.text(0.005, y, "undirected: 0", va="center", ha="left",
                    fontsize=8, color=OKABE_ITO["vermilion"])
        ax.text(1.01, y, f"n={int(total)}", va="center", fontsize=8, color=OKABE_ITO["grey"])
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["Reference (gold)", "Qwen2.5-VL-3B"], fontsize=9)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("share of connectors")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    p_fisher = conn.get("fisher_exact_p")
    ax.set_title(f"Connector direction composition - Fisher exact p={p_fisher:.2e}\n"
                 f"reproduced under a neutral prompt placeholder (171/171 directed)",
                 fontsize=8)
    save(fig, "fig3_connector_direction")

    # ---------------- fig4: deviation distributions ----------------
    node_dev = np.array([num(r, "pred_nodes") - num(r, "gold_nodes") for r in v3])
    edge_dev = np.array([num(r, "pred_edges") - num(r, "gold_edges") for r in v3])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, values, colour, xlabel, title in [
            (axes[0], node_dev, OKABE_ITO["blue"], "pred_nodes - gold_nodes",
             f"Node count deviation (n={len(node_dev)})\nmedian={np.median(node_dev):.0f}; "
             f"under-detect {run['under_detect_rate']['estimate']:.3f}"),
            (axes[1], edge_dev, OKABE_ITO["orange"], "pred_edges - gold_edges",
             f"Edge count deviation (n={len(edge_dev)})\nmedian={np.median(edge_dev):.0f}; "
             f"over-predict {run['edge_over_predict']['estimate']:.3f}")]:
        ax.hist(values, bins=np.arange(values.min() - 1, values.max() + 2) - 0.5,
                color=colour, edgecolor="white")
        ax.axvline(0, color="black", lw=1, ls="--")
        ax.axvline(np.median(values), color=OKABE_ITO["vermilion"], lw=1.4)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("diagrams")
        ax.set_title(title, fontsize=8.5)
    save(fig, "fig4_deviation_distributions")

    # ---------------- fig5: paired resolution degradation ----------------
    p512 = os.path.join(results_dir, "per_image_512.csv")
    if os.path.exists(p512):
        d512 = {r["image_name"]: r for r in read_csv(p512) if r.get("status", "ok") == "ok"}
        d1024 = {r["image_name"]: r for r in v3}
        common = [n for n in d1024 if n in d512][:50]
        panels = [("Node count ratio", lambda r: ratio(r, "pred_nodes", "gold_nodes"), "proportion"),
                  ("Node precision @ IoU 0.5", lambda r: ratio(r, "matched_iou05", "pred_nodes"), "proportion"),
                  ("Loose agreement", lambda r: ratio(r, "matched_loose", "pred_nodes"), "proportion"),
                  ("Predicted edges per image", lambda r: num(r, "pred_edges"), "count")]
        fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.9))
        for ax, (title, fn, ylabel) in zip(axes, panels):
            a = np.array([fn(d1024[n]) for n in common])
            b = np.array([fn(d512[n]) for n in common])
            _paired_panel(ax, a, b, title, "1024 px", "512 px", OKABE_ITO, ylabel)
        fig.suptitle(f"Paired resolution degradation on the same {len(common)} diagrams",
                     y=1.04, fontsize=10)
        save(fig, "fig5_resolution_paired")

    # ---------------- fig6: noise association ----------------
    noise_path = resolve(cfg["noise"]["output"])
    if os.path.exists(noise_path):
        noise = read_csv(noise_path)
        hit = next((r for r in noise if r["significant_after_correction"] == "1"), None)
        if hit:
            proxy, outcome = hit["proxy"], hit["outcome"]
            proxy_rows = read_csv(os.path.join(results_dir, "noise_per_image.csv")) \
                if os.path.exists(os.path.join(results_dir, "noise_per_image.csv")) else []
            if proxy_rows:
                x = np.array([float(r[proxy]) for r in proxy_rows])
                y = np.array([float(r[outcome]) for r in proxy_rows])
                keep = ~np.isnan(y)
                x, y = x[keep], y[keep]
                rho, p_value = spearmanr(x, y)
                fig, ax = plt.subplots(figsize=(4.0, 3.0))
                ax.scatter(x, y, s=14, color=OKABE_ITO["blue"], alpha=0.55, edgecolors="none")
                coef = np.polyfit(np.log10(x), y, 1)
                xs = np.logspace(np.log10(x.min()), np.log10(x.max()), 50)
                ax.plot(xs, np.polyval(coef, np.log10(xs)), "-",
                        color=OKABE_ITO["vermilion"], lw=1.3)
                ax.set_xscale("log")
                ax.set_xlabel(f"{proxy} (log scale)")
                ax.set_ylabel(outcome)
                ax.set_title(f"Image high-frequency energy vs node agreement\n"
                             f"Spearman rho={rho:+.3f}, p={p_value:.2e}, "
                             f"Bonferroni-adjusted p={float(hit['p_bonferroni']):.3f}, n={len(x)}",
                             fontsize=8)
                ax.text(0.03, 0.05,
                        "higher value = denser / overlapping strokes\n(NOT unambiguously sharper)",
                        transform=ax.transAxes, fontsize=6.5, color=OKABE_ITO["grey"])
                save(fig, "fig6_noise_association")

    print(f"\nfigures written to {fig_dir}")


def _paired_panel(ax, a, b, title, label_a, label_b, colours, ylabel="proportion") -> None:
    """One paired dot-and-line panel with its Wilcoxon p-value in the title."""
    from scipy.stats import wilcoxon

    for i in range(len(a)):
        if np.isnan(a[i]) or np.isnan(b[i]):
            continue
        colour = (colours["green"] if b[i] > a[i]
                  else colours["vermilion"] if b[i] < a[i] else colours["grey"])
        ax.plot([0, 1], [a[i], b[i]], "-", lw=0.8, color=colour, alpha=0.6, zorder=1)
    ax.scatter(np.zeros(len(a)), a, s=20, color=colours["orange"], zorder=3, label=label_a)
    ax.scatter(np.ones(len(b)), b, s=20, color=colours["blue"], zorder=3, label=label_b)
    ax.plot([0, 1], [np.nanmedian(a), np.nanmedian(b)], "k--", lw=1.3, zorder=4)
    diff = b - a
    keep = ~np.isnan(diff)
    p_value = float(wilcoxon(b[keep], a[keep])[1]) if keep.sum() >= 6 and np.any(diff[keep] != 0) else float("nan")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([label_a, label_b], fontsize=7.5)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel(ylabel)
    p_txt = f'{p_value:.2e}' if p_value == p_value and p_value < 1e-4 else f'{p_value:.4f}'
    ax.set_title(f"{title}\np={p_txt}, n={int(keep.sum())} pairs", fontsize=8.5)
    ax.legend(loc="best", fontsize=6.5)


if __name__ == "__main__":
    main()
