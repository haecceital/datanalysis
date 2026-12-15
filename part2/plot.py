import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler

abspath = Path(__file__).resolve().parent
projdir = abspath.parent
featcsv = abspath / "data" / "features.csv"
resdir = abspath / "result"
plotdir = resdir / "plots"

sys.path.append(str(projdir))
from part2.analyze import EXPECTED_FEATS
from tool import csvread

MAIN_BRANCHES = (
    ("Germanic", "#4c72b0"),
    ("Slavic", "#1b9e77"),
    ("Romance", "#dd8452"),
    ("Semitic", "#c44e52"),
    ("Indic", "#8172b3"),
    ("Celtic", "#64b5cd"),
    ("Chinese", "#ccb974"),
    ("Armenian", "#8c564b"),
)

WALS_COLORS = (
    ("SVO", "#4c72b0"),
    ("SOV", "#dd8452"),
    ("VSO", "#55a868"),
    ("No dominant order", "#8172b3"),
)

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def load_results() -> tuple[list[dict], list[dict], list[dict], dict]:
    """Load Part 2 coordinates, clustering metrics, PCA loadings, and summary JSON."""
    coords = csvread(resdir / "coords.csv")
    for r in coords:
        for k in ("pc1", "pc2", "umap1", "umap2", "nearest_dist"):
            r[k] = float(r[k])
        r["ward_best_stay_rate"] = (
            float(r["ward_best_stay_rate"]) if r["ward_best_stay_rate"] != "" else None
        )
    metrics = csvread(resdir / "metrics.csv")
    loadings = csvread(resdir / "pca_loadings.csv")
    summary = json.loads((resdir / "summary.json").read_text("utf-8"))
    return coords, metrics, loadings, summary


def draw_map_panel(
    ax,
    coords: list[dict],
    xkey: str,
    ykey: str,
    mode: str,
    annots: dict[str, tuple[int, int]],
    xlabel: str,
    ylabel: str,
    title: str,
    legend_loc: str = "lower left",
) -> None:
    """Draw a 2D language scatter map colored by branch or WALS order, with Esperanto starred."""
    nat = [r for r in coords if r["is_esperanto"] != "True"]
    esp = [r for r in coords if r["is_esperanto"] == "True"][0]

    if mode == "branch":
        groups = MAIN_BRANCHES
        key = "branch"
        other_label = "Other / Small Branch"
    else:
        groups = WALS_COLORS
        key = "wals_order"
        other_label = "No WALS 81A Label"

    known = {g for g, _ in groups}
    others = [r for r in nat if r[key] not in known]
    if others:
        ax.scatter(
            [r[xkey] for r in others],
            [r[ykey] for r in others],
            s=28,
            alpha=0.42,
            color="#999999",
            label=f"{other_label} ({len(others)})",
            zorder=2,
        )

    for name, col in groups:
        sub = [r for r in nat if r[key] == name]
        if not sub:
            continue
        ax.scatter(
            [r[xkey] for r in sub],
            [r[ykey] for r in sub],
            s=40,
            alpha=0.88,
            color=col,
            edgecolors="white",
            linewidths=0.4,
            label=f"{name} ({len(sub)})",
            zorder=3,
        )

    ax.scatter(
        [esp[xkey]],
        [esp[ykey]],
        marker="*",
        s=190,
        color="#e6ab02",
        edgecolors="#8c2d04",
        linewidths=0.9,
        label="Esperanto (projected)",
        zorder=6,
    )

    by_lang = {r["language"]: r for r in coords}
    for lang, (dx, dy) in annots.items():
        if lang not in by_lang:
            continue
        r = by_lang[lang]
        ax.annotate(
            lang.replace("_", " "),
            (r[xkey], r[ykey]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if lang == "Esperanto" else "normal",
            color="#8c2d04" if lang == "Esperanto" else "#222222",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6},
            zorder=7,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=True, fontsize=7.6, loc=legend_loc, ncol=2 if mode == "branch" else 1)


def plot_maps_pca(coords: list[dict], summary: dict) -> Path:
    """Plot PCA 2D maps colored by genealogical branch vs WALS basic word order."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8))
    v = summary["pca_explained_variance_ratio"]
    xl = f"PC1 ({v[0] * 100:.1f}% variance)"
    yl = f"PC2 ({v[1] * 100:.1f}% variance)"

    annots = {
        "English": (-44, -14),
        "French": (8, -12),
        "Spanish": (6, 8),
        "German": (-46, 8),
        "Czech": (8, 8),
        "Arabic": (6, 6),
        "Japanese": (10, -4),
        "Turkish": (8, 8),
        "Chinese": (8, 6),
        "Classical_Chinese": (8, 12),
        "Ancient_Greek": (8, -10),
        "Esperanto": (-54, 14),
    }
    draw_map_panel(ax1, coords, "pc1", "pc2", "branch", annots, xl, yl, "PCA Map Colored by Genealogical Branch")
    draw_map_panel(ax2, coords, "pc1", "pc2", "wals", annots, xl, yl, "PCA Map Colored by WALS 81A Word Order")

    ax1.set_xlim(-8.2, 6.6)
    ax2.set_xlim(-8.2, 6.6)
    ax1.set_ylim(-6.4, 7.6)
    ax2.set_ylim(-6.4, 7.6)

    fig.tight_layout()
    out = plotdir / "01_language_maps_pca.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_maps_umap(coords: list[dict]) -> Path:
    """Plot UMAP 2D maps colored by genealogical branch vs WALS basic word order."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8))

    annots = {
        "English": (-36, 12),
        "French": (-38, 10),
        "Spanish": (-36, 14),
        "German": (8, 8),
        "Czech": (8, -10),
        "Arabic": (-24, -14),
        "Japanese": (8, 4),
        "Turkish": (8, 10),
        "Chinese": (8, 10),
        "Classical_Chinese": (-18, 14),
        "Ancient_Greek": (-32, 12),
        "Esperanto": (-12, -16),
    }
    draw_map_panel(
        ax1, coords, "umap1", "umap2", "branch", annots, "UMAP 1", "UMAP 2",
        "UMAP Map Colored by Genealogical Branch", legend_loc="lower right",
    )
    draw_map_panel(
        ax2, coords, "umap1", "umap2", "wals", annots, "UMAP 1", "UMAP 2",
        "UMAP Map Colored by WALS 81A Word Order", legend_loc="lower right",
    )

    ax1.set_xlim(9.1, 16.0)
    ax2.set_xlim(9.1, 16.0)
    ax1.set_ylim(5.4, 12.6)
    ax2.set_ylim(5.4, 12.6)

    fig.tight_layout()
    out = plotdir / "02_language_maps_umap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_clustering_evaluation(metrics: list[dict], summary: dict) -> Path:
    """Plot ARI match scores (branch vs WALS) and 100-replicate bootstrap CIs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    by_id = {(r["method"], r["space"], r["setting"]): r for r in metrics}
    chosen = [
        ("Ward\n(k=4)", by_id[("Ward", "52D", "k=4")], "branch_ge3_ari", "wals_ari"),
        ("Ward\n(k=8)", by_id[("Ward", "52D", "k=8")], "branch_ge3_ari", "wals_ari"),
        ("GMM\n(k=8)", by_id[("GMM", "52D", "k=8")], "branch_ge3_ari", "wals_ari"),
        ("HDBSCAN\n(52D, 42 noise)", by_id[("HDBSCAN", "52D", "min_size=3")], "branch_ge3_ari", "wals_ari"),
        ("Ward k=8\n(34 common)", by_id[("Ward", "52D", "k=8")], "both34_branch_ari", "both34_wals_ari"),
        ("GMM k=8\n(34 common)", by_id[("GMM", "52D", "k=8")], "both34_branch_ari", "both34_wals_ari"),
    ]

    xs = np.arange(len(chosen))
    w = 0.35
    b_vals = [float(r[bk]) for _, r, bk, _ in chosen]
    w_vals = [float(r[wk]) for _, r, _, wk in chosen]

    b1 = ax1.bar(xs - w / 2, b_vals, width=w, color="#1b9e77", alpha=0.88, label="Genealogical Branch (≥3 langs)")
    b2 = ax1.bar(xs + w / 2, w_vals, width=w, color="#dd8452", alpha=0.88, label="WALS 81A Word Order (60 langs)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6)

    ax1.axvline(3.5, color="#888888", ls=":", lw=1.2)
    ax1.set_xticks(xs, [lbl for lbl, _, _, _ in chosen], fontsize=8.4)
    ax1.set_ylim(0, 0.52)
    ax1.set_ylabel("Cluster Match Score (ARI: Higher = Better Match)")
    ax1.set_title("Do Clusters Match Genealogy or Word Order Better?")
    ax1.legend(frameon=True, fontsize=8.2, loc="upper left")

    boot = summary["bootstrap"]
    items = [
        ("GMM k=8: Word Order ARI", boot["GMM_k8"]["wals_ari_mean"], boot["GMM_k8"]["wals_ari_ci95"], "#dd8452"),
        ("GMM k=8: Branch ARI", boot["GMM_k8"]["branch_ge3_ari_mean"], boot["GMM_k8"]["branch_ge3_ari_ci95"], "#1b9e77"),
        ("GMM k=8: Cluster Stability", boot["GMM_k8"]["stability_ari_mean"], boot["GMM_k8"]["stability_ari_ci95"], "#4c72b0"),
        ("Ward k=8: Word Order ARI", boot["Ward_k8"]["wals_ari_mean"], boot["Ward_k8"]["wals_ari_ci95"], "#dd8452"),
        ("Ward k=8: Branch ARI", boot["Ward_k8"]["branch_ge3_ari_mean"], boot["Ward_k8"]["branch_ge3_ari_ci95"], "#1b9e77"),
        ("Ward k=8: Cluster Stability", boot["Ward_k8"]["stability_ari_mean"], boot["Ward_k8"]["stability_ari_ci95"], "#4c72b0"),
    ]
    ys = np.arange(len(items))
    for y, (lbl, m, ci, col) in enumerate(items):
        ax2.errorbar(
            [m],
            [y],
            xerr=[[m - ci[0]], [ci[1] - m]],
            fmt="o",
            ms=6.5,
            color=col,
            ecolor=col,
            elinewidth=2.0,
            capsize=4,
        )
        ax2.text(ci[1] + 0.02, y, f"{m:.2f}", va="center", fontsize=8.0, color="#222222")

    ax2.axhline(2.5, color="#888888", ls="--", lw=1.0)
    ax2.text(
        0.54,
        1.15,
        "Across 100 sentence bootstraps:\nBranch ARI > Word Order ARI\nin 100/100 draws (both Ward & GMM k=8)",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff8e7", "edgecolor": "#dd8452"},
    )
    ax2.set_yticks(ys, [it[0] for it in items], fontsize=8.5)
    ax2.set_xlim(0, 1.09)
    ax2.set_xlabel("ARI Score (Mean & 95% Bootstrap Range)")
    ax2.set_title("100 Sentence-Level Bootstrap Stability & CIs")

    fig.tight_layout()
    out = plotdir / "03_clustering_vs_labels.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_esperanto_and_drivers(loadings: list[dict], summary: dict) -> Path:
    """Plot Esperanto's 10 nearest natural languages and top PCA loading features."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    branch_pal = dict(MAIN_BRANCHES)
    nns = list(reversed(summary["esperanto"]["nearest_languages"]))
    ys = np.arange(len(nns))
    cols = [branch_pal.get(n["branch"], "#999999") for n in nns]
    dists = [n["dist_52d"] for n in nns]

    ax1.barh(ys, dists, color=cols, alpha=0.88, height=0.68)
    for y, n in zip(ys, nns):
        ax1.text(n["dist_52d"] + 0.08, y, f"{n['dist_52d']:.2f}", va="center", fontsize=8.0)

    ylabels = [
        f"{n['language'].replace('_', ' ')} ({n['branch']}, {n['wals_order'] or 'No WALS'})"
        for n in nns
    ]
    ax1.set_yticks(ys, ylabels, fontsize=8.3)
    ax1.set_xlim(0, max(dists) * 1.16)
    ax1.set_xlabel("Distance to Esperanto in 52D Standardized Space")
    ax1.set_title("Esperanto's 10 Closest Natural Languages (All IE)")

    by_pc1 = sorted(loadings, key=lambda r: float(r["abs_pc1"]), reverse=True)[:12]
    by_pc1 = list(reversed(by_pc1))
    ys2 = np.arange(len(by_pc1))
    vals = [float(r["pc1_loading"]) for r in by_pc1]
    cols2 = ["#4c72b0" if v >= 0 else "#c44e52" for v in vals]
    ax2.barh(ys2, vals, color=cols2, alpha=0.85, height=0.68)
    ax2.axvline(0, color="k", lw=0.9)
    ax2.set_yticks(ys2, [r["feature"] for r in by_pc1], fontsize=8.3)
    ax2.set_xlabel("PC1 Feature Weight (+ vs. − Direction)")
    ax2.set_title("Top 12 Features Driving Main Map Axis (PC1)")

    fig.tight_layout()
    out = plotdir / "04_esperanto_and_drivers.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_ward_dendrogram(coords: list[dict]) -> Path:
    """Plot horizontal Ward hierarchical tree for all 102 natural languages."""
    raw = csvread(featcsv)
    nat = [r for r in raw if r["is_esperanto"] != "True"]
    X = np.array([[float(r[c]) for c in EXPECTED_FEATS] for r in nat], dtype=np.float64)
    Xs = StandardScaler().fit_transform(X)
    Z = linkage(Xs, method="ward")

    by_lang = {r["language"]: r for r in coords}
    labels = [
        f"{r['language'].replace('_', ' ')} [{r['branch']} | {r['wals_order'] or '-'}]"
        for r in nat
    ]

    fig, ax = plt.subplots(figsize=(11.5, 19.5))
    ddata = dendrogram(
        Z,
        orientation="left",
        labels=labels,
        color_threshold=Z[-7, 2],
        leaf_font_size=7.8,
        ax=ax,
    )

    branch_pal = dict(MAIN_BRANCHES)
    for tick in ax.get_yticklabels():
        lang_name = tick.get_text().split(" [")[0].replace(" ", "_")
        br = by_lang.get(lang_name, {}).get("branch", "")
        if br in branch_pal:
            tick.set_color(branch_pal[br])

    ax.axvline(Z[-7, 2], color="#555555", ls="--", lw=1.1, label="k = 8 clusters cut")
    ax.set_xlabel("Ward Merge Distance (52D Standardized Space)")
    ax.set_title("Hierarchical Clustering Tree of All 102 Natural Languages (Colored at k=8)")
    ax.legend(frameon=True, fontsize=9, loc="upper left")

    fig.tight_layout()
    out = plotdir / "05_ward_dendrogram.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    plotdir.mkdir(parents=True, exist_ok=True)
    coords, metrics, loadings, summary = load_results()
    outs = [
        plot_maps_pca(coords, summary),
        plot_maps_umap(coords),
        plot_clustering_evaluation(metrics, summary),
        plot_esperanto_and_drivers(loadings, summary),
        plot_ward_dendrogram(coords),
    ]
    for p in outs:
        print("saved:", p.relative_to(projdir))


if __name__ == "__main__":
    main()
