import json
import math
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

abspath = Path(__file__).resolve().parent
projdir = abspath.parents[1]
datadir = abspath / "data"
resdir = abspath / "result"
plotdir = resdir / "plots"
langmeta = projdir / "data_wash" / "result" / "language_features.csv"

sys.path.append(str(projdir))
from tool import csvread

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


# load + data
def loadata():
    rows = csvread(resdir / "values.csv")
    ffields = (
        "total_sents",
        "d_real",
        "d_free",
        "d_proj",
        "save_vs_free_pct",
        "save_vs_proj_pct",
        "a",
        "alpha",
        "r2",
    )
    for r in rows:
        for k in ffields:
            r[k] = float(r[k])
        r["total_sents"] = int(r["total_sents"])

    meta = {r["language"]: r for r in csvread(langmeta)}
    for r in rows:
        m = meta.get(r["language"], {})
        r["wals_order"] = m.get("wals_order") or m.get("wals_81a", "")
        r["family"] = m.get("family", "")

    sents = json.loads((datadir / "sents.json").read_text("utf-8"))
    summary = json.loads((resdir / "summary.json").read_text("utf-8"))
    return rows, sents, summary


def plot_baselines_comparison(rows: list[dict], summary: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    reals = [r["d_real"] for r in rows]
    frees = [r["d_free"] for r in rows]
    projs = [r["d_proj"] for r in rows]

    ax1.scatter(
        frees, reals, alpha=0.72, s=30, color="#d95f02", label="vs. Free Random"
    )
    ax1.scatter(
        projs, reals, alpha=0.78, s=30, color="#1b9e77", label="vs. Projective Random"
    )

    lim_max = max(frees) * 1.05
    ax1.plot(
        [1, lim_max],
        [1, lim_max],
        "k--",
        lw=1.2,
        alpha=0.65,
        label="y = x (No minimization)",
    )

    highlights = {
        "Arabic": (-2, 6),
        "Catalan": (5, -2),
        "German": (5, -3),
        "Classical_Chinese": (5, -4),
        "Persian": (-38, 6),
        "English": (5, -2),
    }
    for r in rows:
        if r["language"] in highlights:
            dx, dy = highlights[r["language"]]
            ax1.annotate(
                r["language"].replace("_", " "),
                (r["d_free"], r["d_real"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.5,
                color="#8c3b00",
            )

    ax1.set_xlim(1.2, lim_max)
    ax1.set_ylim(1.2, max(reals) * 1.15)
    ax1.set_xlabel("Baseline Mean Dependency Distance")
    ax1.set_ylabel("Real Mean Dependency Distance")
    ax1.set_title(
        f"Real vs. Random Baselines (N = {len(rows)} languages, 100% below y=x)"
    )
    ax1.legend(frameon=True, fontsize=8.5)

    save_free = [r["save_vs_free_pct"] for r in rows]
    save_proj = [r["save_vs_proj_pct"] for r in rows]
    ax2.hist(
        save_free,
        bins=16,
        alpha=0.65,
        color="#d95f02",
        label=f"Saved vs. Free (mean {summary['mean_save_vs_free_pct']:.1f}%)",
    )
    ax2.hist(
        save_proj,
        bins=16,
        alpha=0.72,
        color="#1b9e77",
        label=f"Saved vs. Projective (mean {summary['mean_save_vs_proj_pct']:.1f}%)",
    )
    ax2.axvline(summary["mean_save_vs_free_pct"], color="#a64600", ls="--", lw=1.4)
    ax2.axvline(summary["mean_save_vs_proj_pct"], color="#0f6b4f", ls="--", lw=1.4)
    ax2.set_xlabel("Distance Reduction (%)")
    ax2.set_ylabel("Number of Languages")
    ax2.set_title("Distribution of Dependency Length Reduction")
    ax2.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    out = plotdir / "01_baselines_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_powerlaw_curves(rows: list[dict], len_data: dict) -> Path:
    """Plot d vs sentence length n (linear and log-log) with fitted power-law curves."""
    by_lang = {r["language"]: r for r in rows}
    chosen = [
        "German",
        "English",
        "Chinese",
        "Japanese",
        "Czech",
        "Arabic",
        "Turkish",
        "Classical_Chinese",
    ]
    chosen = [l for l in chosen if l in by_lang]
    colors = plt.cm.tab10.colors

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    for idx, lang in enumerate(chosen):
        color = colors[idx % len(colors)]
        r = by_lang[lang]
        pts = sorted(
            (int(n), v[0], v[1])
            for n, v in len_data[lang].items()
            if 2 <= int(n) <= 50 and v[1] >= 10 and v[0] > 0
        )
        ns = [p[0] for p in pts]
        ds = [p[1] for p in pts]

        n_grid = [2 + i * 0.5 for i in range(int((max(ns) - 2) * 2) + 1)]
        d_fit = [r["a"] * (n ** r["alpha"]) for n in n_grid]

        label = f"{lang.replace('_', ' ')} (α={r['alpha']:.2f}, R²={r['r2']:.3f})"
        ax1.scatter(ns, ds, s=14, alpha=0.5, color=color)
        ax1.plot(n_grid, d_fit, lw=1.8, color=color, label=label)

        ax2.scatter(
            [math.log(n) for n in ns],
            [math.log(d) for d in ds],
            s=14,
            alpha=0.5,
            color=color,
        )
        ax2.plot(
            [math.log(n) for n in n_grid],
            [math.log(d) for d in d_fit],
            lw=1.8,
            color=color,
            label=label,
        )

    ax1.set_xlabel("Sentence Length n (tokens, n ≤ 50, count ≥ 10)")
    ax1.set_ylabel("Mean Dependency Distance d")
    ax1.set_title("Power-Law Growth of Dependency Distance")

    ax2.set_xlabel("ln(n)")
    ax2.set_ylabel("ln(d)")
    ax2.set_title("Log-Log Linearization: ln(d) = ln(a) + α·ln(n)")
    ax2.legend(frameon=True, fontsize=7.8, loc="upper left")

    fig.tight_layout()
    out = plotdir / "02_powerlaw_curves.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_alpha_by_word_order(rows: list[dict], summary: dict) -> Path:
    """Plot overall alpha distribution and breakdown by WALS 81A basic word order."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    alphas = [r["alpha"] for r in rows]
    ax1.hist(alphas, bins=18, color="#4c72b0", edgecolor="white", alpha=0.85)
    mean_a = summary["alpha_stats"]["mean"]
    med_a = summary["alpha_stats"]["median"]
    ax1.axvline(
        mean_a, color="#c44e52", ls="--", lw=1.6, label=f"Mean α = {mean_a:.3f}"
    )
    ax1.axvline(med_a, color="#dd8452", ls=":", lw=1.6, label=f"Median α = {med_a:.3f}")
    ax1.set_xlabel("Power-Law Exponent α")
    ax1.set_ylabel("Number of Languages")
    ax1.set_title(
        f"Distribution of Growth Exponent α (N = {len(rows)}, mean R² = {summary['r2_stats']['mean']:.3f})"
    )
    ax1.legend(frameon=True, fontsize=8.5)

    orders = ["SOV", "SVO", "VSO", "No dominant order"]
    grouped = {o: [r["alpha"] for r in rows if r["wals_order"] == o] for o in orders}
    labels = [f"{o}\n(n={len(grouped[o])})" for o in orders]
    data = [grouped[o] for o in orders]

    bp = ax2.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
    palette = ["#dd8452", "#4c72b0", "#55a868", "#8172b3"]
    for patch, col in zip(bp["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_alpha(0.45)

    rng = random.Random(42)
    for idx, vals in enumerate(data, start=1):
        xs = [idx + rng.uniform(-0.16, 0.16) for _ in vals]
        ax2.scatter(
            xs,
            vals,
            s=22,
            alpha=0.8,
            color=palette[idx - 1],
            edgecolors="white",
            linewidths=0.4,
        )

    matched_n = sum(len(grouped[o]) for o in orders)
    ax2.set_ylabel("Power-Law Exponent α")
    ax2.set_title(f"Exponent α by WALS 81A Word Order (n={matched_n}/{len(rows)} matched)")

    fig.tight_layout()
    out = plotdir / "03_alpha_by_word_order.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_alpha_vs_savings(rows: list[dict]) -> Path:
    """Plot power-law growth exponent alpha vs projective baseline distance reduction."""
    fig, ax = plt.subplots(figsize=(8.2, 5.4))

    order_colors = {
        "SOV": ("#dd8452", "SOV"),
        "SVO": ("#4c72b0", "SVO"),
        "VSO": ("#55a868", "VSO"),
        "No dominant order": ("#8172b3", "No dominant"),
        "": ("#999999", "Unmatched / No 81A"),
    }

    for key, (col, lbl) in order_colors.items():
        sub = [r for r in rows if r["wals_order"] == key]
        if not sub:
            continue
        ax.scatter(
            [r["alpha"] for r in sub],
            [r["save_vs_proj_pct"] for r in sub],
            s=38,
            alpha=0.84 if key else 0.45,
            color=col,
            label=f"{lbl} ({len(sub)})",
        )

    annot_offsets = {
        "Welsh": (-6, 10),
        "Coptic": (-38, -14),
        "Catalan": (8, 5),
        "Japanese": (8, 5),
        "English": (8, 3),
        "Chinese": (8, 4),
        "German": (-42, -13),
        "Classical_Chinese": (8, 5),
        "Turkish": (8, -5),
        "Akkadian": (6, 8),
        "Khoekhoe": (-20, 10),
    }
    for r in rows:
        if r["language"] in annot_offsets:
            dx, dy = annot_offsets[r["language"]]
            ax.annotate(
                r["language"].replace("_", " "),
                (r["alpha"], r["save_vs_proj_pct"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6},
            )

    ax.set_xlim(0.16, 0.58)
    ax.set_ylim(0, 49)
    ax.set_xlabel("Power-Law Growth Exponent α")
    ax.set_ylabel("Distance Saved vs. Projective Random (%)")
    ax.set_title("Faster Distance Growth (Higher α) Means Less Distance Saved")
    ax.legend(frameon=True, fontsize=8.2, loc="upper right")

    fig.tight_layout()
    out = plotdir / "04_alpha_vs_savings.png"
    fig.savefig(out)
    plt.close(fig)
    return out


plotdir.mkdir(parents=True, exist_ok=True)
rows, len_data, summary = loadata()

outs = [
    plot_baselines_comparison(rows, summary),
    plot_powerlaw_curves(rows, len_data),
    plot_alpha_by_word_order(rows, summary),
    plot_alpha_vs_savings(rows),
]
for p in outs:
    print("saved:", p.relative_to(projdir))
