import csv
import json
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

abspath = Path(__file__).resolve().parent
projdir = abspath.parent
resdir = abspath / "result"
plotdir = resdir / "plots"
langmeta_path = projdir / "data_wash" / "results" / "language_features.csv"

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


def csvread(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_data():
    rows = csvread(resdir / "powerlaw_and_baselines.csv")
    num_fields = (
        "total_sents",
        "len_bins",
        "d_real",
        "d_free",
        "d_proj",
        "real_over_free",
        "real_over_proj",
        "proj_over_free",
        "save_vs_free_pct",
        "save_vs_proj_pct",
        "proj_share_of_gap_pct",
        "min_share_of_gap_pct",
        "a",
        "alpha",
        "r2",
    )
    for r in rows:
        for k in num_fields:
            r[k] = float(r[k])
        r["total_sents"] = int(r["total_sents"])

    meta = {
        r["language"]: r
        for r in csvread(langmeta_path)
    }
    for r in rows:
        m = meta.get(r["language"], {})
        r["wals_order"] = m.get("wals_order") or m.get("wals_81a", "")
        r["family"] = m.get("family", "")

    len_data = json.loads((resdir / "len.json").read_text("utf-8"))
    summary = json.loads((resdir / "summary.json").read_text("utf-8"))
    return rows, len_data, summary


def plot_baselines_comparison(rows: list[dict], summary: dict) -> Path:
    """Plot real vs random baselines across all 102 languages and savings distributions."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    reals = [r["d_real"] for r in rows]
    frees = [r["d_free"] for r in rows]
    projs = [r["d_proj"] for r in rows]

    ax1.scatter(frees, reals, alpha=0.72, s=30, color="#d95f02", label="vs. Free Random")
    ax1.scatter(projs, reals, alpha=0.78, s=30, color="#1b9e77", label="vs. Projective Random")

    lim_max = max(frees) * 1.05
    ax1.plot([1, lim_max], [1, lim_max], "k--", lw=1.2, alpha=0.65, label="y = x (No minimization)")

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
    ax1.set_title(f"Real vs. Random Baselines (N = {len(rows)} languages, 100% below y=x)")
    ax1.legend(frameon=True, fontsize=8.5)

    save_free = [r["save_vs_free_pct"] for r in rows]
    save_proj = [r["save_vs_proj_pct"] for r in rows]
    ax2.hist(save_free, bins=16, alpha=0.65, color="#d95f02", label=f"Saved vs. Free (mean {summary['mean_save_vs_free_pct']:.1f}%)")
    ax2.hist(save_proj, bins=16, alpha=0.72, color="#1b9e77", label=f"Saved vs. Projective (mean {summary['mean_save_vs_proj_pct']:.1f}%)")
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

        ax2.scatter([math.log(n) for n in ns], [math.log(d) for d in ds], s=14, alpha=0.5, color=color)
        ax2.plot([math.log(n) for n in n_grid], [math.log(d) for d in d_fit], lw=1.8, color=color, label=label)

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
    ax1.axvline(mean_a, color="#c44e52", ls="--", lw=1.6, label=f"Mean α = {mean_a:.3f}")
    ax1.axvline(med_a, color="#dd8452", ls=":", lw=1.6, label=f"Median α = {med_a:.3f}")
    ax1.set_xlabel("Power-Law Exponent α")
    ax1.set_ylabel("Number of Languages")
    ax1.set_title(f"Distribution of Growth Exponent α (N = {len(rows)}, mean R² = {summary['r2_stats']['mean']:.3f})")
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
        ax2.scatter(xs, vals, s=22, alpha=0.8, color=palette[idx - 1], edgecolors="white", linewidths=0.4)

    ax2.set_ylabel("Power-Law Exponent α")
    ax2.set_title("Exponent α by WALS 81A Basic Word Order")

    fig.tight_layout()
    out = plotdir / "03_alpha_by_word_order.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_params_and_savings(rows: list[dict]) -> Path:
    """Plot fitted (alpha, a) parameter space and alpha vs projective savings."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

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
        ax1.scatter(
            [r["alpha"] for r in sub],
            [r["a"] for r in sub],
            s=34,
            alpha=0.82 if key else 0.45,
            color=col,
            label=f"{lbl} ({len(sub)})",
        )
        ax2.scatter(
            [r["alpha"] for r in sub],
            [r["save_vs_proj_pct"] for r in sub],
            s=34,
            alpha=0.82 if key else 0.45,
            color=col,
            label=f"{lbl} ({len(sub)})",
        )

    annot_offsets = {
        "Khoekhoe": (-14, 7),
        "Akkadian": (5, 3),
        "Turkish": (-42, -9),
        "Classical_Chinese": (-58, -12),
        "Welsh": (5, 3),
        "Coptic": (-34, -10),
        "Catalan": (5, 3),
        "English": (5, 2),
        "Chinese": (5, 2),
        "Japanese": (5, 2),
        "German": (5, 2),
    }
    for r in rows:
        if r["language"] in annot_offsets:
            name = r["language"].replace("_", " ")
            dx1, dy1 = annot_offsets[r["language"]]
            dx2, dy2 = (5, 3) if r["language"] in {"Turkish", "Classical_Chinese"} else (dx1, dy1)
            if r["language"] == "Coptic":
                dx2, dy2 = (-28, -11)
            elif r["language"] == "Catalan":
                dx2, dy2 = (6, 4)
            ax1.annotate(name, (r["alpha"], r["a"]), xytext=(dx1, dy1), textcoords="offset points", fontsize=7.5)
            ax2.annotate(name, (r["alpha"], r["save_vs_proj_pct"]), xytext=(dx2, dy2), textcoords="offset points", fontsize=7.5)

    ax1.set_xlabel("Growth Exponent α")
    ax1.set_ylabel("Base Coefficient a")
    ax1.set_title("Power-Law Parameter Space (α vs. a)")
    ax1.legend(frameon=True, fontsize=8)

    ax2.set_xlabel("Growth Exponent α")
    ax2.set_ylabel("Reduction vs. Projective Baseline (%)")
    ax2.set_title("Growth Exponent α vs. Beyond-Projective Minimization")

    fig.tight_layout()
    out = plotdir / "04_params_and_savings.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    plotdir.mkdir(parents=True, exist_ok=True)
    rows, len_data, summary = load_data()

    outs = [
        plot_baselines_comparison(rows, summary),
        plot_powerlaw_curves(rows, len_data),
        plot_alpha_by_word_order(rows, summary),
        plot_params_and_savings(rows),
    ]
    for p in outs:
        print("saved:", p.relative_to(projdir))


if __name__ == "__main__":
    main()
