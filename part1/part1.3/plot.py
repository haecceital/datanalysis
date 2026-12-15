import random
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

abspath = Path(__file__).resolve().parent
projdir = abspath.parents[1]
resdir = abspath / "result"
plotdir = resdir / "plots"

sys.path.append(str(projdir))
from tool import csvread

WORD_LEVELS = (1000, 3000, 5000, 10000, 20000, 50000)
LEVEL_LABELS = ("1k", "3k", "5k", "10k", "20k", "50k")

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


def to_floats(rows: list[dict], fields: tuple[str, ...]) -> list[dict]:
    """Convert selected string columns from CSV dicts into floats."""
    for r in rows:
        for k in fields:
            r[k] = float(r[k]) if r[k] != "" else None
    return rows


def load_data() -> tuple[list[dict], list[dict], list[dict]]:
    """Load Part 1.3 summary and per-run CSV tables."""
    by_n = to_floats(
        csvread(resdir / "summary_by_n.csv"),
        (
            "word_target",
            "langs",
            "proj_pass_rate_mean",
            "proj_all_pass_langs",
            "real_mae_mean",
            "real_mae_median",
            "real_std_mean",
            "real_std_median",
            "save_proj_mae_mean",
            "save_proj_mae_median",
            "save_proj_std_mean",
            "save_proj_std_median",
            "alpha_mae_mean",
            "alpha_mae_median",
            "alpha_std_mean",
            "alpha_std_median",
            "r2_mae_mean",
            "r2_mae_median",
            "r2_bias_mean",
            "r2_bias_median",
            "alpha_mae_lt_005_langs",
            "alpha_mae_lt_003_langs",
            "alpha_mae_lt_002_langs",
        ),
    )
    lang_n = to_floats(
        csvread(resdir / "summary_by_lang_n.csv"),
        (
            "word_target",
            "proj_pass_rate",
            "proj_ci_pass_rate",
            "full_alpha",
            "alpha_mae",
            "alpha_std",
            "save_proj_mae",
            "save_proj_std",
            "r2_bias",
            "r2_mae",
        ),
    )
    runs = to_floats(
        csvread(resdir / "runs.csv"),
        ("word_target", "rep", "alpha", "proj_p", "save_vs_proj_pct"),
    )
    return by_n, lang_n, runs


def draw_convergence_panel(
    ax,
    lang_n: list[dict],
    by_n: list[dict],
    prefix: str,
    ylabel: str,
    title: str,
    ref_line: float | None = None,
) -> None:
    """Plot cross-language average error vs full corpus and replicate spread."""
    xs = [n / 1000 for n in WORD_LEVELS]
    q25, q75 = [], []
    for n in WORD_LEVELS:
        vals = sorted(r[f"{prefix}_mae"] for r in lang_n if r["word_target"] == n)
        qs = statistics.quantiles(vals, n=4)
        q25.append(qs[0])
        q75.append(qs[2])

    mae_med = [r[f"{prefix}_mae_median"] for r in by_n]
    mae_mean = [r[f"{prefix}_mae_mean"] for r in by_n]
    std_med = [r[f"{prefix}_std_median"] for r in by_n]

    ax.fill_between(xs, q25, q75, color="#4c72b0", alpha=0.22, label="Middle 50% of 52 Languages")
    ax.plot(xs, mae_med, "o-", color="#2b5c8f", lw=1.9, label="Avg Error vs. Full Corpus (Median)")
    ax.plot(xs, mae_mean, "s--", color="#4c72b0", lw=1.4, alpha=0.85, label="Avg Error vs. Full Corpus (Mean)")
    ax.plot(xs, std_med, "^-", color="#d95f02", lw=1.7, label="Variation Across 20 Draws (Std)")

    ax.axvline(10, color="#c44e52", ls="--", lw=1.4, label="10k Word Threshold (Part 1.1)")
    if ref_line is not None:
        ax.axhline(ref_line, color="#1b9e77", ls=":", lw=1.3, label=f"Error = {ref_line}")

    ax.set_xscale("log")
    ax.set_xticks(xs, LEVEL_LABELS)
    ax.minorticks_off()
    ax.set_xlabel("Subsample Size (Words)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=True, fontsize=8.0, loc="upper right")


def plot_convergence_errors(by_n: list[dict], lang_n: list[dict]) -> Path:
    """Plot convergence of alpha and projective savings errors from 1k to 50k words."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))

    draw_convergence_panel(
        ax1,
        lang_n,
        by_n,
        "alpha",
        "Error in Power-Law Slope α (|Subsample − Full|)",
        "How Far Off Is Slope α From Full Corpus?",
        ref_line=0.02,
    )
    draw_convergence_panel(
        ax2,
        lang_n,
        by_n,
        "save_proj",
        "Error in % Distance Saved (Percentage Points)",
        "How Far Off Is % Saved vs. Projective Random?",
    )

    fig.tight_layout()
    out = plotdir / "01_convergence_errors.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_bias_and_thresholds(by_n: list[dict], lang_n: list[dict]) -> Path:
    """Plot R² small-sample underestimation and share of languages meeting targets."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))

    bias_data = [
        [r["r2_bias"] for r in lang_n if r["word_target"] == n] for n in WORD_LEVELS
    ]
    bp = ax1.boxplot(
        bias_data,
        tick_labels=LEVEL_LABELS,
        patch_artist=True,
        showfliers=False,
    )
    for idx, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("#c44e52" if WORD_LEVELS[idx] < 10000 else "#4c72b0")
        patch.set_alpha(0.45)

    rng = random.Random(42)
    for idx, vals in enumerate(bias_data, start=1):
        xs = [idx + rng.uniform(-0.18, 0.18) for _ in vals]
        col = "#c44e52" if WORD_LEVELS[idx - 1] < 10000 else "#2b5c8f"
        ax1.scatter(xs, vals, s=16, alpha=0.65, color=col, edgecolors="white", linewidths=0.3)

    ax1.axhline(0, color="k", ls="--", lw=1.1, alpha=0.75)
    ax1.axvline(3.5, color="#c44e52", ls=":", lw=1.3)
    ax1.text(3.65, -0.52, "0.0 = Matches Full Corpus\nLower (negative) = Worse Fit", fontsize=8.0, color="#444444")
    ax1.set_xlabel("Subsample Size (Words)")
    ax1.set_ylabel("Fit Quality Difference (Subsample R² − Full R²)")
    ax1.set_title("Small Samples Systematically Underestimate Curve Fit R²")

    xs = [n / 1000 for n in WORD_LEVELS]
    total_langs = by_n[0]["langs"]
    series = [
        ("proj_all_pass_langs", "All 20 Draws Significant (p < 0.05)", "D-", "#1b9e77"),
        ("alpha_mae_lt_005_langs", "Avg Slope α Error < 0.05", "^--", "#8172b3"),
        ("alpha_mae_lt_003_langs", "Avg Slope α Error < 0.03", "s-", "#dd8452"),
        ("alpha_mae_lt_002_langs", "Avg Slope α Error < 0.02", "o-", "#2b5c8f"),
    ]
    for key, label, style, col in series:
        pcts = [r[key] / total_langs * 100 for r in by_n]
        ax2.plot(xs, pcts, style, color=col, lw=1.9, ms=5.5, label=label)

    ax2.axvline(10, color="#c44e52", ls="--", lw=1.4, label="10k Threshold (All 52 < 0.02)")
    ax2.annotate(
        "52/52 (100%)\nat 10k words",
        (10, 100),
        xytext=(14, -26),
        textcoords="offset points",
        fontsize=8.2,
        color="#2b5c8f",
        arrowprops={"arrowstyle": "->", "color": "#2b5c8f", "lw": 0.9},
    )

    ax2.set_xscale("log")
    ax2.set_xticks(xs, LEVEL_LABELS)
    ax2.minorticks_off()
    ax2.set_ylim(0, 106)
    ax2.set_xlabel("Subsample Size (Words)")
    ax2.set_ylabel("Languages Meeting Goal (% of 52)")
    ax2.set_title("How Many Languages Become Accurate Enough?")
    ax2.legend(frameon=True, fontsize=8.0, loc="lower right")

    fig.tight_layout()
    out = plotdir / "02_bias_and_thresholds.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_trajectories_and_outliers(lang_n: list[dict], runs: list[dict]) -> Path:
    """Plot per-replicate slope α funnels (real sentences) and 1k vs 10k vs 50k errors."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    anchors = [
        ("Turkish", "#dd8452"),
        ("Chinese", "#c44e52"),
        ("Hindi", "#8172b3"),
        ("English", "#2b5c8f"),
        ("Czech", "#1b9e77"),
    ]
    full_alpha = {
        r["language"]: r["full_alpha"]
        for r in lang_n
        if r["language"] in dict(anchors)
    }

    rng = random.Random(7)
    xs = [n / 1000 for n in WORD_LEVELS]
    for lang, col in anchors:
        rep_means = []
        for n in WORD_LEVELS:
            vals = [
                r["alpha"]
                for r in runs
                if r["language"] == lang and r["word_target"] == n and r["alpha"] is not None
            ]
            jx = [n / 1000 * (1 + rng.uniform(-0.07, 0.07)) for _ in vals]
            ax1.scatter(jx, vals, s=11, alpha=0.35, color=col)
            rep_means.append(statistics.mean(vals))
        ax1.plot(
            xs,
            rep_means,
            "o-",
            color=col,
            lw=1.8,
            ms=4,
            label=f"{lang} (Full α={full_alpha[lang]:.3f})",
        )
        ax1.axhline(full_alpha[lang], color=col, ls=":", lw=1.0, alpha=0.75)

    ax1.axvline(10, color="#555555", ls="--", lw=1.2, alpha=0.8)
    ax1.set_xscale("log")
    ax1.set_xticks(xs, LEVEL_LABELS)
    ax1.minorticks_off()
    ax1.set_xlabel("Subsample Size (Words)")
    ax1.set_ylabel("Estimated Power-Law Slope α")
    ax1.set_title("Slope α Across 20 Real-Sentence Draws (Dotted = Full Corpus)")
    ax1.legend(frameon=True, fontsize=7.9, loc="lower right")

    by_lang_target = {(r["language"], int(r["word_target"])): r for r in lang_n}
    langs_sorted = sorted(
        {r["language"] for r in lang_n},
        key=lambda l: by_lang_target[(l, 1000)]["alpha_mae"],
    )
    ranks = list(range(1, len(langs_sorted) + 1))

    for n, col, marker, label in (
        (1000, "#c44e52", "o", "1k words"),
        (10000, "#2b5c8f", "s", "10k words"),
        (50000, "#1b9e77", "^", "50k words"),
    ):
        maes = [by_lang_target[(l, n)]["alpha_mae"] for l in langs_sorted]
        ax2.scatter(ranks, maes, s=26, alpha=0.82, color=col, marker=marker, label=label)

    annots_1k = {
        "Hindi": (-48, 2),
        "Ancient_Hebrew": (-96, -8),
        "Romanian": (-68, 6),
    }
    for l, (dx, dy) in annots_1k.items():
        idx = langs_sorted.index(l) + 1
        val = by_lang_target[(l, 1000)]["alpha_mae"]
        ax2.annotate(
            l.replace("_", " "),
            (idx, val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            color="#8c2d04",
            arrowprops={"arrowstyle": "->", "color": "#8c2d04", "lw": 0.7},
        )

    ax2.axhline(0.02, color="#2b5c8f", ls=":", lw=1.2, label="Error = 0.02 target")
    ax2.text(
        1.8,
        0.048,
        "1k Monte Carlo note:\nPersian passes 18/20 (p < 0.05)\nand 13/20 (below 95% range);\n100% pass for all ≥ 3k levels.",
        fontsize=7.8,
        va="top",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff8e7", "edgecolor": "#dd8452"},
    )
    ax2.set_xlabel("52 Languages (Sorted by Slope Error at 1k Words)")
    ax2.set_ylabel("Avg Slope α Error vs. Full Corpus")
    ax2.set_title("Per-Language Slope Error Shrinkage: 1k vs. 10k vs. 50k")
    ax2.legend(frameon=True, fontsize=8.0, loc="upper left")

    fig.tight_layout()
    out = plotdir / "03_trajectories_and_outliers.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    plotdir.mkdir(parents=True, exist_ok=True)
    by_n, lang_n, runs = load_data()
    outs = [
        plot_convergence_errors(by_n, lang_n),
        plot_bias_and_thresholds(by_n, lang_n),
        plot_trajectories_and_outliers(lang_n, runs),
    ]
    for p in outs:
        print("saved:", p.relative_to(projdir))


if __name__ == "__main__":
    main()
