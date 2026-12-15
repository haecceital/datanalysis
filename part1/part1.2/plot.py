import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

abspath = Path(__file__).resolve().parent
projdir = abspath.parents[1]
resdir = abspath / "result"
plotdir = resdir / "plots"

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


def load_data() -> list[dict]:
    """Load Monte Carlo summary records and compute projective savings percentage."""
    raw = json.loads((resdir / "data.json").read_text("utf-8"))
    rows = []
    for lang, vals in raw.items():
        save_proj = (vals["proj_mean"] - vals["real_mean"]) / vals["proj_mean"] * 100
        rows.append({"language": lang, "save_proj_pct": save_proj, **vals})
    return rows


def plot_montecarlo_intervals(rows: list[dict]) -> Path:
    """Plot real distances vs 95% projective Monte Carlo ranges without zig-zag connectors."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    by_real = sorted(rows, key=lambda r: r["real_mean"])
    xs = list(range(1, len(by_real) + 1))
    reals = [r["real_mean"] for r in by_real]
    proj_m = [r["proj_mean"] for r in by_real]
    proj_lo = [r["proj_low"] for r in by_real]
    proj_hi = [r["proj_high"] for r in by_real]
    free_m = [r["free_mean"] for r in by_real]

    for x, r_val, p_val in zip(xs, reals, proj_m):
        ax1.plot([x, x], [r_val, p_val], color="#bbbbbb", lw=0.7, zorder=1)

    ax1.errorbar(
        xs,
        proj_m,
        yerr=[
            [p - lo for p, lo in zip(proj_m, proj_lo)],
            [hi - p for p, hi in zip(proj_m, proj_hi)],
        ],
        fmt="o",
        ms=2.8,
        color="#1b9e77",
        ecolor="#1b9e77",
        elinewidth=1.0,
        capsize=1.2,
        alpha=0.85,
        zorder=3,
        label="Projective Random (95% Range)",
    )
    ax1.scatter(
        xs,
        free_m,
        marker="D",
        s=11,
        color="#d95f02",
        alpha=0.72,
        zorder=2,
        label="Free Random Mean",
    )
    ax1.scatter(
        xs,
        reals,
        s=16,
        color="#2b5c8f",
        zorder=4,
        label="Real Language Mean",
    )

    esp_idx = next(i for i, r in enumerate(by_real, 1) if r["language"] == "Esperanto")
    esp = by_real[esp_idx - 1]
    ax1.errorbar(
        [esp_idx],
        [esp["proj_mean"]],
        yerr=[[esp["proj_mean"] - esp["proj_low"]], [esp["proj_high"] - esp["proj_mean"]]],
        fmt="o",
        ms=5,
        color="#c44e52",
        ecolor="#c44e52",
        elinewidth=2.0,
        capsize=4,
        zorder=6,
    )
    ax1.scatter(
        [esp_idx],
        [esp["real_mean"]],
        marker="*",
        s=150,
        color="#e6ab02",
        edgecolors="#8c2d04",
        linewidths=0.9,
        zorder=7,
        label=f"Esperanto ({esp['sents_n']} sents)",
    )
    ax1.annotate(
        f"Esperanto ({esp['sents_n']} sents)\nReal {esp['real_mean']:.2f} vs. Random {esp['proj_mean']:.2f}",
        (esp_idx, esp["proj_high"]),
        xytext=(-48, 36),
        textcoords="offset points",
        fontsize=7.9,
        color="#8c2d04",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff8e7", "edgecolor": "#dd8452"},
        arrowprops={"arrowstyle": "->", "color": "#8c2d04", "lw": 0.9},
    )

    ax1.set_xlabel("103 Languages (Sorted by Real Mean Distance)")
    ax1.set_ylabel("Mean Dependency Distance (Words)")
    ax1.set_title("Real Distance vs. 1,000 Random Runs (103/103 Below 95% Range)")
    ax1.legend(frameon=True, fontsize=8.0, loc="upper left")

    picked_names = list(
        dict.fromkeys(
            [
                "Khoekhoe",
                "Akkadian",
                "Uyghur",
                "Uzbek",
                "Japanese",
                "Turkish",
                "Chinese",
                "Czech",
                "German",
                "English",
                "French",
                "Latin",
                "Esperanto",
                "Classical_Chinese",
                "Spanish",
                "Catalan",
                "Arabic",
            ]
        )
    )
    by_lang = {r["language"]: r for r in rows}
    sub = sorted(
        (by_lang[name] for name in picked_names if name in by_lang),
        key=lambda r: r["proj_mean"] - r["real_mean"],
    )

    ys = list(range(len(sub)))
    ax2.errorbar(
        [r["proj_mean"] for r in sub],
        ys,
        xerr=[
            [r["proj_mean"] - r["proj_low"] for r in sub],
            [r["proj_high"] - r["proj_mean"] for r in sub],
        ],
        fmt="o",
        ms=4.5,
        color="#1b9e77",
        ecolor="#1b9e77",
        elinewidth=1.6,
        capsize=3,
        label="Projective Random (2.5–97.5%)",
    )
    ax2.scatter(
        [r["real_mean"] for r in sub],
        ys,
        s=42,
        color="#2b5c8f",
        zorder=5,
        label="Real Language",
    )
    ax2.scatter(
        [r["free_mean"] for r in sub],
        ys,
        marker="D",
        s=26,
        color="#d95f02",
        alpha=0.85,
        label="Free Random",
    )
    for y, r in zip(ys, sub):
        ax2.plot([r["real_mean"], r["proj_mean"]], [y, y], color="#888888", lw=0.9, zorder=2)

    ylabels = [f"{r['language'].replace('_', ' ')} ({r['sents_n']})" for r in sub]
    ax2.set_yticks(ys, ylabels, fontsize=8.2)
    for tick, r in zip(ax2.get_yticklabels(), sub):
        if r["language"] == "Esperanto":
            tick.set_color("#c44e52")
            tick.set_fontweight("bold")
    ax2.set_xlabel("Mean Dependency Distance (Words)")
    ax2.set_title("Selected Languages & Esperanto (Sentences in Parentheses)")
    ax2.legend(frameon=True, fontsize=8.0, loc="lower right")

    fig.tight_layout()
    out = plotdir / "01_montecarlo_intervals.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_savings_and_uncertainty(rows: list[dict]) -> Path:
    """Plot % distance saved vs projective baseline and null SD vs sentence sample size."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    by_save = sorted(rows, key=lambda r: r["save_proj_pct"])
    esp = next(r for r in by_save if r["language"] == "Esperanto")

    groups = [
        ("3,000 sents", "#1b9e77", "o", [i for i, r in enumerate(by_save, 1) if r["sents_n"] == 3000]),
        (
            "< 3,000 sents (Natural)",
            "#7570b3",
            "^",
            [i for i, r in enumerate(by_save, 1) if r["sents_n"] < 3000 and r["language"] != "Esperanto"],
        ),
    ]
    for label, col, marker, idxs in groups:
        ax1.scatter(
            idxs,
            [by_save[i - 1]["save_proj_pct"] for i in idxs],
            s=28,
            alpha=0.82,
            color=col,
            marker=marker,
            label=f"{label} ({len(idxs)})",
        )

    esp_rank = next(i for i, r in enumerate(by_save, 1) if r["language"] == "Esperanto")
    ax1.scatter(
        [esp_rank],
        [esp["save_proj_pct"]],
        s=155,
        color="#e6ab02",
        edgecolors="#8c2d04",
        marker="*",
        zorder=6,
        label=f"Esperanto ({esp['sents_n']} sents)",
    )

    annots_save = {
        "Khoekhoe": (18, 2),
        "Akkadian": (26, -12),
        "Esperanto": (-72, 20),
        "Galician": (-90, -10),
        "Arabic": (-76, 5),
    }
    for i, r in enumerate(by_save, 1):
        if r["language"] in annots_save:
            dx, dy = annots_save[r["language"]]
            ax1.annotate(
                f"{r['language']} ({r['save_proj_pct']:.1f}%)",
                (i, r["save_proj_pct"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.7},
            )

    ax1.set_ylim(-2, 52)
    ax1.set_xlabel("103 Languages (Sorted by % Distance Saved)")
    ax1.set_ylabel("Distance Saved vs. Projective Random (%)")
    ax1.set_title("How Much Shorter Is Real Language? (All 103 Significant, p < 0.001)")
    ax1.legend(frameon=True, fontsize=8.2, loc="upper left")

    ns_full = [r["sents_n"] for r in rows if r["sents_n"] == 3000]
    sd_full = [r["proj_std"] for r in rows if r["sents_n"] == 3000]
    ns_sub = [r["sents_n"] for r in rows if r["sents_n"] < 3000 and r["language"] != "Esperanto"]
    sd_sub = [r["proj_std"] for r in rows if r["sents_n"] < 3000 and r["language"] != "Esperanto"]

    ax2.scatter(ns_full, sd_full, s=26, alpha=0.65, color="#1b9e77", label=f"3,000 sents ({len(ns_full)})")
    ax2.scatter(
        ns_sub, sd_sub, s=34, alpha=0.82, color="#7570b3", marker="^", label=f"< 3,000 sents ({len(ns_sub)})"
    )
    ax2.scatter(
        [esp["sents_n"]],
        [esp["proj_std"]],
        s=155,
        color="#e6ab02",
        edgecolors="#8c2d04",
        marker="*",
        zorder=6,
        label=f"Esperanto ({esp['sents_n']} sents)",
    )

    c_fit = sum(r["proj_std"] * math.sqrt(r["sents_n"]) for r in rows) / len(rows)
    n_grid = [120 + i * 25 for i in range(118)]
    ax2.plot(
        n_grid,
        [c_fit / math.sqrt(n) for n in n_grid],
        "k--",
        lw=1.1,
        alpha=0.65,
        label=f"Theory curve: ~ {c_fit:.2f} / √n",
    )

    for name, dx, dy in (("Esperanto", 14, -4), ("Tangut", 12, 8), ("Low_Saxon", 10, 12)):
        r = next(x for x in rows if x["language"] == name)
        ax2.annotate(
            f"{name.replace('_', ' ')} (n={r['sents_n']}, SD={r['proj_std']:.3f})",
            (r["sents_n"], r["proj_std"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.7},
        )

    ax2.set_xlabel("Number of Sentences Tested (n)")
    ax2.set_ylabel("Spread Across 1,000 Random Runs (SD)")
    ax2.set_title("Smaller Corpora Have Much Larger Random Fluctuation")
    ax2.legend(frameon=True, fontsize=8.2, loc="upper right")

    fig.tight_layout()
    out = plotdir / "02_savings_and_uncertainty.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    plotdir.mkdir(parents=True, exist_ok=True)
    rows = load_data()
    outs = [
        plot_montecarlo_intervals(rows),
        plot_savings_and_uncertainty(rows),
    ]
    for p in outs:
        print("saved:", p.relative_to(projdir))


if __name__ == "__main__":
    main()
