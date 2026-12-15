import json
import math
import statistics
import sys
from pathlib import Path

abspath = Path(__file__).resolve().parent
projdir = abspath.parents[1]
resdir = abspath / "result"

sys.path.append(str(projdir))
from tool import csvwrite, fmap, lfilter, safewrite


# weighted least squares
def wls(data: dict[str, list]) -> dict:
    pts = [
        (math.log(int(n)), math.log(val[0]), int(val[1]))
        for n, val in data.items()
        if int(n) >= 2 and val[0] > 0 and val[1] > 0
    ]
    total_w = sum(w for _, _, w in pts)
    x_bar = sum(w * x for x, _, w in pts) / total_w
    y_bar = sum(w * y for _, y, w in pts) / total_w

    sxx = sum(w * (x - x_bar) ** 2 for x, _, w in pts)
    sxy = sum(w * (x - x_bar) * (y - y_bar) for x, y, w in pts)
    syy = sum(w * (y - y_bar) ** 2 for _, y, w in pts)

    alpha = sxy / sxx
    intercept = y_bar - alpha * x_bar
    sse = sum(w * (y - (alpha * x + intercept)) ** 2 for x, y, w in pts)
    r2 = 1.0 - sse / syy if syy > 0 else 0.0

    return {
        "total_sents": total_w,
        "a": round(math.exp(intercept), 6),
        "alpha": round(alpha, 6),
        "r2": round(r2, 6),
    }


def build(d_real: float, d_free: float, d_proj: float) -> dict:
    return {
        "d_real": round(d_real, 6),
        "d_free": round(d_free, 6),
        "d_proj": round(d_proj, 6),
        "save_vs_free_pct": round((d_free - d_real) / d_free * 100, 6),
        "save_vs_proj_pct": round((d_proj - d_real) / d_proj * 100, 6),
    }


def paired(xs: list[float], ys: list[float]) -> dict:
    diffs = fmap(lambda a, b: b - a, xs, ys)
    n = len(diffs)

    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs)
    se_d = sd_d / math.sqrt(n)
    t_stat = mean_d / se_d
    cohens_dz = mean_d / sd_d
    wins = len(lfilter(lambda d: d > 0, diffs))
    p_sign = sum(math.comb(n, k) for k in range(wins, n + 1)) * (0.5**n)
    return {
        "mean_diff": round(mean_d, 6),
        "stdev_diff": round(sd_d, 6),
        "t_stat": round(t_stat, 4),
        "cohens_dz": round(cohens_dz, 4),
        "sign_test_p": p_sign,
    }


meansdata = json.loads((abspath / "data" / "means.json").read_text("utf-8"))
sentsdata = json.loads((abspath / "data" / "sents.json").read_text("utf-8"))

rows = []
for lang in meansdata:
    d_real, d_free, d_proj = meansdata[lang]
    rows.append(
        {"language": lang, **build(d_real, d_free, d_proj), **wls(sentsdata[lang])}
    )

rows.sort(key=lambda r: r["alpha"], reverse=True)

fields = [
    "language",
    "total_sents",
    "d_real",
    "d_free",
    "d_proj",
    "save_vs_free_pct",
    "save_vs_proj_pct",
    "a",
    "alpha",
    "r2",
]
csvwrite(resdir / "values.csv", rows, fields)

reals = [r["d_real"] for r in rows]
frees = [r["d_free"] for r in rows]
projs = [r["d_proj"] for r in rows]
alphas = [r["alpha"] for r in rows]
r2s = [r["r2"] for r in rows]

summary = {
    "language_count": len(rows),
    "alpha_stats": {
        "mean": round(statistics.mean(alphas), 4),
        "median": round(statistics.median(alphas), 4),
        "stdev": round(statistics.stdev(alphas), 4),
        "min": (rows[-1]["language"], rows[-1]["alpha"]),
        "max": (rows[0]["language"], rows[0]["alpha"]),
    },
    "r2_stats": {
        "mean": round(statistics.mean(r2s), 4),
        "median": round(statistics.median(r2s), 4),
        "min": round(min(r2s), 4),
    },
    "mean_save_vs_free_pct": round(
        statistics.mean(r["save_vs_free_pct"] for r in rows), 3
    ),
    "mean_save_vs_proj_pct": round(
        statistics.mean(r["save_vs_proj_pct"] for r in rows), 3
    ),
    "paired_real_vs_free": paired(reals, frees),
    "paired_real_vs_proj": paired(reals, projs),
}

safewrite(resdir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
