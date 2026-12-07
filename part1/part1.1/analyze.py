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


def wls(len_map: dict[str, list]) -> dict:
    pts = [
        (math.log(int(n)), math.log(val[0]), int(val[1]))
        for n, val in len_map.items()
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

    body = [
        (math.log(int(n)), math.log(val[0]))
        for n, val in len_map.items()
        if 2 <= int(n) <= 50 and val[0] > 0 and int(val[1]) >= 10
    ]
    if len(body) >= 2:
        reg = statistics.linear_regression([x for x, _ in body], [y for _, y in body])
        alpha_body = reg.slope
        a_body = math.exp(reg.intercept)
    else:
        alpha_body = None
        a_body = None

    return {
        "total_sents": total_w,
        "len_bins": len(pts),
        "a": round(math.exp(intercept), 6),
        "alpha": round(alpha, 6),
        "r2": round(r2, 6),
        "a_body": round(a_body, 6) if a_body is not None else "",
        "alpha_body": round(alpha_body, 6) if alpha_body is not None else "",
    }


def stats(d_real: float, d_free: float, d_proj: float) -> dict:
    gap_total = d_free - d_real
    gap_free_proj = d_free - d_proj
    gap_proj_real = d_proj - d_real
    return {
        "d_real": round(d_real, 6),
        "d_free": round(d_free, 6),
        "d_proj": round(d_proj, 6),
        "real_over_free": round(d_real / d_free, 6),
        "real_over_proj": round(d_real / d_proj, 6),
        "proj_over_free": round(d_proj / d_free, 6),
        "save_vs_free_pct": round((d_free - d_real) / d_free * 100, 3),
        "save_vs_proj_pct": round((d_proj - d_real) / d_proj * 100, 3),
        "proj_share_of_gap_pct": (
            round(gap_free_proj / gap_total * 100, 3) if gap_total else 0.0
        ),
        "min_share_of_gap_pct": (
            round(gap_proj_real / gap_total * 100, 3) if gap_total else 0.0
        ),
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
        "n": n,
        "wins": wins,
        "mean_diff": round(mean_d, 6),
        "stdev_diff": round(sd_d, 6),
        "t_stat": round(t_stat, 4),
        "cohens_dz": round(cohens_dz, 4),
        "sign_test_p": p_sign,
    }


avgdata = json.loads((abspath / "data" / "avg.json").read_text("utf-8"))
lendata = json.loads((abspath / "data" / "len.json").read_text("utf-8"))

rows = []
for lang in avgdata:
    d_real, d_free, d_proj = avgdata[lang]
    fit = wls(lendata[lang])
    base = stats(d_real, d_free, d_proj)
    rows.append({"language": lang, **base, **fit})

rows.sort(key=lambda r: r["alpha"], reverse=True)

fields = [
    "language",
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
    "a_body",
    "alpha_body",
]
csvwrite(resdir / "powerlaw_and_baselines.csv", rows, fields)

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
    "corr_real_vs_free": round(statistics.correlation(reals, frees), 4),
    "corr_real_vs_proj": round(statistics.correlation(reals, projs), 4),
    "paired_real_vs_free": paired(reals, frees),
    "paired_real_vs_proj": paired(reals, projs),
    "paired_proj_vs_free": paired(projs, frees),
}

safewrite(resdir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps(summary, ensure_ascii=False, indent=2))
