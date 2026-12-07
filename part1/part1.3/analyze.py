import json
import math
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

abspath = Path(__file__).resolve().parent
projdir = abspath.parents[1]
datadir = abspath / "data"
resdir = abspath / "result"
basecsv = abspath.parent / "part1.1" / "result" / "powerlaw_and_baselines.csv"

sys.path.append(str(projdir))
from part1.toool import dis, mean, proshuffledis, shuffledis
from tool import csvread, csvwrite, readjsonl, safewrite

NS = (1000, 3000, 5000, 10000, 20000, 50000)
MCROUND = 100

CONVERGE_METRICS = (
    ("real", "real_mean", "d_real"),
    ("save_proj", "save_vs_proj_pct", "save_vs_proj_pct"),
    ("alpha", "alpha", "alpha"),
    ("r2", "r2", "r2"),
)


def wls(idxs: list[int], real_dists: list[float], sent_lens: list[int]) -> dict:
    buckets: dict[int, list[float]] = {}
    for i in idxs:
        ln = sent_lens[i]
        if ln < 2:
            continue
        if ln not in buckets:
            buckets[ln] = [0.0, 0]
        buckets[ln][0] += real_dists[i]
        buckets[ln][1] += 1

    pts = [
        (math.log(ln), math.log(total / cnt), cnt)
        for ln, (total, cnt) in buckets.items()
        if cnt > 0 and total > 0
    ]
    if len(pts) < 2:
        return {"len_bins": len(pts), "a": None, "alpha": None, "r2": None}

    total_w = sum(w for _, _, w in pts)
    x_bar = sum(w * x for x, _, w in pts) / total_w
    y_bar = sum(w * y for _, y, w in pts) / total_w
    sxx = sum(w * (x - x_bar) ** 2 for x, _, w in pts)
    if sxx == 0:
        return {"len_bins": len(pts), "a": None, "alpha": None, "r2": None}

    sxy = sum(w * (x - x_bar) * (y - y_bar) for x, y, w in pts)
    syy = sum(w * (y - y_bar) ** 2 for _, y, w in pts)

    alpha = sxy / sxx
    intercept = y_bar - alpha * x_bar
    sse = sum(w * (y - (alpha * x + intercept)) ** 2 for x, y, w in pts)
    r2 = 1.0 - sse / syy if syy > 0 else 0.0

    return {
        "len_bins": len(pts),
        "a": math.exp(intercept),
        "alpha": alpha,
        "r2": r2,
    }


def summarize(samples: list[float], real_mean: float, prefix: str) -> dict:
    samples.sort()
    n = len(samples)
    m = mean(samples)
    sd = statistics.stdev(samples) if n >= 2 else 0.0
    qs = statistics.quantiles(samples, n=40)
    cnt = sum(x <= real_mean for x in samples)
    return {
        f"{prefix}_mean": m,
        f"{prefix}_std": sd,
        f"{prefix}_low": qs[0],
        f"{prefix}_high": qs[-1],
        f"{prefix}_count": cnt,
        f"{prefix}_p": (cnt + 1) / (n + 1),
        f"{prefix}_z": (real_mean - m) / sd if sd > 0 else None,
    }


def loop(langdir: Path, mc_round: int = MCROUND) -> list[dict]:
    t0 = time.perf_counter()
    lang = langdir.name
    random.seed(f"mc13-{lang}")

    sents = readjsonl(langdir / "sents.jsonl")
    real_dists = [dis(s) for s in sents]
    sent_lens = [len(s) for s in sents]

    rows = []
    for n in NS:
        lines = [
            ln
            for ln in (langdir / f"sents_{n}.index").read_text("utf-8").splitlines()
            if ln.strip()
        ]
        for rep, line in enumerate(lines, start=1):
            idxs = [int(x) for x in line.split("/") if x]
            sub_sents = [sents[i] for i in idxs]
            real_mean = sum(real_dists[i] for i in idxs) / len(idxs)
            fit = wls(idxs, real_dists, sent_lens)

            free = [mean(map(shuffledis, sub_sents)) for _ in range(mc_round)]
            proj = [mean(map(proshuffledis, sub_sents)) for _ in range(mc_round)]
            free_stats = summarize(free, real_mean, "free")
            proj_stats = summarize(proj, real_mean, "proj")

            free_mean = free_stats["free_mean"]
            proj_mean = proj_stats["proj_mean"]
            rows.append(
                {
                    "language": lang,
                    "word_target": n,
                    "rep": rep,
                    "sents_n": len(idxs),
                    "words_n": sum(sent_lens[i] for i in idxs),
                    "real_mean": real_mean,
                    **free_stats,
                    **proj_stats,
                    "real_over_free": real_mean / free_mean,
                    "real_over_proj": real_mean / proj_mean,
                    "save_vs_free_pct": (free_mean - real_mean) / free_mean * 100,
                    "save_vs_proj_pct": (proj_mean - real_mean) / proj_mean * 100,
                    **fit,
                }
            )

    print(f"finish {lang} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return rows


def metric_convergence(vals: list[float | None], full_val: float, prefix: str) -> dict:
    valid = [v for v in vals if v is not None]
    if not valid:
        return {
            f"{prefix}_mean": None,
            f"{prefix}_std": None,
            f"{prefix}_iqr": None,
            f"{prefix}_mae": None,
            f"{prefix}_bias": None,
        }

    m = statistics.mean(valid)
    sd = statistics.stdev(valid) if len(valid) >= 2 else 0.0
    if len(valid) >= 4:
        qs = statistics.quantiles(valid, n=4)
        iqr = qs[2] - qs[0]
    else:
        iqr = max(valid) - min(valid)

    return {
        f"{prefix}_mean": m,
        f"{prefix}_std": sd,
        f"{prefix}_iqr": iqr,
        f"{prefix}_mae": statistics.mean(abs(v - full_val) for v in valid),
        f"{prefix}_bias": m - full_val,
    }


def summarize_lang_n(runs: list[dict], base_map: dict[str, dict]) -> list[dict]:
    grouped: dict[tuple[str, int], list[dict]] = {}
    for r in runs:
        grouped.setdefault((r["language"], r["word_target"]), []).append(r)

    rows = []
    for (lang, n), grp in sorted(grouped.items()):
        full = base_map[lang]
        row = {
            "language": lang,
            "word_target": n,
            "reps": len(grp),
            "sents_mean": statistics.mean(r["sents_n"] for r in grp),
            "words_mean": statistics.mean(r["words_n"] for r in grp),
            "alpha_valid_n": sum(r["alpha"] is not None for r in grp),
            "free_pass_rate": sum(r["free_p"] < 0.05 for r in grp) / len(grp),
            "proj_pass_rate": sum(r["proj_p"] < 0.05 for r in grp) / len(grp),
            "proj_ci_pass_rate": sum(r["real_mean"] < r["proj_low"] for r in grp)
            / len(grp),
        }
        for prefix, run_key, full_key in CONVERGE_METRICS:
            full_val = float(full[full_key])
            row[f"full_{prefix}"] = full_val
            row.update(metric_convergence([r[run_key] for r in grp], full_val, prefix))
        rows.append(row)
    return rows


def summarize_by_n(lang_n_rows: list[dict]) -> list[dict]:
    by_n: dict[int, list[dict]] = {}
    for r in lang_n_rows:
        by_n.setdefault(r["word_target"], []).append(r)

    summary = []
    for n in NS:
        grp = by_n.get(n, [])
        if not grp:
            continue
        row: dict = {
            "word_target": n,
            "langs": len(grp),
            "free_pass_rate_mean": statistics.mean(r["free_pass_rate"] for r in grp),
            "proj_pass_rate_mean": statistics.mean(r["proj_pass_rate"] for r in grp),
            "proj_ci_pass_rate_mean": statistics.mean(
                r["proj_ci_pass_rate"] for r in grp
            ),
            "proj_all_pass_langs": sum(r["proj_pass_rate"] == 1.0 for r in grp),
        }
        for prefix, _, _ in CONVERGE_METRICS:
            for stat_name in ("std", "iqr", "mae", "bias"):
                vals = [
                    r[f"{prefix}_{stat_name}"]
                    for r in grp
                    if r[f"{prefix}_{stat_name}"] is not None
                ]
                row[f"{prefix}_{stat_name}_mean"] = (
                    statistics.mean(vals) if vals else None
                )
                row[f"{prefix}_{stat_name}_median"] = (
                    statistics.median(vals) if vals else None
                )
            abs_biases = [
                abs(r[f"{prefix}_bias"]) for r in grp if r[f"{prefix}_bias"] is not None
            ]
            row[f"{prefix}_abs_bias_mean"] = (
                statistics.mean(abs_biases) if abs_biases else None
            )
            row[f"{prefix}_abs_bias_median"] = (
                statistics.median(abs_biases) if abs_biases else None
            )

        alpha_maes = [r["alpha_mae"] for r in grp if r["alpha_mae"] is not None]
        row["alpha_mae_lt_005_langs"] = sum(v < 0.05 for v in alpha_maes)
        row["alpha_mae_lt_003_langs"] = sum(v < 0.03 for v in alpha_maes)
        row["alpha_mae_lt_002_langs"] = sum(v < 0.02 for v in alpha_maes)
        summary.append(row)
    return summary


def format_rows(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        formatted = {}
        for k, v in row.items():
            if v is None:
                formatted[k] = ""
            elif isinstance(v, float):
                formatted[k] = round(v, 6)
            else:
                formatted[k] = v
        out.append(formatted)
    return out


def round_nested(obj):
    if isinstance(obj, list):
        return [round_nested(x) for x in obj]
    if isinstance(obj, dict):
        return {k: round_nested(v) for k, v in obj.items()}
    if isinstance(obj, float):
        return round(obj, 6)
    return obj


def main() -> None:
    base_map = {r["language"]: r for r in csvread(basecsv)}
    langiter = sorted(p for p in datadir.iterdir() if p.is_dir())

    with ProcessPoolExecutor() as executor:
        per_lang = list(executor.map(loop, langiter, chunksize=1))

    runs = [r for grp in per_lang for r in grp]
    lang_n_rows = summarize_lang_n(runs, base_map)
    by_n_rows = summarize_by_n(lang_n_rows)

    runs_csv = format_rows(runs)
    lang_n_csv = format_rows(lang_n_rows)
    by_n_csv = format_rows(by_n_rows)

    csvwrite(resdir / "runs.csv", runs_csv, list(runs_csv[0].keys()))
    csvwrite(resdir / "summary_by_lang_n.csv", lang_n_csv, list(lang_n_csv[0].keys()))
    csvwrite(resdir / "summary_by_n.csv", by_n_csv, list(by_n_csv[0].keys()))

    summary_json = round_nested(by_n_rows)
    safewrite(
        resdir / "summary_by_n.json",
        json.dumps(summary_json, ensure_ascii=False, indent=2),
    )
    print(json.dumps(summary_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
