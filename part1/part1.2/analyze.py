import json
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

abspath = Path(__file__).resolve().parent
projdir = abspath.parents[1]

sys.path.append(str(projdir))
from part1.toool import dis, mean, proshuffledis, shuffledis
from tool import readjsonl, safewrite

MCROUND = 1000


def summarize(samples: list[float], real_mean: float, prefix: str) -> dict:
    samples.sort()
    n = len(samples)
    m = mean(samples)
    sd = statistics.stdev(samples)
    cnt = sum(x <= real_mean for x in samples)
    return {
        f"{prefix}_mean": m,
        f"{prefix}_std": sd,
        f"{prefix}_low": samples[max(0, int(n * 0.025) - 1)],
        f"{prefix}_high": samples[max(0, int(n * 0.975) - 1)],
        f"{prefix}_count": cnt,
        f"{prefix}_p": (cnt + 1) / (n + 1),
    }


def loop(langpath: Path) -> tuple[str, dict]:
    t0 = time.perf_counter()
    random.seed(f"mc-{langpath.name}")
    sents = list(readjsonl(langpath / "sent.jsonl"))

    real_mean = mean(map(dis, sents))
    free = [mean(map(shuffledis, sents)) for _ in range(MCROUND)]
    proj = [mean(map(proshuffledis, sents)) for _ in range(MCROUND)]

    dct = {
        "sents_n": len(sents),
        "real_mean": real_mean,
        **summarize(free, real_mean, "free"),
        **summarize(proj, real_mean, "proj"),
    }
    print(f"finish {langpath.name} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return langpath.name, dct


if __name__ == "__main__":
    langiter = sorted((abspath / "data").iterdir())
    with ProcessPoolExecutor() as executor:
        MCresult = dict(executor.map(loop, langiter, chunksize=1))

    safewrite(
        abspath / "result" / "data.json",
        json.dumps(MCresult, ensure_ascii=False, indent=2),
    )
