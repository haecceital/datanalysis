import json
import sys
from functools import reduce
from pathlib import Path

abspath = Path(__file__).resolve().parent
projdir = abspath.parents[1]
datadir = projdir / "data_wash" / "result"
resdir = abspath / "data"

sys.path.append(str(projdir))
from part1.toool import dis, mean, proshuffledis, shuffledis
from tool import csvread, fmap, lfilter, readjsonl, safewrite

skiptb = [
    "UD_Chinese-GSDSimp",
    "UD_Japanese-PUDLUW",
    "UD_Japanese-GSDLUW",
    "UD_Japanese-BCCWJLUW",
]


usablelangs = lfilter(
    lambda x: x["pass_10k_words"] == "True" and x["exclude_reason"] == "",
    csvread(datadir / "language_features.csv"),
)

usabletbs = set(
    fmap(
        lambda x: x["treebank"],
        lfilter(
            lambda x: (
                x["genre"] != "learner-essays"
                and x["treebank"] not in skiptb
                and x["exclude"] == ""
            ),
            csvread(datadir / "treebanks_meta.csv"),
        ),
    )
)

means = {}
sents = {}


def paired(acc, x):
    lx = len(x)
    if lx not in acc:
        acc[lx] = [0, 0]
    acc[lx][0] += dis(x)
    acc[lx][1] += 1
    return acc


for row in usablelangs:
    lang = row["language"]
    tbsents = fmap(
        readjsonl,
        (
            datadir / "treebanks" / tb / "result.jsonl"
            for tb in row["treebanks"].split(";")
            if tb in usabletbs
        ),
    )
    tbsents = [x for xs in tbsents for x in xs]

    tmp = reduce(paired, tbsents, {})

    sents[lang] = {k: [tmp[k][0] / tmp[k][1], tmp[k][1]] for k in sorted(tmp)}
    means[lang] = (
        mean(map(dis, tbsents)),
        mean(map(shuffledis, tbsents)),
        mean(map(proshuffledis, tbsents)),
    )
    print(f"finish {lang}")


safewrite(resdir / "means.json", json.dumps(means, ensure_ascii=False, indent=2))
safewrite(resdir / "sents.json", json.dumps(sents, ensure_ascii=False, indent=2))
