import json
import sys
from functools import reduce
from pathlib import Path

abspath = Path(__file__).resolve().parent
projdir = abspath.parent
data = projdir / "data_wash" / "results"

sys.path.append(str(abspath.parent))
from toool import dis, mean, proshuffledis, shuffledis

from tool import csvread, fmap, lfilter, readjsonl, safewrite

skiptb = [
    "UD_Chinese-GSDSimp",
    "UD_Japanese-PUDLUW",
    "UD_Japanese-GSDLUW",
    "UD_Japanese-BCCWJLUW",
]


usablelangs = lfilter(
    lambda x: x["pass_10k_words"] == "True" and x["exclude_reason"] == "",
    csvread(data / "language_features.csv"),
)

usabletbs = set(
    fmap(
        lambda x: x["treebank"],
        lfilter(
            lambda x: x["genre"] != "learner-essays" and x["treebank"] not in skiptb,
            csvread(data / "treebanks_meta.csv"),
        ),
    )
)

allavg = {}
sentlen = {}


def calen(acc, x):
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
            data / "treebanks" / tb / "result.jsonl"
            for tb in row["treebanks"].split(";")
            if tb in usabletbs
        ),
    )
    tbsents = [x for xs in tbsents for x in xs]

    tmp = reduce(calen, tbsents, {})

    sentlen[lang] = {k: [tmp[k][0] / tmp[k][1], tmp[k][1]] for k in sorted(tmp)}
    allavg[lang] = (
        mean(map(dis, tbsents)),
        mean(map(shuffledis, tbsents)),
        mean(map(proshuffledis, tbsents)),
    )


safewrite(
    abspath / "data" / "mean.json", json.dumps(allavg, ensure_ascii=False, indent=2)
)
safewrite(
    abspath / "data" / "sents.json", json.dumps(sentlen, ensure_ascii=False, indent=2)
)
