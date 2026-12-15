import random
import sys
from pathlib import Path

abspath = Path(__file__).resolve().parent
projdir = abspath.parents[1]
datadir = projdir / "data_wash" / "result"
random.seed("language")

sys.path.append(str(projdir))
from tool import csvread, fmap, jsonl, lfilter, readjsonl, safewrite

skiptb = [
    "UD_Chinese-GSDSimp",
    "UD_Japanese-PUDLUW",
    "UD_Japanese-GSDLUW",
    "UD_Japanese-BCCWJLUW",
]


langfeatures = csvread(datadir / "language_features.csv")
treebankmeta = csvread(datadir / "treebanks_meta.csv")

usablelangs = lfilter(
    lambda x: int(x["usable_clean_words"]) >= 100000 and x["exclude_reason"] == "",
    langfeatures,
)

usabletbs = fmap(
    lambda x: x["treebank"],
    lfilter(
        lambda x: (
            x["genre"] != "learner-essays"
            and x["treebank"] not in skiptb
            and x["exclude"] == ""
        ),
        treebankmeta,
    ),
)
usabletbs = set(usabletbs)


def choice(sents: list[list], wordcnt: int) -> tuple[str, int]:
    idxs = list(range(len(sents)))
    random.shuffle(idxs)
    result = []
    words = 0
    for i in idxs:
        result.append(i)
        words += len(sents[i])
        if words >= wordcnt:
            break

    return "/".join(map(str, result))


result = abspath / "data"
ns = (1000, 3000, 5000, 10000, 20000, 50000)
R = 20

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
    safewrite(result / lang / "sents.jsonl", "\n".join(map(jsonl, tbsents)))

    for n in ns:
        content = []
        for r in range(R):
            content.append(choice(tbsents, n))

        safewrite(result / lang / f"sents_{n}.index", "\n".join(content))

    print(f"finish {lang}")
