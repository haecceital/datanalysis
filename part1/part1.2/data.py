import random
import sys
from pathlib import Path

abspath = Path(__file__).resolve().parent
projdir = abspath.parents[1]
data = projdir / "data_wash" / "results"
random.seed("language")

sys.path.append(str(projdir))
from tool import csvread, fmap, jsonl, lfilter, readjsonl, safewrite

SENTENCE_N = 3000

skiptb = [
    "UD_Chinese-GSDSimp",
    "UD_Japanese-PUDLUW",
    "UD_Japanese-GSDLUW",
    "UD_Japanese-BCCWJLUW",
]


langfeatures = csvread(data / "language_features.csv")
treebankmeta = csvread(data / "treebanks_meta.csv")

usablelangs = lfilter(
    lambda x: x["pass_10k_words"] == "True" and x["exclude_reason"] == "",
    langfeatures,
)

usabletbs = fmap(
    lambda x: x["treebank"],
    lfilter(
        lambda x: (
            x["genre"] != "learner-essays"
            and x["treebank"]
            and x["exclude"] == ""
            and x["treebank"] not in skiptb
        ),
        treebankmeta,
    ),
)
usabletbs = set(usabletbs)


esp = lfilter(lambda x: x["is_esperanto"] == "True", langfeatures)[0]

result = abspath / "data"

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

    if len(tbsents) > 3000:
        tbsents = random.sample(tbsents, k=SENTENCE_N)

    safewrite(result / lang / "sent.jsonl", "\n".join(map(jsonl, tbsents)))
    print(f"finifsh {lang}")

espsents = []
for esptb in esp["treebanks"].split(";"):
    if esptb not in usabletbs:
        continue
    espsents.extend(readjsonl(data / "treebanks" / esptb / "result.jsonl"))

safewrite(result / "Esperanto" / "sent.jsonl", "\n".join(map(jsonl, espsents)))
print("finish Esperanto")
