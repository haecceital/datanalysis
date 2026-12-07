import json
import re
from pathlib import Path

absdir = Path(__file__).resolve().parent
trees = absdir.parent / "raw_data" / "ud-2.19" / "ud-treebanks-v2.19"


def mlsearch(pattern, string) -> str:
    return re.search(pattern, string, flags=re.MULTILINE).group(1).strip()


def mlfindall(pattern, string) -> list:
    return re.findall(pattern, string, flags=re.MULTILINE)


info = {}
error = []
for langfolder in sorted(trees.iterdir()):
    if not langfolder.is_dir():
        continue

    lang, treebank = re.search(r"UD_(.*)-(.*)", langfolder.name).groups()

    if lang not in info:
        info[lang] = {"total": 0}

    langd = info[lang]

    treebankd = {}
    langd[treebank] = treebankd

    try:
        readme = next(langfolder.glob("README.*"))
        content = readme.read_text("utf-8").replace("\r", "")

        treebankd["includes"] = mlsearch(r"^Includes text:\s*(.*)", content)
        treebankd["parallel"] = mlsearch(r"^Parallel:\s*(.*)", content)
        treebankd["genre"] = mlsearch(r"^Genre:\s*(.*)", content)
        treebankd["lemmas"] = mlsearch(r"^Lemmas:\s*(.*)", content)
        treebankd["upos"] = mlsearch(r"^UPOS:\s*(.*)", content)
        treebankd["features"] = mlsearch(r"^Features:\s*(.*)", content)
        treebankd["relations"] = mlsearch(r"^Relations:\s*(.*)", content)

        treebankd["total"] = 0
        for conllu in sorted(langfolder.glob("*.conllu")):
            id_cnt = len(mlfindall(r"^#\s*sent_id\s*=\s*", conllu.read_text("utf-8")))

            treebankd[conllu.name.replace(".conllu", "")] = id_cnt
            treebankd["total"] += id_cnt
            langd["total"] += id_cnt
    except Exception as e:
        error.append(f"{langfolder} | {treebank} | {e}")
        info[lang].pop(treebank)
        continue


for k in info:
    info[k] = dict(
        sorted(
            info[k].items(),
            key=lambda x: x[1]["total"] if isinstance(x[1], dict) else float("inf"),
            reverse=True,
        )
    )
info = dict(sorted(info.items(), key=lambda x: x[1]["total"], reverse=True))

(absdir / "info.json").write_text(
    json.dumps(info, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

result = []

result.extend(("error:", *error, ""))

result.extend((f"language count: {len(info)}", ""))

result.extend(
    (
        "languages that have above 1000 sentences:",
        *(
            f"{i + 1}: {lang} - {info[lang]['total']}"
            for i, lang in enumerate(info)
            if info[lang]["total"] >= 1000
        ),
        "",
    )
)

metadataks = (
    "total",
    "includes",
    "parallel",
    "genre",
    "lemmas",
    "upos",
    "features",
    "relations",
)

for lang, langd in info.items():
    result.append(f"==== [{lang}] ====")
    result.extend((f"total: {langd['total']}", ""))
    for treebank, treebankd in langd.items():
        if treebank == "total":
            continue
        result.append(f"[{treebank}]")

        for k in metadataks:
            result.append(f"{k}: {treebankd[k]}")

        result.append("")

result = "\n".join(result)
(absdir / "result.md").write_text(
    result,
    encoding="utf-8",
)
