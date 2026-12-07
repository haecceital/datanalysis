import re
import sys
from operator import add
from pathlib import Path

import yaml

abspath = Path(__file__).resolve().parent
projdir = abspath.parent
trees = abspath.parent / "raw_data" / "ud-2.19" / "ud-treebanks-v2.19"

sys.path.append(str(abspath.parent))
from tool import csvread, csvwrite, fmap, jsonl, lfilter, safewrite

metakeys = [
    "treebank",
    "lang",
    "treebank_code",
    "clean_sents",
    "clean_words",
    "feats_words",
    "feats_rate",
    "genre",
    "includes_text",
    "parallel",
    "lemmas",
    "upos",
    "features",
    "relations",
    "exclude",
    "path",
]
langkeys = [
    "language",
    "lcode",
    "iso3",
    "family",
    "genus",
    "glottocode",
    "glottolog_family",
    "glottolog_lineage",
    "wals_id",
    "wals_name",
    "wals_family",
    "wals_genus",
    "wals_order",
    "wals_order_source",
    "treebank_count",
    "treebanks",
    "clean_sents",
    "clean_words",
    "usable_clean_sents",
    "usable_clean_words",
    "feats_words",
    "feats_ratio",
    "pass_10k_words",
    "has_wals_order",
    "has_feats",
    "has_non_auto_relations",
    "is_esperanto",
    "is_special_category",
    "exclude_reason",
]

macro2riso = {
    "ara": "arb",
    "aze": "azj",
    "est": "ekk",
    "fas": "pes",
    "hrv": "hbs",
    "mlg": "plt",
    "nep": "npi",
    "ori": "ory",
    "srd": "sro",
    "srp": "hbs",
    "swa": "swh",
    "uzb": "uzn",
    "yid": "ydd",
    "zho": "cmn",
    "zza": "diq",
}

specfams = {"Code switching", "Constructed", "Creole", "Sign Language"}


# multi line search
def mlsearch(pattern, string) -> str:
    return re.search(pattern, string, flags=re.MULTILINE).group(1).strip()


# read × 2 + me => read readme
def readx2me(readme: Path) -> list[str]:
    content = readme.read_text("utf-8").replace("\r", "")

    return [
        mlsearch(r"^Genre:\s*(.*)", content),
        mlsearch(r"^Includes text:\s*(.*)", content),
        mlsearch(r"^Parallel:\s*(.*)", content),
        mlsearch(r"^Lemmas:\s*(.*)", content),
        mlsearch(r"^UPOS:\s*(.*)", content),
        mlsearch(r"^Features:\s*(.*)", content),
        mlsearch(r"^Relations:\s*(.*)", content),
    ]


# rules   :: [(extract, combine)]
# extract :: row -> [(key, value)]
# combine :: old_val -> new_val -> updated_val
def csvmapping(csvpath: Path, rules: list[tuple]) -> list[dict]:
    dcts = [{} for _ in rules]

    for row in csvread(csvpath):
        for dct, (extract, combine) in zip(dcts, rules):
            for k, v in extract(row):
                dct[k] = combine(dct[k], v) if k in dct else v

    return dcts


## above function is equivalent to following haskell function ##
# indexFold :: Ord k => (row -> [(k, a)]) -> (a -> a -> a) -> Fold row (Map k a)
# indexFold extract combine = Fold step Map.empty id
#   where step m row = foldl' (\acc (k, v) -> Map.insertWith (flip combine) k v acc) m (extract row)
#
# result = Fold.fold (indexFold extract combine) data


# glotto and wals
def _glottoAwals() -> tuple[dict, dict, dict, dict, dict, dict]:
    result = []
    glottolog = projdir / "raw_data" / "glottolog"
    wals = projdir / "raw_data" / "wals" / "cldf"

    overwrite = lambda _, x: x
    opt = lambda p: [p] if p else []

    Tbyid_G, Tbycd_G = (
        (lambda x: [(x["id"], x)], overwrite),
        (lambda x: opt(x["iso639P3code"] and (x["iso639P3code"], x)), overwrite),
    )
    result.extend(csvmapping(glottolog / "languoid.csv", [Tbyid_G, Tbycd_G]))

    extract = lambda x: opt(x["Parameter_ID"] == "81A" and (x["ID"], x["Name"]))
    Tansid2order = (extract, overwrite)
    (ansid2order,) = csvmapping(wals / "codes.csv", [Tansid2order])

    tmp = lambda x: ansid2order.get(x["Code_ID"], x["Value"])
    extract = lambda x: opt(x["Parameter_ID"] == "81A" and (x["Language_ID"], tmp(x)))
    Tlanid2order = (extract, overwrite)
    result.extend(csvmapping(wals / "values.csv", [Tlanid2order]))

    tmp = lambda x: not x["ID"].startswith(("genus-", "family-"))
    lstcombine = lambda o, n: (o.extend(n), o)[1]

    extract = lambda x: (
        [
            (k, [x])
            for k in set([x["ISO639P3code"]] + (x["ISO_codes"] or "").split())
            if k
        ]
        if tmp(x)
        else []
    )
    Tbyiso_W = (extract, lstcombine)
    Tbyname = (lambda x: opt(tmp(x) and (x["Name"].lower(), [x])), lstcombine)
    extract = lambda x: opt(tmp(x) and x["Glottocode"] and (x["Glottocode"], [x]))
    Tbyglotto = (extract, lstcombine)

    result.extend(csvmapping(wals / "languages.csv", [Tbyiso_W, Tbyname, Tbyglotto]))

    return tuple(result)


def resolve(
    iso3: str, by_id: dict[str, dict], by_iso: dict[str, dict]
) -> tuple[str, str, str]:
    row = by_iso.get(iso3) or by_iso.get(macro2riso.get(iso3, ""))
    if not row:
        return ("", "", "")

    parents = []
    cur = row
    while cur and cur["parent_id"] in by_id:
        cur = by_id[cur["parent_id"]]
        parents.append(cur["name"])
    parents.reverse()

    famid = row["family_id"]
    if famid in by_id:
        famname = by_id[famid]["name"]
    elif row["level"] == "language":
        famname = "Isolate"
    else:
        famname = ""

    return (row["id"], famname, " > ".join(parents))


def choosbest(cands: list[dict], ludname: str, id2order: dict[str, str]) -> dict:
    return min(
        cands,
        key=lambda x: (
            x["ID"] not in id2order,
            x["Name"].lower() != ludname,
            len(x["Name"]),
        ),
    )


def linkwals(
    udname: str, iso3: str, glottocode: str, walsdata: tuple
) -> tuple[dict | None, str, str]:
    lanid2order, byiso, byname, byglotto = walsdata
    attempts = [
        ("iso3", byiso.get(iso3, [])),
        ("glottocode", byglotto.get(glottocode, []) if glottocode else []),
    ]
    if iso3 in macro2riso:
        attempts.append(("macrolanguage", byiso.get(macro2riso[iso3], [])))
    attempts.append(("exact_name", byname.get(udname.lower(), [])))

    estorder = None
    estorder_src = ""
    for src, cands in attempts:
        if not cands:
            continue
        picked = choosbest(cands, udname.lower(), lanid2order)
        if picked["ID"] in lanid2order:
            return (picked, lanid2order[picked["ID"]], src)
        if estorder is None:
            estorder = picked
            estorder_src = src

    if estorder is not None:
        return (estorder, "", f"{estorder_src}_no_81a")
    return (None, "", "unmatched")


def finalcsv(metainfo: list[dict]):
    cfdata = yaml.safe_load((trees.parent / "codes_and_flags.yaml").read_text("utf-8"))

    alotmaps = _glottoAwals()

    bylanguage = {}
    for row in metainfo:
        bylanguage.setdefault(row["lang"], []).append(row)

    rows = []
    for lang in sorted(bylanguage):
        treebanks = bylanguage[lang]
        ud_name = lang.replace("_", " ")
        cf = cfdata.get(ud_name, {})
        lcode = cf.get("lcode", "")
        iso3 = cf.get("iso3", "")
        family = cf.get("family", "")
        genus = cf.get("genus", "")

        glottocode, famname, parents = resolve(iso3, alotmaps[0], alotmaps[1])
        wals_row, wals_order, wals_src = linkwals(
            ud_name, iso3, glottocode, alotmaps[2:]
        )

        usable_treebanks = [t for t in treebanks if not t["exclude"]]
        clean_sents = sum(t["clean_sents"] for t in treebanks)
        clean_words = sum(t["clean_words"] for t in treebanks)
        usable_sents = sum(t["clean_sents"] for t in usable_treebanks)
        usable_words = sum(t["clean_words"] for t in usable_treebanks)
        feats_words = sum(t["feats_words"] for t in usable_treebanks)
        feats_ratio = round(feats_words / usable_words, 4) if usable_words else 0.0

        has_feats = any(
            t["features"] != "not available" and t["feats_words"] > 0
            for t in usable_treebanks
        )
        has_non_auto_rel = any(
            not t["relations"].startswith("automatic") for t in usable_treebanks
        )
        is_esperanto = lang == "Esperanto"
        is_special = family in specfams

        if is_esperanto:
            exclude_reason = "constructed_test_only"
        elif family == "Code switching":
            exclude_reason = "code_switching"
        elif family == "Sign Language":
            exclude_reason = "sign_language"
        elif not usable_treebanks:
            exclude_reason = "no_usable_treebanks"
        else:
            exclude_reason = ""

        rows.append(
            {
                "language": lang,
                "lcode": lcode,
                "iso3": iso3,
                "family": family,
                "genus": genus,
                "glottocode": glottocode,
                "glottolog_family": famname,
                "glottolog_lineage": parents,
                "wals_id": wals_row["ID"] if wals_row else "",
                "wals_name": wals_row["Name"] if wals_row else "",
                "wals_family": wals_row["Family"] if wals_row else "",
                "wals_genus": wals_row["Genus"] if wals_row else "",
                "wals_order": wals_order,
                "wals_order_source": wals_src,
                "treebank_count": len(treebanks),
                "treebanks": ";".join(t["treebank"] for t in treebanks),
                "clean_sents": clean_sents,
                "clean_words": clean_words,
                "usable_clean_sents": usable_sents,
                "usable_clean_words": usable_words,
                "feats_words": feats_words,
                "feats_ratio": feats_ratio,
                "pass_10k_words": usable_words >= 10000,
                "has_wals_order": bool(wals_order),
                "has_feats": has_feats,
                "has_non_auto_relations": has_non_auto_rel,
                "is_esperanto": is_esperanto,
                "is_special_category": is_special,
                "exclude_reason": exclude_reason,
            }
        )

    rows.sort(key=lambda r: r["usable_clean_words"], reverse=True)
    return rows


# conllu files + treebanks handler
class Handler:
    def sentence(self, lst: list[str]) -> tuple[bool, str, tuple[int, int, int]]:
        lst = [s.split("	") for s in lst]

        # should + del => shouldel :)
        shouldel = lambda x: not str(x[0]).isdigit() or x[3] == "PUNCT"
        lst = lfilter(lambda x: not shouldel(x), lst)

        maps = {x[0]: i for i, x in enumerate(lst, 1)}
        maps["0"] = 0

        try:
            lst = [
                [
                    maps[x[0]],
                    x[1],
                    x[3],
                    x[5],
                    maps[x[6]],
                    x[7].split(":")[0],
                ]
                for x in lst
            ]
        except KeyError as e:
            return (True, f"Key err: {e}\n{lst}", (0, 0, 0))

        if len(lst) <= 1:
            err = f"Too short:\n{lst}"
        elif sum(x[4] == 0 for x in lst) != 1:
            err = f"Too many/less root:\n{lst}"
        else:
            d = (1, len(lst), sum(x[3] != "_" for x in lst))
            return (False, jsonl(lst), d)

        return (True, err, (0, 0, 0))

    def conllu(self, content: str) -> tuple[list[str], list[str], tuple[int, int, int]]:
        lst = content.split("\n\n")
        result = []
        erresult = []
        d = [0, 0, 0]

        shouldel = lambda x: not len(x) or x.startswith("#")
        for lines in lst:
            tmp = lfilter(lambda x: not shouldel(x), lines.split("\n"))
            if not len(tmp):
                continue

            err, msg, td = self.sentence(tmp)
            d = fmap(add, d, td)
            if not err:
                result.append(msg)
            else:
                erresult.append(msg)

        return (result, erresult, d)

    def treebank(self, folder: Path) -> dict[str, str | int | float]:
        result = []
        erresult = []
        d = [0, 0, 0]

        for conllu in sorted(folder.glob("*.conllu")):
            content = conllu.read_text("utf-8").replace("\r", "").strip()
            res, ser, td = self.conllu(content)
            result.extend(res)
            erresult.extend(ser)
            d = fmap(add, d, td)

        result = "\n".join(result)
        erresult = "\n\n".join(erresult)

        outf = abspath / "results" / "treebanks" / folder.name / "result.jsonl"
        errf = abspath / "results" / "treebanks" / folder.name / "err.txt"

        safewrite(outf, result)
        if len(erresult):
            safewrite(errf, erresult)

        lang, treebankcd = re.match(r"UD_(.*)-(.*)", folder.name).groups()

        readme = (
            folder / "README.md"
            if (folder / "README.md").exists()
            else folder / "README.txt"
        )
        readmedata = readx2me(readme)

        frate = round(d[2] / d[1], 4) if d[1] else 0.0
        finres = [
            folder.name,
            lang,
            treebankcd,
            *d,
            frate,
            *readmedata,
            "cairo_20_sents" if folder.name == "UD_Esperanto-Cairo" else "",
            str(outf.relative_to(projdir)),
        ]
        return dict(zip(metakeys, finres))


handler = Handler()

metarows = []
for tree in sorted(trees.iterdir()):
    if not tree.is_dir():
        continue

    metarows.append(handler.treebank(tree))
    print(f"finish {tree.name}")

csvwrite(abspath / "results" / "treebanks_meta.csv", metarows, metakeys)

alotinfo = finalcsv(metarows)
csvwrite(abspath / "results" / "language_features.csv", alotinfo, langkeys)
print(
    f"done: {len(metarows)} treebanks, {len(alotinfo)} languages -> "
    f"treebanks_meta.csv & language_features.csv"
)
