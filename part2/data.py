import math
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

abspath = Path(__file__).resolve().parent
projdir = abspath.parent
datadir = projdir / "data_wash" / "result"
part1csv = projdir / "part1" / "part1.1" / "result" / "values.csv"
resdir = abspath / "data"

sys.path.append(str(projdir))
from part1.toool import dis, mean, proshuffledis, shuffledis
from tool import csvread, csvwrite, fmap, lfilter, readjsonl

SKIPTB = {
    "UD_Chinese-GSDSimp",
    "UD_Japanese-PUDLUW",
    "UD_Japanese-GSDLUW",
    "UD_Japanese-BCCWJLUW",
}

UPOS_TAGS = (
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
)

DEPREL_TAGS = (
    "case",
    "nmod",
    "det",
    "nsubj",
    "obl",
    "advmod",
    "obj",
    "amod",
    "conj",
    "cc",
    "mark",
    "aux",
    "acl",
    "advcl",
    "compound",
    "cop",
    "xcomp",
    "ccomp",
    "flat",
    "nummod",
)

ORDER_GROUPS = {
    "subj": {"nsubj", "csubj"},
    "obj": {"obj"},
    "amod": {"amod"},
    "adp": {"case"},
}


def entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def calculalpha(len_buckets: dict[int, list[float]]) -> float | None:
    pts = [
        (math.log(ln), math.log(total / cnt), cnt)
        for ln, (total, cnt) in len_buckets.items()
        if ln >= 2 and cnt > 0 and total > 0
    ]
    if len(pts) < 2:
        return None
    total_w = sum(w for _, _, w in pts)
    x_bar = sum(w * x for x, _, w in pts) / total_w
    y_bar = sum(w * y for _, y, w in pts) / total_w
    sxx = sum(w * (x - x_bar) ** 2 for x, _, w in pts)
    if sxx == 0:
        return None
    sxy = sum(w * (x - x_bar) * (y - y_bar) for x, y, w in pts)
    return sxy / sxx


def treemetrics(sent: list[list]) -> tuple[int, float, int, int]:
    n = len(sent)
    children = [[] for _ in range(n + 1)]
    roots = []
    arcs = []

    for w in sent:
        wid, head = w[0], w[4]
        if head == 0:
            roots.append(wid)
            arcs.append((0, wid))
        elif 1 <= head <= n:
            children[head].append(wid)
            arcs.append((min(wid, head), max(wid, head)))

    maxdepth = 0
    visited = set()
    stack = [(r, 0) for r in roots]
    while stack:
        u, d = stack.pop()
        if u in visited:
            continue
        visited.add(u)
        maxdepth = max(maxdepth, d)
        for v in children[u]:
            stack.append((v, d + 1))

    nonleaf = [len(c) for c in children[1:] if c]
    branching = sum(nonleaf) / len(nonleaf) if nonleaf else 1.0

    arcs.sort()
    totalarc = len(arcs)
    crossing = [False] * totalarc
    for i, (a1, b1) in enumerate(arcs):
        for j in range(i + 1, totalarc):
            a2, b2 = arcs[j]
            if a2 >= b1:
                break
            if a2 > a1 and b2 > b1:
                crossing[i] = True
                crossing[j] = True

    return maxdepth, branching, sum(crossing), totalarc


def processlanguage(task: dict) -> dict:
    row = task["meta"]
    lang = row["language"]
    usabletbs = task["usabletbs"]
    part1_vals = task["part1_vals"]

    tbs = [tb for tb in row["treebanks"].split(";") if tb in usabletbs]
    sents = []
    for tb in tbs:
        sents.extend(readjsonl(datadir / "treebanks" / tb / "result.jsonl"))

    upos_counts = Counter()
    dep_counts = Counter()
    order_pre = Counter()
    order_tot = Counter()
    len_buckets = {}

    total_words = 0
    total_dis = 0.0
    total_depth = 0
    total_branch = 0.0
    total_cross_arcs = 0
    total_arcs = 0

    for sent in sents:
        slen = len(sent)
        total_words += slen
        sd = dis(sent)
        total_dis += sd
        if slen not in len_buckets:
            len_buckets[slen] = [0.0, 0]
        len_buckets[slen][0] += sd
        len_buckets[slen][1] += 1

        depth, branching, cross_arcs, arc_cnt = treemetrics(sent)
        total_depth += depth
        total_branch += branching
        total_cross_arcs += cross_arcs
        total_arcs += arc_cnt

        for w in sent:
            wid, upos, head, deprel = w[0], w[2], w[4], w[5]
            upos_counts[upos] += 1
            if head > 0:
                dep_counts[deprel] += 1
                for key, rels in ORDER_GROUPS.items():
                    if deprel in rels:
                        order_tot[key] += 1
                        if wid < head:
                            order_pre[key] += 1

    n_sents = len(sents)
    if part1_vals is not None:
        d_real = float(part1_vals["d_real"])
        alpha = float(part1_vals["alpha"])
        save_free = float(part1_vals["save_vs_free_pct"])
        save_proj = float(part1_vals["save_vs_proj_pct"])
    else:
        random.seed(f"part2-{lang}")
        d_real = total_dis / n_sents
        alpha = calculalpha(len_buckets)
        d_free = mean(mean(map(shuffledis, sents)) for _ in range(1000))
        d_proj = mean(mean(map(proshuffledis, sents)) for _ in range(1000))
        save_free = (d_free - d_real) / d_free * 100
        save_proj = (d_proj - d_real) / d_proj * 100

    feat = {
        "language": lang,
        "is_esperanto": row["is_esperanto"],
        "family": row["family"],
        "branch": row["genus"] or row["family"],
        "glottolog_family": row["glottolog_family"],
        "wals_order": row["wals_order"],
        "genres": task["genres"],
        "sents_n": n_sents,
        "words_n": total_words,
        "mean_sent_len": round(total_words / n_sents, 6),
        "d_real": round(d_real, 6),
        "alpha": round(alpha, 6) if alpha is not None else "",
        "save_vs_free_pct": round(save_free, 6),
        "save_vs_proj_pct": round(save_proj, 6),
        "mean_tree_depth": round(total_depth / n_sents, 6),
        "mean_branching": round(total_branch / n_sents, 6),
        "non_proj_arc_rate": round(total_cross_arcs / total_arcs, 6)
        if total_arcs
        else 0.0,
    }

    for key in ORDER_GROUPS:
        tot = order_tot[key]
        p = order_pre[key] / tot if tot > 0 else 0.5
        feat[f"pre_{key}"] = round(p, 6)
        feat[f"ent_{key}"] = round(entropy(p), 6)

    for tag in UPOS_TAGS:
        feat[f"upos_{tag}"] = round(upos_counts[tag] / total_words, 6)

    for rel in DEPREL_TAGS:
        feat[f"dep_{rel}"] = (
            round(dep_counts[rel] / total_arcs, 6) if total_arcs else 0.0
        )

    print(f"finish {lang} ({n_sents} sents)", flush=True)
    return feat


def getgenres(tbs_list: list[str], tbmeta: dict[str, dict]) -> str:
    tags = set()
    for tb in tbs_list:
        for g in tbmeta[tb]["genre"].split():
            if g:
                tags.add(g)
    return ";".join(sorted(tags))


if __name__ == "__main__":
    lang_rows = csvread(datadir / "language_features.csv")
    tb_rows = csvread(datadir / "treebanks_meta.csv")
    tb_meta = {r["treebank"]: r for r in tb_rows}
    part1_map = {r["language"]: r for r in csvread(part1csv)}

    usabletbs = set(
        fmap(
            lambda x: x["treebank"],
            lfilter(
                lambda x: (
                    x["genre"] != "learner-essays"
                    and x["treebank"] not in SKIPTB
                    and x["exclude"] == ""
                ),
                tb_rows,
            ),
        )
    )

    targets = lfilter(
        lambda x: (
            (x["pass_10k_words"] == "True" and x["exclude_reason"] == "")
            or x["is_esperanto"] == "True"
        ),
        lang_rows,
    )

    tasks = []
    for row in targets:
        tbs = [tb for tb in row["treebanks"].split(";") if tb in usabletbs]
        tasks.append(
            {
                "meta": row,
                "usabletbs": usabletbs,
                "part1_vals": part1_map.get(row["language"]),
                "genres": getgenres(tbs, tb_meta),
            }
        )

    with ProcessPoolExecutor() as executor:
        feats = list(executor.map(processlanguage, tasks, chunksize=1))

    csvwrite(resdir / "features.csv", feats, list(feats[0].keys()))
    print(
        f"saved {len(feats)} languages x {len(feats[0])} columns to {resdir / 'features.csv'}"
    )
