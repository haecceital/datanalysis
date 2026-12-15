import json
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import umap
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import HDBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

abspath = Path(__file__).resolve().parent
projdir = abspath.parent
datadir = projdir / "data_wash" / "result"
featcsv = abspath / "data" / "features.csv"
resdir = abspath / "result"

sys.path.append(str(projdir))
from part1.toool import dis, proshuffledis, shuffledis
from part2.data import (
    DEPREL_TAGS,
    ORDER_GROUPS,
    SKIPTB,
    UPOS_TAGS,
    calculalpha,
    entropy,
    treemetrics,
)
from tool import csvread, csvwrite, fmap, lfilter, readjsonl, safewrite

BOOT_N = 100
SEED = 42

META_COLS = (
    "language",
    "is_esperanto",
    "family",
    "branch",
    "glottolog_family",
    "wals_order",
    "genres",
    "sents_n",
    "words_n",
)
ORDER_KEYS = tuple(ORDER_GROUPS.keys())
UPOS_IDX = {t: i for i, t in enumerate(UPOS_TAGS)}
DEP_IDX = {t: i for i, t in enumerate(DEPREL_TAGS)}
ORDER_TO_IDX = {rel: i for i, rels in enumerate(ORDER_GROUPS.values()) for rel in rels}

EXPECTED_FEATS = (
    [
        "mean_sent_len",
        "d_real",
        "alpha",
        "save_vs_free_pct",
        "save_vs_proj_pct",
        "mean_tree_depth",
        "mean_branching",
        "non_proj_arc_rate",
    ]
    + [p for k in ORDER_KEYS for p in (f"pre_{k}", f"ent_{k}")]
    + [f"upos_{t}" for t in UPOS_TAGS]
    + [f"dep_{r}" for r in DEPREL_TAGS]
)


def summarize_boot_matrix(
    mat: np.ndarray, slens: np.ndarray, sdists: np.ndarray, rng, fallback_alpha: float
) -> np.ndarray:
    """Compute 100 sentence-level bootstrap 52D feature vectors for one language."""
    n = mat.shape[0]
    n_upos = len(UPOS_TAGS)
    n_dep = len(DEPREL_TAGS)
    out = np.empty((BOOT_N, len(EXPECTED_FEATS)), dtype=np.float64)

    for b in range(BOOT_N):
        w = rng.multinomial(n, np.full(n, 1.0 / n)).astype(np.float64)
        agg = w @ mat

        words = agg[0]
        d_real = agg[1] / n
        d_free = agg[2] / n
        d_proj = agg[3] / n
        depth = agg[4] / n
        branch = agg[5] / n
        cross_arcs = agg[6]
        total_arcs = agg[7]

        len_cnts = np.bincount(slens, weights=w)
        len_tots = np.bincount(slens, weights=w * sdists)
        buckets = {
            ln: [float(len_tots[ln]), float(len_cnts[ln])]
            for ln in range(2, len(len_cnts))
            if len_cnts[ln] > 0
        }
        alpha = calculalpha(buckets)
        if alpha is None:
            alpha = fallback_alpha

        row = [
            words / n,
            d_real,
            alpha,
            (d_free - d_real) / d_free * 100.0 if d_free > 0 else 0.0,
            (d_proj - d_real) / d_proj * 100.0 if d_proj > 0 else 0.0,
            depth,
            branch,
            cross_arcs / total_arcs if total_arcs > 0 else 0.0,
        ]

        pre_vals = agg[8:12]
        tot_vals = agg[12:16]
        for k_idx in range(4):
            p = pre_vals[k_idx] / tot_vals[k_idx] if tot_vals[k_idx] > 0 else 0.5
            row.append(float(p))
            row.append(entropy(float(p)))

        upos_vals = agg[16 : 16 + n_upos]
        dep_vals = agg[16 + n_upos : 16 + n_upos + n_dep]
        row.extend((upos_vals / words).tolist() if words > 0 else [0.0] * n_upos)
        row.extend(
            (dep_vals / total_arcs).tolist() if total_arcs > 0 else [0.0] * n_dep
        )
        out[b] = row

    return out


def boot_worker(task: dict) -> np.ndarray:
    """Build per-sentence summary matrix once and return (BOOT_N, 52) bootstraps."""
    lang = task["language"]
    tbs = task["tbs"]
    fallback_alpha = task["alpha"]

    random.seed(f"boot2-{lang}")
    rng = np.random.default_rng(abs(hash(f"boot2-{lang}")) % (2**32))

    sents = []
    for tb in tbs:
        sents.extend(readjsonl(datadir / "treebanks" / tb / "result.jsonl"))

    n = len(sents)
    n_upos = len(UPOS_TAGS)
    n_dep = len(DEPREL_TAGS)
    mat = np.zeros((n, 16 + n_upos + n_dep), dtype=np.float64)
    slens = np.empty(n, dtype=np.int32)
    sdists = np.empty(n, dtype=np.float64)

    for idx, sent in enumerate(sents):
        slen = len(sent)
        sd = dis(sent)
        slens[idx] = slen
        sdists[idx] = sd
        depth, branch, cross_arcs, total_arcs = treemetrics(sent)

        mat[idx, 0] = slen
        mat[idx, 1] = sd
        mat[idx, 2] = shuffledis(sent)
        mat[idx, 3] = proshuffledis(sent)
        mat[idx, 4] = depth
        mat[idx, 5] = branch
        mat[idx, 6] = cross_arcs
        mat[idx, 7] = total_arcs

        for w in sent:
            wid, upos, head, deprel = w[0], w[2], w[4], w[5]
            ui = UPOS_IDX.get(upos)
            if ui is not None:
                mat[idx, 16 + ui] += 1.0
            if head > 0:
                di = DEP_IDX.get(deprel)
                if di is not None:
                    mat[idx, 16 + n_upos + di] += 1.0
                oi = ORDER_TO_IDX.get(deprel)
                if oi is not None:
                    mat[idx, 12 + oi] += 1.0
                    if wid < head:
                        mat[idx, 8 + oi] += 1.0

    res = summarize_boot_matrix(mat, slens, sdists, rng, fallback_alpha)
    print(f"boot finish {lang} ({n} sents)", flush=True)
    return res


def eval_clustering(
    labels: np.ndarray, space: np.ndarray, masks: dict, refs: dict
) -> dict:
    """Compute cluster counts, silhouette, and ARI/NMI across all label evaluations."""
    uniq = set(labels.tolist())
    n_noise = int((labels == -1).sum())
    n_clusters = len(uniq - {-1})

    non_noise = labels != -1
    if len(set(labels[non_noise].tolist())) >= 2:
        sil = float(silhouette_score(space[non_noise], labels[non_noise]))
    else:
        sil = None

    out = {
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "silhouette": sil,
    }
    for name, ref_vals in refs.items():
        m = masks[name]
        pred = labels[m]
        out[f"{name}_ari"] = float(adjusted_rand_score(ref_vals, pred))
        out[f"{name}_nmi"] = float(normalized_mutual_info_score(ref_vals, pred))
    return out


def align_labels(ref_lbl: np.ndarray, boot_lbl: np.ndarray) -> np.ndarray:
    """Align bootstrap cluster IDs to original cluster IDs via Hungarian matching."""
    k = max(int(ref_lbl.max()), int(boot_lbl.max())) + 1
    cm = np.zeros((k, k), dtype=np.int64)
    for r_val, b_val in zip(ref_lbl, boot_lbl):
        cm[b_val, r_val] += 1
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {int(r): int(c) for r, c in zip(row_ind, col_ind)}
    return np.array([mapping[int(b)] for b in boot_lbl], dtype=np.int64)


def run_clusterer(method: str, k: int, X_mat: np.ndarray) -> np.ndarray:
    """Fit Ward or diagonal GMM on standardized matrix."""
    if method == "Ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_mat)
    return GaussianMixture(
        n_components=k, covariance_type="diag", n_init=10, random_state=SEED
    ).fit_predict(X_mat)


def best_k_by_silhouette(
    method: str, X_mat: np.ndarray
) -> tuple[int, dict[int, float]]:
    """Select optimal cluster count k in 2..15 by silhouette score."""
    scores = {}
    for k in range(2, 16):
        lbl = run_clusterer(method, k, X_mat)
        scores[k] = float(silhouette_score(X_mat, lbl))
    best_k = max(scores, key=scores.get)
    return best_k, scores


def round_nested(obj):
    if isinstance(obj, list):
        return [round_nested(x) for x in obj]
    if isinstance(obj, dict):
        return {k: round_nested(v) for k, v in obj.items()}
    if isinstance(obj, float):
        return round(obj, 6)
    return obj


def format_rows(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        out.append(
            {
                k: "" if v is None else (round(v, 6) if isinstance(v, float) else v)
                for k, v in row.items()
            }
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    raw_rows = csvread(featcsv)
    nat_rows = [r for r in raw_rows if r["is_esperanto"] != "True"]
    esp_row = [r for r in raw_rows if r["is_esperanto"] == "True"][0]

    feat_cols = [c for c in raw_rows[0] if c not in META_COLS]
    assert feat_cols == EXPECTED_FEATS, "Feature column mismatch!"

    X_nat = np.array(
        [[float(r[c]) for c in feat_cols] for r in nat_rows], dtype=np.float64
    )
    X_esp = np.array([[float(esp_row[c]) for c in feat_cols]], dtype=np.float64)

    scaler = StandardScaler()
    Xs_nat = scaler.fit_transform(X_nat)
    Xs_esp = scaler.transform(X_esp)

    # 1. PCA and UMAP
    pca = PCA(n_components=10, random_state=SEED)
    Xp_nat = pca.fit_transform(Xs_nat)
    Xp_esp = pca.transform(Xs_esp)

    umap_model = umap.UMAP(
        n_neighbors=12, min_dist=0.15, n_components=2, random_state=SEED
    )
    Xu_nat = umap_model.fit_transform(Xs_nat)
    Xu_esp = umap_model.transform(Xs_esp)

    # 2. Label evaluation masks
    branch_counts = Counter(r["branch"] for r in nat_rows)
    masks = {
        "branch_all": np.ones(len(nat_rows), dtype=bool),
        "branch_ge3": np.array([branch_counts[r["branch"]] >= 3 for r in nat_rows]),
        "wals": np.array([bool(r["wals_order"]) for r in nat_rows]),
        "both34_branch": np.array(
            [
                bool(r["wals_order"]) and branch_counts[r["branch"]] >= 3
                for r in nat_rows
            ]
        ),
        "both34_wals": np.array(
            [
                bool(r["wals_order"]) and branch_counts[r["branch"]] >= 3
                for r in nat_rows
            ]
        ),
    }
    refs = {
        "branch_all": [r["branch"] for r in nat_rows],
        "branch_ge3": [r["branch"] for r, m in zip(nat_rows, masks["branch_ge3"]) if m],
        "wals": [r["wals_order"] for r, m in zip(nat_rows, masks["wals"]) if m],
        "both34_branch": [
            r["branch"] for r, m in zip(nat_rows, masks["both34_branch"]) if m
        ],
        "both34_wals": [
            r["wals_order"] for r, m in zip(nat_rows, masks["both34_wals"]) if m
        ],
    }

    # 3. Clustering runs
    ward_best_k, ward_sil_curve = best_k_by_silhouette("Ward", Xs_nat)
    gmm_best_k, gmm_sil_curve = best_k_by_silhouette("GMM", Xs_nat)

    settings = [
        ("Ward", "52D", 4),
        ("Ward", "52D", 8),
        ("Ward", "52D", 12),
    ]
    if ward_best_k not in (4, 8, 12):
        settings.append(("Ward", "52D", ward_best_k))
    settings.extend([("GMM", "52D", 4), ("GMM", "52D", 8), ("GMM", "52D", 12)])
    if gmm_best_k not in (4, 8, 12):
        settings.append(("GMM", "52D", gmm_best_k))

    cluster_labels: dict[tuple[str, int], np.ndarray] = {}
    metrics_rows = []
    for method, space_name, k in settings:
        lbl = run_clusterer(method, k, Xs_nat)
        cluster_labels[(method, k)] = lbl
        ev = eval_clustering(lbl, Xs_nat, masks, refs)
        metrics_rows.append(
            {
                "method": method,
                "space": space_name,
                "setting": f"k={k}{'*' if k == (ward_best_k if method == 'Ward' else gmm_best_k) else ''}",
                "k": k,
                **ev,
            }
        )

    hdb_configs = [
        ("HDBSCAN", "52D", Xs_nat, 3),
        ("HDBSCAN", "PCA10", Xp_nat, 3),
        ("HDBSCAN", "PCA10", Xp_nat, 4),
    ]
    hdb_labels = {}
    for method, space_name, mat, mcs in hdb_configs:
        lbl = HDBSCAN(min_cluster_size=mcs, copy=True).fit_predict(mat)
        hdb_labels[(space_name, mcs)] = lbl
        ev = eval_clustering(lbl, mat, masks, refs)
        metrics_rows.append(
            {
                "method": method,
                "space": space_name,
                "setting": f"min_size={mcs}",
                "k": "",
                **ev,
            }
        )

    # 4. Sentence-level bootstrap (B = 100)
    lang_meta = {r["language"]: r for r in csvread(datadir / "language_features.csv")}
    usabletbs = set(
        fmap(
            lambda x: x["treebank"],
            lfilter(
                lambda x: (
                    x["genre"] != "learner-essays"
                    and x["treebank"] not in SKIPTB
                    and x["exclude"] == ""
                ),
                csvread(datadir / "treebanks_meta.csv"),
            ),
        )
    )
    boot_tasks = []
    for r in nat_rows:
        lang = r["language"]
        tbs = [tb for tb in lang_meta[lang]["treebanks"].split(";") if tb in usabletbs]
        boot_tasks.append({"language": lang, "tbs": tbs, "alpha": float(r["alpha"])})

    print("Starting sentence-level bootstrap precompute...", flush=True)
    with ProcessPoolExecutor() as executor:
        boot_per_lang = list(executor.map(boot_worker, boot_tasks, chunksize=1))

    # boot_cube shape: (BOOT_N, 102, 52)
    boot_cube = np.stack(boot_per_lang, axis=1)

    boot_targets = [
        ("Ward", 4),
        ("Ward", 8),
        ("Ward", ward_best_k),
        ("GMM", 8),
        ("GMM", gmm_best_k),
    ]
    boot_targets = list(dict.fromkeys(boot_targets))
    boot_records = {
        key: {"stab_ari": [], "branch_ge3_ari": [], "wals_ari": []}
        for key in boot_targets
    }
    ward_stay_counts = np.zeros(len(nat_rows), dtype=np.int64)

    for b in range(BOOT_N):
        Xb = StandardScaler().fit_transform(boot_cube[b])
        for method, k in boot_targets:
            lbl_b = run_clusterer(method, k, Xb)
            orig_lbl = cluster_labels[(method, k)]
            boot_records[(method, k)]["stab_ari"].append(
                float(adjusted_rand_score(orig_lbl, lbl_b))
            )
            boot_records[(method, k)]["branch_ge3_ari"].append(
                float(
                    adjusted_rand_score(refs["branch_ge3"], lbl_b[masks["branch_ge3"]])
                )
            )
            boot_records[(method, k)]["wals_ari"].append(
                float(adjusted_rand_score(refs["wals"], lbl_b[masks["wals"]]))
            )
            if (method, k) == ("Ward", ward_best_k):
                aligned = align_labels(orig_lbl, lbl_b)
                ward_stay_counts += (aligned == orig_lbl).astype(np.int64)

    boot_summary = {}
    for row in metrics_rows:
        m_key = (row["method"], row["k"])
        if m_key in boot_records:
            stabs = boot_records[m_key]["stab_ari"]
            b_aris = boot_records[m_key]["branch_ge3_ari"]
            w_aris = boot_records[m_key]["wals_ari"]
            diffs = [b_a - w_a for b_a, w_a in zip(b_aris, w_aris)]
            row["boot_stability_ari"] = float(np.mean(stabs))
            row["boot_stability_ci95_low"] = float(np.percentile(stabs, 2.5))
            row["boot_stability_ci95_high"] = float(np.percentile(stabs, 97.5))
            boot_summary[f"{row['method']}_k{row['k']}"] = {
                "stability_ari_mean": float(np.mean(stabs)),
                "stability_ari_ci95": [
                    float(np.percentile(stabs, 2.5)),
                    float(np.percentile(stabs, 97.5)),
                ],
                "branch_ge3_ari_mean": float(np.mean(b_aris)),
                "branch_ge3_ari_ci95": [
                    float(np.percentile(b_aris, 2.5)),
                    float(np.percentile(b_aris, 97.5)),
                ],
                "wals_ari_mean": float(np.mean(w_aris)),
                "wals_ari_ci95": [
                    float(np.percentile(w_aris, 2.5)),
                    float(np.percentile(w_aris, 97.5)),
                ],
                "diff_branch_minus_wals_mean": float(np.mean(diffs)),
                "diff_branch_minus_wals_ci95": [
                    float(np.percentile(diffs, 2.5)),
                    float(np.percentile(diffs, 97.5)),
                ],
                "prob_branch_gt_wals": sum(d > 0 for d in diffs) / len(diffs),
            }
        else:
            row["boot_stability_ari"] = None
            row["boot_stability_ci95_low"] = None
            row["boot_stability_ci95_high"] = None

    # 5. Esperanto projection & nearest neighbors
    dists_to_esp = np.linalg.norm(Xs_nat - Xs_esp[0], axis=1)
    nn_order = np.argsort(dists_to_esp)
    esp_neighbors = [
        {
            "rank": rank + 1,
            "language": nat_rows[i]["language"],
            "dist_52d": float(dists_to_esp[i]),
            "branch": nat_rows[i]["branch"],
            "family": nat_rows[i]["family"],
            "wals_order": nat_rows[i]["wals_order"],
            "genres": nat_rows[i]["genres"],
        }
        for rank, i in enumerate(nn_order[:10])
    ]

    # Nearest branch centroids (branches >= 3) & WALS centroids
    branch_dists = []
    for br in sorted({r["branch"] for r, m in zip(nat_rows, masks["branch_ge3"]) if m}):
        idx_br = [i for i, r in enumerate(nat_rows) if r["branch"] == br]
        centroid = Xs_nat[idx_br].mean(axis=0)
        branch_dists.append(
            {
                "branch": br,
                "n_langs": len(idx_br),
                "dist_52d": float(np.linalg.norm(centroid - Xs_esp[0])),
            }
        )
    branch_dists.sort(key=lambda x: x["dist_52d"])

    wals_dists = []
    for wo in ("SVO", "SOV", "VSO", "No dominant order"):
        idx_wo = [i for i, r in enumerate(nat_rows) if r["wals_order"] == wo]
        centroid = Xs_nat[idx_wo].mean(axis=0)
        wals_dists.append(
            {
                "wals_order": wo,
                "n_langs": len(idx_wo),
                "dist_52d": float(np.linalg.norm(centroid - Xs_esp[0])),
            }
        )
    wals_dists.sort(key=lambda x: x["dist_52d"])

    def nearest_centroid_cluster(lbl: np.ndarray) -> int:
        c_ids = sorted(set(lbl.tolist()) - {-1})
        best_c = min(
            c_ids,
            key=lambda c: float(
                np.linalg.norm(Xs_nat[lbl == c].mean(axis=0) - Xs_esp[0])
            ),
        )
        return int(best_c)

    # Pairwise nearest natural language for every natural language too
    dmat = np.linalg.norm(Xs_nat[:, None, :] - Xs_nat[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    nn_idx_nat = np.argmin(dmat, axis=1)

    coord_rows = []
    stay_rates = ward_stay_counts / BOOT_N
    for i, r in enumerate(nat_rows):
        ni = int(nn_idx_nat[i])
        coord_rows.append(
            {
                "language": r["language"],
                "is_esperanto": "False",
                "family": r["family"],
                "branch": r["branch"],
                "glottolog_family": r["glottolog_family"],
                "wals_order": r["wals_order"],
                "genres": r["genres"],
                "pc1": float(Xp_nat[i, 0]),
                "pc2": float(Xp_nat[i, 1]),
                "umap1": float(Xu_nat[i, 0]),
                "umap2": float(Xu_nat[i, 1]),
                "ward_k4": int(cluster_labels[("Ward", 4)][i]),
                "ward_k8": int(cluster_labels[("Ward", 8)][i]),
                "ward_best": int(cluster_labels[("Ward", ward_best_k)][i]),
                "gmm_k4": int(cluster_labels[("GMM", 4)][i]),
                "gmm_k8": int(cluster_labels[("GMM", 8)][i]),
                "gmm_best": int(cluster_labels[("GMM", gmm_best_k)][i]),
                "hdbscan_52d": int(hdb_labels[("52D", 3)][i]),
                "hdbscan_pca10": int(hdb_labels[("PCA10", 4)][i]),
                "ward_best_stay_rate": float(stay_rates[i]),
                "nearest_lang": nat_rows[ni]["language"],
                "nearest_dist": float(dmat[i, ni]),
            }
        )

    coord_rows.append(
        {
            "language": esp_row["language"],
            "is_esperanto": "True",
            "family": esp_row["family"],
            "branch": esp_row["branch"],
            "glottolog_family": esp_row["glottolog_family"],
            "wals_order": esp_row["wals_order"],
            "genres": esp_row["genres"],
            "pc1": float(Xp_esp[0, 0]),
            "pc2": float(Xp_esp[0, 1]),
            "umap1": float(Xu_esp[0, 0]),
            "umap2": float(Xu_esp[0, 1]),
            "ward_k4": nearest_centroid_cluster(cluster_labels[("Ward", 4)]),
            "ward_k8": nearest_centroid_cluster(cluster_labels[("Ward", 8)]),
            "ward_best": nearest_centroid_cluster(
                cluster_labels[("Ward", ward_best_k)]
            ),
            "gmm_k4": nearest_centroid_cluster(cluster_labels[("GMM", 4)]),
            "gmm_k8": nearest_centroid_cluster(cluster_labels[("GMM", 8)]),
            "gmm_best": nearest_centroid_cluster(cluster_labels[("GMM", gmm_best_k)]),
            "hdbscan_52d": -1,
            "hdbscan_pca10": -1,
            "ward_best_stay_rate": None,
            "nearest_lang": esp_neighbors[0]["language"],
            "nearest_dist": esp_neighbors[0]["dist_52d"],
        }
    )

    loading_rows = [
        {
            "feature": col,
            "pc1_loading": float(pca.components_[0, j]),
            "pc2_loading": float(pca.components_[1, j]),
            "abs_pc1": float(abs(pca.components_[0, j])),
            "abs_pc2": float(abs(pca.components_[1, j])),
        }
        for j, col in enumerate(feat_cols)
    ]
    loading_rows.sort(key=lambda x: max(x["abs_pc1"], x["abs_pc2"]), reverse=True)

    coord_csv = format_rows(coord_rows)
    metrics_csv = format_rows(metrics_rows)
    loadings_csv = format_rows(loading_rows)

    csvwrite(resdir / "coords.csv", coord_csv, list(coord_csv[0].keys()))
    csvwrite(resdir / "metrics.csv", metrics_csv, list(metrics_csv[0].keys()))
    csvwrite(resdir / "pca_loadings.csv", loadings_csv, list(loadings_csv[0].keys()))

    summary = round_nested(
        {
            "natural_langs": len(nat_rows),
            "feature_count": len(feat_cols),
            "bootstrap_reps": BOOT_N,
            "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "pca_cumulative_variance": np.cumsum(
                pca.explained_variance_ratio_
            ).tolist(),
            "ward_best_k": ward_best_k,
            "gmm_best_k": gmm_best_k,
            "ward_silhouette_curve": ward_sil_curve,
            "gmm_silhouette_curve": gmm_sil_curve,
            "ward_best_stay_rate_mean": float(np.mean(stay_rates)),
            "metrics": metrics_rows,
            "bootstrap": boot_summary,
            "esperanto": {
                "nearest_languages": esp_neighbors,
                "nearest_branches_ge3": branch_dists,
                "nearest_wals_orders": wals_dists,
                "projected_ward_best": coord_rows[-1]["ward_best"],
                "projected_gmm_best": coord_rows[-1]["gmm_best"],
            },
            "elapsed_sec": time.perf_counter() - t0,
        }
    )
    safewrite(
        resdir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(f"done in {time.perf_counter() - t0:.1f}s")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "ward_best_k",
                    "gmm_best_k",
                    "ward_best_stay_rate_mean",
                    "bootstrap",
                    "esperanto",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
