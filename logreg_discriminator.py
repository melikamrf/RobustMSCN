"""
Logistic-regression domain classifier: importance weights + PAD.

Both numbers come from one classifier setup -- pooled MSCN features,
StandardScaler + L2 LogisticRegression(class_weight='balanced'), a single C --
over the same two pools (source = training subplans, label 0; target =
disc-target subplans, label 1), so they describe the same workload pair:

  fit A: all source + all target -> score every source row -> w = p / (1 - p)
  fit B: half of each pool (query-grouped), 5 seeds -> balanced error on the
         other half -> PAD = 2 * (1 - 2 * err)

class_weight='balanced' makes the pool sizes drop out, so p / (1 - p) is the
density ratio p_target(x) / p_source(x) directly. Cross-validation is used
only to pick C (grouped by query, scored by balanced log-loss).

Baselines (optional): the same procedure, C selection included, run with the
val / test split as the target pool instead. Those splits come from the
source workload, so their PAD / ESS show what this procedure reports when
there is no real shift. Diagnostics only -- training uses the disc-target
weights. summary.csv lines all pairs up.
"""
import json
import logging
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from cardinality_estimation.dataset import QueryDataset

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(_h)

C_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
PAD_SEEDS = range(5)
KNN_MAX_SOURCE = 50000


def _np(v):
    return v.detach().float().cpu().numpy() if torch.is_tensor(v) \
            else np.asarray(v, dtype=np.float32)


def pooled_features(queries, featurizer, subplan_mask=None, max_num_tables=-1):
    """
    One row per subplan: each MSCN set (tables, predicates, joins) summed over
    its slots, plus the flow features. Padding slots are zero, so they add
    nothing. Rows come out in exactly the order, and under the same
    subplan_mask / max_num_tables filter, as MSCN's training dataset -- that
    is what lets the weights be indexed by dataset_idx during training.
    """
    ds = QueryDataset(queries, featurizer, False, load_padded_mscn_feats=True,
            max_num_tables=max_num_tables, subplan_mask=subplan_mask)
    widths = {"table": featurizer.table_features_len,
            "pred": featurizer.max_pred_len,
            "join": featurizer.join_features_len}
    rows = []
    for i in range(len(ds)):
        x = ds[i][0]
        parts = [np.zeros(w, np.float32) if x.get(k) is None
                else _np(x[k]).reshape(-1, w).sum(0) for k, w in widths.items()]
        parts.append(_np(x["flow"]).reshape(-1))
        rows.append(np.concatenate(parts))
    qid = np.array([info["query_idx"] for info in ds.info])
    return np.stack(rows), qid, ds.info


def _clf(C):
    return make_pipeline(StandardScaler(),
            LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))


def _ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


def score_pair(name, X_src, src_qid, src_info, X_tgt, tgt_qid, out_dir, seed=0):
    """
    C selection, PAD (fit B), weights (fit A) and diagnostics for one
    source/target pair; writes pad.json, weights_diagnostics.json and
    source_weights.csv to out_dir. Returns (weights with mean 1, summary row).
    """
    os.makedirs(out_dir, exist_ok=True)
    X = np.concatenate([X_src, X_tgt])
    d = np.concatenate([np.zeros(len(X_src), int), np.ones(len(X_tgt), int)])
    # target query ids shifted past the source ones so no group spans both pools
    g = np.concatenate([src_qid, tgt_qid + src_qid.max() + 1])
    logger.info(f"[{name}] LogReg discriminator: {len(X_src)} source subplans "
            f"({len(np.unique(src_qid))} queries), {len(X_tgt)} target subplans "
            f"({len(np.unique(tgt_qid))} queries), {X.shape[1]} pooled features")

    # C: grouped CV, balanced log-loss (calibration matters for p / (1 - p))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_loss = {}
    for C in C_GRID:
        losses = []
        for tr, te in cv.split(X, d, g):
            p = _clf(C).fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
            losses.append(log_loss(d[te], p, labels=[0, 1],
                    sample_weight=compute_sample_weight("balanced", d[te])))
        cv_loss[C] = float(np.mean(losses))
        logger.info(f"[{name}]   C={C:g}: balanced log-loss {cv_loss[C]:.4f}")
    C = min(cv_loss, key=cv_loss.get)
    logger.info(f"[{name}] Chosen C={C:g}")

    # fit B -> PAD: split each pool's queries in half separately
    pads, errs = [], []
    for s in PAD_SEEDS:
        rng = np.random.default_rng(s)
        te = np.zeros(len(X), bool)
        for dom in (0, 1):
            q = np.unique(g[d == dom])
            te |= np.isin(g, rng.permutation(q)[: len(q) // 2])
        clf = _clf(C).fit(X[~te], d[~te])
        err = 1 - balanced_accuracy_score(d[te], clf.predict(X[te]))
        errs.append(float(err))
        pads.append(float(2 * (1 - 2 * err)))
    pad = {"C": C, "pads": pads, "errors": errs, "median": float(np.median(pads)),
            "min": float(min(pads)), "max": float(max(pads))}
    logger.info(f"[{name}] PAD median={pad['median']:.4f} (min={pad['min']:.4f}, "
            f"max={pad['max']:.4f}) over {len(pads)} half/half splits")

    # fit A -> weights: all source + all target, score every source row
    clf = _clf(C).fit(X, d)
    p = np.clip(clf.predict_proba(X_src)[:, 1], 1e-6, 1 - 1e-6)
    w_raw = p / (1 - p)
    cap = float(np.percentile(w_raw, 99))
    w = np.minimum(w_raw, cap)
    w = w / w.mean()

    # diagnostics; Spearman on w_raw (the clip only ties the top 1%)
    scaler = clf[0]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_src), min(len(X_src), KNN_MAX_SOURCE), replace=False)
    nn = NearestNeighbors(n_neighbors=1).fit(scaler.transform(X_tgt))
    dist = nn.kneighbors(scaler.transform(X_src[idx]))[0][:, 0]
    rho, rho_p = spearmanr(w_raw[idx], -dist)
    diag = {
        "C": C, "cv_balanced_log_loss": {str(k): v for k, v in cv_loss.items()},
        "n_source": len(X_src), "n_target": len(X_tgt), "feature_dim": X.shape[1],
        "fitA_train_balanced_acc": float(balanced_accuracy_score(d, clf.predict(X))),
        "clip_cap_p99": cap,
        "ess_before_clip": _ess(w_raw), "ess_frac_before_clip": _ess(w_raw) / len(w),
        "ess_after_clip": _ess(w), "ess_frac_after_clip": _ess(w) / len(w),
        "max_over_median_before_clip": float(w_raw.max() / np.median(w_raw)),
        "max_over_median_after_clip": float(w.max() / np.median(w)),
        "spearman_w_vs_neg_nn_dist": float(rho), "spearman_p": float(rho_p),
        "spearman_n_source_scored": len(idx),
    }
    logger.info(
        f"[{name}] Weights: ESS {diag['ess_before_clip']:.0f} -> {diag['ess_after_clip']:.0f} "
        f"of {len(w)} ({diag['ess_frac_before_clip']:.3f} -> "
        f"{diag['ess_frac_after_clip']:.3f}) after clipping at p99={cap:.4f}; "
        f"max/median {diag['max_over_median_before_clip']:.2f} -> "
        f"{diag['max_over_median_after_clip']:.2f}; "
        f"spearman(w, -nn_dist)={rho:.3f} (n={len(idx)})")

    with open(os.path.join(out_dir, "pad.json"), "w") as f:
        json.dump(pad, f, indent=2)
    with open(os.path.join(out_dir, "weights_diagnostics.json"), "w") as f:
        json.dump(diag, f, indent=2)
    pd.DataFrame({
        "dataset_idx": [i["dataset_idx"] for i in src_info],
        "query_idx": src_qid, "node": [i["node"] for i in src_info],
        "p_target": p, "w_raw": w_raw, "w": w,
    }).to_csv(os.path.join(out_dir, "source_weights.csv"), index=False)
    logger.info(f"[{name}] Saved pad.json, weights_diagnostics.json, source_weights.csv to {out_dir}")

    row = {"target": name, "pad_median": pad["median"], "pad_min": pad["min"],
            "pad_max": pad["max"]}
    row.update({k: v for k, v in diag.items() if k != "cv_balanced_log_loss"})
    return w.astype(np.float32), row


def run_logreg_discriminator(source_queries, target_queries, featurizer,
        out_dir, subplan_mask=None, max_num_tables=-1, seed=0,
        target_subplan_mask=None, baselines=None, target_name="target"):
    """
    Returns weights aligned with the MSCN training rows (mean 1), from the
    source vs disc-target pair (files in out_dir).
    subplan_mask: the MSCN training mask (source rows must match it).
    target_subplan_mask: optional mask for the target pool, e.g. dedup.
    baselines: optional {name: (queries, subplan_mask)}, e.g. val / test;
        each is scored against the same source rows into out_dir/baseline_<name>/.
    """
    X_src, src_qid, src_info = pooled_features(source_queries, featurizer,
            subplan_mask=subplan_mask, max_num_tables=max_num_tables)
    X_tgt, tgt_qid, _ = pooled_features(target_queries, featurizer,
            subplan_mask=target_subplan_mask, max_num_tables=max_num_tables)
    w, row = score_pair(target_name, X_src, src_qid, src_info, X_tgt, tgt_qid,
            out_dir, seed=seed)

    rows = [row]
    for name, (qs, mask) in (baselines or {}).items():
        if len(qs) == 0:
            logger.info(f"[{name}] baseline skipped: no queries")
            continue
        X_b, b_qid, _ = pooled_features(qs, featurizer, subplan_mask=mask,
                max_num_tables=max_num_tables)
        rows.append(score_pair(name, X_src, src_qid, src_info, X_b, b_qid,
                os.path.join(out_dir, f"baseline_{name}"), seed=seed)[1])

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    if len(rows) > 1:
        logger.info(f"Discriminator summary (first row = {target_name}, the training "
                "target; others = baselines):\n"
                + summary[["target", "C", "n_target", "pad_median", "ess_frac_before_clip",
                    "ess_frac_after_clip", "max_over_median_after_clip",
                    "spearman_w_vs_neg_nn_dist"]].round(3).to_string(index=False))
    return w
