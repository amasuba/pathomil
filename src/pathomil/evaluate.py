"""Scores, intervals and comparisons from the saved predictions.

All intervals are cluster bootstrap intervals that resample whole hospitals (tissue source sites),
2000 times by default: slides from one hospital are not independent, and the site-held-out question
is about hospitals. Comparisons are paired: each resample draws the same hospitals for both rows.

For each (encoder, aggregator, scheme) the slide's probability is averaged over seeds, and the pooled
out-of-fold AUC is reported with its interval, beside the mean and spread of the per-fold AUCs.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def collect(run_dir: str | Path) -> pd.DataFrame:
    run_dir = Path(run_dir)
    frames = []
    for p in run_dir.glob("*/*/*/seed_*/fold_*/predictions.csv"):
        enc, agg, scheme, seed = p.parts[-6], p.parts[-5], p.parts[-4], int(p.parts[-3].split("_")[1])
        frames.append(pd.read_csv(p).assign(encoder=enc, aggregator=agg, scheme=scheme, seed=seed))
    if not frames:
        raise FileNotFoundError(f"no predictions under {run_dir}")
    return pd.concat(frames, ignore_index=True)


def seed_mean(preds: pd.DataFrame) -> pd.DataFrame:
    keys = ["encoder", "aggregator", "scheme", "slide_id"]
    return preds.groupby(keys, as_index=False).agg(label=("label", "first"), tss=("tss", "first"),
                                                   fold=("fold", "first"), prob=("prob", "mean"))


def _auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def _site_index(tss: np.ndarray):
    sites, inv = np.unique(tss, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(sites))]
    return sites, members


def bootstrap_auc(y, ps: list[np.ndarray], tss, n_boot=2000, seed=0):
    """Resample sites; return an (n_boot, len(ps)) array of AUCs, same resample for every column."""
    rng = np.random.default_rng(seed)
    _, members = _site_index(np.asarray(tss))
    out = np.full((n_boot, len(ps)), np.nan)
    for b in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        out[b] = [roc_auc_score(yb, p[idx]) for p in ps]
    return out


def ci(a, level=0.95):
    a = a[np.isfinite(a)]
    lo, hi = np.percentile(a, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def summary_table(preds: pd.DataFrame, n_boot=2000) -> pd.DataFrame:
    rows = []
    sm = seed_mean(preds)
    for (enc, agg, scheme), g in sm.groupby(["encoder", "aggregator", "scheme"]):
        y, p, tss = g["label"].to_numpy(), g["prob"].to_numpy(), g["tss"].to_numpy()
        boot = bootstrap_auc(y, [p], tss, n_boot)[:, 0]
        per_fold = (preds[(preds.encoder == enc) & (preds.aggregator == agg) & (preds.scheme == scheme)]
                    .groupby(["seed", "fold"]).apply(lambda d: _auc(d["label"].to_numpy(), d["prob"].to_numpy()), include_groups=False))
        lo, hi = ci(boot)
        rows.append({"encoder": enc, "aggregator": agg, "scheme": scheme, "slides": len(g),
                     "seeds": preds.loc[(preds.encoder == enc) & (preds.scheme == scheme), "seed"].nunique(),
                     "auc": _auc(y, p), "auc_lo": lo, "auc_hi": hi,
                     "fold_auc_mean": float(np.nanmean(per_fold)), "fold_auc_sd": float(np.nanstd(per_fold)),
                     "bal_acc": balanced_accuracy_score(y, p >= 0.5)})
    return pd.DataFrame(rows)


def comparisons(preds: pd.DataFrame, n_boot=2000) -> pd.DataFrame:
    """Paired differences: encoders within each scheme, and the random-minus-site gap of each encoder.

    The gap is computed on the slides scored under both schemes; the difference of gaps between two
    encoders says whether one loses less when the hospital is new.
    """
    sm = seed_mean(preds)
    wide = sm.pivot_table(index=["slide_id"], columns=["encoder", "aggregator", "scheme"], values="prob")
    meta = sm.drop_duplicates("slide_id").set_index("slide_id").loc[wide.index]
    y, tss = meta["label"].to_numpy(), meta["tss"].to_numpy()
    rows = []
    cols = list(wide.columns)

    def add(name, a_cols, b_cols, kind):
        sub = wide[a_cols + b_cols].dropna()
        if sub.empty:
            return
        m = meta.loc[sub.index]
        yy, tt = m["label"].to_numpy(), m["tss"].to_numpy()
        ps = [sub[c].to_numpy() for c in a_cols + b_cols]
        boot = bootstrap_auc(yy, ps, tt, n_boot)
        point = np.array([_auc(yy, p) for p in ps])
        if kind == "diff":
            d, db = point[0] - point[1], boot[:, 0] - boot[:, 1]
        else:  # difference of gaps: (a_random - a_site) - (b_random - b_site)
            d = (point[0] - point[1]) - (point[2] - point[3])
            db = (boot[:, 0] - boot[:, 1]) - (boot[:, 2] - boot[:, 3])
        lo, hi = ci(db)
        rows.append({"comparison": name, "slides": len(sub), "diff": d, "lo": lo, "hi": hi,
                     "resolved": bool(lo > 0 or hi < 0)})

    for scheme in sorted({c[2] for c in cols}):
        within = [c for c in cols if c[2] == scheme]
        for a, b in combinations(within, 2):
            add(f"{a[0]}/{a[1]} minus {b[0]}/{b[1]} ({scheme})", [a], [b], "diff")
    pairs = sorted({(c[0], c[1]) for c in cols})
    for enc, agg in pairs:
        if (enc, agg, "random") in cols and (enc, agg, "site") in cols:
            add(f"{enc}/{agg}: random minus site (gap)", [(enc, agg, "random")], [(enc, agg, "site")], "diff")
    for (a, aa), (b, bb) in combinations(pairs, 2):
        need = [(a, aa, "random"), (a, aa, "site"), (b, bb, "random"), (b, bb, "site")]
        if all(c in cols for c in need):
            add(f"gap of {a}/{aa} minus gap of {b}/{bb}", need[:2], need[2:], "gap")
    return pd.DataFrame(rows)
