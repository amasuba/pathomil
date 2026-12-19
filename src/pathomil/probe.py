"""How much of the hospital can be read from the features? (the site probe)

A linear classifier is trained to predict the tissue source site from each slide's mean tile
embedding, over the sites with at least `min_slides` slides, scored by balanced accuracy in stratified
5-fold cross-validation. If it succeeds well above chance, a slide-level model has the hospital within
reach and can use it as a shortcut.

In TCGA-LUAD/LUSC every site contributed slides of one cancer type only (0 of 68 sites have both), so
the site is partly predictable from the label alone. Two controls separate that from the image signal:
  - `label_only`: predict the site from the label alone (the best any label-driven shortcut can do);
  - the probe is repeated within each class, where the label carries no information about the site.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def slide_means(feat_dir: Path, slide_ids) -> np.ndarray:
    out = []
    for sid in slide_ids:
        with h5py.File(feat_dir / f"{sid}.h5", "r") as f:
            out.append(f["features"][:].astype(np.float32).mean(0))
    return np.stack(out)


def _probe(X, y, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = cross_val_predict(clf, X, y, cv=cv)
    return balanced_accuracy_score(y, pred)


def run(cfg: dict, slides: pd.DataFrame, encoders: list[str]) -> pd.DataFrame:
    p = cfg["probe"]
    counts = slides["tss"].value_counts()
    keep = counts[counts >= p["min_slides"]].index
    d = slides[slides["tss"].isin(keep)].reset_index(drop=True)
    rows = []
    # label-only control: each slide gets the most common site of its class
    major = d.groupby("label")["tss"].agg(lambda s: s.value_counts().index[0])
    rows.append({"encoder": "label_only", "subset": "all", "sites": d.tss.nunique(), "slides": len(d),
                 "bal_acc": balanced_accuracy_score(d["tss"], d["label"].map(major)), "chance": 1 / d.tss.nunique()})
    for enc in encoders:
        feat_dir = Path(cfg["paths"]["features"]) / enc
        have = d["slide_id"].map(lambda s: (feat_dir / f"{s}.h5").exists())
        dd = d[have].reset_index(drop=True)
        dd = dd[dd["tss"].map(dd["tss"].value_counts()) >= p["min_slides"]].reset_index(drop=True)
        if dd.tss.nunique() < 2:
            continue
        X = slide_means(feat_dir, dd["slide_id"])
        rows.append({"encoder": enc, "subset": "all", "sites": dd.tss.nunique(), "slides": len(dd),
                     "bal_acc": _probe(X, dd["tss"].to_numpy()), "chance": 1 / dd.tss.nunique()})
        for lab in sorted(dd["label"].unique()):
            m = (dd["label"] == lab).to_numpy()
            ys = dd.loc[m, "tss"]
            ok = ys.map(ys.value_counts()) >= p["min_slides"]
            if ok.sum() < 10 or ys[ok].nunique() < 2:
                continue
            rows.append({"encoder": enc, "subset": f"label={lab}", "sites": ys[ok].nunique(), "slides": int(ok.sum()),
                         "bal_acc": _probe(X[m][ok.to_numpy()], ys[ok].to_numpy()), "chance": 1 / ys[ok].nunique()})
    return pd.DataFrame(rows)
