"""The two evaluation schemes, both keeping each patient's slides on one side of every split.

- `random`: stratified k-fold over patients. The usual benchmark protocol: training and test slides
  come from the same hospitals.
- `site`: k-fold over tissue source sites (hospitals). Every slide of a test hospital is unseen in
  training, which is the question this project asks.

Sites are assigned to site folds greedily, largest first, to the fold whose slide count is furthest
below its share, while keeping both classes present in every test fold. Inside each training set a
validation split for early stopping is drawn the same way (by patient for `random`, by site for
`site`), so model selection never sees the test hospitals.

In TCGA-LUAD/LUSC each hospital contributed one cancer type only, so under `random` the hospital is a
perfect proxy for the label, and a model may learn the hospital instead of the tumour. Under `site`
that shortcut cannot help on the test hospitals, which is what makes the gap between the two schemes
a measure of it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def random_folds(slides: pd.DataFrame, k: int, seed: int) -> np.ndarray:
    fold = np.full(len(slides), -1)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, te) in enumerate(sgkf.split(slides, slides["label"], slides["patient"])):
        fold[te] = f
    return fold


def site_folds(slides: pd.DataFrame, k: int, seed: int) -> np.ndarray:
    """Greedy balanced assignment of whole sites to k folds, with both classes in every fold."""
    rng = np.random.default_rng(seed)
    per_site = slides.groupby("tss")["label"].agg(n="size", pos="sum").reset_index()
    per_site["neg"] = per_site["n"] - per_site["pos"]
    # random tie-break, then largest sites first
    per_site = per_site.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).sort_values("n", ascending=False, kind="stable")
    n_tot, pos_tot = per_site["n"].sum(), per_site["pos"].sum()
    load = np.zeros(k)
    pos = np.zeros(k)
    assign = {}
    for r in per_site.itertuples():
        # deficit in slides, plus a smaller weight on deficit in positives, so classes stay mixed
        score = (n_tot / k - load) / max(n_tot / k, 1) + 0.5 * (pos_tot / k - pos) / max(pos_tot / k, 1)
        f = int(np.argmax(score))
        assign[r.tss] = f
        load[f] += r.n
        pos[f] += r.pos
    fold = slides["tss"].map(assign).to_numpy()
    for f in range(k):
        labs = slides.loc[fold == f, "label"]
        if labs.nunique() < 2:
            raise ValueError(f"site fold {f} has one class only; lower k or check the slide list")
    return fold


def inner_val(train: pd.DataFrame, scheme: str, frac: float, seed: int) -> np.ndarray:
    """Boolean mask over `train` marking the validation part, grouped like the outer scheme."""
    group = train["tss"] if scheme == "site" else train["patient"]
    k = max(2, int(round(1 / frac)))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    _, va = next(sgkf.split(train, train["label"], group))
    mask = np.zeros(len(train), bool)
    mask[va] = True
    return mask


def make(slides: pd.DataFrame, scheme: str, k: int, seed: int) -> np.ndarray:
    if scheme == "random":
        return random_folds(slides, k, seed)
    if scheme == "site":
        return site_folds(slides, k, seed)
    raise ValueError(scheme)


def describe(slides: pd.DataFrame, fold: np.ndarray) -> pd.DataFrame:
    d = slides.assign(fold=fold)
    return d.groupby("fold").agg(slides=("slide_id", "size"), patients=("patient", "nunique"),
                                 sites=("tss", "nunique"), frac_label1=("label", "mean")).round(3)
