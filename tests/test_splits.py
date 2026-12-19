import numpy as np
import pandas as pd

from pathomil import splits


def synthetic_slides(n_sites=24, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sites):
        p1 = rng.choice([0.1, 0.5, 0.9])          # sites lean towards one class, as in TCGA
        for pt in range(rng.integers(3, 15)):
            lab = int(rng.random() < p1)
            for k in range(rng.integers(1, 3)):
                rows.append({"slide_id": f"S{s}-P{pt}-{k}", "patient": f"S{s}-P{pt}", "tss": f"{s:02d}", "label": lab})
    return pd.DataFrame(rows)


def test_random_folds_keep_patients_together():
    d = synthetic_slides()
    f = splits.random_folds(d, 5, 0)
    assert (d.assign(f=f).groupby("patient")["f"].nunique() == 1).all()
    assert set(f) == set(range(5))


def test_site_folds_hold_out_whole_sites_with_both_classes():
    d = synthetic_slides()
    f = splits.site_folds(d, 5, 0)
    assert (d.assign(f=f).groupby("tss")["f"].nunique() == 1).all()
    for k in range(5):
        assert d.loc[f == k, "label"].nunique() == 2
    sizes = np.bincount(f)
    assert sizes.max() <= 2.5 * sizes.min()


def test_inner_val_grouping():
    d = synthetic_slides()
    m = splits.inner_val(d, "site", 0.2, 0)
    assert not set(d.loc[m, "tss"]) & set(d.loc[~m, "tss"])
    m = splits.inner_val(d, "random", 0.2, 0)
    assert not set(d.loc[m, "patient"]) & set(d.loc[~m, "patient"])
