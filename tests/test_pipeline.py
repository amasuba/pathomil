"""End to end on synthetic features: train both schemes, probe, report."""
import h5py
import numpy as np
import pandas as pd

from pathomil import evaluate, probe, report, train
from tests.test_splits import synthetic_slides


def make_features(root, slides, dim=32, site_shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    site_vec = {s: rng.normal(0, 1, dim) for s in slides["tss"].unique()}
    d = root / "features" / "toy"
    d.mkdir(parents=True)
    for r in slides.itertuples():
        n = int(rng.integers(20, 60))
        x = rng.normal(0, 1, (n, dim))
        k = rng.choice(n, n // 4, replace=False)
        x[k, 0] += 2.5 if r.label == 1 else -2.5            # a few informative tiles per slide
        x += site_shift * site_vec[r.tss]
        with h5py.File(d / f"{r.slide_id}.h5", "w") as f:
            f.create_dataset("features", data=x.astype(np.float16))


def cfg(root):
    return {"run_name": "t", "paths": {"features": str(root / "features"), "runs": str(root / "runs")},
            "train": {"aggregator": "abmil", "hidden": 32, "dropout": 0.0, "lr": 3e-3, "weight_decay": 1e-4,
                      "epochs": 6, "min_epochs": 2, "patience": 3, "accumulate": 4, "max_instances": 40,
                      "cache_features": True},
            "eval": {"k_folds": 3, "split_seed": 1, "seeds": [0], "val_frac": 0.25, "n_boot": 100},
            "probe": {"min_slides": 3}}


def test_end_to_end(tmp_path):
    slides = synthetic_slides(n_sites=18)
    make_features(tmp_path, slides, site_shift=0.8)
    c = cfg(tmp_path)
    for scheme in ("random", "site"):
        train.run(c, slides, "toy", scheme)
    train.run(c, slides, "toy", "random")                   # second call resumes: nothing to redo
    ledger = pd.read_csv(tmp_path / "runs" / "t" / "ledger.csv")
    assert len(ledger) == 6 and (ledger.status == "done").all()
    preds = evaluate.collect(tmp_path / "runs" / "t")
    s = evaluate.summary_table(preds, 100)
    assert set(s.scheme) == {"random", "site"} and (s.auc > 0.8).all()
    comps = evaluate.comparisons(preds, 100)
    assert comps.comparison.str.contains("gap").any()
    pt = probe.run(c, slides, ["toy"])
    toy = pt[(pt.encoder == "toy") & (pt.subset == "all")].iloc[0]
    assert toy.bal_acc > toy.chance                         # the site shift is readable from features
    out = report.run(c, pt)
    assert (out / "results.md").exists() and (out / "auc_random_vs_site.png").exists()
