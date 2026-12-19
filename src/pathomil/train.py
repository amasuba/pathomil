"""Train and test the MIL aggregator for every (encoder, scheme, seed, fold).

Outputs, under `<runs>/<run_name>/<encoder>/<aggregator>/<scheme>/seed_<s>/fold_<f>/`:
  predictions.csv  slide_id, label, prob (probability of label 1), tss, fold
  history.csv      epoch, train loss, validation loss and AUC
Each finished unit is recorded in `<runs>/<run_name>/ledger.csv`; finished units are skipped on rerun.
"""
from __future__ import annotations

import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from . import model as models
from . import splits
from .utils import Ledger, atomic_replace, ensure_dir, seed_everything


class BagStore:
    """Reads a slide's features from disk, or from memory if `cache` is set."""

    def __init__(self, feat_dir: Path, cache: bool):
        self.dir = Path(feat_dir)
        self.cache = {} if cache else None

    def get(self, slide_id: str) -> np.ndarray:
        if self.cache is not None and slide_id in self.cache:
            return self.cache[slide_id]
        with h5py.File(self.dir / f"{slide_id}.h5", "r") as f:
            x = f["features"][:]
        if self.cache is not None:
            self.cache[slide_id] = x
        return x

    def dim(self, slide_id: str) -> int:
        with h5py.File(self.dir / f"{slide_id}.h5", "r") as f:
            return int(f["features"].shape[1])


def _bag(store: BagStore, sid: str, device, max_instances: int | None, rng: np.random.Generator | None):
    x = store.get(sid)
    if max_instances and rng is not None and len(x) > max_instances:
        x = x[rng.choice(len(x), max_instances, replace=False)]
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)


@torch.no_grad()
def predict(net, store, ids, device) -> np.ndarray:
    net.eval()
    out = []
    for sid in ids:
        logits = net(_bag(store, sid, device, None, None))
        out.append(torch.softmax(logits, -1)[0, 1].item())
    return np.asarray(out)


def _auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def fit_one(train_df, val_df, test_df, store, in_dim, cfg, seed, device, log_prefix=""):
    t = cfg["train"]
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    net = models.build(t["aggregator"], in_dim, hidden=t["hidden"], dropout=t["dropout"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    # class weights from the training labels, so an unbalanced fold does not tip the decision
    counts = np.bincount(train_df["label"], minlength=2).astype(float)
    weight = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    lossf = nn.CrossEntropyLoss(weight=weight)
    best, best_state, bad, hist = -np.inf, None, 0, []
    ids, ys = train_df["slide_id"].to_numpy(), train_df["label"].to_numpy()
    for ep in range(1, t["epochs"] + 1):
        net.train()
        order = rng.permutation(len(ids))
        tot = 0.0
        opt.zero_grad()
        for j, i in enumerate(order, 1):
            logits = net(_bag(store, ids[i], device, t.get("max_instances"), rng))
            loss = lossf(logits, torch.tensor([ys[i]], device=device)) / t["accumulate"]
            loss.backward()
            tot += loss.item() * t["accumulate"]
            if j % t["accumulate"] == 0 or j == len(order):
                opt.step()
                opt.zero_grad()
        sched.step()
        pv = predict(net, store, val_df["slide_id"], device)
        yv = val_df["label"].to_numpy()
        vloss = float(nn.functional.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6),
                                                         torch.tensor(yv, dtype=torch.float64)))
        vauc = _auc(yv, pv)
        score = vauc if np.isfinite(vauc) else -vloss
        hist.append({"epoch": ep, "train_loss": tot / len(order), "val_loss": vloss, "val_auc": vauc})
        if score > best + 1e-4:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        if ep >= t["min_epochs"] and bad >= t["patience"]:
            break
    net.load_state_dict(best_state)
    return predict(net, store, test_df["slide_id"], device), pd.DataFrame(hist)


def run(cfg: dict, slides: pd.DataFrame, encoder: str, scheme: str) -> None:
    t, ev = cfg["train"], cfg["eval"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_dir = Path(cfg["paths"]["features"]) / encoder
    have = {p.stem for p in feat_dir.glob("*.h5")}
    data = slides[slides["slide_id"].isin(have)].reset_index(drop=True)
    if len(data) < len(slides):
        print(f"{encoder}: features for {len(data)} of {len(slides)} slides")
    run_dir = ensure_dir(Path(cfg["paths"]["runs"]) / cfg["run_name"])
    ledger = Ledger(run_dir / "ledger.csv", ["encoder", "aggregator", "scheme", "seed", "fold", "n_train", "n_test", "test_auc", "minutes"])
    store = BagStore(feat_dir, t.get("cache_features", False))
    in_dim = store.dim(data["slide_id"].iloc[0])
    # the outer folds depend on the split seed only, so every encoder and seed sees the same test sets
    fold = splits.make(data, scheme, ev["k_folds"], ev["split_seed"])
    data.assign(fold=fold).to_csv(run_dir / f"folds_{scheme}.csv", index=False)
    print(splits.describe(data, fold).to_string())
    for seed in ev["seeds"]:
        for f in range(ev["k_folds"]):
            key = f"{encoder}|{t['aggregator']}|{scheme}|{seed}|{f}"
            if ledger.done(key):
                continue
            t0 = time.time()
            train_all, test = data[fold != f].reset_index(drop=True), data[fold == f].reset_index(drop=True)
            vmask = splits.inner_val(train_all, scheme, ev["val_frac"], seed + 1000 * f)
            prob, hist = fit_one(train_all[~vmask], train_all[vmask], test, store, in_dim, cfg, seed, device)
            out = ensure_dir(run_dir / encoder / t["aggregator"] / scheme / f"seed_{seed}" / f"fold_{f}")
            pred = test[["slide_id", "label", "tss", "patient"]].assign(prob=prob, fold=f)
            tmp = out / "predictions.csv.tmp"
            pred.to_csv(tmp, index=False)
            atomic_replace(tmp, out / "predictions.csv")
            hist.to_csv(out / "history.csv", index=False)
            auc = _auc(pred["label"], pred["prob"])
            mins = (time.time() - t0) / 60
            ledger.add(key, encoder=encoder, aggregator=t["aggregator"], scheme=scheme, seed=seed, fold=f,
                       n_train=len(train_all), n_test=len(test), test_auc=f"{auc:.4f}", minutes=f"{mins:.1f}")
            print(f"{key}: test AUC {auc:.3f} ({len(test)} slides, {mins:.1f} min)")
