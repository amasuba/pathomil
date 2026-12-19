"""Tile features with a frozen encoder, one HDF5 file per slide and encoder.

`<features>/<encoder>/<slide_id>.h5` holds `features` (n_tiles x dim, float16) and `coords`.
A slide is skipped if its file exists, so the stage resumes after an interruption. Files are written
to a temporary name and moved into place when complete.
"""
from __future__ import annotations

import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import encoders, tiling
from .utils import atomic_replace, ensure_dir


class TileDataset(Dataset):
    """Reads tiles of one slide from level 0 (or the nearest lower-resolution level) and resizes them."""

    def __init__(self, slide_path: str, grid: dict, transform):
        self.path = slide_path
        self.coords = grid["coords"]
        self.tile0 = int(grid["tile0"])
        self.tile_px = int(grid["tile_px"])
        self.transform = transform
        self._slide = None  # opened lazily, once per worker

    def __len__(self):
        return len(self.coords)

    def _open(self):
        import openslide

        if self._slide is None:
            self._slide = openslide.open_slide(self.path)
            ds = self.tile0 / self.tile_px  # wanted downsample from level 0
            self.level = self._slide.get_best_level_for_downsample(max(ds, 1.0))
            self.level_ds = self._slide.level_downsamples[self.level]
        return self._slide

    def __getitem__(self, i):
        s = self._open()
        x, y = (int(v) for v in self.coords[i])
        size = max(1, int(round(self.tile0 / self.level_ds)))
        img = s.read_region((x, y), self.level, (size, size)).convert("RGB")
        if size != self.tile_px:
            img = img.resize((self.tile_px, self.tile_px))
        return self.transform(img)


@torch.no_grad()
def embed_slide(model, ds: TileDataset, device, batch_size: int, workers: int, amp: bool) -> np.ndarray:
    dl = DataLoader(ds, batch_size=batch_size, num_workers=workers, pin_memory=device.type == "cuda",
                    persistent_workers=False)
    out = []
    for xb in dl:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            f = model(xb)
        out.append(f.float().cpu().numpy().astype(np.float16))
    return np.concatenate(out) if out else np.zeros((0, 1), np.float16)


def run(cfg: dict, slides, encoder_name: str) -> None:
    e = cfg["extract"]
    device = torch.device(e.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    coords_dir = Path(cfg["paths"]["coords"])
    out = ensure_dir(Path(cfg["paths"]["features"]) / encoder_name)
    todo = [r for r in slides.itertuples()
            if r.path and (coords_dir / f"{r.slide_id}.h5").exists() and not (out / f"{r.slide_id}.h5").exists()]
    print(f"{encoder_name}: {len(todo)} slides to embed on {device}")
    if not todo:
        return
    model = encoders.build(encoder_name).to(device)
    tf = encoders.transform(cfg["tiling"].get("encoder_px", 224))
    for i, r in enumerate(todo, 1):
        grid = tiling.load_grid(coords_dir / f"{r.slide_id}.h5")
        if len(grid["coords"]) == 0:
            print(f"[{i}/{len(todo)}] {r.slide_id}: no tissue tiles, skipped")
            continue
        t0 = time.time()
        try:
            feats = embed_slide(model, TileDataset(r.path, grid, tf), device, e["batch_size"], e["workers"], e.get("amp", True))
        except Exception as ex:
            print(f"[{i}/{len(todo)}] {r.slide_id}: FAILED {type(ex).__name__}: {ex}")
            continue
        tmp = out / f"{r.slide_id}.h5.tmp"
        with h5py.File(tmp, "w") as f:
            f.create_dataset("features", data=feats)
            f.create_dataset("coords", data=grid["coords"])
            f.attrs["encoder"] = encoder_name
        atomic_replace(tmp, out / f"{r.slide_id}.h5")
        print(f"[{i}/{len(todo)}] {r.slide_id}: {feats.shape[0]} x {feats.shape[1]} in {time.time() - t0:.0f} s")


def load_features(cfg: dict, encoder_name: str, slide_id: str) -> np.ndarray:
    with h5py.File(Path(cfg["paths"]["features"]) / encoder_name / f"{slide_id}.h5", "r") as f:
        return f["features"][:]
