"""Tissue detection and the tile grid of each slide.

Tiles are `tile_px` pixels at `target_mpp` microns per pixel (default 256 px at 0.5 um/px, about 20x),
the setting most pathology foundation models were trained at. For each slide we store the top-left
corner of every tissue tile in level-0 coordinates, together with the level-0 size of a tile, in
`<coords>/<slide_id>.h5`. The pixels themselves are read later, during feature extraction.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import numpy as np

from .utils import atomic_replace, ensure_dir

DEFAULT_MPP = 0.25  # used only when a slide records no resolution (most TCGA scans are 40x, 0.25 um/px)


def slide_mpp(slide) -> tuple[float, bool]:
    """Microns per pixel at level 0, and whether it came from the file rather than the default."""
    props = slide.properties
    for key in ("openslide.mpp-x", "aperio.MPP"):
        if key in props:
            try:
                return float(props[key]), True
            except ValueError:
                pass
    return DEFAULT_MPP, False


def tissue_mask(thumb_rgb: np.ndarray, min_sat: int = 15, close_px: int = 5) -> np.ndarray:
    """Tissue mask from a thumbnail: Otsu on HSV saturation, then a morphological close and open.

    Glass and background are grey or white (low saturation); stained tissue is not. Pen marks are
    often saturated too, so very dark pixels (value < 40) are dropped as well.
    """
    hsv = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    blur = cv2.medianBlur(sat, 7)
    thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (blur > max(thr, min_sat)) & (val > 40)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask.astype(bool)


def tile_grid(slide, tile_px: int = 256, target_mpp: float = 0.5, thumb_mpp: float = 8.0,
              min_tissue: float = 0.5, max_tiles: int | None = None, seed: int = 0) -> dict:
    """Return the level-0 corners of tissue tiles and the level-0 tile size."""
    mpp0, mpp_known = slide_mpp(slide)
    w0, h0 = slide.dimensions
    tile0 = int(round(tile_px * target_mpp / mpp0))          # tile edge in level-0 pixels
    scale = mpp0 / thumb_mpp                                   # level-0 px -> thumbnail px
    thumb = np.asarray(slide.get_thumbnail((max(1, int(w0 * scale)), max(1, int(h0 * scale)))).convert("RGB"))
    mask = tissue_mask(thumb)
    sy, sx = mask.shape[0] / h0, mask.shape[1] / w0             # actual thumbnail scale (rounding)
    xs = np.arange(0, w0 - tile0 + 1, tile0)
    ys = np.arange(0, h0 - tile0 + 1, tile0)
    integral = cv2.integral(mask.astype(np.uint8))
    coords = []
    for y in ys:
        ty0, ty1 = int(y * sy), max(int(y * sy) + 1, int((y + tile0) * sy))
        for x in xs:
            tx0, tx1 = int(x * sx), max(int(x * sx) + 1, int((x + tile0) * sx))
            area = (ty1 - ty0) * (tx1 - tx0)
            s = integral[ty1, tx1] - integral[ty0, tx1] - integral[ty1, tx0] + integral[ty0, tx0]
            if s >= min_tissue * area:
                coords.append((x, y))
    coords = np.asarray(coords, dtype=np.int64).reshape(-1, 2)
    if max_tiles and len(coords) > max_tiles:
        rng = np.random.default_rng(seed)
        coords = coords[np.sort(rng.choice(len(coords), max_tiles, replace=False))]
    return {"coords": coords, "tile0": tile0, "mpp0": mpp0, "mpp_known": mpp_known,
            "tile_px": tile_px, "target_mpp": target_mpp, "tissue_fraction": float(mask.mean())}


def save_grid(path: Path, grid: dict) -> None:
    tmp = path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("coords", data=grid["coords"])
        for k in ("tile0", "mpp0", "mpp_known", "tile_px", "target_mpp", "tissue_fraction"):
            f.attrs[k] = grid[k]
    atomic_replace(tmp, path)


def load_grid(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        g = {k: f.attrs[k] for k in f.attrs}
        g["coords"] = f["coords"][:]
    return g


def run(cfg: dict, slides) -> None:
    """Tile every slide that has a local path and no grid yet."""
    import openslide

    t = cfg["tiling"]
    out = ensure_dir(cfg["paths"]["coords"])
    todo = [r for r in slides.itertuples() if r.path and not (out / f"{r.slide_id}.h5").exists()]
    print(f"tiling {len(todo)} slides ({len(slides) - len(todo)} already done or missing)")
    for i, r in enumerate(todo, 1):
        try:
            with openslide.open_slide(r.path) as s:
                g = tile_grid(s, t["tile_px"], t["target_mpp"], t.get("thumb_mpp", 8.0),
                              t["min_tissue"], t.get("max_tiles"), t.get("seed", 0))
        except Exception as e:  # a corrupt or truncated download should not stop the batch
            print(f"[{i}/{len(todo)}] {r.slide_id}: FAILED {type(e).__name__}: {e}")
            continue
        save_grid(out / f"{r.slide_id}.h5", g)
        flag = "" if g["mpp_known"] else " (mpp missing, assumed 0.25)"
        print(f"[{i}/{len(todo)}] {r.slide_id}: {len(g['coords'])} tiles{flag}")
