import numpy as np
import torch
from PIL import Image

from pathomil import encoders, extract, tiling


def _slide_png(tmp_path):
    img = np.full((1024, 1536, 3), 240, np.uint8)          # glass
    img[200:800, 300:900] = (200, 80, 150)                  # a block of pink "tissue"
    p = tmp_path / "TCGA-05-4244-01Z-00-DX1.test.png"
    Image.fromarray(img).save(p)
    return p


def test_grid_covers_tissue_only(tmp_path):
    import openslide

    p = _slide_png(tmp_path)
    with openslide.open_slide(str(p)) as s:
        g = tiling.tile_grid(s, tile_px=32, target_mpp=0.5, thumb_mpp=2.0, min_tissue=0.5)
    assert g["tile0"] == 64 and not g["mpp_known"]           # 0.25 um/px assumed -> 64 px at level 0
    c = g["coords"]
    assert len(c) > 0
    assert (c[:, 0] >= 300 - 64).all() and (c[:, 0] <= 900).all()
    assert (c[:, 1] >= 200 - 64).all() and (c[:, 1] <= 800).all()
    tiling.save_grid(tmp_path / "g.h5", g)
    g2 = tiling.load_grid(tmp_path / "g.h5")
    assert np.array_equal(g2["coords"], c) and int(g2["tile0"]) == 64


def test_tile_dataset_and_embedding(tmp_path):
    import openslide

    p = _slide_png(tmp_path)
    with openslide.open_slide(str(p)) as s:
        g = tiling.tile_grid(s, tile_px=32, target_mpp=0.5, thumb_mpp=2.0)
    ds = extract.TileDataset(str(p), g, encoders.transform(28))
    x = ds[0]
    assert x.shape == (3, 28, 28)
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 28 * 28, 16))
    f = extract.embed_slide(net, ds, torch.device("cpu"), batch_size=8, workers=0, amp=False)
    assert f.shape == (len(g["coords"]), 16) and f.dtype == np.float16
