"""Command line: `python -m pathomil <stage> --config configs/tcga_nsclc.yaml [options]`.

Stages, in order:
  manifest      query the GDC and write meta/gdc_manifest.txt and meta/slides.csv
  status        count downloaded slides, tile grids and feature files per encoder
  check-access  confirm the Hugging Face weights of each encoder can be fetched (HF_TOKEN)
  tile          tissue detection and tile grid for every downloaded slide
  extract       tile features with one frozen encoder (--encoder)
  train         ABMIL for one encoder and one scheme (--encoder, --scheme random|site)
  probe         predict the hospital from slide features (the site probe)
  report        tables, paired comparisons and the figure
Every stage skips finished work, so any of them can be stopped and run again.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .utils import load_config


def _slides(cfg: dict) -> pd.DataFrame:
    from .gdc import attach_local_paths

    meta = Path(cfg["paths"]["meta"]) / "slides.csv"
    if not meta.exists():
        raise SystemExit(f"{meta} not found: run `python -m pathomil manifest` first")
    s = attach_local_paths(pd.read_csv(meta), cfg["paths"]["slides"])
    lim = cfg["data"].get("limit_slides")
    if lim:  # for a smoke test on a handful of slides
        s = s[s["path"] != ""].groupby("label", group_keys=False).head(lim // 2).reset_index(drop=True)
    return s


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="pathomil", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["manifest", "status", "check-access", "tile", "extract", "train", "probe", "report"])
    ap.add_argument("--config", default="configs/tcga_nsclc.yaml")
    ap.add_argument("--encoder", action="append", help="encoder name; repeat for several (default: config list)")
    ap.add_argument("--scheme", action="append", choices=["random", "site"], help="default: both")
    ap.add_argument("--aggregator", choices=["abmil", "meanpool"], help="override train.aggregator")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    encs = args.encoder or cfg["encoders"]
    schemes = args.scheme or ["random", "site"]
    if args.aggregator:
        cfg["train"]["aggregator"] = args.aggregator

    if args.stage == "manifest":
        from . import gdc

        gdc.run(cfg)
    elif args.stage == "status":
        s = _slides(cfg)
        coords = Path(cfg["paths"]["coords"])
        print(f"slides listed {len(s)}, downloaded {(s['path'] != '').sum()}, "
              f"tiled {sum((coords / f'{x}.h5').exists() for x in s['slide_id'])}")
        for e in encs:
            fd = Path(cfg["paths"]["features"]) / e
            print(f"  features {e}: {sum((fd / f'{x}.h5').exists() for x in s['slide_id'])}")
    elif args.stage == "check-access":
        from . import encoders

        for k, v in encoders.check_access(encs).items():
            print(f"{k:16s} {v}")
    elif args.stage == "tile":
        from . import tiling

        tiling.run(cfg, _slides(cfg))
    elif args.stage == "extract":
        from . import extract

        s = _slides(cfg)
        for e in encs:
            extract.run(cfg, s, e)
    elif args.stage == "train":
        from . import train

        s = _slides(cfg)
        for e in encs:
            for sc in schemes:
                train.run(cfg, s, e, sc)
    elif args.stage == "probe":
        from . import probe
        from .utils import ensure_dir

        t = probe.run(cfg, _slides(cfg), encs)
        print(t.to_string(index=False))
        out = ensure_dir(Path(cfg["paths"]["runs"]) / cfg["run_name"] / "report")
        t.to_csv(out / "site_probe.csv", index=False)
    elif args.stage == "report":
        from . import report

        report.run(cfg)


if __name__ == "__main__":
    main()
