"""Build the slide list from the NCI Genomic Data Commons (GDC) API.

Writes two files into `paths.meta`:
  - `gdc_manifest.txt`: the manifest format that `gdc-client download -m` reads;
  - `slides.csv`: one row per slide with its label, patient and tissue source site (hospital).

Only formalin-fixed diagnostic slides (`-DX` in the name) of primary tumours are kept, one label per
project (TCGA-LUAD -> 0, TCGA-LUSC -> 1 by default).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import barcodes
from .utils import ensure_dir

GDC_FILES = "https://api.gdc.cancer.gov/files"


def query_gdc(projects: list[str], page_size: int = 2000) -> list[dict]:
    import requests

    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": projects}},
            {"op": "in", "content": {"field": "data_format", "value": ["SVS"]}},
            {"op": "in", "content": {"field": "experimental_strategy", "value": ["Diagnostic Slide"]}},
            {"op": "in", "content": {"field": "access", "value": ["open"]}},
        ],
    }
    fields = "file_id,file_name,md5sum,file_size,cases.project.project_id,cases.submitter_id"
    hits, start = [], 0
    while True:
        params = {"filters": json.dumps(filters), "fields": fields, "format": "JSON",
                  "size": str(page_size), "from": str(start)}
        r = requests.get(GDC_FILES, params=params, timeout=120)
        r.raise_for_status()
        data = r.json()["data"]
        hits += data["hits"]
        start += page_size
        if start >= data["pagination"]["total"]:
            break
    return hits


def build_tables(hits: list[dict], labels: dict[str, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for h in hits:
        project = h["cases"][0]["project"]["project_id"]
        b = barcodes.parse(h["file_name"])
        if not (b["is_diagnostic"] and b["is_tumour"]):
            continue
        rows.append({
            "slide_id": barcodes.slide_id(h["file_name"]),
            "file_id": h["file_id"],
            "file_name": h["file_name"],
            "md5": h["md5sum"],
            "size": h["file_size"],
            "project": project,
            "label": labels[project],
            "patient": b["patient"],
            "tss": b["tss"],
        })
    slides = pd.DataFrame(rows).sort_values("slide_id").reset_index(drop=True)
    manifest = slides.rename(columns={"file_id": "id", "file_name": "filename"})[["id", "filename", "md5", "size"]]
    manifest = manifest.assign(state="released")
    return slides, manifest


def run(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    meta = ensure_dir(cfg["paths"]["meta"])
    hits = query_gdc(d["projects"])
    slides, manifest = build_tables(hits, d["labels"])
    manifest.to_csv(meta / "gdc_manifest.txt", sep="\t", index=False)
    slides.to_csv(meta / "slides.csv", index=False)
    summarise(slides)
    return slides


def summarise(slides: pd.DataFrame) -> None:
    gb = slides["size"].sum() / 1e9
    print(f"{len(slides)} slides, {slides.patient.nunique()} patients, {slides.tss.nunique()} sites, {gb:.0f} GB")
    print(slides.groupby("project").agg(slides=("slide_id", "size"), patients=("patient", "nunique"),
                                        sites=("tss", "nunique")).to_string())
    mixed = slides.groupby("tss")["label"].nunique()
    print(f"sites contributing both classes: {(mixed > 1).sum()} of {len(mixed)}")


def attach_local_paths(slides: pd.DataFrame, slide_dir: str | Path) -> pd.DataFrame:
    """gdc-client saves each file as <slide_dir>/<file_id>/<file_name>; find each one, or a flat layout."""
    slide_dir = Path(slide_dir)
    paths = []
    for r in slides.itertuples():
        for cand in (slide_dir / r.file_id / r.file_name, slide_dir / r.file_name):
            if cand.exists():
                paths.append(str(cand))
                break
        else:
            paths.append("")
    out = slides.copy()
    out["path"] = paths
    return out
