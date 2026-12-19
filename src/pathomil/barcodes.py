"""TCGA barcodes: the hospital (tissue source site) and the patient are encoded in every slide name.

A slide file such as `TCGA-05-4244-01Z-00-DX1.<uuid>.svs` reads
    TCGA - 05   - 4244    - 01Z ...  - DX1
         TSS    participant  sample     slide
The tissue source site (TSS) code identifies the institution that contributed the tissue; it is the
unit held out in the site-held-out scheme. The patient is TCGA-<TSS>-<participant>, which is the unit
kept together in every split so that no patient has slides on both sides of a fold.
"""
from __future__ import annotations

import re

_BARCODE = re.compile(r"(TCGA)-([A-Z0-9]{2})-([A-Z0-9]{4})(?:-([0-9]{2})([A-Z])?)?", re.IGNORECASE)


def parse(name: str) -> dict:
    """Parse a TCGA slide or file name. Raises ValueError if no barcode is found."""
    m = _BARCODE.search(name)
    if not m:
        raise ValueError(f"no TCGA barcode in {name!r}")
    _, tss, participant, sample, _vial = m.groups()
    tss = tss.upper()
    participant = participant.upper()
    return {
        "tss": tss,
        "patient": f"TCGA-{tss}-{participant}",
        "sample_type": sample or "",
        "is_tumour": (sample or "01") < "10",  # sample types 01-09 are tumour, 10-19 normal
        "is_diagnostic": "-DX" in name.upper(),
    }


def slide_id(file_name: str) -> str:
    """The slide id used throughout: the file name without its extension (the uuid part is kept)."""
    return file_name.rsplit(".svs", 1)[0] if file_name.lower().endswith(".svs") else file_name
