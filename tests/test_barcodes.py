import pytest

from pathomil import barcodes


def test_parse_diagnostic_slide():
    b = barcodes.parse("TCGA-05-4244-01Z-00-DX1.d4ff32cd-38cf-40ea-8213-45c2b100ac01.svs")
    assert b["tss"] == "05" and b["patient"] == "TCGA-05-4244"
    assert b["is_tumour"] and b["is_diagnostic"]


def test_normal_and_frozen():
    b = barcodes.parse("TCGA-AB-1234-11A-01-TS1.abc.svs")
    assert not b["is_tumour"] and not b["is_diagnostic"]


def test_slide_id_and_error():
    assert barcodes.slide_id("TCGA-05-4244-01Z-00-DX1.x.svs") == "TCGA-05-4244-01Z-00-DX1.x"
    with pytest.raises(ValueError):
        barcodes.parse("no-barcode-here.svs")
