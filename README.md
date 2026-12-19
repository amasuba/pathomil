# PathoMIL

**Do pathology foundation models carry across hospitals?**
Attention-based multiple instance learning on frozen DINOv2 and pathology foundation-model features,
evaluated on random splits and with whole hospitals held out.

PathoMIL classifies H&E whole-slide images of non-small cell lung cancer (TCGA lung adenocarcinoma
against lung squamous cell carcinoma) from frozen tile embeddings, and asks how much of the accuracy
survives when the test slides come from hospitals the model has never seen. The same model is scored
under two schemes on the same slides, and the gap between them is the quantity of interest.

> Not to be confused with *PathMIL* (Wu et al., 2025, coarse-to-fine self-distillation for MIL).

## Why this question

Slides from one hospital share a scanner, a staining protocol and a patient population, and features
strong enough to recognise tissue are often strong enough to recognise the hospital
([Howard et al., 2021](https://doi.org/10.1038/s41467-021-24698-1)). In TCGA-LUAD/LUSC the problem is
extreme: **each of the 68 contributing hospitals sent slides of only one cancer type** (checked from
the GDC slide list: 0 of 68 sites have both). Under a random split, the hospital is therefore a
perfect proxy for the label. Holding out whole hospitals removes that shortcut, so

    gap = AUC(random split) - AUC(hospital held out)

measures how much a pipeline leans on where a slide came from. The project compares that gap for an
encoder trained on natural images (DINOv2) and one trained on histopathology (UNI2-h), and adds a
*site probe*, a linear classifier that tries to read the hospital from the features directly.

## What is in the box

| stage | module | what it does |
|---|---|---|
| slide list | `gdc.py`, `barcodes.py` | queries the GDC API for open diagnostic (`-DX`) primary-tumour slides; parses patient and tissue source site from each barcode |
| tiling | `tiling.py` | tissue mask (Otsu on saturation), grid of 256 px tiles at 0.5 um/px (about 20x) |
| features | `encoders.py`, `extract.py` | frozen encoders, fp16, one HDF5 per slide and encoder; resumable |
| splits | `splits.py` | `random`: stratified 5-fold over patients; `site`: 5-fold over hospitals, balanced, both classes in every test fold; inner validation grouped the same way |
| model | `model.py` | gated ABMIL (Ilse et al., 2018) and a mean-pooling control |
| training | `train.py` | AdamW, cosine schedule, class-weighted loss, early stopping on validation AUC; 5 seeds x 5 folds; append-only ledger |
| evaluation | `evaluate.py` | pooled out-of-fold AUC with **hospital-resampling** bootstrap intervals; paired encoder differences; random-minus-site gaps and their difference |
| site probe | `probe.py` | balanced accuracy of predicting the hospital from slide-mean features, against chance, a label-only control, and within each class |
| report | `report.py` | `summary.csv`, `comparisons.csv`, `site_probe.csv`, `results.md`, `auc_random_vs_site.png` |

Encoders (`encoders.py`):

| name | model | dim | access |
|---|---|---|---|
| `dinov2_vitb14` | DINOv2 ViT-B/14, natural images | 768 | open |
| `uni2_h` | UNI2-h ViT-H/14, pathology (Mahmood Lab) | 1536 | gated on Hugging Face |
| `uni` | UNI ViT-L/16, pathology | 1024 | gated |
| `dinov2_vitl14` | DINOv2 ViT-L/14 | 1024 | open |
| `imagenet_vitb16` | supervised ImageNet ViT-B/16 (control) | 768 | open |

The default run compares `dinov2_vitb14` and `uni2_h`. Gated weights are read with the token in
`HF_TOKEN`; the code never logs in or changes a shared Hugging Face login.

## Quick start

```bash
git clone https://github.com/amasuba/pathomil && cd pathomil
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q                       # 9 tests on synthetic slides and features, CPU, about 10 s

export PATHOMIL_DATA=/path/with/1TB/free  # slides, tile grids, features and runs go here
export HF_TOKEN=hf_...                    # after access to MahmoodLab/UNI2-h is granted
python -m pathomil manifest               # slide list: 1053 slides, 956 patients, 68 hospitals, about 824 GB
bash scripts/titan_check.sh               # disk, GPUs, packages, weight access (read-only)
bash scripts/titan_download.sh            # gdc-client, resumable
bash scripts/titan_run.sh                 # tile, extract, train both schemes, probe, report
```

A smoke test on 20 slides runs the whole chain in under an hour:

```bash
SUBSET=40 bash scripts/titan_download.sh
SCHEMES="--scheme random" bash scripts/titan_run.sh configs/smoke.yaml
```

The step-by-step guide for the shared lab machine is in [`docs/TITAN_RUNBOOK.md`](docs/TITAN_RUNBOOK.md).

## Outputs

```
$PATHOMIL_DATA/runs/nsclc_v1/
  ledger.csv                         one row per finished (encoder, aggregator, scheme, seed, fold)
  folds_random.csv, folds_site.csv   the outer folds, shared by every encoder and seed
  <encoder>/<aggregator>/<scheme>/seed_<s>/fold_<f>/predictions.csv, history.csv
  report/results.md, summary.csv, comparisons.csv, site_probe.csv, auc_random_vs_site.png
```

## Reading the results

- **Within a scheme**, compare encoders with the paired rows of `comparisons.csv`; an interval that
  excludes zero is marked `resolved`.
- **The gap row** of each encoder is its random-minus-site AUC; the **gap-of-gaps row** says whether
  one encoder loses less than the other when the hospital is new.
- **The site probe** is read against two references: chance, and the `label_only` row, which is what
  the label alone tells you about the hospital. The within-class rows (`label=0`, `label=1`) show how
  much hospital identity the features carry when the label cannot help.
- Intervals resample **hospitals**, not slides, because slides from one hospital are not independent.
  With about 68 hospitals they are wider than slide-level intervals; that is the honest width.

## Design choices and limits

- One diagnostic slide set (TCGA NSCLC). Hospitals here are TCGA tissue source sites, which also
  differ in era and collection protocol, so "hospital" means everything that comes with a site.
- Frozen encoders only; no stain normalisation or augmentation, so the comparison is of the features
  as published.
- Five site folds mix several hospitals per test fold; a leave-one-hospital-out run is possible but
  most hospitals contribute too few slides for a per-hospital AUC.

## References

- Ilse, Tomczak, Welling. Attention-based deep multiple instance learning. ICML 2018.
- Oquab et al. DINOv2: learning robust visual features without supervision. TMLR 2024.
- Chen et al. Towards a general-purpose foundation model for computational pathology. Nature Medicine 2024 (UNI).
- Howard et al. The impact of site-specific digital histology signatures on deep learning model accuracy and bias. Nature Communications 2021.
- Wu et al. Multiple instance learning with coarse-to-fine self-distillation (PathMIL). arXiv:2502.02707, 2025.

## Licence

MIT, see [LICENSE](LICENSE). The slides are from the NCI Genomic Data Commons (TCGA, open access);
the UNI weights are under the Mahmood Lab's own licence and terms of use, which you accept on
Hugging Face before downloading them.
