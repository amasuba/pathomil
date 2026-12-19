# Running PathoMIL on the Titan

The Titan is shared. Everything below writes only under your own `PATHOMIL_DATA` folder and your own
virtual environment, uses the GPU with the most free memory, and stops nothing that belongs to anyone
else. Do not delete or move files outside your folder.

## 0. Once: environment and access

```bash
cd ~/pathomil                          # your clone of github.com/amasuba/pathomil
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q                    # 9 passed

export PATHOMIL_DATA=/<large disk>/aaron/pathomil   # needs about 0.9 TB (slides 824 GB + features)
export HF_TOKEN=hf_...                 # a read token from your own Hugging Face account
```

- Request access to `MahmoodLab/UNI2-h` (and `MahmoodLab/uni` if you want it) on Hugging Face with
  your institutional email; approval is manual and can take a few days. DINOv2 needs no approval, so
  everything up to and including the DINOv2 features can run while you wait.
- Pass the token only through `HF_TOKEN`. Do not run `huggingface-cli login` on the shared account,
  and leave the machine's proxy settings as they are.
- The GDC Data Transfer Tool: download the Ubuntu `gdc-client` zip from
  https://gdc.cancer.gov/access-data/gdc-data-transfer-tool, unzip it into `~/bin`, and add `~/bin`
  to `PATH`.

Put the two `export` lines in `~/.pathomil_env` (readable only by you: `chmod 600`) and `source` it in
each new shell.

## 1. Check the machine (read-only)

```bash
bash scripts/titan_check.sh
```

It prints free disk at `PATHOMIL_DATA`, each GPU's memory and the processes using it, the Python
packages, and whether the encoder weights can be fetched. If the disk has less than about 0.9 TB free,
download a subset first (`SUBSET=300`) and run on that.

## 2. Slide list and download

```bash
python -m pathomil manifest            # 1053 slides, 956 patients, 68 sites, about 824 GB
tmux new -s gdc
bash scripts/titan_download.sh         # resumable; rerun the same command after any interruption
```

At a few tens of MB/s the full download takes one to three days. `python -m pathomil status` shows
progress.

## 3. Smoke test (about an hour)

```bash
SUBSET=40 bash scripts/titan_download.sh                     # if the full download has not started
SCHEMES="--scheme random" bash scripts/titan_run.sh configs/smoke.yaml
```

The smoke run uses its own `run_name` (`smoke`), so its outputs never mix with the main run. It
shares the tile grids and DINOv2 features with the main run, which simply skips those slides later.

## 4. Main run

```bash
tmux new -s pathomil
source ~/.pathomil_env && source .venv/bin/activate
bash scripts/titan_run.sh              # configs/tcga_nsclc.yaml
```

Rough timings on one 24 GB GPU (they depend on disk speed and the number of tiles per slide):

| stage | time |
|---|---|
| tiling, 1053 slides | 1 to 2 h (CPU) |
| DINOv2 ViT-B/14 features | about 6 to 10 h |
| UNI2-h features | about 20 to 30 h |
| ABMIL, 2 encoders x 2 schemes x 5 seeds x 5 folds | about 4 to 8 h |
| mean-pooling control, site probe, report | under 1 h |

Every stage resumes: if the job stops, run the same command again. To run one piece:

```bash
python -m pathomil extract --encoder uni2_h
python -m pathomil train --encoder dinov2_vitb14 --scheme site
python -m pathomil report
```

If UNI2-h runs out of GPU memory, lower `extract.batch_size` in the config to 128 or 64. To choose a
GPU yourself, set `CUDA_VISIBLE_DEVICES` before the script.

## 5. Results

`$PATHOMIL_DATA/runs/nsclc_v1/report/results.md` has the tables and links the figure. Copy the
`report/` folder back (it is small); the features stay on the Titan.

## Disk tidy-up

The slides are needed only for tiling and feature extraction. Once both encoders' features exist,
the 824 GB of slides can be removed by you, from your own `PATHOMIL_DATA/slides` folder only. Keep
`meta/`, `coords/`, `features/` and `runs/`.
