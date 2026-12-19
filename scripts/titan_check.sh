#!/usr/bin/env bash
# Read-only check of the Titan before a run: disk, GPUs and who is using them, Python packages,
# and Hugging Face access. It changes nothing and stops nothing.
set -u
: "${PATHOMIL_DATA:?set PATHOMIL_DATA to the folder that will hold slides, features and runs}"
echo "== disk at PATHOMIL_DATA ($PATHOMIL_DATA)"
mkdir -p "$PATHOMIL_DATA"
df -h "$PATHOMIL_DATA" | tail -1
echo "   needed: about 1.1 TB for the slides, plus about 60 GB for tile grids and features"
echo
echo "== GPUs"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || echo "nvidia-smi not available"
echo "== GPU processes (other users' jobs are left alone)"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
echo
echo "== Python"
python - <<'PY'
import importlib
for m in ["torch", "timm", "openslide", "h5py", "sklearn", "cv2", "pandas", "huggingface_hub"]:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:16s} {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        print(f"  {m:16s} MISSING ({type(e).__name__})")
try:
    import torch
    print("  cuda available:", torch.cuda.is_available(), "| devices:", torch.cuda.device_count())
except Exception:
    pass
PY
echo
echo "== gdc-client"
command -v gdc-client >/dev/null && gdc-client --version || echo "  gdc-client not on PATH (see docs/TITAN_RUNBOOK.md)"
echo
echo "== Hugging Face access (uses HF_TOKEN if set; no login is changed)"
[ -n "${HF_TOKEN:-}" ] && echo "  HF_TOKEN is set" || echo "  HF_TOKEN is not set: gated encoders (uni, uni2_h) will fail"
python -m pathomil check-access --config "${PATHOMIL_CONFIG:-configs/tcga_nsclc.yaml}" --encoder dinov2_vitb14 --encoder uni2_h || true
