#!/usr/bin/env bash
# Run in the separately installed TRIDENT environment.
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: bash scripts/extract_features.sh TRIDENT_DIR WSI_DIR OUTPUT_DIR [GPU_ID]" >&2
    exit 2
fi
trident_dir=$(realpath "$1")
wsi_dir=$(realpath "$2")
mkdir -p "$3"
feature_dir=$(realpath "$3")
gpu_id=${4:-0}
trident_python=${TRIDENT_PYTHON:-python}
cd "$trident_dir"
common=(--task all --wsi_dir "$wsi_dir" --job_dir "$feature_dir" --gpus "$gpu_id" --overlap 0)

"$trident_python" run_batch_of_slides.py "${common[@]}" --patch_encoder keep --mag 20 --patch_size 256
"$trident_python" run_batch_of_slides.py "${common[@]}" --slide_encoder titan --mag 20 --patch_size 512
"$trident_python" run_batch_of_slides.py "${common[@]}" --slide_encoder prism --mag 20 --patch_size 224
"$trident_python" run_batch_of_slides.py "${common[@]}" --slide_encoder gigapath --mag 20 --patch_size 256
"$trident_python" run_batch_of_slides.py "${common[@]}" --slide_encoder chief --mag 10 --patch_size 256
