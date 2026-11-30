#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

tag=$1
gpu=$2
cap=$3
case "$tag" in
    b32) model=ViT-B/32; source=reference/source_b32.npz ;;
    l14) model=ViT-L/14; source=l14/source.npz ;;
    *) exit 64 ;;
esac
[[ "$gpu" =~ ^[01]$ && "$cap" =~ ^[0-9]+$ && "$cap" -gt 5 && "$cap" -le 1200 ]]
compute=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$compute" ]]; then
    echo "GPU $gpu is reserved by another process."
    exit 75
fi
mkdir "$tag"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
python="$HOME/.conda/envs/tip_adapter/bin/python"
{
    date -Iseconds
    printf 'Run name: %s; model=%s; GPU=%s; cap=%s s\n' "$tag" "$model" "$gpu" "$cap"
    nvidia-smi -i "$gpu" --query-gpu=index,name,uuid,driver_version,memory.used --format=csv
    sha256sum -c frozen.sha
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" /usr/bin/time -p timeout --kill-after=5s "$((cap - 5))" "$python" -u encode_extension.py "$model" "$tag"
    code=$?
    printf '%s\n' "$code" > "$tag/gpu_exit.txt"
    date -Iseconds
    exit "$code"
} > "$tag/gpu.log" 2>&1
