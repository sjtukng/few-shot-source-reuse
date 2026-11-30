#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag=$1
gpu=$2
[[ "$gpu" =~ ^[01]$ ]]
case "$tag" in
    b32) env_name=tip_adapter; command=(encode_extension.py ViT-B/32 b32) ;;
    biomed) env_name=scl; command=(encode_biomed.py) ;;
    *) exit 64 ;;
esac
[[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]] || exit 75
mkdir "$tag"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
{
    date -Iseconds
    printf 'Run %s, GPU %s, cap 1200 s\n' "$tag" "$gpu"
    nvidia-smi -i "$gpu" --query-gpu=index,name,uuid,driver_version,memory.used --format=csv
    sha256sum -c frozen.sha
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" /usr/bin/time -p timeout --kill-after=5s 1195 \
        "$HOME/.conda/envs/$env_name/bin/python" -u "${command[@]}"
    code=$?
    printf '%s\n' "$code" > "$tag/gpu_exit.txt"
    date -Iseconds
    exit "$code"
} > "$tag/gpu.log" 2>&1
