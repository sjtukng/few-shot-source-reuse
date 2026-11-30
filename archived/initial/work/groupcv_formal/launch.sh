#!/usr/bin/env bash
set -euo pipefail

tag=$1
model=$2
gpu=$3
seconds=$4
[[ "$tag" =~ ^(b32|rn50)_[0-9]+$ ]]
[[ "$model" == ViT-B/32 || "$model" == RN50 ]]
[[ "$gpu" =~ ^[01]$ && "$seconds" =~ ^[0-9]+$ && "$seconds" -gt 0 && "$seconds" -le 1200 ]]
cd "$(dirname "$0")"
compute=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$compute" ]]; then
    printf 'GPU %s busy; no job started.\n' "$gpu" >&2
    exit 75
fi
mkdir "$tag"
{
    date -Iseconds
    printf 'Run name: %s; scientific protocol: frozen; GPU=%s; cap=%s s\n' "$tag" "$gpu" "$seconds"
    nvidia-smi -i "$gpu" --query-gpu=index,name,uuid,driver_version,memory.used --format=csv
    sha256sum -c frozen.sha
    export CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
    set +e
    /usr/bin/time -p timeout "$seconds" "$HOME/.conda/envs/tip_adapter/bin/python" -u encode_external.py "$model" "$tag" target_fit test
    code=$?
    printf '%s\n' "$code" > "$tag/exit.txt"
    date -Iseconds
    exit "$code"
} > "$tag/run.log" 2>&1
