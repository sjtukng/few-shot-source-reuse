#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

tag=$1
stage=$2
gpu=$3
[[ "$tag" =~ ^(b32|mimic|padchest|biovil)$ && "$stage" =~ ^(target_fit|fit|test)$ && "$gpu" =~ ^[01]$ ]]
[[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]] || exit 75
python="$HOME/.conda/envs/tip_adapter/bin/python"
if [ "$stage" != target_fit ]; then
    selected=$4
    "$python" -B qualification.py authorize "$selected"
    [[ "$tag" == "$selected" || "$tag" == b32 ]]
fi
if [ "$tag" = b32 ]; then
    cmd=("$python" -B -u encode_baseline.py "$stage")
else
    cmd=("$HOME/.conda/envs/scl/bin/python" -B -u encode_xrv_legacy_v2.py "$tag" "$stage")
fi
mkdir -p "$tag"
test ! -e "$tag/$stage.legacy.gpu.log" && test ! -e "$tag/$stage.legacy.exit"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
{
    date -Iseconds
    printf '%s %s GPU=%s maximum_seconds=1200\n' "$tag" "$stage" "$gpu"
    nvidia-smi -i "$gpu" --query-gpu=index,name,uuid,driver_version,memory.used --format=csv
    sha256sum -c frozen.sha
    sha256sum -c legacy_retry.sha
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" /usr/bin/time -p timeout --kill-after=5s 1195 "${cmd[@]}"
    code=$?
    echo "$code" > "$tag/$stage.legacy.exit"
    date -Iseconds
    exit "$code"
} > "$tag/$stage.legacy.gpu.log" 2>&1
