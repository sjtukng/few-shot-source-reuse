#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
python="$HOME/.conda/envs/tip_adapter/bin/python"
test -s preflight.passed
sha256sum -c r11_frozen.sha
sha256sum -c inputs.sha
"$python" -B study_r11.py authorize
cap=$("$python" -B -c 'import json; print(json.load(open("config_r11.json"))["gpu_job_seconds"])')

for tag in b32 l14; do
    gpu=
    for device in 1 0; do
        if [ -z "$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader)" ]; then
            gpu=$device
            break
        fi
    done
    test -n "$gpu"
    mkdir "$tag"
    printf '%s R11-formal-%s gpu=%s reservation=%ss\n' "$(date -Iseconds)" "$tag" "$gpu" "$cap" >> submission.log
    exit_code=0
    {
        date -Iseconds
        nvidia-smi -i "$gpu" --query-gpu=index,name,driver_version,memory.used --format=csv
        CUDA_VISIBLE_DEVICES="$gpu" /usr/bin/time -p timeout --kill-after=5s "$((cap-5))" "$python" -B -u encode_r11.py "$tag" || exit_code=$?
        date -Iseconds
        printf '%s\n' "$exit_code" > "$tag/encode.exit"
    } > "$tag/encode.log" 2>&1
    cat "$tag/encode.log"
    test "$exit_code" -eq 0
    /usr/bin/time -p timeout --kill-after=5s 595 "$python" -B -u study_r11.py formal "$tag" > "$tag/analysis.log" 2>&1
    cat "$tag/analysis.log"
done
