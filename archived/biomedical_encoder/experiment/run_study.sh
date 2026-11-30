#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e submission.log

if [ ! -s open_clip_config.json ]; then
    "$HOME/.conda/envs/scl/bin/python" -B -u fetch_model_config.py > config_fetch.log 2>&1
fi
printf '52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be  open_clip_pytorch_model.bin\n' > checkpoint.sha
sha256sum -c checkpoint.sha
sha256sum -c initial_protocol.sha > checks.log
sha256sum -c panels.sha >> checks.log
printf 'Prior documented GPU command time: 417.88 s, conservatively charged to the selected device. No unresolved reservations. Reserving at most 2400 s.\n' > budget_before.log
bash -n run_r07.sh
sha256sum PROTOCOL.md config.json *.py run_*.sh reference/* open_clip_config.json checkpoint.sha \
    target_fit.json test.json image_hashes.json origin.log > frozen.sha
date -Iseconds > freeze_time.txt

gpu=
for candidate in 1 0; do
    processes=$(nvidia-smi -i "$candidate" --query-compute-apps=pid --format=csv,noheader)
    if [ -z "$processes" ]; then
        gpu=$candidate
        break
    fi
done
test -n "$gpu"
printf '%s medical_encoder_R07_b32_then_biomed GPU=%s cap=1200s+1200s\n' "$(date -Iseconds)" "$gpu" > submission.log
for tag in b32 biomed; do
    bash run_r07.sh "$tag" "$gpu" || { cat "$tag/gpu.log" 2>/dev/null; exit 1; }
    tail -n 8 "$tag/gpu.log"
done

export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python="$HOME/.conda/envs/tip_adapter/bin/python"
"$python" -B -u evaluate_extension.py reference/source_b32.npz b32 > b32/analysis.log 2>&1 || { cat b32/analysis.log; exit 1; }
"$python" -B -u evaluate_extension.py biomed/source.npz biomed > biomed/analysis.log 2>&1 || { cat biomed/analysis.log; exit 1; }
"$python" -B evaluate_extension.py compare b32 biomed backbone_comparison.json
cat b32/analysis.log biomed/analysis.log backbone_comparison.json
