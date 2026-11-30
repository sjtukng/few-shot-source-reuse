#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag=$1
[[ "$tag" =~ ^(mimic|padchest|biovil)$ ]]
test ! -e selected.txt
test -s b32/target_fit.npz
if [ ! -e "$tag.pt" ]; then
    cp -n "range_weights/$tag.pt" "range_weights/$tag.receipt.json" .
fi
test -s "$tag.receipt.json"
gpu=
for device in 1 0; do
    if [ -z "$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader)" ]; then
        gpu=$device
        break
    fi
done
test -n "$gpu"
printf '%s R08-%s-target_fit gpu=%s reservation=1200s\n' "$(date -Iseconds)" "$tag" "$gpu" >> submission.log
bash launch_xrv_retry.sh "$tag" target_fit "$gpu" || { tail -n 24 "$tag/target_fit.legacy.gpu.log"; exit 1; }
tail -n 8 "$tag/target_fit.legacy.gpu.log"

export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python="$HOME/.conda/envs/tip_adapter/bin/python"
"$python" -B -u qualification.py target_fit "$tag"
if ! "$python" -B qualification.py authorize "$tag" > "$tag/gate_check.log" 2>&1; then
    echo "$tag did not pass the auxiliary strength gate."
    exit 0
fi
printf '%s\n' "$tag" > selected.txt

for model in b32 "$tag"; do
    printf '%s R08-%s-test gpu=%s reservation=1200s\n' "$(date -Iseconds)" "$model" "$gpu" >> submission.log
    bash launch_xrv_retry.sh "$model" test "$gpu" "$tag" || { tail -n 24 "$model/test.legacy.gpu.log"; exit 1; }
done
"$python" -B -u qualification.py test "$tag"
if ! "$python" -B -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["stronger_gate_passed"])' "$tag/formal_strength.json"; then
    echo 'The strength threshold did not reproduce on the independent test panel.'
    exit 0
fi
printf '%s R08-%s-source-fit gpu=%s reservation=1200s\n' "$(date -Iseconds)" "$tag" "$gpu" >> submission.log
bash launch_xrv_retry.sh "$tag" fit "$gpu" "$tag" || { tail -n 24 "$tag/fit.legacy.gpu.log"; exit 1; }
"$python" -B -u evaluate_extension.py reference/source_b32.npz b32 > b32/formal_analysis.log 2>&1 || { cat b32/formal_analysis.log; exit 1; }
"$python" -B -u evaluate_extension.py "$tag/source.npz" "$tag" > "$tag/formal_analysis.log" 2>&1 || { cat "$tag/formal_analysis.log"; exit 1; }
"$python" -B -u formal_controls.py b32 "$tag"
"$python" -B -u formal_controls.py "$tag" "$tag"
