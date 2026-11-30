#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
method="$root/method_v5"
test -s "$method/formal_authorization_final.json"
test ! -e "$root/b32/test.npz"
test ! -e "$root/b32/test.methodv5_1.gpu.log"
test ! -e "$root/b32/test.methodv5_1.exit"
python="$HOME/.conda/envs/tip_adapter/bin/python"
"$python" -B "$method/check_final.py" "$root"
"$python" -B "$method/verify_final.py" "$root"

gpu=
for device in 1 0; do
    if [ -z "$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader)" ]; then
        gpu=$device
        break
    fi
done
test -n "$gpu"
printf '%s R09-B32-local-only-test gpu=%s reservation=1200s\n' "$(date -Iseconds)" "$gpu" >> "$method/submission.log"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
set +e
{
    date -Iseconds
    printf 'R09 final target-only grouped-CV evaluation GPU=%s maximum_seconds=1200\n' "$gpu"
    nvidia-smi -i "$gpu" --query-gpu=index,name,uuid,driver_version,memory.used --format=csv
    sha256sum -c "$root/frozen.sha"
    sha256sum -c "$method/method_final.sha"
    CUDA_VISIBLE_DEVICES="$gpu" /usr/bin/time -p timeout --kill-after=5s 1195 "$python" -B -u "$root/encode_baseline.py" test
    code=$?
    echo "$code" > "$root/b32/test.methodv5_1.exit"
    date -Iseconds
    exit "$code"
} > "$root/b32/test.methodv5_1.gpu.log" 2>&1
code=$?
set -e
test "$code" -eq 0
test "$(cat "$root/b32/test.methodv5_1.exit")" -eq 0
"$python" -B -u "$method/evaluate_local.py" "$root" test "$method/test.local_final.json"
