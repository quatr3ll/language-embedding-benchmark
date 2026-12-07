#!/usr/bin/env bash
# Sequential full-corpus GPU track.
# Launch via a separate systemd user service to survive client disconnection.
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
PYTHON=${EMBED_PYTHON:-python3}
DATASET=${RUBQ_DATASET:-data/retrieval-bench-data/rubq-retrieval-20261111}
PARENT=${RUBQ_OUTPUT_PARENT:-data/retrieval-bench-data}
DOWNLOADS=${EMBED_DOWNLOADS:-data/embedding-benchmark-downloads-20261111}
CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
ROOT=$(mktemp -d "$PARENT/rubq-dense-512-20261111-XXXXXX")
# Duplicate output into an external suite log as well as the service journal.
exec > >(tee -a "$ROOT/suite.log") 2>&1
printf 'Run root: %s\n' "$ROOT"
finish() {
    local status=$?
    trap - EXIT
    printf 'Suite exited with status %s\n' "$status"
    printf '%s\n' "$status" > "$ROOT/suite-exit-code.txt"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Optional: STOP_UNITS="a.service b.service" frees the GPU first; units are not restarted.
if [[ -n ${STOP_UNITS:-} ]]; then
    read -ra units <<< "$STOP_UNITS"
    systemctl --user stop "${units[@]}"
fi
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits
failed=0
for key in granite harrier gemma e5 bge qwen-embedding; do
    case "$key" in
        granite) repo=models--ibm-granite--granite-embedding-311m-multilingual-r2; rev=44399559930365213510b1ee2eb15ded83374f0e; model="$CACHE/$repo/snapshots/$rev";;
        harrier) repo=models--microsoft--harrier-oss-v1-270m; rev=31de22b673913c7d658c0f03f792d77c2dcf8ebd; model="$CACHE/$repo/snapshots/$rev";;
        gemma) repo=models--unsloth--embeddinggemma-300m; rev=bfa3c846ac738e62aa61806ef9112d34acb1dc5a; model="$CACHE/$repo/snapshots/$rev";;
        e5) rev=d128750597153bb5987e10b1c3493a34e5a4502a; model="$DOWNLOADS/intfloat--multilingual-e5-base";;
        bge) rev=5617a9f61b028005a4858fdac845db406aefb181; model="$DOWNLOADS/BAAI--bge-m3";;
        qwen-embedding) rev=97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3; model="$DOWNLOADS/Qwen--Qwen3-Embedding-0.6B";;
    esac
    printf 'Starting %s\n' "$key"
    if timeout --signal=TERM --kill-after=30s 5400s "$PYTHON" -I -B "$HERE/dense_qrels.py" \
        --dataset "$DATASET" --split test --model "$key" --model-path "$model" \
        --revision "$rev" --out "$ROOT/$key" --batch 64 --max-length 512 \
        > "$ROOT/$key.log" 2>&1; then
        printf '%s completed\n' "$key"
    else
        status=$?
        printf '%s failed with exit %s; preserved log: %s/%s.log\n' "$key" "$status" "$ROOT" "$key"
        failed=1
    fi
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits
done
printf 'Suite completed; outputs: %s\n' "$ROOT"
exit "$failed"
