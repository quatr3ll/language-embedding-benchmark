#!/usr/bin/env bash
# A6 technical track: BM25, six dense models, EmbeddingGemma 2 (original, Q8).
# Resumable; never starts or stops Qwen/gateway services.
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
PYTHON=${EMBED_PYTHON:-python3}
KEYS=${TECH_KEYS:-"granite harrier gemma e5 bge qwen-embedding gemma2 gemma2-q8"}
DATA_BASE=${DATA_ROOT:-${RETRIEVAL_DATA:-data/retrieval-bench-data}}
ROOT=$DATA_BASE/${TECH_ROOT:-a6-tech-20261204}
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < ${MIN_FREE_MIB:-4000} )); then
    printf 'Only %s MiB VRAM free; stop the model using the GPU first\n' "$free" >&2
    exit 3
fi
mkdir -p "$ROOT"
exec > >(tee -a "$ROOT/suite.log") 2>&1
failed=0
step() {
    printf '%s start %s\n' "$(date -Is)" "$*"
    if timeout --signal=TERM --kill-after=30s 3600s "$PYTHON" -I -B "$HERE/tech_dense.py" "$@"; then
        printf '%s done %s\n' "$(date -Is)" "$*"
    else
        printf '%s FAILED %s exit %s\n' "$(date -Is)" "$*" "$?"
        failed=1
    fi
}
step bm25
for key in $KEYS; do step run "$key"; done
step report
printf '%s suite end, failed=%s\n' "$(date -Is)" "$failed"
exit "$failed"
