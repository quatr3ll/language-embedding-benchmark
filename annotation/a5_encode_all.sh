#!/usr/bin/env bash
# A5 pool: encode the approved subset with all six models, one after another.
# Does not start or stop Qwen/gateway. Launch via systemd-run --user to survive disconnects.
# Usage: a5_encode_all.sh CORPUS_DIR OUT_ROOT
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
PYTHON=${EMBED_PYTHON:-python3}
DOWNLOADS=${EMBED_DOWNLOADS:-data/embedding-benchmark-downloads-20261111}
CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
CORPUS=$1
ROOT=$2
mkdir -p "$ROOT"
exec > >(tee -a "$ROOT/suite.log") 2>&1
printf 'Corpus: %s\nRun root: %s\nStarted: %s\n' "$CORPUS" "$ROOT" "$(date -Is)"
failed=0
for key in granite harrier gemma e5 bge qwen-embedding; do
    case "$key" in
        granite) rev=44399559930365213510b1ee2eb15ded83374f0e; model="$CACHE/models--ibm-granite--granite-embedding-311m-multilingual-r2/snapshots/$rev";;
        harrier) rev=31de22b673913c7d658c0f03f792d77c2dcf8ebd; model="$CACHE/models--microsoft--harrier-oss-v1-270m/snapshots/$rev";;
        gemma) rev=bfa3c846ac738e62aa61806ef9112d34acb1dc5a; model="$CACHE/models--unsloth--embeddinggemma-300m/snapshots/$rev";;
        e5) rev=d128750597153bb5987e10b1c3493a34e5a4502a; model="$DOWNLOADS/intfloat--multilingual-e5-base";;
        bge) rev=5617a9f61b028005a4858fdac845db406aefb181; model="$DOWNLOADS/BAAI--bge-m3";;
        qwen-embedding) rev=97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3; model="$DOWNLOADS/Qwen--Qwen3-Embedding-0.6B";;
    esac
    if [[ -f "$ROOT/$key/summary.json" ]]; then printf '%s already complete, skipping\n' "$key"; continue; fi
    printf '%s starting %s; GPU used MiB: %s\n' "$(date -Is)" "$key" "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"
    if timeout --signal=TERM --kill-after=30s 7200s "$PYTHON" -I -B "$HERE/a5_encode.py" \
        --corpus "$CORPUS" --model "$key" --model-path "$model" --revision "$rev" \
        --out "$ROOT/$key" --batch 64 --max-length 512 > "$ROOT/$key.log" 2>&1; then
        printf '%s %s completed: %s\n' "$(date -Is)" "$key" "$(tail -n1 "$ROOT/$key.log")"
    else
        printf '%s %s failed with exit %s; log: %s/%s.log\n' "$(date -Is)" "$key" "$?" "$ROOT" "$key"
        failed=1
    fi
done
printf 'Suite finished %s, failed=%s\n' "$(date -Is)" "$failed"
echo "$failed" > "$ROOT/suite-exit-code.txt"
exit "$failed"
