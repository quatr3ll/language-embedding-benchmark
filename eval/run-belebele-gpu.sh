#!/usr/bin/env bash
# Six dense models x three Belebele pairs (ru/sk/en questions -> English passages).
# Resumable: each run is written to .work/ and moved into place only when complete;
# finished runs are skipped on restart. Never starts or stops Qwen/gateway services.
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
PYTHON=${EMBED_PYTHON:-python3}
DATA=${BELEBELE_DATASET:-data/retrieval-bench-data/belebele-20261112}
ROOT=${BELEBELE_OUTPUT:-data/retrieval-bench-data/belebele-dense-512-20261112}
DOWNLOADS=${EMBED_DOWNLOADS:-data/embedding-benchmark-downloads-20261111}
CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
MODELS=${BELEBELE_MODELS:-"granite harrier gemma e5 bge qwen-embedding"}
PAIRS=${BELEBELE_PAIRS:-"eng_Latn-rus_Cyrl eng_Latn-slk_Latn eng_Latn-eng_Latn"}
mkdir -p "$ROOT/.work"
exec > >(tee -a "$ROOT/suite.log") 2>&1
printf '%s suite start, root %s\n' "$(date -Is)" "$ROOT"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits
failed=0
for pair in $PAIRS; do
    for key in $MODELS; do
        case "$key" in
            granite) rev=44399559930365213510b1ee2eb15ded83374f0e; model="$CACHE/models--ibm-granite--granite-embedding-311m-multilingual-r2/snapshots/$rev";;
            harrier) rev=31de22b673913c7d658c0f03f792d77c2dcf8ebd; model="$CACHE/models--microsoft--harrier-oss-v1-270m/snapshots/$rev";;
            gemma) rev=bfa3c846ac738e62aa61806ef9112d34acb1dc5a; model="$CACHE/models--unsloth--embeddinggemma-300m/snapshots/$rev";;
            e5) rev=d128750597153bb5987e10b1c3493a34e5a4502a; model="$DOWNLOADS/intfloat--multilingual-e5-base";;
            bge) rev=5617a9f61b028005a4858fdac845db406aefb181; model="$DOWNLOADS/BAAI--bge-m3";;
            qwen-embedding) rev=97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3; model="$DOWNLOADS/Qwen--Qwen3-Embedding-0.6B";;
            *) printf 'unknown model %s\n' "$key"; exit 2;;
        esac
        final="$ROOT/$pair/$key"
        if [[ -f "$final/summary.json" ]]; then printf 'skip %s %s (complete)\n' "$pair" "$key"; continue; fi
        work="$ROOT/.work/$pair-$key"
        # An interrupted attempt is kept aside, never deleted.
        if [[ -e "$work" ]]; then mv "$work" "$work.interrupted-$(date +%s)"; fi
        printf '%s start %s %s\n' "$(date -Is)" "$pair" "$key"
        if timeout --signal=TERM --kill-after=30s 1800s "$PYTHON" -I -B "$HERE/dense_qrels.py" \
            --dataset "$DATA/$pair" --split test --model "$key" --model-path "$model" \
            --revision "$rev" --out "$work" --batch 64 --max-length 512 \
            > "$ROOT/.work/$pair-$key.log" 2>&1; then
            mkdir -p "$ROOT/$pair"
            mv "$work" "$final"; mv "$ROOT/.work/$pair-$key.log" "$final/run.log"
            printf '%s done %s %s\n' "$(date -Is)" "$pair" "$key"
        else
            status=$?
            printf '%s FAILED %s %s exit %s; log %s\n' "$(date -Is)" "$pair" "$key" "$status" "$ROOT/.work/$pair-$key.log"
            failed=1
        fi
    done
done
printf '%s suite end, failed=%s\n' "$(date -Is)" "$failed"
exit "$failed"
