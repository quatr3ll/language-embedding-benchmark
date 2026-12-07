#!/usr/bin/env bash
# EmbeddingGemma 2: original weights (sentence-transformers) and GGUF quants
# (llama-server) on RuBQ + three Belebele pairs. Resumable; never starts or stops
# Qwen/gateway services and refuses to start without enough free VRAM.
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
PYTHON=${EMBED_PYTHON:-python3}
DATA=${RETRIEVAL_DATA:-data/retrieval-bench-data}
MODEL=${GEMMA2_DIR:-data/embeddinggemma-2}
LLAMA=${LLAMA_SERVER:-llama-server}
ROOT=${GEMMA2_OUTPUT:-$DATA/gemma2-dense-512-20261204}
KEYS=${GEMMA2_KEYS:-"gemma2 gemma2-q8"}
SETS=${GEMMA2_SETS:-"belebele/eng_Latn-rus_Cyrl belebele/eng_Latn-slk_Latn belebele/eng_Latn-eng_Latn rubq"}
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < ${MIN_FREE_MIB:-4000} )); then
    printf 'Only %s MiB VRAM free; stop the model using the GPU first\n' "$free" >&2
    exit 3
fi
mkdir -p "$ROOT/.work"
exec > >(tee -a "$ROOT/suite.log") 2>&1
failed=0
for set in $SETS; do
    case "$set" in
        rubq) dataset="$DATA/rubq-retrieval-20261111";;
        belebele/*) dataset="$DATA/belebele-20261112/${set#belebele/}";;
        *) printf 'unknown set %s\n' "$set"; exit 2;;
    esac
    for key in $KEYS; do
        case "$key" in
            gemma2) cmd=("$HERE/dense_qrels.py" --model gemma2 --model-path "$MODEL/hf" --revision f9972ac22e696a105c482202646979e33e4b5a1e --batch 64);;
            gemma2-bf16) file=BF16;;
            gemma2-f16) file=F16;;
            gemma2-q8) file=Q8_0;;
            gemma2-q6) file=UD-Q6_K_XL;;
            gemma2-q5) file=UD-Q5_K_XL;;
            gemma2-q4) file=UD-Q4_K_XL;;
            *) printf 'unknown model %s\n' "$key"; exit 2;;
        esac
        [[ $key == gemma2 ]] || cmd=("$HERE/dense_gguf.py" --model "$key" --model-file "$MODEL/gguf/embeddinggemma-2-$file.gguf" --llama-server "$LLAMA")
        final="$ROOT/$set/$key"
        if [[ -f "$final/summary.json" ]]; then printf 'skip %s %s (complete)\n' "$set" "$key"; continue; fi
        tag="${set//\//-}-$key"
        work="$ROOT/.work/$tag"
        if [[ -e "$work" ]]; then mv "$work" "$work.interrupted-$(date +%s)"; fi
        printf '%s start %s %s\n' "$(date -Is)" "$set" "$key"
        if timeout --signal=TERM --kill-after=30s 3600s "$PYTHON" -I -B "${cmd[@]}" \
            --dataset "$dataset" --split test --out "$work" > "$ROOT/.work/$tag.log" 2>&1; then
            mkdir -p "$(dirname "$final")"
            mv "$work" "$final"; mv "$ROOT/.work/$tag.log" "$final/run.log"
            printf '%s done %s %s\n' "$(date -Is)" "$set" "$key"
        else
            printf '%s FAILED %s %s exit %s; log %s\n' "$(date -Is)" "$set" "$key" "$?" "$ROOT/.work/$tag.log"
            failed=1
        fi
    done
done
printf '%s suite end, failed=%s\n' "$(date -Is)" "$failed"
exit "$failed"
