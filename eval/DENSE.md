# Full-corpus dense retrieval

## Current status — 2026-11-11

All six full-corpus RuBQ GPU runs completed successfully in **67 minutes 33
seconds**. All 1,692 queries per model were scored with zero missing runs.
A fresh rescore matched every metric exactly; document/query vector hashes,
shapes, finite values, unit norms and ID counts/uniqueness were verified.
See [results and caveats](../results/2026-11-11-rubq-dense/summary.md).
Qwen and its gateway remain stopped as requested.

The first session-bound attempt was interrupted by SIGTERM during Granite
encoding; its partial vectors are retained and were not used in final results.
The successful suite ran in an independent systemd user service.

The three additional models were downloaded to separate HDD directories, pinned
and verified against upstream file metadata. Downloads finished before the GPU
runner was ready; encoding did not overlap downloading in this execution.

## Fixed comparison track

- Full RuBQ corpus: 56,826 passages and all 1,692 test queries.
- Common maximum of **512 tokens including task prefixes and special tokens**.
  This compares a shared input budget, not each model's maximum context.
- Model-specific query/document prefixes and original built-in
  SentenceTransformer pooling/projection/normalization modules.
- Normalized float32 stored vectors; exhaustive float32 GPU dot products;
  TF32 disabled. No approximate index, quantization, sparse/ColBERT fusion,
  translation or test-qrels tuning.
- Exclude equal original query/document IDs before taking top 100, matching the
  upstream RuBQ task option. Ties use original corpus row order.
- The shared [exact-qrels scorer](QRELS.md) includes every selected query and
  emits separate source/split metrics and per-query scores.
- Batch size 64. Truncated-row counts, encoding/search times, PyTorch peak
  allocated VRAM, runtime versions, model/data/code/run hashes are recorded.
- Seed 42, but no bitwise cross-platform determinism or official MTEB parity is
  claimed. One run is not a controlled speed study or a significant leaderboard.

| Key | Model repository | Revision | Compute dtype | Dimension | Query prefix / pooling |
| --- | --- | --- | --- | ---: | --- |
| `granite` | `ibm-granite/granite-embedding-311m-multilingual-r2` | `44399559930365213510b1ee2eb15ded83374f0e` | FP16 | 768 | Empty / CLS |
| `harrier` | `microsoft/harrier-oss-v1-270m` | `31de22b673913c7d658c0f03f792d77c2dcf8ebd` | BF16 | 640 | Saved `web_search_query` / last token |
| `gemma` | `unsloth/embeddinggemma-300m` | `bfa3c846ac738e62aa61806ef9112d34acb1dc5a` | BF16 | 768 | `task: search result \| query: ` / mean + two Dense projections |
| `e5` | `intfloat/multilingual-e5-base` | `d128750597153bb5987e10b1c3493a34e5a4502a` | FP16 | 768 | `query: ` / mean |
| `bge` | `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` | FP16 | 1024 | Empty / CLS; dense only |
| `qwen-embedding` | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | BF16 | 1024 | Saved `query` / last token, left padding |

Harrier's prefix is
`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: `.
Qwen uses the same instruction but **no trailing space** after `Query:`.
E5 documents use `passage: `; EmbeddingGemma documents use
`title: none | text: `. Other document prefixes are empty. RuBQ titles are empty;
the generic runner prepends a nonempty title plus newline before text.

Mixed inference dtypes follow the previous local runtime choices and are explicit,
not an identical-FP32 accuracy comparison. Model-training overlap remains a
limitation: E5 explicitly lists MIRACL among supervised training datasets, so a
future MIRACL score must not be advertised as guaranteed unseen-data evaluation.
No such guarantee is made for the other models either.

## Dependencies and individual runs

Use a trusted Python environment with NumPy, CUDA PyTorch, transformers and
sentence-transformers. The environment checked here is Python in
a dedicated venv, torch `2.15.0+cu132`, transformers `5.22.2`,
sentence-transformers `6.2.0`, NumPy `2.5.4`, RTX 3060 12 GiB. These are observed
versions, not a claim that every older package combination works.

Run from a trusted code directory with isolated Python, not from downloaded
model/data directories. Supply a pinned local model snapshot:

```sh
/path/to/gpu-venv/bin/python -I -B eval/dense_qrels.py \
  --dataset /path/to/rubq-canonical --split test \
  --model granite \
  --model-path /path/to/hub/models--ibm-granite--granite-embedding-311m-multilingual-r2/snapshots/44399559930365213510b1ee2eb15ded83374f0e \
  --revision 44399559930365213510b1ee2eb15ded83374f0e \
  --out /path/to/new-external-output --batch 64 --max-length 512

/path/to/gpu-venv/bin/python -I -B eval/test_dense_qrels.py
```

The first three models require a cache snapshot directory named by its pinned
revision. E5/BGE/Qwen require the verified download manifest in their common
parent directory. No model is downloaded by the runner. Repository model code is
never trusted; module types/paths and Dense activations are restricted.
`TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` enforces safe binary weight deserialization.
BGE's official pinned checkpoint is `.bin`; downloaded sparse/ColBERT `.pt` heads
are not used in this dense track.

## GPU suite

`run-rubq-gpu.sh` runs six models sequentially. Set `STOP_UNITS` to stop user
services that hold the GPU; they stay stopped afterwards. By default it touches none.
Launch in an independent systemd user service to survive SSH disconnection;
with user lingering enabled it also survives logout, but not host reboot.

```sh
# Example: use a fresh service name for each run; no enable/autostart.
systemd-run --user --unit=ru-tech-embed-rubq-run1 \
  --property=Type=exec --property=Restart=no --property=KillMode=control-group \
  --property=WorkingDirectory="$PWD" --property=RuntimeMaxSec=10h \
  --property=TimeoutStopSec=45s --property=OOMScoreAdjust=800 \
  /usr/bin/bash "$PWD/eval/run-rubq-gpu.sh"

systemctl --user status ru-tech-embed-rubq-run1.service
journalctl --user -fu ru-tech-embed-rubq-run1.service
```

Paths can be supplied through `EMBED_PYTHON`, `RUBQ_DATASET`,
`RUBQ_OUTPUT_PARENT`, `EMBED_DOWNLOADS`, and `HF_HUB_CACHE`.
Defaults are relative to the working directory (`data/...`). Every suite creates a new external run root.
Each model has a 90-minute timeout; failure logs/partial artifacts are retained,
other models continue, and the suite returns failure if any run failed.
No automatic OOM retry or partial-resume correctness is claimed.

Outputs include document/query `.npy` vectors and ID order, `run.trec`,
`scores/results.json`, and `summary.json` only for a completed run. Keep all these
external artifacts on the HDD. Copy only reviewed aggregate/provenance summaries
into `results/`; do not add corpus text, vectors, model weights or credentials.

This runner currently reads a corpus into RAM and is intended for RuBQ. It is
**not a resource-ready full MIRACL encoder**. MIRACL needs separate streaming,
vector-storage and exact/approximate-search planning before launch.

## Download provenance and licensing

New model root: `$EMBED_DOWNLOADS`.
The verified manifest records 34 assets, 4,637,457,664 bytes (about 4.32 GiB),
immutable revisions, source URLs, size checks, LFS SHA-256 or Git blob SHA-1,
and a fresh SHA-256 reread. E5 and BGE declare MIT; Qwen declares Apache-2.0
in pinned cards/API metadata. These pinned repositories have no standalone
LICENSE file; the manifest records that absence. No blanket redistribution
permission for all benchmark data or weights is inferred.

### Belebele suite

`run-belebele-gpu.sh` runs the same six models on the three Belebele pairs
(`dataset/BELEBELE.md`). Unlike the RuBQ wrapper it **never stops
any services**. It is resumable: each
run is written under `.work/` and moved into `<pair>/<model>/` only when
complete; finished runs are skipped on restart, interrupted attempts are kept
aside as `.interrupted-<time>`. Paths and selection: `EMBED_PYTHON`,
`BELEBELE_DATASET`, `BELEBELE_OUTPUT`, `EMBED_DOWNLOADS`, `HF_HUB_CACHE`,
`BELEBELE_MODELS`, `BELEBELE_PAIRS`. The 2026-11-12 suite took 6 min 21 s.

## EmbeddingGemma 2 (prepared 2026-12-04, not yet run on GPU)

Two tracks over RuBQ and the three Belebele pairs, same 512-token budget,
prefixes, ranking and scorer:

- `gemma2` in `dense_qrels.py`: original `google/embeddinggemma-2`, revision
  `f9972ac22e696a105c482202646979e33e4b5a1e`, BF16 (the model card forbids FP16).
- `dense_gguf.py`: `unsloth/embeddinggemma-2-GGUF`, revision
  `031f0d4b35536f69ab3509d4893c923264fcf253`, served by a private `llama-server`
  (default: Q8_0 only, the server target; other quants stay selectable).

Weights and the verified manifest: `$GEMMA2_DIR`
(including unused `mmproj` multimodal files). The GPU venv additionally needs
`pillow` and `torchvision` (0.29.2 added with `--no-deps`; torch unchanged,
2.15.0), because the model's processor imports them even for text.

CPU smoke checks: llama.cpp token IDs including 512-token truncation matched the
Hugging Face tokenizer on four texts; BF16 GGUF vectors had cosine ≥0.9999 to
the sentence-transformers vectors. A 30-query subset passed end to end.

```sh
eval/run-gemma2-gpu.sh   # resumable; needs ~4 GB free VRAM, stops no services
```

`GEMMA2_KEYS`, `GEMMA2_SETS` and `GEMMA2_OUTPUT` narrow or redirect the suite.

## Technical track, A6 (prepared 2026-12-04, not yet run)

`eval/run-tech-gpu.sh` runs BM25, the six dense models and EmbeddingGemma 2
(original and GGUF Q8_0; Q8 is the server target) on `tech-en` and `tech-mixed`, splits `ru`,
`en`, `sk`, `sk_nodiac`, then writes `tables.md` and `unjudged-top10.jsonl`
under `$DATA_ROOT/a6-tech-20261204/`.

The six A5 document encodings are reused: `tech_dense.py check` confirmed
subset hash, ID order, vector hashes and unchanged model files after the models
moved disks (download manifests are now matched by directory name, files are
still hash-verified). Only queries are re-encoded for them. Scoring and BM25
plumbing passed a dry run with random query vectors; GPU encoding of
EmbeddingGemma 2 documents has not been exercised.

Raw tables are not conclusions: judgments were pooled from Russian queries and
did not include EmbeddingGemma 2, so unjudged top-10 pairs need judging first.
