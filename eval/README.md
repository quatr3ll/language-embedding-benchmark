# Offline retrieval evaluation

Compares **Granite FP16, Harrier BF16 and EmbeddingGemma BF16 document embeddings** against the same existing 159,648-chunk corpus. This is an offline CPU search runner, not an encoder or deployment tool. It never calls an API, downloads models, connects to SSH or modifies source matrices/corpus.

## Inputs and query encoding contract

`queries.json` is an ordered JSON array of **36 queries: 30 positives (15 Russian/English equivalent pairs) and 6 presumed out-of-domain probes**. Every row has `id`, `query`, `relevant_doc_prefixes`, `negative`.

Produce one plain floating-point `.npy` query matrix per model, **in exactly this array order, including negatives**:

- Granite: `(36, 768)`; its encoder's correct query prompt (reference document encoder has no document prefix).
- Harrier: `(36, 640)`; use the model's `web_search_query` query prompt.
- Gemma: `(36, 768)`; use its `query` prompt. Existing document matrix used `title: none | text: `.

Use the existing CPU encoder's tokenizer, query prefix, pooling, sequence limit and model revision correctly; the runner cannot infer these from a `.npy` file. It normalizes query vectors and document vectors in float32 and rejects zero/nonfinite embeddings. Row order can only be guaranteed by the producer; same-shaped shuffled query vectors cannot be detected. Save encoder/backend/prefix provenance alongside your encoding job if available. CPU-query versus GPU-document backend/precision differences are part of this comparison, not a pure precision-only experiment.

Each model document directory must contain `vectors.npy`, `ids.txt`, `meta.json`. Shape/count must agree with metadata. All models must have byte-identical `ids.txt`; building the local index additionally verifies **every streamed JSONL `id` equals the corresponding `ids.txt` row**. All expected relevance prefixes are checked against corpus document IDs before evaluation. The bundled labels were verified locally: every prefix exists, all three ID files have identical SHA-256, and corpus count is 159,648.

## Run

Use an existing Python environment with NumPy and SQLite FTS5; nothing is installed. All source paths can be overridden. Example:

```sh
python -I $RUN_DIR/eval.py \
  --queries $RUN_DIR/queries.json \
  --corpus $RUN_DIR/inputs/chunks-400.jsonl \
  --doc-vectors granite=$RUN_DIR/inputs/granite \
  --doc-vectors harrier=$RUN_DIR/inputs/harrier \
  --doc-vectors gemma=$RUN_DIR/inputs/gemma \
  --query-vectors granite=$RUN_DIR/queries-granite.npy \
  --query-vectors harrier=$RUN_DIR/queries-harrier.npy \
  --query-vectors gemma=$RUN_DIR/queries-gemma.npy \
  --index-cache $RUN_DIR/chunks.sqlite \
  --out $RUN_DIR/results-run1
```

`--out` must be a **new directory**; an existing directory is refused. No overwrites of previous reports. Use a unique new directory to rerun. `--document-vectors` aliases `--doc-vectors`; `--chunks` aliases `--corpus`. `--pool` defaults to 100 and must be at least 10. Subsets of models are accepted for smoke tests; pass all three for the requested comparison.

Desktop defaults: corpus `~/rag-corpus/chunks/chunks-400.jsonl`; document root `~/rag-corpus/vectors` with `granite-fp16`, `harrier-bf16`, `gemma-bf16`; queries and local `chunks.sqlite` beside `eval.py`. Overrides avoid any dependency on desktop absolute paths. Do not point `--index-cache` at the production shared index: this runner has its own index schema.

For low-RAM hosts cap BLAS threads in the launching environment if needed (`OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`). The runner loads and scans **one model at a time**, materializing float32 (Granite/Gemma about **468 MiB**, Harrier about **390 MiB**), normalizing in 4096-row blocks. It does not hold three matrices concurrently and does not load the JSONL corpus into memory. Metadata, IDs, a small SQLite cache, candidate lists and output add overhead. Source `.npy` matrices are float16 regardless of GPU inference BF16/FP16 setting.

The first run streams JSONL into a separate local SQLite table and builds external-content FTS5. Corpus and IDs SHA-256 plus schema version/count gate cache reuse; existing mismatched caches are refused, not overwritten. Choose a new cache path after corpus/schema changes. An interrupted build may leave `.building`; choose another cache path or inspect/remove that temporary file manually. Existing matching caches are opened read-only, with exact ID-order/count validation.

The runner itself is an ordinary foreground process. Closing its terminal may stop it; persistence, daemon/nohup/systemd launching, query encoding, uploading inputs and choosing host resources belong to the caller, not this script.

## Retrieval variants

All variants operate at **chunk level**, without document deduplication:

1. `dense`: exact full-matrix cosine scan; normalize loaded FP16 vectors in float32, no ANN.
2. `bm25`: SQLite FTS5 `bm25`, ascending score (smaller is better), Unicode61 tokens, OR across unique query tokens; title/section/text equal weights. No Russian stemming, translation or stopword removal. This deliberately exposes multilingual lexical limitations rather than disguising them.
3. `rrf_50_50`: reciprocal rank fusion, rank constant **60**, equal weights.
4. `rrf_75_25`: dense/BM25 weights **0.75/0.25**.
5. `rrf_25_75`: dense/BM25 weights **0.25/0.75**.

RRF contribution is `weight / (60 + rank)` for **1-based ranks**, missing candidates contribute zero. Only top `--pool` from each retriever are fused. Ties use corpus row order, including dense cutoff ties. BM25 may return fewer candidates or none. RRF scores are **not cosine scores or probabilities**. Top hits expose both ranking score and dense cosine, even for lexical-only candidates. BM25 is model-independent and repeated per model only so each model report is self-contained.

## Weak-label methodology and limitations

These are **curated weak document-topic labels, NOT human chunk-level qrels**. A chunk counts as a topic hit iff its `doc_id` equals a `relevant_doc_prefixes` entry or is a descendant separated by `/`. For example a `Systemd` document does not accidentally match `Systemd-networkd`; `NTFS` does not automatically include `NTFS-3G`. Broad accepted documents may contain irrelevant chunks, while useful unnamed documents are unjudged. Metrics answer “did the retriever reach the intended document topic?”, **not** “is this exact passage sufficient to answer correctly?”.

- **MRR@10**: average reciprocal rank of first topic-matching chunk in top 10, zero if none.
- **hit@1/5/10**: fraction of positive queries with at least one topic match in first k chunks.
- Negatives are **excluded from all MRR/hit denominators**. No observed retrieval result proves an empty relevant set. They are distributional diagnostics only, not labeled rejection accuracy/false-positive-rate tests.
- JSON includes RU/EN metrics based on `-ru`/`-en` IDs and per-query rankings. Pairs are correlated, not 30 independent trials. No confidence/significance or representative production quality claim is made.
- Fixed RRF weights are exploratory presets, not tuned on independent validation data. Do not select a universal winner or cosine floor from this small set.
- Every query records cosine quantiles over **all documents** and over dense top 10, including negative probes; each model also reports positive/negative **top-1 cosine distributions**. These show overlap, not a calibrated universal accept/reject threshold. A production floor needs separate human judgment and a held-out task distribution.

The technical topics cover systemd/journalctl, zram, pacman signatures, Btrfs snapshots, NTFS/Windows hibernation, Limine, Docker loopback port publication/volumes/multistage builds, Python venv/asyncio/sqlite3, SSH keys and TCP socket ownership.

## Outputs

Everything stays local in the new `--out` directory, transferable as ordinary files:

- `queries.json`: exact ordered query snapshot used for the run.
- `granite.json`, `harrier.json`, `gemma.json`: written immediately after each model, preserving completed work if a later model fails.
- `results.json`: combined completed comparison, full model source metadata and input SHA-256 hashes, methodology, parameters, metrics, top-10 hits/snippets and cosine distributions.
- `summary.md`: readable comparison table plus top-5 hits for **every query and variant**, negative probes included. This is generated codebase output, not a published artifact.

Only after all selected models complete are `results.json` and `summary.md` written. Progress prints to stdout with model/query count; failures return nonzero. Missing NumPy, invalid shapes, stale index, absent expected prefixes or nonfinite/zero vectors are errors, never silently skipped.
