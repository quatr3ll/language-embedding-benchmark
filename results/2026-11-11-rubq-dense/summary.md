# RuBQRetrieval — six dense models, common 512-token track

## Scope and completion

Completed locally on 2026-11-11: all **56,826 corpus passages**, **1,692 test
queries** and **2,845 upstream positive passage judgments**, independently for
six models. Every run has zero missing query rankings. Suite elapsed time:
**67 minutes 33 seconds**; exit code 0. No model-training or test-qrels tuning
was performed. Nothing has been published or committed.

| Retriever | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | Run minutes |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE-M3 (dense) | 0.7132 | 0.7259 | 0.8406 | 0.9526 | 9.19 |
| EmbeddingGemma-300M | 0.6984 | 0.6908 | 0.8605 | 0.9673 | 10.84 |
| multilingual-E5-base | 0.6962 | 0.7063 | 0.8305 | 0.9480 | 3.55 |
| Harrier-270M | 0.6911 | 0.6973 | 0.8366 | 0.9510 | 9.09 |
| Granite-311M-r2 | 0.6704 | 0.6856 | 0.8010 | 0.9330 | 7.20 |
| Qwen3-Embedding-0.6B | 0.6667 | 0.6814 | 0.8001 | 0.9289 | 26.27 |
| SQLite FTS5 BM25 (separate baseline) | 0.3412 | 0.3496 | 0.4657 | 0.6842 | — |

Rows sorted by nDCG@10. BGE leads nDCG@10 and MRR@10 in this run;
EmbeddingGemma leads Recall@10 and Recall@100. Timing is a single measured run,
not a repeated controlled speed benchmark; individual run time excludes some
wrapper/import/preflight work, so it does not sum exactly to suite elapsed time.
No confidence intervals, statistical significance or production winner are
claimed. See the [BM25 baseline](../2026-11-11-rubq-bm25/summary.md) separately.

## Verification performed after completion

- Suite log reports six completions and final exit code 0; no encoder remains.
- Every model summary is complete, with correct corpus/query counts and no
  missing run queries; its metrics match its saved scorer output.
- Recomputed SHA-256 of all TREC files, document/query vector files, canonical
  dataset inputs, runner and scorer match recorded provenance.
- All stored vectors have the expected float32 shape, finite entries and unit
  norms; document/query ID files have matching counts and unique IDs.
- Freshly rescored all six TREC runs using the shared exact-qrels scorer. Every
  metric matched the original output exactly. This verifies rescoring, not
  bitwise reproducibility of a new GPU encoding run or official leaderboard parity.

## Fixed retrieval method

- Offline pinned local model snapshots; audited built-in SentenceTransformer
  modules, including EmbeddingGemma's two Dense projections.
- Common maximum 512 tokens, including each model's task prefixes and special
  tokens; batch 64; original full corpus, no candidate-only shortcut.
- Correct query/document prefixes, native CLS/mean/last-token pooling, Qwen left
  padding; settings and immutable model revisions in [DENSE.md](../../eval/DENSE.md).
- Explicit FP16/BF16 model compute; normalized float32 stored vectors and
  exhaustive float32 GPU dot products, TF32 disabled.
- Exclude equal original query/document IDs before truncating top 100. Stable
  score ties use source corpus row order. No ANN, reranker, sparse/ColBERT output,
  RRF, translation or threshold filtering.
- Exact passage-ID qrels; linear nDCG gain; positive relevance for binary
  metrics; all queries included; no pooled cross-dataset score.

### Truncation

| Model | Truncated passages | Share | Truncated queries |
| --- | ---: | ---: | ---: |
| Granite | 684 | 1.20% | 0 |
| Harrier | 692 | 1.22% | 0 |
| EmbeddingGemma | 725 | 1.28% | 0 |
| E5 | 587 | 1.03% | 0 |
| BGE-M3 | 580 | 1.02% | 0 |
| Qwen3-Embedding | 1,601 | 2.82% | 0 |

A shared token count is not identical text coverage across tokenizers. Results
compare these recorded 512-token configurations, not maximum-context capability.
The runner counts raw token lengths without truncation for this report, then the
model actually encodes with the 512-token limit. The tokenizer warning in logs
about raw lengths above 512 did not constitute an encoding failure.

## Runtime and provenance

Desktop RTX 3060 12 GiB; torch `2.15.0+cu132`, CUDA `13.2`, transformers `5.22.2`,
sentence-transformers `6.2.0`, NumPy `2.5.4`. Observed versions, not universal
minimum dependency requirements. Seed 42; no cross-platform bitwise guarantee.

All six runs used dense runner SHA-256
`dc3ef8e9726396ebfacbb1b073ab0f6e2eff36c2a553070b5ca5039a55b0370a`.
Scorer, input, model-file, vector and run hashes are recorded in
[summary.json](summary.json). This aggregate file contains no corpus/query text,
weights, vectors or credentials. Per-query scores and full TREC runs stay on HDD.

Local completed output root:
`$DATA_ROOT/rubq-dense-512-20261111-7n95a3/`.
The independent systemd service was `ru-tech-embed-rubq-20261111-run2.service`.
It survived client/session disconnection and left Qwen and its gateway stopped
as requested. It is not enabled at login and does not survive host reboot.

The earlier session-bound attempt was interrupted by SIGTERM after 50,176
Granite vectors; its partial output in `rubq-dense-512-20261111-ddoJi5/` was
preserved and **not reused** for these scores. Downloading the three new models
completed before encoding started; download/encoding did not overlap.

## Remaining limitations

- Not a certified MTEB result: loader/runtime choices and evaluation conventions
  are documented rather than an asserted official evaluator reproduction.
- Possible training-data overlap: no guaranteed unseen-data claim. E5 explicitly
  lists MIRACL in training, relevant to the future separate MIRACL track.
- RuBQ is Russian Wikipedia retrieval, not Russian-query → English technical
  documentation and not end-to-end RAG answer quality.
- MIRACL requires a new resumable streaming runner and disk/throughput planning;
  this result does not mean MIRACL encoding has run.
- Human technical qrels, numerical precision sensitivity checks and release
  licensing review remain pending. Paired confidence intervals were added on
  2026-11-12: [RuBQ intervals](../2026-11-12-rubq-intervals/summary.md).
