# Exact passage-qrels evaluation

`score_qrels.py` is a provider-independent, offline scorer for the canonical
retrieval suite. It does **not** use the weak document-prefix labels in
`queries.json`, and it does not load a model or contact an API.

## Canonical dataset contract

One source directory contains:

- `corpus.jsonl.gz`: `{id, original_id, source, lang, title, text}`.
- `queries.jsonl`: `{id, original_id, source, split, lang, text}`.
- `qrels.jsonl`: `{query_id, corpus_id, relevance, source, split, annotation_origin}`.
- `manifest.json`: completed schema-v1 import, source revisions, checksums, corpus
  scope and counts, split counts, annotation and license provenance.
  Optional `binary_relevance_threshold` (positive integer, default 1): minimum
  relevance counted as a hit by binary metrics.

IDs have separate source, entity and query-split namespaces. Original IDs are
preserved; neither row offsets nor deduplicated text hashes become document IDs.
Each source keeps its own corpus and upstream query splits. This is a common
suite, **not** a claim that external questions are relevant to the technical
RU→EN corpus. A corpus made by mixing all sources is a different retrieval task.

Public qrels retain their original integer grades and explicit zeros. Unjudged
documents are not turned into negative annotations. Imported human judgments
are labelled `upstream_human_judgments`: importing is not a new human review.
Query-only splits without public positive qrels cannot be evaluated locally.

## Run format and command

Export one retriever's output in standard six-column TREC form, using canonical
IDs (not the upstream unnamespaced IDs):

```text
rubq-retrieval:test:query:0 Q0 rubq-retrieval:doc:35622 1 0.82 example-retriever
```

Ranks must start at 1 and be contiguous, IDs must be unique per query, scores
must be finite and nonincreasing. Larger scores mean better results; negate
SQLite FTS5 BM25 costs when exporting them. One run file represents one source,
selected split and retriever. Unexpected query IDs and unknown document IDs
are errors, not silently filtered rows.

```sh
python -I eval/score_qrels.py \
  --dataset /path/to/canonical/rubq-retrieval \
  --split test --run /path/to/run.trec \
  --out /path/to/new-score-directory --cutoffs 10 100

python -I eval/test_score_qrels.py -v
```

The output directory must be new. `results.json` contains aggregate and
per-query scores, corpus scope, missing-run count, code and input hashes.
Scoring streams the corpus to validate every referenced qrel/run document ID;
it does not hold corpus text in memory. This can take time on a large corpus.
All selected queries count, including queries absent from the run, which score
zero. This prevents reporting an artificially high score by dropping failures.

## Full-corpus lexical baseline

`bm25_qrels.py` builds a separate SQLite FTS5 index, retrieves all queries in a
selected judged split, exports `run.trec`, and invokes the exact scorer:

```sh
python -I -B eval/bm25_qrels.py \
  --dataset "$DATA_ROOT/rubq-canonical" --split test \
  --index "$DATA_ROOT/rubq-fts5-v1.sqlite" \
  --out "$DATA_ROOT/new-bm25-run"
python -I -B eval/test_bm25_qrels.py -v
```

The untuned baseline uses equal title/text weights, Unicode61 tokens and OR
terms, without stemming, stopword removal or translation. BM25 costs are negated
for larger-is-better TREC scores. Ties use original corpus row order. By default,
`--identical-ids upstream` honors the manifest's equal-original-ID exclusion
**before** top-k truncation; `--identical-ids keep` is a separate reported setting.

Index reuse requires matching corpus hash, row count and schema. Failed index
builds are retained as `.building` and are not reused; select a new path after
inspection. Existing run directories are refused. `summary.json` is written only
after retrieval and exact scoring succeed. The initial RuBQ full-corpus run is
recorded in [its report](../results/2026-11-11-rubq-bm25/summary.md).
A full MIRACL index/retrieval run has not been executed; plan storage and runtime
separately instead of assuming its millions of passages have RuBQ-sized costs.

## Metrics and interpretation

- **Hit threshold**: binary metrics count a passage as a hit when
  `relevance >= binary_relevance_threshold` from the dataset's `manifest.json`
  (default 1, so binary-labelled sources are unaffected). The graded technical
  track (0 = off topic, 1 = on topic but does not answer, 2 = answers) sets it
  to 2, following the TREC Deep Learning binarization: grade 1 is too uncertain
  to count as finding the answer (second-judge agreement on grade 1 was 49 %,
  on 2 vs not-2 89 %, κ 0.72).
- **nDCG@k**: exponential gain `2^relevance - 1`, discounted by `log2(rank + 1)`;
  ideal ranking is built from all qrels with relevance > 0. Binary labels get
  gain 1, exactly as with linear gain; on the 0–2 scale grade 1 is worth a third
  of grade 2. nDCG is the only metric where grade 1 counts.
- **MRR@k**: reciprocal rank of the first hit.
- **Recall@k**: retrieved hits divided by all judged hits for the query.
- **Hit@k**: whether any hit appears in the first k results.
- **Precision@k**: hits / k, even if fewer than k results were returned.

Every evaluated query must have at least one qrel at or above the hit threshold.
Graded and binary sources are scored separately; do not compare nDCG across
sources with different scales.
- **JudgedFractionOfReturned@k**: explicitly judged hits / returned top-k hits;
  zero for an empty ranking. This is diagnostic, not retrieval accuracy.

All aggregates are macro averages over queries of **one source and split**.
There is no undocumented cross-source aggregate or statistical-significance
claim. Scores give zero gain to unjudged hits by conventional evaluation rules;
that convention is not a human judgment that those passages are irrelevant.
No-positive-query splits fail explicitly rather than being treated as OOD data.

### Official benchmark parity

These definitions are explicit, but exact numerical parity with a particular
MTEB/official evaluator has not been certified. RuBQRetrieval declares
`ignore_identical_ids=True`: original query/document numeric IDs overlap even
though they describe different entities. Typed canonical IDs prevent collisions
but **do not reproduce that upstream filtering rule**. A strict MTEB reproduction
must remove equal-*original*-ID hits during retrieval, before top-k truncation,
and pin/check the evaluator version. Do not label an ordinary canonical run as
an official MTEB result. RuBQ has only `test`; do not tune on it or on a related
reranking dataset with overlapping questions and then claim held-out results.

The importer validates all original corpus IDs and qrel references. The scorer
checks referenced IDs and corpus count again, rejects conflicting/duplicate
qrels and checks that inputs did not change during scoring. It does not replace
an integrity audit of arbitrary third-party manifests or detect semantic
train/test leakage across different datasets.
