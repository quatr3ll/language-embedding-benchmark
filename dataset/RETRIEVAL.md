# Public retrieval datasets

This repository assembles a **common evaluation suite**, not a single mixed
corpus with interchangeable labels. Ready-made questions, their original
passages, and existing human relevance judgments are imported together. You do
not need to manually re-annotate the public benchmarks to begin evaluating them.

## Verified local import — 2026-11-11

| Source | Corpus passages | Query split | Queries | Judgment pairs | Positive pairs |
| --- | ---: | --- | ---: | ---: | ---: |
| RuBQRetrieval | 56,826 | test | 1,692 | 2,845 | 2,845 |
| MIRACL-ru | 9,543,918 | train | 4,683 | 33,921 | 10,000 |
| MIRACL-ru | same shared corpus | dev | 1,252 | 13,100 | 3,560 |
| MIRACL-ru | same shared corpus | testA | 911 | not public | not public |
| MIRACL-ru | same shared corpus | testB | 718 | not public | not public |

There are **7,627 queries with public positive qrels** across RuBQ test and
MIRACL train/dev, and 49,866 judgment pairs including explicit negatives. Those
counts describe suite size, **not a pooled metric or 7,627 independent samples**.
MIRACL testA/testB are retained but not scored without public qrels. The full
original corpora are present; this is not a judged-candidate-only evaluation.

Both canonical imports completed locally, their output SHA-256 hashes were
checked after a session interruption, and all public judged splits were accepted
by the exact-qrels scorer. Original query/document references were validated by
the importers without silently dropping missing judgments. Corpus texts and raw
downloads are **not** included in Git.

### Immutable source revisions

- RuBQRetrieval: `ai-forever/rubq-retrieval` at
  `e19b6ffa60b3bc248e0b41f4cc37c26a55c2a67b`, matching the inspected MTEB task.
- MIRACL queries/qrels: `miracl/miracl` at
  `5be20db9509754dadad47689368639fcec739c00`.
- MIRACL corpus: `miracl/miracl-corpus` at
  `d921ec7e349ce0d28daf30b2da9da5ee698bef0d`.

The original 20 MIRACL Russian shards contain **9,543,918 rows**, matching the
original corpus card. The smaller approximately 7.95M viewer count was not used;
why that conversion differs has not been established.

## Reproduce acquisition

Only Python's standard library is required for import and scoring. Run from the
trusted code directory, using isolated Python. Keep downloaded data in separate,
new directories outside the repository. Never run an upstream loader or enable
`trust_remote_code` for these imports.

```sh
# Choose an existing writable data volume with sufficient space.
export DATA_ROOT=/path/to/retrieval-data

python -I -B dataset/import_rubq.py \
  --raw "$DATA_ROOT/rubq-raw" --out "$DATA_ROOT/rubq-canonical"

python -I -B dataset/import_miracl.py \
  --raw-dir "$DATA_ROOT/miracl-raw" \
  --output-dir "$DATA_ROOT/miracl-canonical"
```

Directories must be new; previous data, annotations and results are not
overwritten. MIRACL supports explicit verified-file resume as documented in
[MIRACL.md](MIRACL.md). RuBQ supports conversion of an existing completed raw
download with `--convert-only`. Raw downloads retain upstream URLs, revisions,
byte sizes, and SHA-256/Git blob checks. A canonical `manifest.json` with
`status: complete` is written last, after validation.

MIRACL raw corpus archives occupy about 1.58 GB; the compression-level-1 canonical
corpus occupies about 2.87 GB (2.67 GiB). Allow additional temporary space for
validation and search indexes. RuBQ's compressed canonical corpus is about
13.8 MB. Full MIRACL embedding/search indexes are separate, much larger jobs;
importing does not create vectors or prove their feasibility on a small host.

## Common schema and evaluation boundaries

See [exact-qrels contract and metrics](../eval/QRELS.md).

- Each source retains a separate corpus, original query splits and source metrics.
- Canonical IDs namespace source, entity type and query split. Original string IDs
  are preserved; sparse numeric IDs are never replaced by row offsets.
- Qrels retain original grades and explicit zeros. Unjudged pairs remain absent.
- Upstream human annotations are marked `upstream_human_judgments`; importing does
  not claim that this project's author personally reviewed every pair.
- Do not randomly split RuBQ test for training and later report it as held-out
  MTEB evaluation. RuBQ reranking shares question provenance and is not independent
  training data without overlap analysis.
- MIRACL train can support development; reserve dev for evaluation rather than
  repeatedly tuning on it. TestA/testB are not automatically usable test labels.
- Combining all source corpora introduces new distractors and changes the task.
  If attempted, label it as a separate experimental setting, not a canonical
  RuBQ/MIRACL score.

The custom technical track remains **RU→EN documentation retrieval**, unlike
these Russian Wikipedia tracks. Its 60 sampled passages are unlabelled seeds;
local model drafts and human-written questions are supplementary work, not a
precondition for using public qrels. Human review is still needed for that custom
track, including relevance of retrieved passages beyond the seed passage.

## RuBQ source details

The package is **RuBQRetrieval**, a paragraph-retrieval adaptation of RuBQ 2.0,
not the original Wikidata/SPARQL QA JSON. It has only one evaluation split: test.
Supporting Hugging Face configs named `queries` and `corpus` are tables, not
additional training splits. All 56,826 passages, empty titles, multiple positives,
and duplicate texts with distinct IDs are retained.

Original query and document numbers overlap. MTEB declares
`ignore_identical_ids=True`; the lexical runner applies this to original IDs
before top-k truncation by default. The generic scorer does not apply filtering
itself, and exact leaderboard parity has not been certified. See
[QRELS.md](../eval/QRELS.md#official-benchmark-parity).

Authoritative references:

- [Pinned RuBQ retrieval dataset](https://huggingface.co/datasets/ai-forever/rubq-retrieval/tree/e19b6ffa60b3bc248e0b41f4cc37c26a55c2a67b).
- [Inspected MTEB task](https://github.com/embeddings-benchmark/mteb/blob/652cacc6d2ecfb5eb9fa01a76842b23287dc117b/mteb/tasks/retrieval/rus/ru_bq_retrieval.py).
- [Original RuBQ 2.0](https://github.com/vladislavneon/RuBQ/tree/master/RuBQ_2.0).

## Licenses and redistribution

No data license is replaced by a repository code license.

- **RuBQ:** MTEB and original RuBQ declare CC BY-SA 4.0. The pinned retrieval
  repository itself has no license declaration/file or conversion attribution;
  the manifest records that gap. Preserve RuBQ/Wikipedia attribution and applicable
  share-alike obligations before redistribution.
- **MIRACL:** Hugging Face cards declare Apache-2.0, but loader license fields are
  empty and underlying Wikipedia text has its own applicable attribution and
  share-alike obligations. The importer does not reconstruct contributor or
  revision histories for every passage.
- **Technical corpus:** source-by-source licensing audit is still pending.

The current imports and repository remain local. Publication is a separate step
requiring an explicit decision, removal of machine-specific assumptions and a
license review. Reproducible download scripts are not a blanket redistribution
permission.
