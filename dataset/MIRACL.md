# MIRACL Russian import

`import_miracl.py` imports the **original, full MIRACL v1.0 Russian retrieval
benchmark** directly from pinned official Hugging Face files. It uses only the
Python standard library. It never runs upstream dataset loaders, imports downloaded
Python, enables `trust_remote_code`, starts services, or loads embedding models.

## Sources and pinned revisions

| Component | Official repository | Revision |
| --- | --- | --- |
| Queries and public qrels | `miracl/miracl` | `5be20db9509754dadad47689368639fcec739c00` |
| Original Russian corpus | `miracl/miracl-corpus` | `d921ec7e349ce0d28daf30b2da9da5ee698bef0d` |

The importer downloads these original files, not a viewer/parquet conversion:

- `miracl-corpus-v1.0-ru/docs-{0..19}.jsonl.gz` — all 20 original shards.
- `miracl-v1.0-ru/topics/topics.miracl-v1.0-ru-{train,dev,test-a,test-b}.tsv`.
- `miracl-v1.0-ru/qrels/qrels.miracl-v1.0-ru-{train,dev}.tsv`.
- Each repository's pinned `README.md` and loader source, saved separately under
  `notices/`. Loader source is stored as `.py.txt` and is **never executed**. Any
  root `LICENSE`, `COPYING`, or `NOTICE` files exposed by the pinned tree are also
  downloaded.

The 20 corpus shards total **1,575,287,888 bytes**. Queries and qrels add
1,570,771 bytes, making the 26 raw data files **1,576,858,659 bytes**. Notices and
API snapshots are additional. The importer records actual corpus rows: the corpus card's 9.543M
Russian passages and the viewer's approximately 7.95M rows are an **unresolved
upstream discrepancy**, not interchangeable counts. The original shard inventory
is authoritative for this import.

## Verified import — 2026-11-11

The full pinned import completed locally before a session interruption. Subsequent
verification matched all canonical SHA-256 hashes and byte sizes to the completed
manifest. Actual original-shard count: **9,543,918 passages**, matching the card;
the smaller viewer conversion count was not used. Missing query/document qrel
references: **zero**.

| Split | Queries | Judgments | Positive judgments | Locally evaluable |
| --- | ---: | ---: | ---: | --- |
| train | 4,683 | 33,921 | 10,000 | yes |
| dev | 1,252 | 13,100 | 3,560 | yes |
| testA | 911 | not public | not public | no |
| testB | 718 | not public | not public | no |

The exact-qrels scorer accepted the public train/dev label contracts. This
confirms import/scoring compatibility, **not measured MIRACL retrieval quality**.
No embedding vectors or full-corpus search index were produced by this import.
The canonical gzip occupies 2,865,168,205 bytes; raw inputs and temporary search
indexes require additional disk space.

## Run locally

Run from the trusted repository, keeping **all raw data, validation databases, and
outputs outside the repository**, on a volume with enough free disk space. The
compressed input alone is about 1.58 GB; allow additional space for the canonical
corpus, SQLite validation index, and retained partial files. No GPU is involved.

```sh
# DATA_ROOT is a local data volume, not a directory inside this repository.
python -I -B dataset/test_import_miracl.py
python -I -B dataset/import_miracl.py \
  --raw-dir "$DATA_ROOT/miracl-ru-20261111-raw" \
  --output-dir "$DATA_ROOT/miracl-ru-v1.0-20261111" \
  --suffix-if-exists
```

Without `--suffix-if-exists`, an existing raw/output directory is rejected. With
it, a fresh numbered suffix is selected. Existing outputs are never overwritten.
To restart after an interrupted download, explicitly reuse its download plan and
choose a **new** output:

```sh
python -I -B dataset/import_miracl.py \
  --raw-dir "$RAW_DIRECTORY" \
  --output-dir "$NEW_OUTPUT_DIRECTORY" \
  --resume-raw
```

`--download-only` stops after verified raw acquisition. `--resume-raw` skips only
complete files that pass upstream integrity checks. Incomplete downloads are not
byte-range resumed: a new partial file is used, preserving old partial files for
diagnosis. Downloads use a generic User-Agent, no credentials or private local
paths. Network retries are bounded.

## Integrity and reproducibility

Before downloading data, the importer saves `download-plan.json` and pinned API
tree snapshots under the raw directory. Each plan entry includes its original
repository path, revision, official URL, byte size, Git object ID, and the upstream
LFS SHA256 where applicable.

**Every corpus shard must match both the API byte size and its LFS SHA256.** Small
Git-backed files are checked against size and Git blob SHA1 (including the Git
blob header), and also receive a recorded local SHA256. Thus queries, qrels, cards,
and static loader notices have upstream provenance, not merely unchecked local
hashes. `raw-source-manifest.json` is written only after every input passes. All
inputs are reverified before transformation. Raw manifests use relative input
names and retain the pinned upstream URLs, never temporary signed redirect URLs.

The transformer streams gzip/JSONL and TSV records. It keeps document IDs in a
disk-backed SQLite primary-key index, not a full-text in-memory dictionary. It
checks all qrel document/query references, with queries scoped to their original
split. It rejects duplicate documents across or within shards, duplicate queries
within a split, duplicate qrel pairs regardless of judgment value, malformed
records, invalid UTF-8/gzip, empty required inputs, and unexpected official
inventory or train/dev query counts. Identical original qids in different splits
are allowed because canonical IDs include the split.

Train is expected to contain **4,683** queries and dev **1,252**; the CLI checks
these values, while counting testA/testB directly. It does not resplit data or
silently adapt to upstream changes.

## Canonical output, schema version 1

`corpus.jsonl.gz` contains one row per original passage, preserving title and text:

```json
{"id":"miracl-ru:doc:123#0","original_id":"123#0","source":"miracl-ru","lang":"ru","title":"Example title","text":"Example passage"}
```

`queries.jsonl` contains all four original splits. Upstream `test-a`/`test-b`
filenames map to canonical split values `testA`/`testB`:

```json
{"id":"miracl-ru:dev:query:1","original_id":"1","source":"miracl-ru","split":"dev","lang":"ru","text":"Example query"}
```

`qrels.jsonl` contains only the public train/dev judgments:

```json
{"query_id":"miracl-ru:dev:query:1","corpus_id":"miracl-ru:doc:123#0","relevance":0,"source":"miracl-ru","split":"dev","annotation_origin":"upstream_human_judgments"}
```

The examples above are illustrative, not real source records. Original integer
relevance values, **including explicit zero judgments**, are retained. Unjudged
pairs remain absent: absence is never converted to zero. Train/dev share the same
full corpus. TestA/testB are query-only and explicitly **not evaluable without
public qrels**. Their queries are not discarded, and no random train/test split is
introduced.

### Completion and blockers

`manifest.json` is written **last**, only after full validation and canonical file
hashing. Its `schema_version: 1` and `status: "complete"` are the completion marker.
It records revisions, canonical sizes/SHA256, input hashes/URLs/revisions, actual
corpus and per-shard counts, queries/qrels/positive qrels per split, zero missing
reference counts, evaluation availability, and explicit provenance/license
caveats. Do not treat partial output or a complete raw manifest as a successful
canonical import.

If official qrels reference missing corpus documents or queries, the importer
checks **all** references and writes `validation-errors.json` with exact total,
per-split and distinct-missing-document counts plus bounded examples. It exits
nonzero, retains raw inputs, the SQLite index and all partial canonical judgments,
and writes **no success manifest**. Missing qrels are neither dropped nor repaired.
Other malformed input or integrity errors also fail closed without a complete
canonical manifest. Diagnosis/retries should use fresh output directories.

The gzip output uses fixed metadata and compression level 1 for a deterministic
stream and CPU-efficient processing. The success manifest itself has a completion
timestamp, so manifests are not byte-identical between runs.

## Licenses and attribution

The Hugging Face cards declare **Apache-2.0**; the upstream loader license fields
are empty. This is not evidence that every underlying Wikipedia passage can be
freely relicensed as Apache-2.0. Wikipedia content has its own applicable
attribution/share-alike obligations. Preserve original passage IDs and downloaded
notices, consult original Wikipedia sources and the relevant content licenses
before redistribution, and do not imply this importer reconstructs full
per-passage contributor or revision histories. This import is local-only.

For benchmark attribution, cite the MIRACL paper linked from the pinned upstream
cards (arXiv:2210.09984; TACL DOI:10.1162/tacl_a_00595). The pinned query/corpus cards
and static loader notices are retained under the raw directory's `notices/`
folders for inspection and provenance.

## Offline tests

`test_import_miracl.py` uses temporary synthetic files and mocked downloads. Tests
cover the canonical schema, all splits, explicit zeros and negative integer
judgments, shared corpus IDs, completion ordering, duplicates, missing qrels and
references, malformed records/encoding/gzip, count validation, existing outputs,
path traversal, raw provenance/hash errors, upstream size/SHA256/Git checks, and
verified-only resume. It does not require Hugging Face, real corpus files, GPU,
models, or additional packages.
