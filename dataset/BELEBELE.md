# Belebele import (cross-lingual sanity track)

`import_belebele.py` builds MTEB `BelebeleRetrieval` pairs with an **English
corpus** and questions in Russian, Slovak and English. Standard library only. It
never runs the upstream loader (`unused/belebele.py` is not downloaded).

## Source and pins

| Item | Value |
| --- | --- |
| Dataset | `mteb/belebele`, revision `979a211276faa22f671e69d096634193567cfd05`, split `test` |
| Identical original | `facebook/belebele` revision `7899cdfa4e1e0d733fd77c848e2c273cb1d32be2` (same Git blob hashes; checked 2026-11-12) |
| MTEB task code | `embeddings-benchmark/mteb` commit `ef22076a0ea84331ed1bc8ad64a23076decc1bfa`, `mteb/tasks/retrieval/multilingual/belebele_retrieval.py` |
| License | CC BY-SA 4.0 (dataset card, `LICENSE_CC-BY-SA4.0` in `facebookresearch/belebele`); passages come from FLORES-200 |

Each data file is verified by byte size, Git blob SHA-1 and SHA-256:

| File | Bytes | Git blob SHA-1 |
| --- | --- | --- |
| `data/eng_Latn.jsonl` | 836,071 | `a678517e601a401ba28a8c51287b7e186b161ef6` |
| `data/rus_Cyrl.jsonl` | 3,574,715 | `5a229a51a29e854e587b6cd98ca71c98f57fae62` |
| `data/slk_Latn.jsonl` | 1,086,863 | `c5fe0eeecf47571ae63634f7bdec13aa543fd670` |

## Direction trap in MTEB subset names

In MTEB's `load_data`, subset `X-Y` uses **X as the corpus and Y as the
questions**. Russian questions over English passages are therefore subset
`eng_Latn-rus_Cyrl`. Subset `rus_Cyrl-eng_Latn` is the opposite direction
(English questions, Russian passages) and is not built here.

## Output

One folder per pair, each a normal schema-v1 canonical dataset
(`corpus.jsonl.gz`, `queries.jsonl`, `qrels.jsonl`, `manifest.json`), plus a
summary `manifest.json` at the top:

| Pair (MTEB subset) | Questions | Passages | Corpus | Queries | Positive qrels |
| --- | --- | --- | --- | --- | --- |
| `eng_Latn-rus_Cyrl` | Russian | English | 488 | 900 | 900 |
| `eng_Latn-slk_Latn` | Slovak | English | 488 | 900 | 900 |
| `eng_Latn-eng_Latn` | English | English | 488 | 900 | 900 |

Counts were checked against the pinned files on 2026-11-12; the importer fails
if they differ. Every question has exactly one positive: the passage it was
written for. Other passages were never judged and are assumed non-relevant.

- **Same corpus everywhere.** All three `corpus.jsonl.gz` files are identical
  bytes, in MTEB order (first appearance of each `link` in the English file),
  with empty titles, as MTEB does.
- **Shared query IDs.** `belebele:test:query:<i>` is the same parallel question
  (`link` + `question_number`) in every language, numbered in English file
  order. All pairs use `source: belebele`, split `test`, so
  `eval/paired_bootstrap.py` can compare one model's Russian and English scores
  question by question (the "language penalty"). The Russian file is ordered
  differently from the English one; the importer joins by key, not by line.
- **MTEB parity.** On 2026-11-12 the canonical (question text, passage text)
  pairs and the corpus order were compared with an independent re-implementation
  of MTEB's construction: identical for all three pairs. `mteb_id` keeps MTEB's
  `C<n>`/`Q<n>` numbers. Scores do not depend on IDs. This is not an official MTEB
  run.
- **Stricter than MTEB.** MTEB merges questions with identical text into one
  query; the importer refuses such input instead. The pinned files have none.

## Reproduce

```sh
python -I -B dataset/import_belebele.py \
  --raw "$DATA_ROOT/belebele-raw" --out "$DATA_ROOT/belebele"
python -I -B dataset/test_import_belebele.py   # 5 offline tests
```

## BM25 check (import sanity, not a result)

`eval/bm25_qrels.py` on the canonical pairs, 2026-11-12, top 100, CPU:

| Pair | nDCG@10 | Recall@100 | Queries with no hits |
| --- | --- | --- | --- |
| English → English | 0.8903 | 0.9767 | 0 |
| Slovak → English | 0.2291 | 0.2733 | 271 |
| Russian → English | 0.0661 | 0.0711 | 834 |

This only shows that the data loads and that word overlap breaks down across
languages, as expected; Russian hits come from Latin-script names and numbers.
Runs: `$DATA_ROOT/belebele-bm25-20261112/`.

## Limits

- Tiny corpus (488 passages), general topics (Wikinews, Wikivoyage, Wikibooks).
  The result does not carry over to technical documentation.
- English → English is at the ceiling for dense models (0.93–0.96 nDCG@10,
  five of six indistinguishable): see
  [dense results](../results/2026-11-12-belebele-dense/summary.md).
- Questions were written for reading comprehension, not search; many refer to
  "the passage" (370 of 900 English questions contain the word). 412 passages
  have two questions (824 of 900 questions), so queries are not fully
  independent; interval methods that assume independence are approximate.
- FLORES passages and Belebele may be in the training data of the evaluated
  models; no overlap check.
- Slovak is imported for model probes; whether it belongs in benchmark v1 is not
  decided.
