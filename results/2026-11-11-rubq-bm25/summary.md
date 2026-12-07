# RuBQRetrieval lexical baseline

Completed locally on 2026-11-11. **Exact upstream passage judgments**, unlike the
separate weak-label technical diagnostic. This is an untuned lexical reference,
not an embedding-model result or certified official leaderboard reproduction.

| Setting | Value |
| --- | --- |
| Source | `ai-forever/rubq-retrieval` |
| Revision | `e19b6ffa60b3bc248e0b41f4cc37c26a55c2a67b` |
| Split | test |
| Corpus | all 56,826 original passages |
| Queries | all 1,692; none omitted |
| Positive qrels | 2,845 |
| Retriever | SQLite FTS5 BM25 |
| Tokenization | Unicode61; unique query tokens joined with OR |
| Language processing | no stemming, translation or stopword removal |
| Title/text weights | 1 / 1 |
| Pool | top 100 per query |
| Identical-ID policy | exclude equal **original** query/doc IDs before truncation |
| Ties | original corpus row order |

| Metric | Score |
| --- | ---: |
| nDCG@10 | 0.341194 |
| MRR@10 | 0.349632 |
| Recall@10 | 0.465679 |
| Hit@10 | 0.580378 |
| Recall@100 | 0.684185 |
| Hit@100 | 0.777778 |

All scores are macro averages over the full query split. Unjudged hits contribute
zero gain by conventional evaluation rules, not because they have been manually
labelled negative. Linear relevance gain is used for nDCG. The baseline applies
the inspected task's identical-original-ID filter; parity with the full official
evaluator remains uncertified.

End-to-end wall time was approximately **50.1 seconds**, including initial index
construction, query retrieval and scoring on the local machine. This is a single
run, not a controlled CPU throughput benchmark or a cross-machine comparison.
No model, inference service or production index was changed.

## Reproduce

First acquire the pinned dataset using [the importer](../../dataset/RETRIEVAL.md).
Then run from the trusted repository with isolated Python:

```sh
python -I -B eval/bm25_qrels.py \
  --dataset "$DATA_ROOT/rubq-canonical" --split test \
  --index "$DATA_ROOT/rubq-fts5-v1.sqlite" \
  --out "$DATA_ROOT/rubq-bm25-new-run"
```

The index is a separate local cache. A stale index is refused rather than
replaced; output must be new. The full TREC run and per-query scores remain
outside Git, while [summary.json](summary.json) records aggregate scores,
input/code/run hashes and runtime versions. No questions or corpus passages
are redistributed here. See [metric definitions](../../eval/QRELS.md).

MIRACL has been imported but has **not** been retrieved/scored by this run.
Dense model comparisons and confidence intervals remain future work.
