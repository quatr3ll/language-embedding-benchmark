# RuBQRetrieval — confidence intervals and paired comparisons

Computed locally on 2026-11-12 on CPU (about 5 s) from the saved per-query
scores of the [six dense runs](../2026-11-11-rubq-dense/summary.md). Nothing
was re-encoded, re-retrieved or rescored. Full tables: [tables.md](tables.md);
machine-readable output with input hashes: [intervals.json](intervals.json).

## Method

- **Unit:** the query. All 1,692 RuBQ test queries, all six models aligned by
  query ID. Before analysis, each model's per-query mean was checked to
  reproduce its stored aggregate metric.
- **Per-model interval:** percentile bootstrap of the macro mean, 10,000
  resamples, seed 42, 95%.
- **Pairwise difference:** paired bootstrap — the same resampled queries for
  both models — giving a 95% interval of the mean difference.
- **Pairwise test:** two-sided paired sign-flip randomization test (10,000
  permutations). p-values are Holm-adjusted across the 15 pairs **within each
  metric**; metrics are not corrected against each other.
- **Rank stability:** share of resamples in which a model is first, and its 95%
  rank range.
- **Independence:** queries are assumed independent. RuBQ test queries carry no
  group field and have no duplicate texts, so no grouping was applied.
- Code: [`eval/paired_bootstrap.py`](../../eval/paired_bootstrap.py), offline
  tests: `eval/test_paired_bootstrap.py` (needs NumPy).

With 10,000 permutations the smallest possible raw p is about 0.0001, and after
Holm about 0.0015. Values at that floor mean "at most", not an exact p.

## Findings

Headline metric nDCG@10 (95% intervals):

| Model | nDCG@10 | 95% CI | Rank 1 share | Rank range |
| --- | ---: | ---: | ---: | ---: |
| BGE-M3 | 0.7132 | 0.6978–0.7287 | 99.6% | 1–1 |
| EmbeddingGemma-300M | 0.6984 | 0.6834–0.7129 | 0.4% | 2–4 |
| multilingual-E5-base | 0.6962 | 0.6805–0.7119 | 0.0% | 2–4 |
| Harrier-270M | 0.6911 | 0.6755–0.7066 | 0.0% | 2–4 |
| Granite-311M-r2 | 0.6704 | 0.6541–0.6865 | 0.0% | 5–6 |
| Qwen3-Embedding-0.6B | 0.6667 | 0.6507–0.6829 | 0.0% | 5–6 |

- **nDCG@10 forms three tiers.** BGE-M3 is ahead of every other model
  (Holm p < 0.05 for all five pairs; closest is EmbeddingGemma, Δ +0.0148,
  CI +0.0043…+0.0256, Holm p 0.040 — the weakest of the significant gaps).
  EmbeddingGemma, E5 and Harrier are not distinguishable from each other.
  Granite and Qwen3-Embedding are not distinguishable from each other and are
  below the middle three.
- **MRR@10:** BGE-M3 is first against all five. Below it, only E5 over Granite
  and over Qwen3 survive correction; the rest of the order is not resolved.
- **Recall@10 and Recall@100:** EmbeddingGemma is first and ahead of every other
  model, including BGE-M3 (Recall@10 Δ +0.0200, CI +0.0081…+0.0318). BGE-M3,
  Harrier and E5 are mostly not distinguishable; Granite and Qwen3-Embedding are
  the bottom pair.
- **Most queries tie.** For Recall@100 about 1,550–1,600 of 1,692 queries are
  equal between any two models; differences come from a minority of queries.
  Win/tie/loss counts per pair are in [tables.md](tables.md).

So the earlier statement "BGE-M3 leads nDCG@10, EmbeddingGemma leads Recall"
is supported by these intervals; the order among EmbeddingGemma, E5 and Harrier
on nDCG@10 is not.

## What this does not show

- Statistical uncertainty over **this query sample only**. It does not cover
  other datasets, domains, the Russian→English technical scenario, other
  context limits or precision settings, or GPU re-encoding variance.
- No correction across the four metrics; the metrics are correlated, and the
  headline metric (nDCG@10) was fixed in advance by the MTEB task definition.
- Not an official MTEB evaluation; no production winner is implied. Training
  data overlap with RuBQ/Wikipedia is not ruled out for any model.
- The BM25 baseline is far below all dense models and was not included.
