# Belebele — six dense models, three query languages, one English corpus

## Scope

Run on 2026-11-12 on the desktop RTX 3060 through the `ai-runner` queue
(`eval/run-belebele-gpu.sh`): six models × three pairs = 18 runs, all
**488 English passages** and **900 questions** per language, one upstream positive
per question. All 18 runs complete with zero missing rankings and no truncated
passages or queries. Suite time: **6 min 21 s**. Same protocol as RuBQ: pinned
local snapshots, common 512-token limit, FP16/BF16 compute, float32 vectors,
exhaustive exact search, top 100. No identical-ID exclusion (Belebele query and
passage IDs never coincide). Data: [import notes](../../dataset/BELEBELE.md).

## nDCG@10

| Model | English → EN | Russian → EN | Slovak → EN | Penalty RU | Penalty SK |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE-M3 (dense) | 0.9555 | 0.9292 | **0.9276** | 0.026 | **0.028** |
| EmbeddingGemma-300M | **0.9647** | **0.9412** | 0.8115 | **0.024** | 0.153 |
| multilingual-E5-base | 0.9580 | 0.8735 | 0.8628 | 0.085 | 0.095 |
| Harrier-270M | 0.9596 | 0.9025 | 0.8647 | 0.057 | 0.095 |
| Granite-311M-r2 | 0.9312 | 0.8446 | 0.8450 | 0.087 | 0.086 |
| Qwen3-Embedding-0.6B | 0.9593 | 0.9177 | 0.8162 | 0.042 | 0.143 |
| SQLite FTS5 BM25 (sanity check) | 0.8903 | 0.0661 | 0.2291 | — | — |

"Penalty" = English nDCG@10 minus the other language's nDCG@10 on the same 900
parallel questions, same model, same corpus. Every one of the 12 penalties is
greater than zero (paired bootstrap 95% CI excludes zero, Holm p < 0.05 within
each model). Per-model tables, including MRR@10, Recall@10 and Recall@100:
`language-<model>/tables.md`; between-model tables per pair:
`models-<pair>/tables.md`.

## What the intervals support (nDCG@10, Holm-adjusted across 15 pairs)

- **English → English is at the ceiling.** Five models are indistinguishable
  (0.955–0.965); only Granite is lower than each of them.
- **Russian → English:** EmbeddingGemma is ahead of all five others, including
  BGE-M3 (+0.012). BGE-M3 and Qwen3-Embedding are indistinguishable. Below them,
  in significant order: Harrier, then E5, then Granite.
- **Slovak → English:** BGE-M3 is ahead of all five others. E5, Harrier and
  Granite are indistinguishable from each other. EmbeddingGemma and Qwen3-Embedding
  are indistinguishable and the lowest; their Slovak penalty (0.14–0.15) is five
  times BGE-M3's.
- The model ranking changes with the query language: the best model on Russian
  is among the two lowest on Slovak.

## Measured vs. estimated

- **Measured:** all metrics, intervals and timings above (single run each).
- **Not measured:** why EmbeddingGemma and Qwen3-Embedding lose so much on
  Slovak. A guess is less Slovak training data; this was not checked.

## Note: possible causes of the Slovak and Russian gaps

Model cards and papers were read on 2026-11-12; tokenizer counts were measured
on the 900 Belebele questions with each pinned local tokenizer. **These are
explanations consistent with the data, not tested causes.** No ablation was run.

| Model | Base / tokenizer | Tokens per word en / ru / sk | Cross-lingual or parallel training data (per source) | Slovak named? | Penalty ru / sk |
| --- | --- | --- | --- | --- | ---: |
| BGE-M3 | XLM-RoBERTa, 568M | 1.31 / 1.82 / 1.84 | Yes: NLLB and CCMatrix parallel sentences; 1.2B pairs in 194 languages [1] | No (not in MKQA eval list either) [1] | 0.026 / 0.028 |
| multilingual-E5-base | XLM-RoBERTa, 278M | 1.31 / 1.82 / 1.84 | Yes: NLLB translation pairs in pre-training and fine-tuning [2] | No [2] | 0.085 / 0.095 |
| Granite-311M-r2 | ModernBERT, Gemma 3-derived 262k tokenizer | 1.18 / 1.84 / 2.30 | Yes: "pairs across multiple language combinations to enable cross-lingual retrieval" [3] | Yes, among 52 "enhanced" languages, as is Russian [3] | 0.087 / 0.086 |
| Harrier-270M | Gemma 3 (`gemma3_text`), 262k tokenizer | 1.18 / 1.84 / 2.30 | Not described; distilled from the larger Harrier models [4] | Yes, in the card's language list [4] | 0.057 / 0.095 |
| EmbeddingGemma-300M | Gemma 3 via T5Gemma, 262k tokenizer | 1.18 / 1.84 / 2.30 | None described; "100+ languages" overall [5] | No | 0.024 / 0.153 |
| Qwen3-Embedding-0.6B | Qwen3, 152k tokenizer | 1.19 / 2.43 / 2.99 | Synthetic pairs whose query language can differ from the passage language; language choice not specified [6] | Base Qwen3 lists Slovak among 119 languages [7] | 0.042 / 0.143 |

What the pattern suggests:

1. **Russian has public supervised retrieval data; Slovak has almost none.**
   Russian is in MIRACL and Mr.TyDi, which BGE-M3, E5 and Qwen3-Embedding all
   name as fine-tuning data [1, 2, 6]; it is also in the cross-lingual
   evaluation sets MKQA (BGE-M3) and XOR-Retrieve (EmbeddingGemma) [1, 5], so
   developers measure it. Slovak is in none of these sets. A model that learned its multilingual retrieval mostly from such sets
   gets Russian "for free" and Slovak only through general pre-training. This
   fits EmbeddingGemma and Qwen3-Embedding: low Russian penalty, high Slovak
   penalty.
2. **Explicit cross-lingual or Slovak-covering training seems to help.** The two
   models with roughly equal ru and sk penalties (BGE-M3 via parallel corpora,
   Granite via named Slovak and Russian cross-lingual pairs) are those whose
   sources describe such data. E5 also uses NLLB pairs, and its ru and sk
   penalties are close too, but larger. It is the smallest XLM-R model here
   (12 layers); this is a guess, not measured.
3. **The tokenizer is a weak factor, not the main one.** Qwen3 splits Slovak
   most finely (2.99 tokens per word) and has a large Slovak penalty. But
   EmbeddingGemma, Harrier and Granite share almost the same tokenizer behaviour
   on these texts, and their Slovak penalties differ (0.153 vs 0.095 vs 0.086).
   So the training data matters more than the tokenizer.
4. **Same base, different outcome.** Harrier-270M and EmbeddingGemma both
   start from Gemma 3. Harrier names Slovak and is distilled from larger
   Harrier models [4]; it loses 0.095 on Slovak against EmbeddingGemma's 0.153,
   while EmbeddingGemma is better on Russian.

Contradiction found: Microsoft's Harrier page says the family is "built on the
Qwen3 backbone" [4]. The pinned 270M checkpoint's `config.json` is
`gemma3_text` (262,144 tokens); the 0.6B is `qwen3`. The page describes the
family, not each size.

Possible checks, minutes of GPU each, not run: Czech and Ukrainian questions
from Belebele (Czech is close to Slovak, Ukrainian to Russian; neither is in
MIRACL); Slovak questions with diacritics removed; Slovak passages
(`slk_Latn-slk_Latn`) to separate "weak in Slovak" from "weak at crossing
languages".

Sources: [1] [BGE-M3 paper](https://arxiv.org/abs/2402.03216);
[2] [Multilingual E5 report](https://arxiv.org/abs/2402.05672);
[3] [Granite Embedding Multilingual R2 paper](https://arxiv.org/abs/2605.13521) and the
pinned model card; [4] [Harrier model card](https://huggingface.co/microsoft/harrier-oss-v1-270m),
[Microsoft Labs page](https://labs.ai.azure.com/projects/harrier-oss-v1/);
[5] [EmbeddingGemma paper](https://arxiv.org/abs/2509.20354);
[6] [Qwen3 Embedding report](https://arxiv.org/abs/2506.05176);
[7] [Qwen3 announcement](https://qwenlm.github.io/blog/qwen3/).

## Verification

- Every summary: status complete, 900 queries, 488 passages, zero missing; the
  SHA-256 of each `run.trec` matches its summary; dataset hashes match the import.
- Intervals: `eval/paired_bootstrap.py`, 10,000 resamples, 10,000 sign-flip
  permutations, seed 42, 95%. It resamples questions as if independent; but
  412 passages carry two questions each. A separate passage-level (cluster)
  bootstrap of the same differences widened the intervals by at most 0.003 and
  did not make any significant difference cross zero
  (`passage-cluster-check.txt`). Holm p-values were not recomputed under
  clustering.

## Limits

- General-topic news/travel/books passages, 488 of them: this does not show how
  models behave on technical documentation.
- English → English has no headroom; the useful signal is the penalty and the
  cross-lingual pairs.
- Questions were written for reading comprehension, not as search queries.
- Belebele/FLORES may be in some models' training data; not audited.
- Not an official MTEB run; single run per model; timing is not a controlled
  speed benchmark.
- Slovak is in this run, but whether it belongs in benchmark v1 is not decided.

## Files

- Full runs (vectors, TREC, per-query scores, logs):
  `$DATA_ROOT/belebele-dense-512-20261112/<pair>/<model>/`,
  suite log `suite.log` there.
- Here: `summary.json` (metrics and provenance of all 18 runs),
  `models-<pair>/`, `language-<model>/` (`tables.md`, `intervals.json`),
  `passage-cluster-check.txt`.
