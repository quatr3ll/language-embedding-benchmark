# Public tracks: RuBQ and Belebele

### RuBQRetrieval — full corpus, common 512-token dense track

| Retriever | nDCG@10 | MRR@10 | Recall@10 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| BGE-M3 (dense) | 0.7132 | 0.7259 | 0.8406 | 0.9526 |
| EmbeddingGemma-300M | 0.6984 | 0.6908 | 0.8605 | 0.9673 |
| EmbeddingGemma 2 (BF16, HF) | 0.6972 | 0.6897 | 0.8558 | — |
| EmbeddingGemma 2 (Q8_0, GGUF) | 0.6967 | 0.6896 | 0.8550 | — |
| multilingual-E5-base | 0.6962 | 0.7063 | 0.8305 | 0.9480 |
| Harrier-270M | 0.6911 | 0.6973 | 0.8366 | 0.9510 |
| Granite-311M-r2 | 0.6704 | 0.6856 | 0.8010 | 0.9330 |
| Qwen3-Embedding-0.6B | 0.6667 | 0.6814 | 0.8001 | 0.9289 |
| SQLite FTS5 BM25 | 0.3412 | 0.3496 | 0.4657 | 0.6842 |

All 1,692 test questions were scored against all 56,826 passages. The lexical
baseline uses Unicode61 tokenization and OR query terms without Russian
stemming, translation or stopword removal, and applies the upstream
equal-original-ID filter before truncation. **Not a certified MTEB leaderboard
result.**

[Lexical methodology](../2026-11-11-rubq-bm25/summary.md),
[dense results and verification](../2026-11-11-rubq-dense/summary.md), and
[GPU runner / model configuration](../../eval/DENSE.md). The six-model dense suite ran
in 67 minutes 33 seconds with zero missing queries; 1.0–2.8% of passages were
truncated at 512 tokens. On 2026-12-04, `EmbeddingGemma 2` (`google/embeddinggemma-2`
BF16 and `unsloth/embeddinggemma-2-GGUF` Q8_0 via `llama-server`) scored
virtually identically to `EmbeddingGemma-300M` on RuBQ (`0.6972` / `0.6967` vs
`0.6984` nDCG@10).

**Uncertainty (2026-11-12, six original dense models).** Paired bootstrap over
the 1,692 queries plus a sign-flip test, Holm-adjusted across the 15 pairs per
metric ([intervals and tests](../2026-11-12-rubq-intervals/summary.md)):

- nDCG@10 falls into three tiers: BGE-M3 is ahead of all five others;
  EmbeddingGemma-300M, E5 and Harrier are not distinguishable from each other;
  Granite and Qwen3-Embedding form the bottom pair.
- EmbeddingGemma-300M leads all models on Recall@10 and Recall@100.

### Belebele — parallel questions across languages → English passages

nDCG@10, 900 parallel questions per language, 488 English passages, common
512-token dense track (2026-11-12 + 2026-12-04 EmbeddingGemma 2):

| Retriever | English → EN | Russian → EN | Slovak → EN |
| --- | ---: | ---: | ---: |
| BGE-M3 (dense) | 0.9555 | 0.9292 | 0.9276 |
| EmbeddingGemma-300M | 0.9647 | 0.9412 | 0.8115 |
| EmbeddingGemma 2 (BF16, HF) | 0.9457 | 0.9249 | 0.8737 |
| EmbeddingGemma 2 (Q8_0, GGUF) | 0.9470 | 0.9251 | 0.8722 |
| multilingual-E5-base | 0.9580 | 0.8735 | 0.8628 |
| Harrier-270M | 0.9596 | 0.9025 | 0.8647 |
| Granite-311M-r2 | 0.9312 | 0.8446 | 0.8450 |
| Qwen3-Embedding-0.6B | 0.9593 | 0.9177 | 0.8162 |
| SQLite FTS5 BM25 | 0.8903 | 0.0661 | 0.2291 |

- On the six original dense models (2026-11-12), every non-English query
  language incurs a significant language penalty (paired bootstrap, Holm).
  Russian→EN is led by EmbeddingGemma-300M; Slovak→EN is led by BGE-M3
  (`0.9276`), while EmbeddingGemma-300M (`0.8115`) and Qwen3-Embedding
  (`0.8162`) drop by 0.14–0.15.
- EmbeddingGemma 2 (2026-12-04, HF BF16 and five GGUF quants Q4–BF16) improves
  Slovak→EN over EmbeddingGemma-300M (`0.8737` / `0.8722` Q8 vs `0.8115`), while
  trailing slightly on EN→EN (`0.9457` vs `0.9647`) and RU→EN (`0.9249` vs
  `0.9412`). All tested GGUF quantizations from Q4_K_XL to BF16 stay within
  ~0.005 nDCG@10 of HF BF16.
- **Slovak-penalty diagnostic (2026-11-19):** 30 runs across `uk→en`, `cs→en`,
  `sk_nodiac→en`, `ru→ru`, `sk→sk`
  ([report](../2026-11-19-belebele-sk-diag/summary.md)) showed that
  EmbeddingGemma-300M and Qwen3-Embedding also drop on monolingual `sk→sk`
  versus `ru→ru` (`−0.094` and `−0.051`), supporting lower Slovak training
  coverage rather than cross-lingual alignment alone. Removing Slovak
  diacritics (`sk_nodiac→en`) costs every model `0.041–0.112` nDCG@10 (BGE-M3
  remains highest at `0.887`; others drop to `0.733–0.764`).

[2026-11-12 Belebele report](../2026-11-12-belebele-dense/summary.md) and
[2026-11-19 Slovak diagnostic](../2026-11-19-belebele-sk-diag/summary.md).
