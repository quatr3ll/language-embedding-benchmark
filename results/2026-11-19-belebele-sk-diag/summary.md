# Belebele — diagnostic: where does the Slovak penalty come from?

Diagnostic, not part of the v1 track. Run on 2026-11-19, desktop RTX 3060, `ai-runner` job
`20261119-105952-belebele-extra-sk-diag`: six models × five new pairs = 30 runs, 0 failed, 17 min
(11:00–11:17). Same protocol as [2026-11-12](../2026-11-12-belebele-dense/summary.md): pinned snapshots,
512 tokens, exact search, top 100, `eval/run-belebele-gpu.sh` unchanged (pairs and paths via env).

Data: `dataset/import_belebele_extra.py`, same `mteb/belebele` revision `979a2112…`, Czech and Ukrainian
files verified by Git blob hash from the HF API. Corpus and query IDs identical to the main import, so all
eight conditions are paired question by question. New pairs:

- `eng_Latn-ces_Latn`, `eng_Latn-ukr_Cyrl` — Czech / Ukrainian questions → English passages.
- `eng_Latn-slk_Latn_nodiac` — Slovak questions with diacritics removed (NFD, combining marks dropped;
  895 of 900 questions changed) → English passages. Our construction, not in MTEB.
- `slk_Latn-slk_Latn`, `rus_Cyrl-rus_Cyrl` — monolingual: questions and passages in the same language
  (FLORES translations of the same 488 passages). Our construction.

## nDCG@10 (en→en, ru→en, sk→en from the 2026-11-12 runs)

| Model | en→en | ru→en | uk→en | sk→en | sk no-diacr.→en | cs→en | ru→ru | sk→sk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BGE-M3 | 0.955 | 0.929 | 0.918 | 0.928 | 0.887 | 0.930 | 0.947 | 0.944 |
| EmbeddingGemma | 0.965 | 0.941 | 0.884 | 0.812 | 0.733 | 0.843 | 0.951 | 0.857 |
| mE5-base | 0.958 | 0.873 | 0.834 | 0.863 | 0.751 | 0.868 | 0.939 | 0.928 |
| Harrier-270M | 0.960 | 0.902 | 0.861 | 0.865 | 0.764 | 0.878 | 0.921 | 0.883 |
| Granite-311M-r2 | 0.931 | 0.845 | 0.801 | 0.845 | 0.763 | 0.871 | 0.909 | 0.893 |
| Qwen3-Emb-0.6B | 0.959 | 0.918 | 0.860 | 0.816 | 0.740 | 0.855 | 0.930 | 0.879 |

Recall@10: `python3 -I eval/belebele_diag_summary.py Recall@10`. Intervals per model (8 conditions,
28 pairs, Holm within model): `language-<model>/tables.md`; 10,000 resamples / permutations, seed 42.

## Key differences (Δ nDCG@10, 95% CI; `**` = Holm p < 0.05)

| Model | sk→en − no-diacr. | ru→ru − sk→sk | cs→en − sk→en | ru→en − uk→en | sk→sk − sk→en |
| --- | --- | --- | --- | --- | --- |
| BGE-M3 | +0.041 ** | +0.003 (−0.006…+0.011) | +0.002 (n.s.) | +0.012 (n.s. after Holm) | +0.016 ** |
| EmbeddingGemma | +0.078 ** | **+0.094** ** | +0.031 ** | +0.057 ** | +0.046 ** |
| mE5-base | +0.112 ** | +0.011 (n.s.) | +0.006 (n.s.) | +0.039 ** | +0.065 ** |
| Harrier-270M | +0.101 ** | +0.038 ** | +0.014 (n.s. after Holm) | +0.041 ** | +0.018 (n.s. after Holm) |
| Granite-311M-r2 | +0.082 ** | +0.016 ** | +0.026 ** | +0.043 ** | +0.048 ** |
| Qwen3-Emb-0.6B | +0.076 ** | **+0.051** ** | +0.039 ** | +0.058 ** | +0.063 ** |

## What this supports

- **EmbeddingGemma and Qwen3-Embedding are weak on Slovak itself, not only on Slovak→English.** Even with
  Slovak passages, Slovak questions score 0.094 (Gemma) and 0.051 (Qwen3) below Russian→Russian. For BGE-M3
  and E5 the monolingual Slovak and Russian scores are indistinguishable. So the 2026-11-12 guess "less
  Slovak training data" is consistent with this; a cross-lingual-alignment-only explanation is not.
- **Czech beats Slovak** for Gemma, Qwen3 and Granite (+0.03–0.04), not for BGE-M3 / E5 / (Harrier after Holm).
  The weak models handle the bigger neighbour language better.
- **Removing diacritics costs every model a lot**: −0.04 (BGE-M3) to −0.11 (E5). Slovak users often type
  without diacritics, so this is the more realistic Slovak query condition. BGE-M3 stays highest (0.887);
  the others drop to 0.73–0.76.
- **Ukrainian→English is below Russian→English** for five models (Gemma, Qwen3 −0.06); BGE-M3 −0.012,
  not significant after Holm. EmbeddingGemma's Russian lead does not carry over to Ukrainian.
- Monolingual Russian beats Russian→English for all six (significant for five after Holm).

## Measured vs. not

- **Measured:** all scores and intervals above; one run each.
- **Not measured / caveats:** monolingual pairs change the corpus too (Slovak/Russian FLORES translations),
  so "sk→sk − sk→en" mixes query and passage effects. Diacritics removal is mechanical: real users mix
  forms and make typos. Questions are resampled as independent although 412 passages carry two questions
  (the 2026-11-12 cluster check widened intervals by ≤ 0.003; not repeated here). General-domain text,
  not technical documentation.
