# Naturalness comparison (`nat-20261206`, all 162 queries)

User review of 30 `ru` questions ([notes](../../annotation/naturalness/review-20261206.md))
identified answer leakage (technical terms and options from the target chunk)
and overly formal phrasing. All 173 `ru` questions were rewritten with
`deepseek-v4.1-flash` to reflect how a real user asks without knowing the
answer, then checked by `kimi-k3`: **162** kept grade-2 answerability (`11`
excluded). Full retrieval was rerun on `orig162` vs `natural162`, and all
`4,859/4,859` top-10 candidate pairs were judged by `kimi-k3` and merged into
`tech-{en,mixed}-20261206-{orig162,natural162}` (`Judged@10 = 1.000` for all 9
systems).

**nDCG@10 on all 162 queries (grade-1 weight 1/3; 95% bootstrap CI over 10k resamples, ordered by `tech-en/ru` natural):**

| Retriever | `tech-en/ru` orig | `tech-en/ru` natural (rank, 95% CI) | `tech-en/ru` Δ (95% CI) | `tech-mixed/ru` orig | `tech-mixed/ru` natural (rank, 95% CI) | `tech-mixed/ru` Δ (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma` | 0.489 | 0.430 (1, 1–1) | −0.059 (−0.097…−0.023) | 0.466 | 0.412 (1, 1–1) | −0.054 (−0.093…−0.016) |
| `gemma2` | 0.453 | 0.384 (2, 2–3) | −0.068 (−0.108…−0.029) | 0.389 | 0.327 (4, 2–5) | −0.062 (−0.099…−0.026) |
| `gemma2-q8` | 0.457 | 0.381 (3, 2–4) | −0.076 (−0.116…−0.036) | 0.390 | 0.323 (6, 3–6) | −0.067 (−0.104…−0.030) |
| `bge` | 0.395 | 0.341 (4, 4–7) | −0.054 (−0.091…−0.019) | 0.385 | 0.328 (3, 2–6) | −0.057 (−0.093…−0.022) |
| `qwen-embedding` | 0.435 | 0.337 (5, 4–7) | −0.097 (−0.136…−0.059) | 0.417 | 0.347 (2, 2–5) | −0.070 (−0.108…−0.033) |
| `granite` | 0.429 | 0.332 (6, 4–7) | −0.097 (−0.135…−0.061) | 0.420 | 0.323 (5, 2–6) | −0.097 (−0.135…−0.061) |
| `harrier` | 0.362 | 0.311 (7, 5–8) | −0.051 (−0.088…−0.014) | 0.236 | 0.188 (7, 7–8) | −0.048 (−0.082…−0.013) |
| `e5` | 0.367 | 0.287 (8, 7–8) | −0.080 (−0.116…−0.044) | 0.211 | 0.168 (8, 7–8) | −0.044 (−0.076…−0.013) |
| `bm25` | 0.250 | 0.157 (9, 9–9) | −0.093 (−0.126…−0.061) | 0.138 | 0.115 (9, 9–9) | −0.022 (−0.050…+0.005) |

Removing answer leakage lowers absolute nDCG@10 by `0.05–0.10` on `tech-en/ru`
and `0.04–0.10` for dense models on `tech-mixed/ru` (BM25 `−0.022`, CI crosses
0). System ordering stays strongly correlated (`Kendall τ = 0.778` on
`tech-en/ru`, `0.667` on `tech-mixed/ru`), with `17/36` and `24/36`
Holm-significant pairs (`p < 0.05`) on natural queries: `gemma` remains #1 on
both tracks (rank CI `1–1`, Holm-significantly above every other system on
`tech-mixed/ru`), `bge` loses less than `qwen-embedding` and `granite` and moves
up into the middle tier, and `harrier`/`e5`/`bm25` remain at the bottom.
