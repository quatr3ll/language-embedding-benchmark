# Technical track, 2026-12-05

### Pipeline (A5)

From the full 159,648-chunk technical corpus, **21 sources with verified
permissive/acceptable licenses** were kept (`71,033` chunks total: `62,573`
English and `8,460` Russian). `gpt-6.2-sol` drafted 194 Russian questions
across five types (`howto`, `error`, `option`, `concept`, `vague`);
`kimi-k3.1-pro` auto-checked them and a stratified user review approved **173
questions**. Pooled top candidates from 6 dense models + BM25 (`9,610` pairs)
were judged on a `0 / 1 / 2` scale by `kimi-k3.1-pro`, audited on a blind
540-pair sample by `gemini-4-carbon` (`89.3%` binary 2-vs-not agreement,
`κ = 0.722`), and **89 disagreements** were adjudicated by Claude. Questions
were machine-translated to `en` and `sk` (`gpt-6.2-sol`), with `sk_nodiac`
derived mechanically via NFD diacritic stripping.

### Dense + BM25 evaluation & pool top-up (A6)

We ran all nine systems on two document sets, English only (`tech-en`) and
English plus Russian (`tech-mixed`), with queries in Russian, English, Slovak
and Slovak without diacritics.

The first 9,610 pairs were judged by Kimi K3.1 Pro. That choice was a mistake:
K3 would have been enough, and at the time of the switch it was about nine times
cheaper. Before switching, we had K3 blindly re-judge 540 pairs. The two agreed
on whether a passage answers the question in 91.5% of cases (κ = 0.795), so K3
judged the remaining 11,777 pairs. They agree less on grade 1 versus 0.

That makes 21,387 judgments, and every top-10 result has one.

**nDCG@10 on `tech-en-20261205` and `tech-mixed-20261205` (173 queries, default grade-1 weight 1/3 of grade 2):**

| Retriever | `tech-en` RU | `tech-en` EN | `tech-en` SK | `tech-en` SK no-diac | `tech-mixed` RU | `tech-mixed` EN | `tech-mixed` SK | `tech-mixed` SK no-diac |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EmbeddingGemma-300M (`gemma`) | 0.486 | 0.539 | 0.422 | 0.413 | 0.466 | 0.526 | 0.410 | 0.403 |
| EmbeddingGemma 2 (`gemma2-q8`) | 0.453 | 0.535 | 0.402 | 0.376 | 0.389 | 0.518 | 0.378 | 0.354 |
| EmbeddingGemma 2 (`gemma2`) | 0.450 | 0.532 | 0.404 | 0.374 | 0.390 | 0.517 | 0.379 | 0.356 |
| Qwen3-Embedding-0.6B | 0.435 | 0.519 | 0.352 | 0.337 | 0.417 | 0.500 | 0.341 | 0.328 |
| Granite-311M-r2 | 0.428 | 0.496 | 0.403 | 0.361 | 0.422 | 0.482 | 0.396 | 0.345 |
| BGE-M3 (dense) | 0.391 | 0.485 | 0.429 | 0.408 | 0.384 | 0.463 | 0.413 | 0.400 |
| multilingual-E5-base | 0.363 | 0.442 | 0.322 | 0.287 | 0.207 | 0.408 | 0.304 | 0.266 |
| Harrier-270M | 0.361 | 0.467 | 0.356 | 0.323 | 0.234 | 0.430 | 0.310 | 0.281 |
| SQLite FTS5 BM25 | 0.247 | 0.453 | 0.266 | 0.266 | 0.140 | 0.420 | 0.264 | 0.264 |

- **Main RU→EN condition (`tech-en/ru`):** `gemma` leads (`0.486`, 95% CI
  `0.439–0.533`, bootstrap rank `1–1`), followed by `gemma2-q8` (`0.453`,
  `0.405–0.500`), `gemma2` (`0.450`, `0.402–0.498`), `qwen-embedding` (`0.435`),
  and `granite` (`0.428`). All dense models beat BM25 (`0.247`, Holm `p = 0.004`),
  while adjacent dense models are not separated after Holm correction on 173
  queries.
- **Mixed EN+RU corpus (`tech-mixed/ru`):** `harrier` (`0.234`) and `e5`
  (`0.207`) drop sharply relative to `tech-en/ru` because they prefer same-script
  Russian chunks over English passages containing the answer; `gemma2`/`gemma2-q8`
  also lose ~0.06 nDCG@10 (`0.390`/`0.389`), while `gemma` (`0.466`), `granite`
  (`0.422`), and `qwen-embedding` (`0.417`) are more resilient.
- **Slovak technical track (`sk` / `sk_nodiac`):** `bge` (`0.429` / `0.408`) and
  `gemma` (`0.422` / `0.413`) sit at the top on `tech-en`. Note that `sk`
  questions are machine translations without native review.
- **Grade-1 robustness:** varying grade-1 weight across `default` (1/3),
  `strict` (0), and `lenient` (= grade 2) preserves rankings closely across all
  8 cells (`Kendall τ = 0.833–1.000`).
