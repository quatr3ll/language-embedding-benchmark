# Language Embedding Benchmark

**English** · [Русский](README.ru.md)

**Which embeddings find English documentation when you ask in Russian or Slovak?**

On 162 rewritten Russian questions, **EmbeddingGemma-300M** had the highest nDCG@10 (0.430). For Slovak, **BGE-M3** and **EmbeddingGemma-300M** were close on technical docs (0.429 vs 0.422), but far apart on Belebele (0.9276 vs 0.8115).

[Benchmark your own model](#benchmark-your-own-model) · [Browse the data](https://huggingface.co/datasets/quatrell/language-embedding-benchmark) · [Contribute a result](#contribute-a-result)

## What happens when the question gives away the answer?

In a [manual review](annotation/naturalness/review-20261206.md), I noticed that some generated questions already named the setting or shortcut the user was trying to find. I had an LLM simplify the wording and remove clues. Of 173 questions, 162 passed the answerability check after rewriting.

[![All nine systems scored lower on the same 162 Russian questions after rewriting. EmbeddingGemma-300M went from 0.489 to 0.430 and BM25 from 0.250 to 0.157.](results/2026-12-06-naturalness/naturalness-ru-en.svg)](results/2026-12-06-naturalness/summary.md)

Both versions use the same relevance judgments. For EmbeddingGemma-300M the paired change was **−0.059** (95% bootstrap CI −0.097 to −0.023). The rewrite changed phrasing as well as clues, so this measures their combined effect. [All paired scores and intervals](results/2026-12-06-naturalness/summary.md)

## What happens when you add Russian docs?

The **original 173 questions** cover Linux and software. The English index contains 62,573 chunks from sources including ArchWiki, Docker and Python. The mixed index adds 8,460 Russian chunks. For the same Russian queries, multilingual-E5-base went from **0.363 to 0.207** and Harrier-270M from **0.361 to 0.234**. Granite-311M-r2 barely moved (0.428 to 0.422).

| System | RU → EN | RU → EN + RU | SK → EN | EN → EN |
| --- | ---: | ---: | ---: | ---: |
| EmbeddingGemma-300M | **0.486** | **0.466** | 0.422 | **0.539** |
| EmbeddingGemma 2 (Q8_0) | 0.453 | 0.389 | 0.402 | 0.535 |
| EmbeddingGemma 2 (BF16) | 0.450 | 0.390 | 0.404 | 0.532 |
| Qwen3-Embedding-0.6B | 0.435 | 0.417 | 0.352 | 0.519 |
| Granite-311M-r2 | 0.428 | 0.422 | 0.403 | 0.496 |
| BGE-M3 (dense) | 0.391 | 0.384 | **0.429** | 0.485 |
| multilingual-E5-base | 0.363 | 0.207 | 0.322 | 0.442 |
| Harrier-270M | 0.361 | 0.234 | 0.356 | 0.467 |
| SQLite FTS5 BM25 | 0.247 | 0.140 | 0.266 | 0.453 |

**nDCG@10** rewards ranking relevant chunks near the top of the first ten results. Higher is better. Bold marks the highest observed mean. Small gaps often don't survive paired tests. The graph uses a matched subset, so its original scores differ from this table.

[Technical results](results/2026-12-05-tech/summary.md) · [Belebele and RuBQ](results/2026-12-04-public-tracks/summary.md) · [Slovak diacritics and Czech comparisons](results/2026-11-19-belebele-sk-diag/summary.md)

The rewritten RU → EN scores for all nine systems are in the [paired study](results/2026-12-06-naturalness/summary.md), including EmbeddingGemma 2 BF16 (0.384) and Q8_0 (0.381).

## Benchmark your own model

Use Python 3.10+ on a Unix-like system. The first run needs internet access for the datasets and any uncached model. No judge API key is needed.

```sh
git clone https://github.com/quatr3ll/language-embedding-benchmark.git
cd language-embedding-benchmark
python3 -m venv venv
venv/bin/python -m pip install numpy torch sentence-transformers
venv/bin/python bench.py --model BAAI/bge-m3 --preset bge --name bge-m3-local
```

This runs the original and rewritten technical tracks on both indexes, plus Belebele. Open **`data/bench/runs/bge-m3-local/report.md`** for scores, comparisons and differences from English queries. Use a fresh `--name` on each run.

- **Your encoder.** Replace `BAAI/bge-m3` with a Hugging Face ID or local SentenceTransformer directory. Match the preset to the model (`bge`, `e5`, `gemma`, `gemma2`, `granite`, `harrier`, `qwen-embedding`). Otherwise use `--preset none` and supply any required `--query-prefix` and `--doc-prefix`, including trailing spaces. See [exact prefixes](eval/eval_model.py).
- **Resources.** CPU works with `--device cpu`. Lower `--batch` if memory is tight. The author's RTX 3060 run took about 12 minutes for an EmbeddingGemma-300M-sized model, about 23 minutes with `--full` to add RuBQ (Russian Wikipedia). Other setups will vary.
- **GGUF.** Use `--gguf /path/to/model.gguf --llama-server /path/to/llama-server` in place of `--model`, with the matching preset. This requires a local llama.cpp server binary and NumPy.
- **Options.** For encoder options run `venv/bin/python eval/eval_model.py --help`. The wrapper chooses the datasets, splits and output directory.

### Prepare once and run offline

The first command downloads the datasets. The second checks the local files and available checksums. Both use only the Python standard library. The last command requires the model to be cached or supplied as a local directory.

```sh
python3 bench.py --prepare-only
python3 bench.py --prepare-only --offline
venv/bin/python bench.py --offline --model BAAI/bge-m3 --preset bge --name bge-m3-offline
```

Add `--full` to all three commands for RuBQ. Use the same `--data PATH` throughout if you move the cache. With `--offline`, missing data stops the run before model loading. If a cache is damaged, prepare a fresh directory to keep earlier runs intact.

<details>
<summary>Try the scorer offline or run a smaller example</summary>

From the repo root, check scoring on local test fixtures with just Python. This does not evaluate an encoder.

```sh
python3 -I -B eval/test_score_qrels.py
```

For a small **real retrieval run** without model weights, use Python with SQLite FTS5. On a fresh checkout this downloads Belebele, then searches 488 English passages for 900 Slovak questions.

```sh
python3 -I -B dataset/import_belebele.py --raw data/bench/belebele-raw --out data/bench/belebele
python3 -I -B eval/bm25_qrels.py --dataset data/bench/belebele/eng_Latn-slk_Latn --split test --index data/bench/belebele.sqlite --out data/bench/bm25-sk
```

Skip the import if `bench.py` already prepared Belebele. The output directory must be new. Compare `data/bench/bm25-sk/summary.json` with the [published BM25 baseline](results/2026-12-04-public-tracks/summary.md) (0.2291 nDCG@10).

To try an encoder on just this language pair, install the model dependencies above and reuse the same folder. This downloads the model if needed and writes `data/bench/bge-sk/report.md`. Use the full wrapper above for a submission JSON.

```sh
venv/bin/python eval/eval_model.py --model BAAI/bge-m3 --preset bge --dataset data/bench/belebele/eng_Latn-slk_Latn --out data/bench/bge-sk
```

</details>

## Contribute a result

1. Run `bench.py` with the default 512-token limit. Check the model ID, prefixes and **Judged@10** in your report.
2. Open a [pull request](https://github.com/quatr3ll/language-embedding-benchmark/pulls) with just **`results/models/<name>.json`**. Include your command, model revision or GGUF quantization, device and precision in the description. Omit private paths, credentials and weights.
3. **Provisional results are welcome.** On a technical split with less than 95% of returned top-ten chunks graded, the report shows a score but withholds the rank. Unjudged chunks earn zero credit. The JSON lists them in `unjudged_top10` for follow-up grading. Keep the published table unchanged in your PR.

**Speak Slovak?** Pick a question from the [dataset](https://huggingface.co/datasets/quatrell/language-embedding-benchmark) (`questions` → `original`, filter `split=sk`). [Open an issue](https://github.com/quatr3ll/language-embedding-benchmark/issues/new) with its `original_id`, a more natural phrasing and what changed. Suggestions for other languages are welcome.

## How to interpret the scores

- This measures retrieval, not generated answers. Dense search uses normalized vectors and exact dot products. BM25 uses SQLite FTS5 without translation. [Scoring protocol](eval/QRELS.md)
- LLMs drafted and graded the technical questions with human spot checks. English and Slovak are machine translations. Slovak still needs native review. The rewrites are synthetic, not user logs.
- The original pool has 21,387 judgments. Grade 2 answers the question, grade 1 is on topic and earns a third as much nDCG credit, and grade 0 earns none. The paired study added 4,859 judgments. Coverage of published top tens does not imply full corpus coverage.
- Belebele and RuBQ are separate checks with different corpora and labels. These are independent runs outside the official MTEB leaderboard.

<details>
<summary>How the technical questions were graded</summary>

GPT-6.2 Sol drafted 194 questions. After review by Kimi K3.1 Pro and human spot checks, 173 remained. DeepSeek V4.1 Flash rewrote them and Kimi K3 checked that 162 still had an answer. The corpus covers 21 sources, including Ubuntu and GNOME documentation.

Kimi K3.1 Pro graded the first 9,610 pairs. Before switching to Kimi K3, I had it independently grade 540 of those pairs. The judges agreed on whether a passage answered the question in 91.5% of cases (κ = 0.795). Kimi K3 graded the remaining 11,777 pairs.

</details>

## Repository guide

- `bench.py` runs the benchmark. See [dense retrieval](eval/DENSE.md) and [configuration](eval/CONFIG.md) in `eval/`.
- `dataset/` contains [RuBQ](dataset/RETRIEVAL.md) and [Belebele](dataset/BELEBELE.md) importers and [question generation](dataset/README.md). See `annotation/` for grading, `corpus/` and `embed/` for preprocessing and encoding, and `results/` for reports.

Run the offline tests with NumPy installed. No GPU is required.

```sh
for t in dataset/test_*.py eval/test_*.py; do venv/bin/python -I -B "$t" || break; done
```

[Code (MIT)](LICENSE) · [Original questions, translations, judgments and reports (CC BY 4.0)](LICENSE-DATA) · [Documentation licenses by source](dataset/hf/SOURCES.md). RuBQ and Belebele retain their upstream terms.
