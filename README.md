# language-embedding-benchmark

**English** | [Русский](README.ru.md)

**You ask in Russian, but the docs are in English. Which embedding model finds the answer?**

Most benchmarks don't really tell you: their questions and texts are usually in
the same language. So I built my own: 173 questions about Linux and software in
Russian, English and Slovak, searched against 62 thousand chunks of real
documentation. All the models are small enough to run at home. I used an RTX 3060.

## What I found

- **For Russian, use EmbeddingGemma-300M.** It stays first even when the questions
  are rewritten the way a real person would ask them.
- **For Slovak, go with BGE-M3.** On Belebele it scores 0.93 against 0.81 for
  EmbeddingGemma-300M. On technical docs they are almost even.
- **If your docs include Russian texts too, skip E5 and Harrier.** They pull up
  Russian chunks even when the answer is in the English ones.
- **Questions without hints are harder.** In the first version, words from the
  answers leaked into the questions. I removed them, and every model scored lower.

| Model | Russian, natural questions | Russian | English | Slovak | Russian, mixed docs |
| --- | ---: | ---: | ---: | ---: | ---: |
| EmbeddingGemma-300M | **0.430** | **0.486** | **0.539** | 0.422 | **0.466** |
| EmbeddingGemma 2 | 0.384 | 0.450 | 0.532 | 0.404 | 0.390 |
| BGE-M3 | 0.341 | 0.391 | 0.485 | **0.429** | 0.384 |
| Qwen3-Embedding-0.6B | 0.337 | 0.435 | 0.519 | 0.352 | 0.417 |
| Granite-311M-r2 | 0.332 | 0.428 | 0.496 | 0.403 | 0.422 |
| Harrier-270M | 0.311 | 0.361 | 0.467 | 0.356 | 0.234 |
| multilingual-E5-base | 0.287 | 0.363 | 0.442 | 0.322 | 0.207 |
| BM25 (keyword search) | 0.157 | 0.247 | 0.453 | 0.266 | 0.140 |

This is nDCG@10: how high the right chunks land in the top ten. 1 is perfect, 0
means nothing was found. "Natural questions" are 162 rewritten ones; the other
columns use the original 173. "Mixed docs" adds Russian texts to the English ones.

Neighbouring rows are often within the margin of error. Intervals and all other
numbers: [technical docs](results/2026-12-05-tech/summary.md),
[natural questions](results/2026-12-06-naturalness/summary.md),
[RuBQ and Belebele](results/2026-12-04-public-tracks/summary.md).

## Try your own model

One command downloads the data and runs the benchmark: technical docs and Belebele.

```sh
git clone https://github.com/quatr3ll/language-embedding-benchmark.git
cd language-embedding-benchmark
python3 -m venv .venv
.venv/bin/pip install torch sentence-transformers

.venv/bin/python bench.py --model BAAI/bge-m3 --preset bge
```

At the end it tells you where to find the report: the scores, a comparison with my
models, and how much you lose by not asking in English. On an RTX 3060, a model the
size of EmbeddingGemma-300M takes about 12 minutes. It works without a GPU too, but slowly.

- **RuBQ too:** add `--full`. That's Russian questions over Russian Wikipedia, about
  23 minutes in total.
- **Another model:** pass a Hugging Face name or a local folder to `--model`.
- **Prefixes:** many models expect one before the text. Use `--preset` for the
  known models, or set `--query-prefix` and `--doc-prefix` yourself.
- **GGUF:** replace `--model` with `--gguf model.gguf --llama-server /path/to/llama-server`.

A new model may find chunks I haven't graded yet. Until they are graded they count
as misses, so its real score on the technical docs may be higher. If there are many,
the report says "provisional" instead of showing a rank.

## How it was made

**Docs.** 21 sources with suitable licenses: ArchWiki, Ubuntu and GNOME help,
Docker, Python and others. That's 62,573 English chunks and 8,460 Russian ones.

**Questions.** GPT-6.2 Sol wrote the drafts, Kimi K3.1 Pro checked them, and I
looked through some. Of 194, 173 stayed. Then I noticed that real people don't ask
like that: the questions were too clever and hinted at the answer. DeepSeek V4.1
Flash rewrote them, and 162 passed the check.

**Grades.** A judge model reads a question and a chunk and gives it 0, 1 or 2,
where 2 means "the answer is here". Kimi K3.1 Pro graded the first 9,610 pairs.
I picked it by mistake: K3 would have been enough, and was about nine times cheaper
when I switched. Before that, I had K3 blindly regrade 540 pairs. On "is the answer
here or not", the two judges agreed 91.5% of the time (κ = 0.795), so K3 did the
remaining 11,777. That's 21,387 grades in total, covering everything in every
model's top ten.

**Public datasets.** For comparison there are also RuBQ (Russian questions,
Russian Wikipedia) and Belebele (the same questions in several languages, English
texts).

## What to take with a grain of salt

- Most questions and grades come from LLMs. I only checked samples.
- The Slovak questions are machine-translated, and no native speaker has reviewed them.
- There are only 173 questions. Small gaps between models may be chance.
- Only top-ten results were graded. A good chunk that no model found went unnoticed.
- These are not official MTEB results.

## What's where

| Folder | Contents |
| --- | --- |
| `bench.py` | the benchmark in one command |
| `eval/` | running models and scoring, [more on the runs](eval/DENSE.md), [settings](eval/CONFIG.md) |
| `dataset/` | importing [RuBQ](dataset/RETRIEVAL.md) and [Belebele](dataset/BELEBELE.md), [preparing custom questions](dataset/README.md) |
| `annotation/` | how the questions were written and graded |
| `corpus/`, `embed/` | splitting the docs and computing vectors |
| `results/` | detailed reports |

The tests need no GPU or network, only `numpy`:

```sh
for t in dataset/test_*.py eval/test_*.py; do .venv/bin/python -I -B "$t" || break; done
```

## Join in

**Tested a model? Send it over.** I'll take any embedding model into the benchmark:
open a pull request with the file that `bench.py` puts in `results/models/`. I'll
have the ungraded chunks judged and add the model to the table.

**Speak another language?** I'd love a native speaker's help translating the
questions and adding a new language. Slovak needs help too: it's still machine
translated. Open an issue or go straight to a pull request.

## License

Code is [MIT](LICENSE); my questions and grades are [CC BY 4.0](LICENSE-DATA). The
documentation, RuBQ and Belebele have their own licenses.
