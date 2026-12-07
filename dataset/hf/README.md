---
pretty_name: Language Embedding Benchmark
language:
- en
- ru
- sk
license: other
license_name: mixed-per-source
license_link: https://huggingface.co/datasets/quatrell/language-embedding-benchmark/blob/main/SOURCES.md
task_categories:
- text-retrieval
tags:
- embeddings
- cross-lingual
- retrieval
- linux
- technical-documentation
size_categories:
- 10K<n<100K
configs:
- config_name: questions
  default: true
  data_files:
  - split: original
    path: tech-en/queries.jsonl
  - split: natural
    path: tech-en-natural162/queries.jsonl
- config_name: grades
  data_files:
  - split: original
    path: tech-en/qrels.jsonl
  - split: natural
    path: tech-en-natural162/qrels.jsonl
- config_name: grades-mixed
  data_files:
  - split: original
    path: tech-mixed/qrels.jsonl
  - split: natural
    path: tech-mixed-natural162/qrels.jsonl
- config_name: corpus
  data_files:
  - split: train
    path: corpus/*.jsonl.gz
---

# Language Embedding Benchmark

**You ask in Russian, but the docs are in English. Which embedding model finds the answer?**

This is the data behind [language-embedding-benchmark](https://github.com/quatr3ll/language-embedding-benchmark):
questions about Linux and software, the documentation to search, and grades showing which
chunks answer what. Results for the models I tested are in the GitHub README.

## Run it

```sh
git clone https://github.com/quatr3ll/language-embedding-benchmark.git
cd language-embedding-benchmark
python3 -m venv .venv
.venv/bin/pip install torch sentence-transformers

.venv/bin/python bench.py --model BAAI/bge-m3 --preset bge
```

The script downloads this dataset by itself.

## What's inside

- **Questions:** 173, each in Russian, English and Slovak, plus Slovak without
  diacritics. 162 of them also have a more natural Russian version.
- **Docs:** 71,033 chunks from 21 sources, 62,573 in English and 8,460 in Russian.
- **Grades:** 0 is off topic, 1 is on topic but no answer, 2 is the answer.

| Folder | What it is |
| --- | --- |
| `corpus/` | the docs, one file per source |
| `tech-en/` | questions and grades, English docs only |
| `tech-mixed/` | the same, English and Russian docs together |
| `tech-en-natural162/`, `tech-mixed-natural162/` | the same two, with natural Russian questions |

Each chunk in `corpus/` has an `original_id`. In the grades it follows a prefix:
`ru-tech-en:doc:` or `ru-tech-mixed:doc:`. `bench.py` takes care of this.

## Before you trust it

- Most questions and grades come from LLMs. I only checked samples. GPT-6.2 Sol wrote
  the questions, DeepSeek V4.1 Flash rewrote them, and Kimi K3.1 Pro and K3 graded the chunks.
- The English and Slovak questions are machine-translated. No native speaker has checked
  the Slovak.
- Only chunks that the tested models found were graded. Anything else counts as a miss.
- It's meant for testing. If you train on it, its scores stop meaning anything.

## License

My questions, translations and grades are CC BY 4.0, see [LICENSE-DATA](LICENSE-DATA).
The documentation belongs to its authors, and **each source has its own license, some of
them copyleft**. They are all listed in [SOURCES.md](SOURCES.md).

## Help out

Speak Slovak or a language that isn't here yet? I'd love help with the translation. And if
you've tested a model, send the result to GitHub.
