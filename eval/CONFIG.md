# Environment variables

| Variable | Where used | Purpose / default |
| --- | --- | --- |
| `DATA_ROOT` / `RETRIEVAL_DATA` | `eval/tech_dense.py`, `eval/a6_rescore.py`, `eval/run-tech-gpu.sh`, `eval/a6_grade1_bootstrap.py`, `eval/nat_compare.py`, `eval/belebele_diag_summary.py`, `eval/run-gemma2-gpu.sh`, `annotation/*.py`, `annotation/naturalness/*.py` | Root directory for canonical benchmark datasets and intermediate subsets (defaults to `data/retrieval-bench-data`) |
| `RAG_CORPUS_DIR` | `corpus/build_docs.py`, `corpus/chunk.py`, `embed/embed.py`, `embed/run-full.sh`, `eval/eval.py`, `annotation/a5_select.py` | Root of `raw/`, `docs/`, `chunks/`, `vectors/` (defaults to `data/rag-corpus`) |
| `TECH_TAG`, `TECH_ROOT`, `TECH_LANGS`, `TECH_KEYS` | `eval/tech_dense.py`, `eval/run-tech-gpu.sh` | Selects `tech-{en,mixed}-<TECH_TAG>` (default `20261202`), output dir under `DATA` (`a6-tech-20261204`), comma-separated splits (`ru,en,sk,sk_nodiac`), and model list |
| `NAT_QIDS` | `eval/nat_compare.py` | Optional path to JSON list of query IDs to restrict naturalness comparison |
| `EMBED_PYTHON` | `eval/run-rubq-gpu.sh`, `eval/run-belebele-gpu.sh`, `eval/run-gemma2-gpu.sh`, `eval/run-tech-gpu.sh` | Path to the GPU Python interpreter (defaults to `python3`) |
| `HF_HUB_CACHE`, `EMBED_DOWNLOADS`, `GEMMA2_DIR`, `LLAMA_SERVER` | `eval/tech_dense.py`, `eval/eval_model.py`, `eval/run-*.sh`, `annotation/a5_pool.py` | Local model caches, pinned downloads, EmbeddingGemma 2 weights, and `llama-server` binary |
| `APILSIN_KEY` | `annotation/*.py`, `annotation/naturalness/rewrite_*.py` | API key for LLM drafting/judging/translation (falls back to `~/.config/apilsin/key.txt` when unset) |
| `STOP_UNITS` | `eval/run-rubq-gpu.sh` | systemd user units to stop before the run; they are not restarted |
