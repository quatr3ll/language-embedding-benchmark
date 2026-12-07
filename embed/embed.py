#!/usr/bin/env python3
"""Эмбеддинг чанков на видеокарте.

Запуск: venv/bin/python embed.py <модель> [--chunks файл.jsonl] [--limit N] [--dtype fp16|fp32] [--batch 64] [--no-save]
Модели: granite, harrier, gemma.
Результат: ~/rag-corpus/vectors/<модель>-<dtype>/{vectors.npy (float16), ids.txt, meta.json}
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np, torch
from sentence_transformers import SentenceTransformer

MODELS = {   # имя на HF, префикс документа, имя промпта запроса (для справки)
    "granite": ("ibm-granite/granite-embedding-311m-multilingual-r2", "", None),
    "harrier": ("microsoft/harrier-oss-v1-270m", "", "web_search_query"),
    "gemma":   ("unsloth/embeddinggemma-300m", "title: none | text: ", "query"),   # открытое зеркало google/embeddinggemma-300m
}
_CORPUS = Path(os.environ.get("RAG_CORPUS_DIR", "data/rag-corpus"))
ap = argparse.ArgumentParser()
ap.add_argument("model", choices=MODELS)
ap.add_argument("--chunks", default=str(_CORPUS / "chunks/chunks-400.jsonl"))
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--dtype", default="fp16", choices=("fp16", "bf16", "fp32"))
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--no-save", action="store_true")
a = ap.parse_args()

name, dprefix, _ = MODELS[a.model]
rows = [json.loads(l) for l in open(a.chunks)]
if a.limit:
    rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]          # равномерная выборка по корпусу
texts = [dprefix + r["text"] for r in rows]
tokens = sum(r["tokens"] for r in rows)

t0 = time.time()
model = SentenceTransformer(name, device="cuda", model_kwargs={"torch_dtype": {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]})
model.max_seq_length = 512
load_s = time.time() - t0

model.encode(texts[:a.batch], batch_size=a.batch)                    # прогрев
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
vecs = model.encode(texts, batch_size=a.batch, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False).float().cpu().numpy()
dt = time.time() - t0
bad = int(np.isnan(vecs).any(axis=1).sum())

res = {"model": name, "dtype": a.dtype, "batch": a.batch, "chunks": len(rows), "dim": int(vecs.shape[1]),
       "seconds": round(dt, 1), "chunks_per_s": round(len(rows) / dt, 1), "tokens_per_s": round(tokens / dt),
       "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20), "load_s": round(load_s, 1), "nan_rows": bad,
       "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "chunks_file": a.chunks}
print(json.dumps(res, ensure_ascii=False))
if not a.no_save:
    out = _CORPUS / "vectors" / f"{a.model}-{a.dtype}"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "vectors.npy", vecs.astype(np.float16))
    (out / "ids.txt").write_text("\n".join(r["id"] for r in rows))
    (out / "meta.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
