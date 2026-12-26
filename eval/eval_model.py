#!/usr/bin/env python3
"""Evaluate any SentenceTransformer or GGUF embedding model on canonical benchmark tracks.

Single-command A7 runner for external models. Supports any canonical dataset
directory (RuBQ, Belebele, tech-en, tech-mixed, or custom) — including parent
directories such as Belebele that contain multiple canonical subdirectories.

Corpus embeddings are reused automatically across splits and across datasets
that share an identical corpus.jsonl.gz SHA-256 (e.g. Belebele language pairs).
Search is exact float32 cosine similarity (normalized dot product); scoring
delegates to eval/score_qrels.py so every metric matches published tables.
"""
import argparse
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import time


def _load_sibling(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scorer = _load_sibling('score_qrels')

PRESETS = {
    'none': {'query': '', 'document': '', 'padding_side': None},
    'granite': {'query': '', 'document': '', 'padding_side': None},
    'bge': {'query': '', 'document': '', 'padding_side': None},
    'e5': {'query': 'query: ', 'document': 'passage: ', 'padding_side': None},
    'gemma': {'query': 'task: search result | query: ', 'document': 'title: none | text: ', 'padding_side': None},
    'gemma2': {'query': 'task: search result | query: ', 'document': 'title: none | text: ', 'padding_side': None},
    'harrier': {
        'query': 'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ',
        'document': '',
        'padding_side': None,
    },
    'qwen-embedding': {
        'query': 'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:',
        'document': '',
        'padding_side': 'left',
    },
}

# Published reference nDCG@10 (512-token track) for quick comparison in report.md.
REFERENCE_NDCG10 = {
    'rubq/test': {
        'BGE-M3': 0.7132, 'EmbeddingGemma-300M': 0.6984, 'EmbeddingGemma 2 (BF16)': 0.6972,
        'EmbeddingGemma 2 (Q8)': 0.6967, 'multilingual-E5-base': 0.6962, 'Harrier-270M': 0.6911,
        'Granite-311M-r2': 0.6704, 'Qwen3-Embedding-0.6B': 0.6667, 'BM25': 0.3412,
    },
    'belebele/eng_Latn-eng_Latn': {
        'EmbeddingGemma-300M': 0.9647, 'Harrier-270M': 0.9596, 'Qwen3-Embedding-0.6B': 0.9593,
        'multilingual-E5-base': 0.9580, 'BGE-M3': 0.9555, 'EmbeddingGemma 2 (Q8)': 0.9470,
        'EmbeddingGemma 2 (BF16)': 0.9457, 'Granite-311M-r2': 0.9312, 'BM25': 0.8903,
    },
    'belebele/eng_Latn-rus_Cyrl': {
        'EmbeddingGemma-300M': 0.9412, 'BGE-M3': 0.9292, 'EmbeddingGemma 2 (Q8)': 0.9251,
        'EmbeddingGemma 2 (BF16)': 0.9249, 'Qwen3-Embedding-0.6B': 0.9177, 'Harrier-270M': 0.9025,
        'multilingual-E5-base': 0.8735, 'Granite-311M-r2': 0.8446, 'BM25': 0.0661,
    },
    'belebele/eng_Latn-slk_Latn': {
        'BGE-M3': 0.9276, 'EmbeddingGemma 2 (BF16)': 0.8737, 'EmbeddingGemma 2 (Q8)': 0.8722,
        'Harrier-270M': 0.8647, 'multilingual-E5-base': 0.8628, 'Granite-311M-r2': 0.8450,
        'Qwen3-Embedding-0.6B': 0.8162, 'EmbeddingGemma-300M': 0.8115, 'BM25': 0.2291,
    },
    'tech-en/ru': {
        'EmbeddingGemma-300M': 0.486, 'EmbeddingGemma 2 (Q8)': 0.453, 'EmbeddingGemma 2 (BF16)': 0.450,
        'Qwen3-Embedding-0.6B': 0.435, 'Granite-311M-r2': 0.428, 'BGE-M3': 0.391,
        'multilingual-E5-base': 0.363, 'Harrier-270M': 0.361, 'BM25': 0.247,
    },
    'tech-en/en': {
        'EmbeddingGemma-300M': 0.539, 'EmbeddingGemma 2 (Q8)': 0.535, 'EmbeddingGemma 2 (BF16)': 0.532,
        'Qwen3-Embedding-0.6B': 0.519, 'Granite-311M-r2': 0.496, 'BGE-M3': 0.485,
        'Harrier-270M': 0.467, 'BM25': 0.453, 'multilingual-E5-base': 0.442,
    },
    'tech-en/sk': {
        'BGE-M3': 0.429, 'EmbeddingGemma-300M': 0.422, 'EmbeddingGemma 2 (BF16)': 0.404,
        'Granite-311M-r2': 0.403, 'EmbeddingGemma 2 (Q8)': 0.402, 'Harrier-270M': 0.356,
        'Qwen3-Embedding-0.6B': 0.352, 'multilingual-E5-base': 0.322, 'BM25': 0.266,
    },
    'tech-en/sk_nodiac': {
        'EmbeddingGemma-300M': 0.413, 'BGE-M3': 0.408, 'EmbeddingGemma 2 (Q8)': 0.376,
        'EmbeddingGemma 2 (BF16)': 0.374, 'Granite-311M-r2': 0.361, 'Qwen3-Embedding-0.6B': 0.337,
        'Harrier-270M': 0.323, 'multilingual-E5-base': 0.287, 'BM25': 0.266,
    },
    'tech-mixed/ru': {
        'EmbeddingGemma-300M': 0.466, 'Granite-311M-r2': 0.422, 'Qwen3-Embedding-0.6B': 0.417,
        'EmbeddingGemma 2 (BF16)': 0.390, 'EmbeddingGemma 2 (Q8)': 0.389, 'BGE-M3': 0.384,
        'Harrier-270M': 0.234, 'multilingual-E5-base': 0.207, 'BM25': 0.140,
    },
    'tech-mixed/en': {
        'EmbeddingGemma-300M': 0.526, 'EmbeddingGemma 2 (Q8)': 0.518, 'EmbeddingGemma 2 (BF16)': 0.517,
        'Qwen3-Embedding-0.6B': 0.500, 'Granite-311M-r2': 0.482, 'BGE-M3': 0.463,
        'Harrier-270M': 0.430, 'BM25': 0.420, 'multilingual-E5-base': 0.408,
    },
    'tech-mixed/sk': {
        'BGE-M3': 0.413, 'EmbeddingGemma-300M': 0.410, 'Granite-311M-r2': 0.396,
        'EmbeddingGemma 2 (BF16)': 0.379, 'EmbeddingGemma 2 (Q8)': 0.378, 'Qwen3-Embedding-0.6B': 0.341,
        'Harrier-270M': 0.310, 'multilingual-E5-base': 0.304, 'BM25': 0.264,
    },
    'tech-mixed/sk_nodiac': {
        'EmbeddingGemma-300M': 0.403, 'BGE-M3': 0.400, 'EmbeddingGemma 2 (BF16)': 0.356,
        'EmbeddingGemma 2 (Q8)': 0.354, 'Granite-311M-r2': 0.345, 'Qwen3-Embedding-0.6B': 0.328,
        'Harrier-270M': 0.281, 'multilingual-E5-base': 0.266, 'BM25': 0.264,
    },
    'tech-en-natural/ru': {
        'EmbeddingGemma-300M': 0.430, 'EmbeddingGemma 2 (BF16)': 0.384, 'EmbeddingGemma 2 (Q8)': 0.381,
        'BGE-M3': 0.341, 'Qwen3-Embedding-0.6B': 0.337, 'Granite-311M-r2': 0.332,
        'Harrier-270M': 0.311, 'multilingual-E5-base': 0.287, 'BM25': 0.157,
    },
    'tech-mixed-natural/ru': {
        'EmbeddingGemma-300M': 0.412, 'Qwen3-Embedding-0.6B': 0.347, 'BGE-M3': 0.328,
        'EmbeddingGemma 2 (BF16)': 0.327, 'Granite-311M-r2': 0.323, 'EmbeddingGemma 2 (Q8)': 0.323,
        'Harrier-270M': 0.188, 'multilingual-E5-base': 0.168, 'BM25': 0.115,
    },
}


# Below this graded share of the top 10, technical scores get no rank.
MIN_JUDGED = 0.95


def sanitize_tag(name):
    cleaned = re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('_')
    return cleaned or 'custom_model'


def document_text(row):
    title = row.get('title', '')
    if not isinstance(title, str):
        raise ValueError('Expected string corpus title')
    return (title + '\n' if title else '') + row['text']


def normalize(vectors):
    import numpy as np
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError('Invalid embedding shape or nonfinite values')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError('Zero embedding')
    return values / norms


def ordered_top(scores, originals, query_original, k, exclude=True):
    import numpy as np
    values = np.asarray(scores)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite similarity')
    indices = np.arange(len(values))
    if exclude:
        indices = indices[np.asarray(originals) != query_original]
    return indices[np.argsort(-values[indices], kind='stable')[:k]]


CANONICAL_FILES = ('manifest.json', 'corpus.jsonl.gz', 'queries.jsonl', 'qrels.jsonl')


def _is_canonical_dataset(path):
    return all((path / name).is_file() for name in CANONICAL_FILES)


def discover_datasets(paths):
    """Expand parent directories (e.g. Belebele root with summary manifest.json) into canonical dataset directories."""
    found = []
    for raw in paths:
        path = Path(raw)
        if not path.is_dir():
            raise ValueError(f'Dataset path is not a directory: {path}')
        if _is_canonical_dataset(path):
            found.append(path)
            continue
        children = sorted(p for p in path.iterdir() if p.is_dir() and _is_canonical_dataset(p))
        if not children:
            raise ValueError(f'No canonical dataset (manifest.json + corpus/queries/qrels) found in {path}')
        found.extend(children)
    return found


def available_splits(dataset):
    """Return ordered splits that have at least one positive qrel in the dataset."""
    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8'))
    threshold = scorer.hit_threshold(manifest)
    q_splits = {}
    order = []
    for row in scorer.records(dataset / 'queries.jsonl'):
        sp = row['split']
        q_splits[row['id']] = sp
        if sp not in order:
            order.append(sp)
    positive_splits = set()
    for row in scorer.records(dataset / 'qrels.jsonl'):
        if row['relevance'] >= threshold and row['query_id'] in q_splits:
            positive_splits.add(q_splits[row['query_id']])
    return [sp for sp in order if sp in positive_splits]


def verify_dataset_hashes(dataset, manifest):
    hashes = {name: scorer.sha256(dataset / name)
              for name in ('manifest.json', 'corpus.jsonl.gz', 'queries.jsonl', 'qrels.jsonl')}
    for name, expected in manifest.get('files', {}).items():
        if name in hashes:
            digest = expected.get('sha256') if isinstance(expected, dict) else expected
            if digest != hashes[name]:
                raise ValueError(f'{dataset.name}: checksum mismatch for {name}')
    return hashes


def make_st_encoder(model_name, device='auto', dtype='auto', batch=64, max_length=512,
                    padding_side=None, offline=False, trust_remote_code=False):
    """Return (encode_fn, info_dict, cleanup_fn) backed by SentenceTransformer."""
    if offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    resolved_device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    if resolved_device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available; pass --device cpu')
    torch.manual_seed(42)
    if resolved_device.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')

    dtype_map = {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}
    model_kwargs = {}
    if dtype != 'auto':
        model_kwargs['dtype'] = dtype_map[dtype]
    elif resolved_device.startswith('cuda'):
        model_kwargs['dtype'] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    t0 = time.monotonic()
    try:
        model = SentenceTransformer(
            str(model_name),
            device=resolved_device,
            trust_remote_code=trust_remote_code,
            local_files_only=offline,
            model_kwargs=model_kwargs or None,
        )
    except TypeError as exc:
        if 'dtype' in model_kwargs and 'dtype' in str(exc):
            fallback_kwargs = {'torch_dtype': model_kwargs['dtype']}
            model = SentenceTransformer(
                str(model_name),
                device=resolved_device,
                trust_remote_code=trust_remote_code,
                local_files_only=offline,
                model_kwargs=fallback_kwargs,
            )
        else:
            raise
    model.max_seq_length = max_length
    if padding_side and hasattr(model, 'tokenizer') and model.tokenizer is not None:
        model.tokenizer.padding_side = padding_side
    load_s = time.monotonic() - t0

    def encode_fn(texts, prefix, label):
        started = time.monotonic()
        chunks = []
        truncated = 0
        token_total = 0
        for offset in range(0, len(texts), batch):
            batch_texts = [prefix + t for t in texts[offset:offset + batch]]
            if hasattr(model, 'tokenizer') and model.tokenizer is not None:
                lengths = [len(ids) for ids in model.tokenizer(batch_texts, truncation=False, padding=False)['input_ids']]
                truncated += sum(n > max_length for n in lengths)
                token_total += sum(min(n, max_length) for n in lengths)
            vec = model.encode(
                batch_texts,
                batch_size=batch,
                prompt='',
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            chunks.append(normalize(vec))
            if offset == 0 or (offset // batch) % 50 == 0:
                print(json.dumps({'phase': 'encode', 'target': label, 'completed': offset + len(batch_texts), 'total': len(texts)}), flush=True)
        matrix = np.vstack(chunks)
        return matrix, {
            'seconds': time.monotonic() - started,
            'rows': len(texts),
            'dim': int(matrix.shape[1]),
            'truncated_rows': truncated,
            'post_prefix_input_tokens_capped': token_total,
        }

    def cleanup_fn():
        nonlocal model
        del model
        gc.collect()
        if resolved_device.startswith('cuda'):
            torch.cuda.empty_cache()

    info = {
        'backend': 'sentence_transformers',
        'model': str(model_name),
        'device': resolved_device,
        'dtype': dtype,
        'max_length': max_length,
        'batch_size': batch,
        'load_seconds': load_s,
    }
    return encode_fn, info, cleanup_fn


def make_gguf_encoder(gguf_path, llama_server, log_path, batch=32, max_length=512, gpu_layers=99, threads=0):
    """Return (encode_fn, info_dict, cleanup_fn) backed by llama-server."""
    import numpy as np
    gguf = _load_sibling('dense_gguf')
    log_handle = log_path.open('x', encoding='utf-8')
    try:
        process, base, command = gguf.start_server(Path(llama_server), Path(gguf_path), log_handle, gpu_layers, batch, threads)
    except Exception:
        log_handle.close()
        raise

    def encode_fn(texts, prefix, label):
        started = time.monotonic()
        chunks = []
        truncated = 0
        token_total = 0
        for offset in range(0, len(texts), batch):
            prepared = [gguf.tokenize(base, prefix + t, max_length) for t in texts[offset:offset + batch]]
            truncated += sum(n > max_length for _, n in prepared)
            token_total += sum(len(t) for t, _ in prepared)
            rows = sorted(gguf.post(base, '/v1/embeddings', {'input': [t for t, _ in prepared]})['data'],
                          key=lambda r: r['index'])
            if len(rows) != len(prepared):
                raise ValueError('Embedding count mismatch from llama-server')
            chunks.append(normalize(np.asarray([r['embedding'] for r in rows], dtype=np.float32)))
            if offset == 0 or (offset // batch) % 50 == 0:
                print(json.dumps({'phase': 'encode', 'target': label, 'completed': offset + len(prepared), 'total': len(texts)}), flush=True)
        matrix = np.vstack(chunks)
        return matrix, {
            'seconds': time.monotonic() - started,
            'rows': len(texts),
            'dim': int(matrix.shape[1]),
            'truncated_rows': truncated,
            'post_prefix_input_tokens_capped': token_total,
        }

    def cleanup_fn():
        process.terminate()
        try:
            process.wait(30)
        except Exception:
            process.kill()
        log_handle.close()

    info = {
        'backend': 'llama_server_gguf',
        'model': str(gguf_path),
        'gpu_layers': gpu_layers,
        'max_length': max_length,
        'batch_size': batch,
        'server_command': command[1:],
    }
    return encode_fn, info, cleanup_fn


def _reference_key(dataset_name, source, split):
    if source in ('rubq', 'rubq-retrieval') and split == 'test':
        return 'rubq/test'
    if source == 'belebele':
        for pair in ('eng_Latn-eng_Latn', 'eng_Latn-rus_Cyrl', 'eng_Latn-slk_Latn'):
            if pair in dataset_name:
                return f'belebele/{pair}'
    for prefix in ('tech-en', 'tech-mixed'):
        if dataset_name.startswith(prefix):
            if 'orig162' in dataset_name:
                return None
            if 'natural162' in dataset_name:
                return f'{prefix}-natural/{split}'
            return f'{prefix}/{split}'
    return None


def compute_language_penalties(results):
    """Compute nDCG@10 difference (non-EN minus EN) for comparable splits/datasets."""
    penalties = []
    # 1. Within-dataset multi-split (e.g. tech-en: ru/sk/sk_nodiac vs en)
    by_dataset = {}
    for r in results:
        by_dataset.setdefault(r['dataset'], {})[r['split']] = r
    for ds_name, splits in by_dataset.items():
        if 'en' in splits and len(splits) > 1:
            en_score = splits['en']['metrics']['nDCG@10']
            for sp, row in splits.items():
                if sp != 'en':
                    penalties.append({
                        'scope': ds_name,
                        'baseline': f'{ds_name}/en',
                        'target': f'{ds_name}/{sp}',
                        'en_ndcg10': en_score,
                        'target_ndcg10': row['metrics']['nDCG@10'],
                        'penalty': row['metrics']['nDCG@10'] - en_score,
                    })
    # 2. Cross-dataset Belebele (eng_Latn-eng_Latn vs eng_Latn-*)
    belebele = {r['dataset']: r for r in results if r['source'] == 'belebele'}
    en_keys = [k for k in belebele if 'eng_Latn-eng_Latn' in k]
    if len(en_keys) == 1:
        en_key = en_keys[0]
        en_score = belebele[en_key]['metrics']['nDCG@10']
        for k, row in belebele.items():
            if k != en_key and 'eng_Latn-' in k:
                penalties.append({
                    'scope': 'belebele',
                    'baseline': en_key,
                    'target': k,
                    'en_ndcg10': en_score,
                    'target_ndcg10': row['metrics']['nDCG@10'],
                    'penalty': row['metrics']['nDCG@10'] - en_score,
                })
    return penalties


def render_markdown(model_label, summary):
    lines = [
        f'# Model evaluation report: `{model_label}`',
        '',
        f'- Backend: `{summary["encoder"]["backend"]}` (`{summary["encoder"]["model"]}`)',
        f'- Max length: `{summary["encoder"]["max_length"]}`, query prefix: `{summary["query_prefix"]!r}`, doc prefix: `{summary["document_prefix"]!r}`',
        f'- Wall time: `{summary["wall_seconds"]:.1f}s`',
        '',
        '## Results by dataset and split',
        '',
        '| Dataset | Split | Queries | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | Judged@10 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for r in summary['runs']:
        m = r['metrics']
        rec100 = f'{m["Recall@100"]:.4f}' if 'Recall@100' in m else '—'
        lines.append(
            f'| {r["dataset"]} | {r["split"]} | {r["queries"]} | '
            f'{m["nDCG@10"]:.4f} | {m["MRR@10"]:.4f} | {m["Recall@10"]:.4f} | '
            f'{rec100} | {m["JudgedFractionOfReturned@10"]:.3f} |'
        )
    if summary['language_penalties']:
        lines += [
            '',
            '## Language penalty (nDCG@10 target − EN)',
            '',
            '| Target | EN baseline | Target nDCG@10 | EN nDCG@10 | Δ (penalty) |',
            '| --- | --- | ---: | ---: | ---: |',
        ]
        for p in summary['language_penalties']:
            lines.append(
                f'| {p["target"]} | {p["baseline"]} | {p["target_ndcg10"]:.4f} | '
                f'{p["en_ndcg10"]:.4f} | {p["penalty"]:+.4f} |'
            )
    comparisons = []
    for r in summary['runs']:
        ref_key = _reference_key(r['dataset'], r['source'], r['split'])
        if ref_key and ref_key in REFERENCE_NDCG10:
            ref = dict(REFERENCE_NDCG10[ref_key])
            score = r['metrics']['nDCG@10']
            higher = sum(1 for v in ref.values() if v > score)
            rank = higher + 1
            best_name, best_val = max(ref.items(), key=lambda kv: kv[1])
            judged = r['metrics']['JudgedFractionOfReturned@10']
            # Ungraded technical results count as misses, so a rank would be unfair. RuBQ and
            # Belebele only label the right answers, and that is fine for them.
            provisional = ref_key.startswith('tech-') and judged < MIN_JUDGED
            place = f'provisional, {math.floor(judged * 100)}% graded' if provisional else f'{rank}/{len(ref) + 1}'
            delta = '—' if provisional else f'{score - best_val:+.4f}'
            comparisons.append((ref_key, score, place, best_name, best_val, delta, provisional))
    if comparisons:
        lines += [
            '',
            '## Reference comparison (published 512-token baselines)',
            '',
            '| Track | Your nDCG@10 | Rank vs baselines | Best published baseline | Δ vs best |',
            '| --- | ---: | ---: | --- | ---: |',
        ]
        for key, score, place, best_name, best_val, delta, _ in comparisons:
            lines.append(f'| {key} | {score:.4f} | {place} | {best_name} ({best_val:.4f}) | {delta} |')
        if any(c[-1] for c in comparisons):
            lines += ['', '**Provisional** means this model found many chunks that nobody has graded yet. They count as '
                      'misses, so the real score may be higher.']
    lines.append('')
    return '\n'.join(lines)


def evaluate_datasets(datasets, out, encode_fn, encoder_info, *, splits=None, query_prefix='',
                      document_prefix='', top_k=100, model_label='custom_model', save_vectors=False,
                      _out_precreated=False):
    import numpy as np
    out = Path(out)
    if not _out_precreated:
        if out.exists() or out.is_symlink():
            raise ValueError(f'Output directory must be new: {out}')
    if top_k < 10:
        raise ValueError('top_k must be >= 10')

    expanded = discover_datasets(datasets)
    seen_names = set()
    for ds_path in expanded:
        if ds_path.name in seen_names:
            raise ValueError(f'Duplicate dataset directory name: {ds_path.name}')
        seen_names.add(ds_path.name)
    out.mkdir(parents=True, exist_ok=_out_precreated)
    started = time.monotonic()
    tag = f'eval_{sanitize_tag(model_label)}'

    corpus_cache = {}
    known_texts = {}
    run_entries = []

    for ds_path in expanded:
        manifest = json.loads((ds_path / 'manifest.json').read_text(encoding='utf-8'))
        data_hashes = verify_dataset_hashes(ds_path, manifest)
        target_splits = list(splits) if splits else available_splits(ds_path)
        if not target_splits:
            raise ValueError(f'{ds_path.name}: no scorable splits found')

        corpus_hash = data_hashes['corpus.jsonl.gz']
        if corpus_hash not in corpus_cache:
            docs = list(scorer.records(ds_path / 'corpus.jsonl.gz'))
            ids = [scorer.identifier(row['id']) for row in docs]
            originals = [scorer.identifier(row['original_id']) for row in docs]
            if len(ids) != manifest['corpus_count'] or len(set(ids)) != len(ids) or len(set(originals)) != len(originals):
                raise ValueError(f'{ds_path.name}: corpus count/ID mismatch')
            if any(not row['text'].strip() for row in docs):
                raise ValueError(f'{ds_path.name}: empty corpus text')
            doc_texts = [document_text(row) for row in docs]
            # Reuse vectors of identical texts from earlier corpora (tech-en is part of tech-mixed).
            fresh = [t for t in dict.fromkeys(doc_texts) if t not in known_texts]
            doc_meta = {'seconds': 0.0, 'rows': 0}
            if fresh:
                fresh_vecs, doc_meta = encode_fn(fresh, document_prefix, f'{ds_path.name}:corpus')
                fresh_vecs = normalize(fresh_vecs)
                if fresh_vecs.shape[0] != len(fresh):
                    raise ValueError('Document vector row count mismatch')
                known_texts.update(zip(fresh, fresh_vecs))
            doc_vecs = np.stack([known_texts[t] for t in doc_texts])
            if doc_vecs.shape[0] != len(ids):
                raise ValueError('Document vector row count mismatch')
            corpus_cache[corpus_hash] = (ids, originals, doc_vecs, doc_meta)
            if save_vectors:
                vec_dir = out / 'corpus-vectors' / corpus_hash[:12]
                vec_dir.mkdir(parents=True, exist_ok=True)
                np.save(vec_dir / 'document-vectors.npy', doc_vecs)
                (vec_dir / 'document-ids.txt').write_text('\n'.join(ids) + '\n', encoding='utf-8')
        else:
            ids, originals, doc_vecs, doc_meta = corpus_cache[corpus_hash]

        exclude = bool(manifest.get('mteb_reference', {}).get('ignore_identical_ids'))

        for split in target_splits:
            _, queries, _ = scorer.load_labels(ds_path, split)
            qids = list(queries)
            q_texts = [queries[q]['text'] for q in qids]
            q_vecs, q_meta = encode_fn(q_texts, query_prefix, f'{ds_path.name}:{split}:queries')
            q_vecs = normalize(q_vecs)
            if q_vecs.shape != (len(qids), doc_vecs.shape[1]):
                raise ValueError('Query vector shape mismatch against corpus vectors')

            run_dir = out / 'runs' / ds_path.name / split
            run_dir.mkdir(parents=True, exist_ok=False)
            run_trec = run_dir / 'run.trec'
            search_t0 = time.monotonic()
            with run_trec.open('x', encoding='utf-8') as stream:
                for offset in range(0, len(qids), 32):
                    sims = q_vecs[offset:offset + 32] @ doc_vecs.T
                    for qid, scores in zip(qids[offset:offset + 32], sims):
                        selected = ordered_top(scores, originals, queries[qid]['original_id'], top_k, exclude)
                        for rank, idx in enumerate(selected, 1):
                            stream.write(f'{qid} Q0 {ids[idx]} {rank} {float(scores[idx]):.10g} {tag}\n')
            search_s = time.monotonic() - search_t0
            cutoffs = (10, 100) if top_k >= 100 else ((10,) if top_k == 10 else (10, top_k))
            report = scorer.evaluate(ds_path, split, run_trec, run_dir / 'scores', cutoffs=cutoffs)
            run_entries.append({
                'dataset': ds_path.name,
                'source': manifest['source'],
                'split': split,
                'corpus_count': len(ids),
                'corpus_sha256': corpus_hash,
                'queries': len(qids),
                'missing_run_queries': report['missing_run_queries'],
                'metrics': report['metrics'],
                'documents_encode': doc_meta,
                'queries_encode': q_meta,
                'search_seconds': search_s,
                'run_sha256': report['run_sha256'],
            })

    summary = {
        'schema_version': 1,
        'status': 'complete',
        'model_label': model_label,
        'encoder': encoder_info,
        'query_prefix': query_prefix,
        'document_prefix': document_prefix,
        'top_k': top_k,
        'wall_seconds': time.monotonic() - started,
        'runs': run_entries,
        'language_penalties': compute_language_penalties(run_entries),
        'code_sha256': scorer.sha256(Path(__file__)),
        'scorer_sha256': scorer.sha256(Path(scorer.__file__)),
    }
    md = render_markdown(model_label, summary)
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'report.md').write_text(md, encoding='utf-8')
    return summary, md


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--model', help='Hugging Face model ID or local SentenceTransformer directory')
    src.add_argument('--gguf', type=Path, help='Path to a GGUF embedding model file (requires --llama-server)')
    p.add_argument('--llama-server', type=Path,
                   help='Path to llama-server binary (used with --gguf; defaults to $LLAMA_SERVER)')
    p.add_argument('--dataset', type=Path, action='append', required=True,
                   help='Canonical dataset directory or parent directory (repeatable)')
    p.add_argument('--splits', help='Comma-separated split names (default: auto-detect all scorable splits)')
    p.add_argument('--out', type=Path, required=True, help='New output directory')
    p.add_argument('--name', help='Display label for the report (default: derived from --model/--gguf)')
    p.add_argument('--preset', choices=sorted(PRESETS), default='none',
                   help='Prefix/padding preset matching one of the reference models')
    p.add_argument('--query-prefix', help='Override query prefix from --preset')
    p.add_argument('--doc-prefix', help='Override document prefix from --preset')
    p.add_argument('--padding-side', choices=('left', 'right'), help='Override tokenizer padding side')
    p.add_argument('--device', default='auto', help='Device for SentenceTransformer: auto, cuda, cpu (default: auto)')
    p.add_argument('--dtype', choices=('auto', 'fp32', 'fp16', 'bf16'), default='auto')
    p.add_argument('--batch', type=int, default=None, help='Batch size (default: 64 for --model, 32 for --gguf)')
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--top-k', type=int, default=100)
    p.add_argument('--gpu-layers', type=int, default=99, help='GPU layers for --gguf llama-server')
    p.add_argument('--threads', type=int, default=0, help='CPU threads for --gguf llama-server (0 = default)')
    p.add_argument('--offline', action='store_true', help='Require local files only (no Hugging Face downloads)')
    p.add_argument('--trust-remote-code', action='store_true', help='Allow custom model code (disabled by default)')
    p.add_argument('--save-vectors', action='store_true', help='Persist corpus .npy vectors under output directory')
    a = p.parse_args(argv)

    llama_server = a.llama_server or (Path(os.environ['LLAMA_SERVER']) if os.environ.get('LLAMA_SERVER') else None)
    if a.gguf and not llama_server:
        p.error('--llama-server (or $LLAMA_SERVER) is required when using --gguf')
    batch = a.batch if a.batch is not None else (32 if a.gguf else 64)
    if batch < 1:
        p.error('--batch must be >= 1')
    if a.max_length < 1:
        p.error('--max-length must be >= 1')
    if a.top_k < 10:
        p.error('--top-k must be >= 10')
    if a.out.exists() or a.out.is_symlink():
        p.error(f'Output directory must be new: {a.out}')
    a.batch = batch
    a.llama_server = llama_server
    return a


def run(a):
    try:
        expanded = discover_datasets(a.dataset)
        seen_names = set()
        for ds_path in expanded:
            if ds_path.name in seen_names:
                raise ValueError(f'Duplicate dataset directory name: {ds_path.name}')
            seen_names.add(ds_path.name)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    preset = PRESETS[a.preset]
    q_prefix = preset['query'] if a.query_prefix is None else a.query_prefix
    d_prefix = preset['document'] if a.doc_prefix is None else a.doc_prefix
    pad_side = preset['padding_side'] if a.padding_side is None else a.padding_side
    splits = [s.strip() for s in a.splits.split(',') if s.strip()] if a.splits else None
    label = a.name or (a.gguf.stem if a.gguf else Path(a.model.rstrip('/')).name)

    if a.gguf:
        a.out.mkdir(parents=True, exist_ok=False)
        log_path = a.out / 'llama-server.log'
        encode_fn, info, cleanup = make_gguf_encoder(
            a.gguf, a.llama_server, log_path, batch=a.batch, max_length=a.max_length,
            gpu_layers=a.gpu_layers, threads=a.threads,
        )
    else:
        encode_fn, info, cleanup = make_st_encoder(
            a.model, device=a.device, dtype=a.dtype, batch=a.batch, max_length=a.max_length,
            padding_side=pad_side, offline=a.offline, trust_remote_code=a.trust_remote_code,
        )

    try:
        _, md = evaluate_datasets(
            a.dataset, a.out, encode_fn, info,
            splits=splits, query_prefix=q_prefix, document_prefix=d_prefix,
            top_k=a.top_k, model_label=label, save_vectors=a.save_vectors,
            _out_precreated=bool(a.gguf),
        )
    finally:
        cleanup()
    print(md)
    return 0


def main(argv=None):
    return run(parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
