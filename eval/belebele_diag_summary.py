#!/usr/bin/env python3
"""nDCG@10 table for the Belebele Slovak-penalty diagnostic (2026-11-19).

Joins the main A6 runs (en/ru/sk -> en) with the diagnostic runs (cs/uk/sk-nodiac -> en, sk-sk, ru-ru)
and prints one Markdown table per metric. Intervals come separately from paired_bootstrap.py.
"""
import json
import os
from pathlib import Path
import sys

_BASE = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
MAIN = _BASE / 'belebele-dense-512-20261112'
EXTRA = _BASE / 'belebele-extra-dense-512-20261119'
CONDITIONS = [  # key, label, root, pair
    ('en', 'en→en', MAIN, 'eng_Latn-eng_Latn'),
    ('ru', 'ru→en', MAIN, 'eng_Latn-rus_Cyrl'),
    ('uk', 'uk→en', EXTRA, 'eng_Latn-ukr_Cyrl'),
    ('sk', 'sk→en', MAIN, 'eng_Latn-slk_Latn'),
    ('sknd', 'sk без диакр.→en', EXTRA, 'eng_Latn-slk_Latn_nodiac'),
    ('cs', 'cs→en', EXTRA, 'eng_Latn-ces_Latn'),
    ('rurur', 'ru→ru', EXTRA, 'rus_Cyrl-rus_Cyrl'),
    ('sksk', 'sk→sk', EXTRA, 'slk_Latn-slk_Latn'),
]
MODELS = [('bge', 'BGE-M3'), ('gemma', 'EmbeddingGemma'), ('e5', 'mE5-base'), ('harrier', 'Harrier-270M'),
          ('granite', 'Granite-311M-r2'), ('qwen-embedding', 'Qwen3-Emb-0.6B')]


def path(root, pair, model):
    return root / pair / model / 'scores' / 'results.json'


def metric(p, name):
    d = json.loads(p.read_text())
    assert d['queries'] == 900 and d['missing_run_queries'] == 0, p
    m = d['metrics']
    return m[name]


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'nDCG@10'
    print('| Модель | ' + ' | '.join(c[1] for c in CONDITIONS) + ' |')
    print('| --- |' + ' ---: |' * len(CONDITIONS))
    for key, label in MODELS:
        cells = [f'{metric(path(r, p, key), name):.3f}' for _, _, r, p in CONDITIONS]
        print(f'| {label} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__': main()
