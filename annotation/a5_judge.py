#!/usr/bin/env python3
"""A5 judge: grade every (question, candidate fragment) pair of the pool 2/1/0 with an API model.

decisions/2026-11-20-a4-annotation-design.md (pool + judge) and 2026-11-27-a5-review-by-sample.md (accepted set).
Candidates of one question are shuffled (seeded by qid) and sent in batches of <= BATCH, without ranks, systems or
the "source" flag; the source chunk is judged blind too, as a calibration check (by design its qrel is 2 anyway).
Resumable: finished batches are skipped; API errors and invalid answers are retried and never written as results.
Usage:
  python3 -I a5_judge.py RUN_DIR [--model kimi-k3.1-pro] [--limit-questions N] [--out judge.jsonl] [--pool P]
Inputs in RUN_DIR: accepted-qids.json, pool-20261122/pool.jsonl. Corpus: CORPUS below.
Output: RUN_DIR/<out> (one row per batch), judge.log.
"""
import argparse
import gzip
import importlib.util
import json
import os
import random
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('a5_api', HERE / 'a5_api.py')
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)

_DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
CORPUS = _DATA / 'a5-subset-20261122/corpus.jsonl.gz'
BATCH = 12
CAP_USD = 4.0
LOCK = threading.RLock()

PROMPT = """You grade search results for a retrieval benchmark. A Russian-speaking Linux user asked the question below.
For EACH numbered documentation fragment decide how well it answers the question on its own:

2 = answers it: the user could solve their problem or get the asked fact from this fragment alone.
1 = partly: gives a real part of the answer or a necessary step, but something essential is missing.
0 = does not answer: other topic, only the same words, a different program/version/setting, or just mentions it.

Judge only by the fragment text, not by what you know. A fragment may be in English or Russian. Fragments are
independent: several may get 2, or none. Be strict with 2.

Question: %(question)s

%(fragments)s

Return JSON only, one entry per fragment, in order:
{"grades": [{"n": 1, "grade": 0, "why": "a few words, only for grade 1 or 2"}, ...]}"""


def load_texts(ids):
    out = {}
    with gzip.open(CORPUS, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r['id'] in ids:
                out[r['id']] = (r.get('title') or '', r['text'])
    missing = ids - set(out)
    if missing:
        raise SystemExit(f'{len(missing)} candidate chunks not in corpus, e.g. {sorted(missing)[:3]}')
    return out


def batches(pool):
    for p in pool:
        cands = sorted(c['id'] for c in p['candidates'])
        random.Random(p['qid']).shuffle(cands)
        n = -(-len(cands) // BATCH)                      # balanced batch sizes
        size = -(-len(cands) // n)
        for b in range(n):
            yield p, b, cands[b * size:(b + 1) * size]


def valid(parsed, n):
    g = parsed.get('grades') if isinstance(parsed, dict) else None
    return (isinstance(g, list) and [x.get('n') for x in g] == list(range(1, n + 1))
            and all(x.get('grade') in (0, 1, 2) for x in g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--model', default='kimi-k3.1-pro')
    ap.add_argument('--limit-questions', type=int)
    ap.add_argument('--out', default='judge.jsonl')
    ap.add_argument('--pool', default='pool-20261122/pool.jsonl', help='relative to RUN_DIR')
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--cap', type=float, default=CAP_USD, help='stop new batches above this spend, USD')
    a = ap.parse_args()
    for v in ('ALL_PROXY', 'all_proxy'):
        os.environ.pop(v, None)
    key = os.environ.get('APILSIN_KEY') or (Path.home() / '.config/apilsin/key.txt').read_text().strip()
    run = Path(a.run_dir)
    acc = set(json.loads((run / 'accepted-qids.json').read_text()))
    pool = [p for p in map(json.loads, (run / a.pool).open()) if p['qid'] in acc]
    pool.sort(key=lambda p: p['qid'])
    if a.limit_questions:
        pool = random.Random(20261127).sample(pool, a.limit_questions)
    texts = load_texts({c['id'] for p in pool for c in p['candidates']})

    out = run / a.out
    done = {json.loads(l)['key'] for l in out.open()} if out.exists() else set()
    spent = sum(json.loads(l)['cost_usd'] for l in out.open()) if out.exists() else 0.0
    todo = [t for t in batches(pool) if f'{t[0]["qid"]}#{t[1]}' not in done]
    logf = (run / 'judge.log').open('a', encoding='utf-8')

    def log(msg):
        line = time.strftime('%H:%M:%S ') + msg
        with LOCK:
            print(line, flush=True); logf.write(line + '\n'); logf.flush()

    log(f'judge {a.model}: {len(pool)} questions, {len(todo)} batches to do, {len(done)} done, spent ${spent:.4f}')

    def one(t):
        nonlocal spent
        p, b, ids = t
        k = f'{p["qid"]}#{b}'
        with LOCK:
            if spent > a.cap:
                return
        frags = '\n\n'.join(f'[{i}] {texts[c][0]}\n<<<\n{texts[c][1]}\n>>>' for i, c in enumerate(ids, 1))
        prompt = PROMPT % {'question': p['question'], 'fragments': frags}
        cost_try = 0.0
        for attempt in range(4):
            try:
                raw, usage, served, sec = api.call(key, a.model, prompt)
                c = api.cost(a.model, usage); cost_try += c
                parsed = api.parse(raw)
                if valid(parsed, len(ids)):
                    break
                msg = 'invalid grades'
            except urllib.error.HTTPError as e:
                if e.code in (400, 401, 402, 403):
                    raise
                msg = f'HTTP {e.code}'
            except (TimeoutError, urllib.error.URLError, json.JSONDecodeError, ConnectionError, OSError) as e:
                msg = repr(e)[:120]
            log(f'{k} {msg}, retry {attempt + 1}')
            time.sleep(5 * (attempt + 1))
        else:
            with LOCK:
                spent += cost_try
            log(f'{k} SKIPPED after retries (not recorded), lost ${cost_try:.4f}')
            return
        src = {c['id'] for c in p['candidates'] if c['source']}
        grades = [{'chunk_id': c, 'grade': g['grade'], 'why': g.get('why', ''), 'source': c in src}
                  for c, g in zip(ids, parsed['grades'])]
        row = {'key': k, 'qid': p['qid'], 'batch': b, 'model': a.model, 'served_model': served,
               'seconds': round(sec, 1), 'usage': usage, 'cost_usd': cost_try, 'grades': grades}
        with LOCK:
            spent += cost_try
            with out.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            log(f'{k} n={len(ids)} {sec:.0f}s ${cost_try:.4f} total ${spent:.4f}')

    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, t) for t in todo]):
            f.result()
    log(f'finished, spent ${spent:.4f}')
    if spent > a.cap:
        raise SystemExit(f'cost cap ${a.cap} reached')


if __name__ == '__main__':
    main()
