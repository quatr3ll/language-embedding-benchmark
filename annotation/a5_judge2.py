#!/usr/bin/env python3
"""A5: second judge on a stratified sample of pairs, then agreement with the first judge (Kimi).

decisions/2026-12-02-a5-judge-check-without-user.md (ai-lab). Same prompt and batching rules as a5_judge.py, pairs
of one question shuffled (seeded) into batches of <= BATCH; the first judge's grades are never shown.
Usage:
  python3 -I a5_judge2.py RUN_DIR sample              # draw the sample -> judge2-sample.json
  python3 -I a5_judge2.py RUN_DIR judge [--model M] [--limit-batches N]   # -> judge2.jsonl (resumable)
  python3 -I a5_judge2.py RUN_DIR report              # -> judge2-agreement.json, judge2-disagreements.jsonl
"""
import argparse
import collections
import importlib.util
import json
import os
import random
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('a5_judge', HERE / 'a5_judge.py')
j1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(j1)
api = j1.api

SEED = 20261202
SAMPLE = {'2': 140, '1': 140, '0-hard': 140, '0-easy': 80}   # plus the 40 pairs of the closed user page
CAP_USD = 1.5
LOCK = threading.RLock()


def first_judge(run):
    """(qid, chunk) -> {'grade', 'why', 'stratum'} for non-source pairs, strata as in a5_judge_report.py."""
    pdir = run / 'pool-20261122'
    acc = set(json.loads((run / 'accepted-qids.json').read_text()))
    info, qtext = {}, {}
    for p in map(json.loads, (pdir / 'pool.jsonl').open()):
        if p['qid'] in acc:
            qtext[p['qid']] = p['question']
            for c in p['candidates']:
                info[(p['qid'], c['id'])] = (c['source'], min(c['ranks'].values(), default=999))
    for p in map(json.loads, (pdir / 'pool-en-extra.jsonl').open()):
        for c in p['candidates']:
            info[(p['qid'], c['id'])] = (False, min(c['ranks_en'].values()))
    out = {}
    for fn in ('judge.jsonl', 'judge-en-extra.jsonl'):
        for row in map(json.loads, (run / fn).open()):
            for g in row['grades']:
                k = (row['qid'], g['chunk_id'])
                src, rank = info[k]
                if src:
                    continue
                s = str(g['grade']) if g['grade'] else ('0-hard' if rank <= 3 else '0-easy')
                out[k] = {'grade': g['grade'], 'why': g.get('why', ''), 'stratum': s}
    return out, qtext


def cmd_sample(run):
    fj, qtext = first_judge(run)
    page = {(v['qid'], v['chunk_id']) for v in json.loads((run / 'judge-sample-key.json').read_text()).values()}
    strata = collections.defaultdict(list)
    for k, v in sorted(fj.items()):
        if k not in page:
            strata[v['stratum']].append(k)
    rng = random.Random(SEED)
    picked = [(k, 'page') for k in sorted(page)]
    picked += [(k, 'rand') for s, n in SAMPLE.items() for k in rng.sample(strata[s], n)]
    rows = [{'qid': q, 'chunk_id': c, 'question': qtext[q], 'origin': o, 'stratum': fj[(q, c)]['stratum']}
            for (q, c), o in picked]
    sizes = {s: len(v) + sum(1 for k in page if fj[k]['stratum'] == s) for s, v in strata.items()}
    (run / 'judge2-sample.json').write_text(json.dumps({'seed': SEED, 'stratum_sizes': sizes, 'pairs': rows},
                                                       ensure_ascii=False, indent=1))
    print(len(rows), 'pairs;', collections.Counter(r['stratum'] for r in rows), 'sizes', sizes)


def cmd_rest2(run):
    """All first-judge '2' pairs not in the main sample -> judge2-rest2-sample.json (same format)."""
    fj, qtext = first_judge(run)
    have = {(r['qid'], r['chunk_id']) for r in json.loads((run / 'judge2-sample.json').read_text())['pairs']}
    rows = [{'qid': q, 'chunk_id': c, 'question': qtext[q], 'origin': 'rest2', 'stratum': '2'}
            for (q, c), v in sorted(fj.items()) if v['grade'] == 2 and (q, c) not in have]
    (run / 'judge2-rest2-sample.json').write_text(json.dumps({'seed': SEED, 'stratum_sizes': {'2': len(rows)},
                                                             'pairs': rows}, ensure_ascii=False, indent=1))
    print(len(rows), 'pairs')


def cmd_judge(run, model, limit, tag=''):
    for v in ('ALL_PROXY', 'all_proxy'):
        os.environ.pop(v, None)
    key = os.environ.get('APILSIN_KEY') or (Path.home() / '.config/apilsin/key.txt').read_text().strip()
    rows = json.loads((run / f'judge2{tag}-sample.json').read_text())['pairs']
    texts = j1.load_texts({r['chunk_id'] for r in rows})
    byq = collections.defaultdict(list)
    for r in rows:
        byq[r['qid']].append(r['chunk_id'])
    qtext = {r['qid']: r['question'] for r in rows}
    todo = []
    for q in sorted(byq):
        ids = sorted(byq[q])
        random.Random(f'{SEED}{q}').shuffle(ids)
        n = -(-len(ids) // j1.BATCH)
        size = -(-len(ids) // n)
        todo += [(q, b, ids[b * size:(b + 1) * size]) for b in range(n)]
    out = run / f'judge2{tag}.jsonl'
    done = {json.loads(l)['key'] for l in out.open()} if out.exists() else set()
    spent = sum(json.loads(l)['cost_usd'] for l in out.open()) if out.exists() else 0.0
    todo = [t for t in todo if f'{t[0]}#{t[1]}' not in done][:limit]
    logf = (run / 'judge2.log').open('a', encoding='utf-8')

    def log(msg):
        line = time.strftime('%H:%M:%S ') + msg
        with LOCK:
            print(line, flush=True); logf.write(line + '\n'); logf.flush()

    log(f'judge2 {model}: {len(todo)} batches to do, {len(done)} done, spent ${spent:.4f}')

    def one(t):
        nonlocal spent
        q, b, ids = t
        k = f'{q}#{b}'
        with LOCK:
            if spent > CAP_USD:
                return
        frags = '\n\n'.join(f'[{i}] {texts[c][0]}\n<<<\n{texts[c][1]}\n>>>' for i, c in enumerate(ids, 1))
        prompt = j1.PROMPT % {'question': qtext[q], 'fragments': frags}
        cost_try = 0.0
        for attempt in range(4):
            try:
                raw, usage, served, sec = api.call(key, model, prompt)
                cost_try += api.cost(model, usage)
                parsed = api.parse(raw)
                if j1.valid(parsed, len(ids)):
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
        grades = [{'chunk_id': c, 'grade': g['grade'], 'why': g.get('why', '')} for c, g in zip(ids, parsed['grades'])]
        row = {'key': k, 'qid': q, 'batch': b, 'model': model, 'served_model': served, 'seconds': round(sec, 1),
               'usage': usage, 'cost_usd': cost_try, 'grades': grades}
        with LOCK:
            spent += cost_try
            with out.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            log(f'{k} n={len(ids)} {sec:.0f}s ${cost_try:.4f} total ${spent:.4f}')

    with ThreadPoolExecutor(12) as ex:
        for f in as_completed([ex.submit(one, t) for t in todo]):
            f.result()
    log(f'finished, spent ${spent:.4f}')


def kappa(pairs, weighted):
    cats = (0, 1, 2)
    n = len(pairs)
    w = (lambda a, b: 1 - abs(a - b) / 2) if weighted else (lambda a, b: float(a == b))
    po = sum(w(a, b) for a, b in pairs) / n
    pa = collections.Counter(a for a, _ in pairs)
    pb = collections.Counter(b for _, b in pairs)
    pe = sum(pa[x] * pb[y] * w(x, y) for x in cats for y in cats) / n / n
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def cmd_report(run, tag=''):
    fj, qtext = first_judge(run)
    smp = json.loads((run / f'judge2{tag}-sample.json').read_text())
    g2 = {}
    model = None
    for row in map(json.loads, (run / f'judge2{tag}.jsonl').open()):
        model = row['model']
        for g in row['grades']:
            g2[(row['qid'], g['chunk_id'])] = (g['grade'], g['why'])
    rows = [r for r in smp['pairs'] if (r['qid'], r['chunk_id']) in g2]
    pairs = [(fj[(r['qid'], r['chunk_id'])]['grade'], g2[(r['qid'], r['chunk_id'])][0]) for r in rows]
    bin_pairs = [(int(a == 2), int(b == 2)) for a, b in pairs]
    by_s = collections.defaultdict(collections.Counter)
    for r, (a, b) in zip(rows, pairs):
        by_s[r['stratum']][b] += 1
    # population estimate of exact agreement: reweight strata by their size
    sizes = smp['stratum_sizes']
    agree_s = {s: sum(1 for r, (a, b) in zip(rows, pairs) if r['stratum'] == s and a == b)
                  / max(1, sum(1 for r in rows if r['stratum'] == s)) for s in sizes}
    pop = sum(agree_s[s] * sizes[s] for s in sizes) / sum(sizes.values())
    rep = {
        'judge1': 'kimi-k3.1-pro', 'judge2': model, 'pairs': len(rows), 'missing': len(smp['pairs']) - len(rows),
        'exact_agreement_sample': round(sum(a == b for a, b in pairs) / len(pairs), 3),
        'exact_agreement_population_est': round(pop, 3),
        'kappa_linear_weighted': kappa(pairs, True), 'kappa_unweighted': kappa(pairs, False),
        'binary_2_vs_not': {'agreement': round(sum(a == b for a, b in bin_pairs) / len(bin_pairs), 3),
                            'kappa': kappa([(a * 2, b * 2) for a, b in bin_pairs], False)},
        'judge2_grade_by_judge1_stratum': {s: dict(sorted(c.items())) for s, c in sorted(by_s.items())},
        'agreement_by_stratum': {s: round(v, 3) for s, v in agree_s.items()},
        'cost_usd': round(sum(json.loads(l)['cost_usd'] for l in (run / f'judge2{tag}.jsonl').open()), 4),
    }
    (run / f'judge2{tag}-agreement.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    with (run / f'judge2{tag}-disagreements.jsonl').open('w', encoding='utf-8') as f:
        for r, (a, b) in zip(rows, pairs):
            if a != b:
                k = (r['qid'], r['chunk_id'])
                f.write(json.dumps({'qid': r['qid'], 'chunk_id': r['chunk_id'], 'question': r['question'],
                                    'stratum': r['stratum'], 'kimi': a, 'kimi_why': fj[k]['why'],
                                    'judge2': b, 'judge2_why': g2[k][1]}, ensure_ascii=False) + '\n')
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('cmd', choices=('sample', 'rest2', 'judge', 'report'))
    ap.add_argument('--tag', default='', help="file suffix, e.g. -rest2 for judge2-rest2-sample.json")
    ap.add_argument('--model', default='gemini-4-carbon')
    ap.add_argument('--limit-batches', type=int)
    a = ap.parse_args()
    run = Path(a.run_dir)
    {'sample': lambda: cmd_sample(run), 'rest2': lambda: cmd_rest2(run), 'report': lambda: cmd_report(run, a.tag),
     'judge': lambda: cmd_judge(run, a.model, a.limit_batches, a.tag)}[a.cmd]()
