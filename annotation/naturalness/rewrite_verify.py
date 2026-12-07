#!/usr/bin/env python3
"""Проверка переписанных вопросов: отвечает ли исходный фрагмент на НОВЫЙ вопрос (шкала A5: 2/1/0). 2026-12-06.

Судья kimi-k3 (тот же, что добирал пул A6). Вопросы с оценкой < 2 исключаются из парного сравнения.
Usage: python3 -I rewrite_verify.py DIR   (DIR/rewrites.jsonl -> DIR/verify.jsonl, DIR/verify-summary.json)
"""
import gzip, json, os, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
DATA = _DATA / 'tech-en-20261205'
API = 'https://apils.in/v1/chat/completions'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
MODEL = 'kimi-k3'
CAP_USD = 0.10

PROMPT = """Пользователь задал вопрос. Оцени, отвечает ли на него фрагмент документации.
2 — фрагмент содержит ответ на вопрос (пользователь получил бы то, что искал);
1 — фрагмент по теме и частично помогает, но ответа на именно этот вопрос в нём нет;
0 — не отвечает.
Верни только JSON: {"grade": 0|1|2, "why": "коротко"}

Вопрос: %(q)s

Фрагмент:
%(f)s"""


def main():
    d = Path(sys.argv[1])
    rows = [json.loads(l) for l in open(d / 'rewrites.jsonl')]
    corpus = {}
    with gzip.open(DATA / 'corpus.jsonl.gz', 'rt') as f:
        for line in f:
            x = json.loads(line)
            corpus[x['original_id']] = (x.get('title', '') + '\n' + x['text']).strip()
    m = {x['id']: x for x in json.load(open(Path.home() / 'ai-lab/reference/apilsin-models.json'))['data']}[MODEL]
    price = (m['input_price_per_million_tokens'], m['output_price_per_million_tokens'])
    key = os.environ.get('APILSIN_KEY') or (Path.home() / '.config/apilsin/key.txt').read_text().strip()
    spent, lock = [0.0], threading.Lock()

    def judge(r):
        body = json.dumps({'model': MODEL, 'temperature': 0, 'max_tokens': 3000, 'messages': [
            {'role': 'user', 'content': PROMPT % {'q': r['new'], 'f': corpus[r['chunk']][:6000]}}]}).encode()
        err = None
        for attempt in range(4):
            with lock:
                if spent[0] > CAP_USD:
                    raise RuntimeError('cap reached')
            try:
                req = urllib.request.Request(API, body, {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
                resp = json.load(OPENER.open(req, timeout=180))
                u = resp.get('usage', {})
                with lock:
                    spent[0] += u.get('prompt_tokens', 0) / 1e6 * price[0] + u.get('completion_tokens', 0) / 1e6 * price[1]
                out = json.loads(re.search(r'\{.*\}', resp['choices'][0]['message']['content'], re.S).group(0))
                return {'id': r['id'], 'n': r['n'], 'grade': int(out['grade']), 'why': out.get('why', ''), 'model': MODEL}
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f'{r["id"]}: {err}')

    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(judge, rows))
    with open(d / 'verify.jsonl', 'w') as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False) + '\n')
    counts = {g: sum(x['grade'] == g for x in res) for g in (2, 1, 0)}
    summary = {'model': MODEL, 'n': len(res), 'grades': counts, 'usd': round(spent[0], 4),
               'excluded': [x['id'] for x in res if x['grade'] < 2]}
    (d / 'verify-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'excluded'}, ensure_ascii=False), 'excluded', len(summary['excluded']))


if __name__ == '__main__':
    main()
