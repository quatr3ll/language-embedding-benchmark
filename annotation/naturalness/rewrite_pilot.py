#!/usr/bin/env python3
"""Проба переписывания ru-вопросов «как спросил бы живой человек» без подсказки из ответа (2026-12-06).

Берёт 30 вопросов выборки естественности, исходный фрагмент каждого (A5 qid-map → корпус tech-en), просит модель
переписать вопрос, считает долю «утёкших» латинских терминов (есть в вопросе и во фрагменте) до/после и пишет
лист для просмотра пользователем.
Usage: python3 -I rewrite_pilot.py [--model deepseek-v4.1-flash] [--out DIR]
"""
import argparse, gzip, json, os, re, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
DATA = _DATA / 'tech-en-20261205'
API = 'https://apils.in/v1/chat/completions'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PRICES = Path.home() / 'ai-lab/reference/apilsin-models.json'
CAP_USD = 0.08

PROMPT = """Ниже вопрос для поискового бенчмарка и фрагмент документации, где есть ответ. Вопрос писала модель, и он
звучит неестественно: в него протекли знания из ответа (термины, названия опций, причина проблемы), и он длиннее
и «экспертнее», чем написал бы живой пользователь Linux.

Перепиши вопрос так, как его напечатал бы в поиск или чат обычный русскоязычный пользователь, который ответа НЕ знает.
Правила:
- Сохрани ту же потребность: чтобы этот же фрагмент оставался ответом. Сохрани то, что пользователь видит сам:
  программу, которой пользуется, текст ошибки на экране, симптом, свою цель, важные условия (версия, «без форматирования»).
- Убери то, что можно знать только из ответа: названия нужных опций/флагов/команд, причину проблемы, механизм решения,
  определения. Если пользователь не знал бы термина — опиши своими словами.
- Коротко и просто: обычно одно предложение, 6–15 слов; второе предложение только если без него непонятно
  (например «почему так?»). Разговорный стиль допустим, канцелярит — нет.
- Тип вопроса: %(type)s (howto — хочет сделать; error — видит симптом/ошибку; option — что делает настройка;
  concept — что это / чем отличается; vague — новичок своими словами).

Верни только JSON: {"question": "...", "removed": "что убрал как подсказку (коротко)"}

Вопрос: %(question)s

Фрагмент:
%(fragment)s"""

LAT = re.compile(r'[A-Za-z][A-Za-z0-9_.+/-]{2,}')
STOP = {'the', 'and', 'for', 'linux', 'how', 'what'}


def latin_terms(s):
    return {t.lower().strip('.-/') for t in LAT.findall(s)} - STOP


def leak(question, fragment):
    q = latin_terms(question)
    f = latin_terms(fragment)
    return sorted(q & f), len(q)


def call(model, prompt, price):
    body = json.dumps({'model': model, 'messages': [{'role': 'user', 'content': prompt}],
                       'temperature': 0.3, 'max_tokens': 3000}).encode()
    key = os.environ.get('APILSIN_KEY') or (Path.home() / '.config/apilsin/key.txt').read_text().strip()
    for attempt in range(4):
        try:
            req = urllib.request.Request(API, body, {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
            r = json.load(OPENER.open(req, timeout=120))
            txt = r['choices'][0]['message']['content']
            m = re.search(r'\{.*\}', txt, re.S)
            out = json.loads(m.group(0))
            u = r.get('usage', {})
            cost = u.get('prompt_tokens', 0) / 1e6 * price[0] + u.get('completion_tokens', 0) / 1e6 * price[1]
            return out, cost
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f'API failed: {err}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='deepseek-v4.1-flash')
    ap.add_argument('--out', default=str(Path(__file__).parent / 'rewrite-pilot-20261206'))
    ap.add_argument('--all', action='store_true', help='all accepted ru questions instead of the 30-question sample')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    ids = json.load(open(Path(__file__).parent / 'sample-20261206.ids.json'))
    if a.all:
        ids = [q['id'] for q in map(json.loads, open(DATA / 'queries.jsonl')) if q['split'] == 'ru']
    queries = {q['id']: q for q in map(json.loads, open(DATA / 'queries.jsonl'))}
    qmap = json.load(open(ROOT / 'annotation/a5/run1/qid-map.json'))
    q2chunk = {v: k.split('::')[0] for k, v in qmap.items()}
    corpus = {}
    with gzip.open(DATA / 'corpus.jsonl.gz', 'rt') as f:
        for line in f:
            d = json.loads(line)
            corpus[d['original_id']] = d
    m = {x['id']: x for x in json.load(open(PRICES))['data']}[a.model]
    price = (m['input_price_per_million_tokens'], m['output_price_per_million_tokens'])

    rows, spent, lock = [], [0.0], threading.Lock()

    def work(i, qid):
        q = queries[qid]
        chunk = corpus[q2chunk[q['original_id']]]
        frag = (chunk.get('title', '') + '\n' + chunk['text']).strip()
        with lock:
            if spent[0] > CAP_USD:
                raise RuntimeError('cap reached')
        res, cost = call(a.model, PROMPT % {'type': q['type'], 'question': q['text'], 'fragment': frag[:6000]}, price)
        with lock:
            spent[0] += cost
        l0, n0 = leak(q['text'], frag)
        l1, n1 = leak(res['question'], frag)
        return dict(n=i + 1, id=qid, type=q['type'], chunk=chunk['original_id'], old=q['text'], new=res['question'],
                    removed=res.get('removed', ''), old_words=len(q['text'].split()), new_words=len(res['question'].split()),
                    leak_old=l0, leak_new=l1)

    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(lambda p: work(*p), enumerate(ids)))

    with open(out / 'rewrites.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    med = lambda xs: sorted(xs)[len(xs) // 2]
    lo = sum(len(r['leak_old']) for r in rows); ln = sum(len(r['leak_new']) for r in rows)
    lines = [f'# Переписывание: {len(rows)} вопросов ({a.model}, 2026-12-06)', '',
             f'Слов (медиана): было {med([r["old_words"] for r in rows])} → стало {med([r["new_words"] for r in rows])}. '
             f'Латинских терминов из фрагмента в вопросах: было {lo} → стало {ln}. Стоимость ${spent[0]:.4f}.', '',
             'Отметь: **ок** — естественно и про то же; **смысл** — потеряна деталь, без которой ответ не тот; '
             '**странно** — всё ещё неестественно. Можно одной строкой: «все ок, кроме 4 — …».', '']
    for r in rows:
        lines += [f'{r["n"]}. [{r["type"]}]', f'   - было: {r["old"]}', f'   - **стало: {r["new"]}**',
                  f'   - оценка: ', '']
    (out / 'review.md').write_text('\n'.join(lines))
    print(f'done: {len(rows)} rows, ${spent[0]:.4f}, words {med([r["old_words"] for r in rows])}->'
          f'{med([r["new_words"] for r in rows])}, leaked terms {lo}->{ln}; {out}/review.md')


if __name__ == '__main__':
    main()
