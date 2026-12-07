#!/usr/bin/env python3
"""A5 steps 2-3: draft Russian questions for fragments (drafter) and check them with a second model (checker).

decisions/2026-11-20-a4-annotation-design.md: drafter gpt-6.2-sol, checker kimi-k3.1-pro (streaming), quotas per type.
Resumable: finished rows are skipped. API errors are retried and never written as results.
Usage:
  python3 -I a5_api.py draft FRAGMENTS_JSON OUT_DIR [--model gpt-6.2-sol] [--limit N]
  python3 -I a5_api.py check OUT_DIR [--model kimi-k3.1-pro] [--limit N]
Outputs in OUT_DIR: drafts.jsonl (one row per fragment), checks.jsonl (one row per question), *.log
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request

API = 'https://apils.in/v1/chat/completions'
PRICES = Path.home() / 'ai-lab/reference/apilsin-models.json'
CAP = {'draft': 0.60, 'check': 1.20}     # USD per stage for this A5 run
# apils.in is not reachable through the local xray proxy (2026-11-20, SSL EOF); direct works. Bypass all proxies.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LOCK = threading.RLock()     # log() is called while the lock is held

EXAMPLES = """howto: Как в fish считать два слова с клавиатуры в разные переменные?
howto: как в .network для systemd-networkd задать шлюз, который встроенный dhcp-сервер будет отдавать клиентам?
howto: как подготовить uptime kuma к обновлению с v1 до v2? данные терять нельзя
error: Добавил приветствие в ~/.config/fish/config.fish, а оно теперь вылезает даже при запуске скриптов. Как оставить его только для обычной работы в терминале?
error: после обновления networkd ругается, что IPv6Token= в [Network] устарел. куда переносить эту настройку?
error: gitea embedded list **.tmpl в bash иногда выдаёт неправильный список, похоже звёздочки что-то ломают. как это исправить?
error: Почему llama.cpp не использует ядра SME, хотя процессор поддерживает SME и сборка с KleidiAI?
option: что делает read -U в fish и переживёт ли такая переменная перезапуск шелла?
concept: Чем в AUR пакет с суффиксом -git отличается от обычного пакета той же программы?
concept: Что означает KleidiAI CPU buffer в логе llama.cpp: это про размещение тензоров или про то, какими ядрами выполняются операции?
vague: Хочу поменять картинку на своём сервере с Гитеей, но не нахожу её среди файлов установки. Где взять оригинал и куда потом положить свою?
vague: в hyprland окошко от дополнения firefox открывается как обычное и ломает раскладку. как сделать, чтобы оно было поверх остальных, по центру, разумного размера и сразу активным?
vague: В Xray на клиенте выставил отправку побыстрее, а на сервере приём ограничен сильнее. Какая в итоге будет скорость от клиента к серверу?"""

DRAFT_PROMPT = """You help build a retrieval benchmark: a person types a question in Russian, and a search system must find
the English documentation fragment below. Write questions that a REAL Russian-speaking Linux user would type into a
search box or ask a chat assistant, whose answer is fully contained in this fragment.

Write exactly 2 questions, of these types: %(types)s.
Types:
- howto: wants to do something ("как сделать X")
- error: describes an observable symptom: an error/warning text, unexpected output or behaviour they saw. If the
  fragment contains an exact message, the user may paste it.
- option: what a specific flag / setting / parameter does, its default or units — always with the situation or reason
  that made them ask
- concept: what something is, or how two things differ
- vague: a newcomer describes the problem in their own words, WITHOUT any key term of the fragment
If the fragment really cannot support an assigned type, replace it with another type and say so in "assigned_type".

Rules:
- Start from what the user SEES or WANTS (a symptom, a log line, command output, a goal), not from the explanation
  the fragment gives. Never restate a sentence of the fragment as a question.
- One need per question: do not glue several facts ("units and default of X and Y").
- At most 2 identifiers (option names, functions, paths) copied from the fragment; the program name does not count.
- Natural Russian as people actually type: may be informal, lowercase, commands/option names in Latin letters.
  For desktop (GNOME/Ubuntu) screens, name UI items as a Russian-locale user sees them, or describe them.
- No "according to the text/document", no questions about the document itself, no yes/no trivia.
- The question must make sense without seeing the fragment (name the program if the user would).
- The two questions must ask about different things.
- If the fragment is junk (navigation, a bare list or table, release-note boilerplate with nothing a user would ask),
  return no questions and give "skip_reason".

Examples of the wanted style (other topics; do not reuse them):
%(examples)s

Return JSON only:
{"skip_reason": null, "questions": [{"assigned_type": "...", "type": "...", "question_ru": "...",
"answer_quote": "an EXACT substring of the fragment (English, up to 300 characters) that answers the question"}]}

Fragment (source: %(source)s, title: %(title)s):
<<<
%(text)s
>>>"""

CHECK_PROMPT = """You review one question for a retrieval benchmark. A Russian-speaking Linux user asks the question;
the benchmark claims the English documentation fragment below answers it. Be strict and literal.

Question (type claimed: %(type)s): %(question)s

Fragment (source: %(source)s, title: %(title)s):
<<<
%(text)s
>>>

Answer in JSON only:
{"answerable": "full" | "partial" | "no",      // does the fragment alone fully answer it? partial = only some of it
 "answer_quote": "exact English substring of the fragment with the answer, or empty",
 "restates_answer": true/false,   // the question is mostly a rephrasing of a fragment sentence, not a real user need
 "refers_to_document": true/false, // mentions "the text", "this guide", "in this scenario" etc.
 "compound": true/false,          // asks for several separate facts at once
 "type_ok": true/false,           // matches the claimed type (howto/error/option/concept/vague)
 "realistic": 1 | 2 | 3,          // 3 = a real user would plausibly write this; 1 = artificial
 "note": "one short sentence, only if something is wrong"}"""


def cost(model, usage):
    for m in json.loads(PRICES.read_text())['data']:
        if m['id'] == model:
            return (usage.get('prompt_tokens', 0) * m['input_price_per_million_tokens']
                    + usage.get('completion_tokens', 0) * m['output_price_per_million_tokens']) / 1e6
    raise KeyError(model)


def call(key, model, prompt):
    """Streaming chat call; the provider's proxy returns 504 on non-streamed answers over 60 s (2026-11-20)."""
    body = json.dumps({'model': model, 'messages': [{'role': 'user', 'content': prompt}],
                       'response_format': {'type': 'json_object'}, 'temperature': 0.7,
                       'stream': True, 'stream_options': {'include_usage': True}}).encode()
    req = urllib.request.Request(API, body, {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    t, parts, usage, served = time.time(), [], None, None
    with OPENER.open(req, timeout=120) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith('data:') or line == 'data: [DONE]':
                continue
            ev = json.loads(line[5:])
            served = ev.get('model') or served
            usage = ev.get('usage') or usage
            for ch in ev.get('choices', []):
                parts.append(ch.get('delta', {}).get('content') or '')
    text = ''.join(parts).strip()
    if not usage:
        raise TimeoutError('stream ended without usage (cost unknown)')
    if not text:
        raise TimeoutError('empty answer')
    return text, usage, served, time.time() - t


def parse(text):
    return json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip()))


def with_retries(key, model, prompt, tag, log):
    for attempt in range(5):
        try:
            text, usage, served, sec = call(key, model, prompt)
            return parse(text), text, usage, served, sec
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 402, 403):
                raise
            msg = f'HTTP {e.code}'
        except (TimeoutError, urllib.error.URLError, json.JSONDecodeError, ConnectionError) as e:
            msg = repr(e)[:120]
        log(f'{tag} {msg}, retry {attempt + 1}')
        time.sleep(5 * (attempt + 1))
    log(f'{tag} SKIPPED after retries (not recorded)')
    return None


def norm(s):
    return re.sub(r'[\s`*]+', ' ', s).strip().lower()


def run(stage, items, out_path, model, key, log, workers=4):
    """items: [(row_key, prompt, extra_dict)]; appends rows to out_path."""
    done = {json.loads(l)['key'] for l in out_path.open()} if out_path.exists() else set()
    spent = sum(json.loads(l)['cost_usd'] for l in out_path.open()) if out_path.exists() else 0.0
    todo = [it for it in items if it[0] not in done]
    log(f'{stage}: {len(todo)} to do, {len(done)} done, spent so far ${spent:.4f}')

    def one(it):
        nonlocal spent
        k, prompt, extra = it
        with LOCK:
            if spent > CAP[stage]:
                return
        res = with_retries(key, model, prompt, k, log)
        if res is None:
            return
        parsed, raw, usage, served, sec = res
        row = {'key': k, 'model': model, 'served_model': served, 'seconds': round(sec, 1), 'usage': usage,
               'cost_usd': cost(model, usage), 'parsed': parsed, 'raw': raw, **extra}
        with LOCK:
            spent += row['cost_usd']
            with out_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            log(f'{k} {sec:.0f}s ${row["cost_usd"]:.4f} total ${spent:.4f}')

    with ThreadPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(one, it) for it in todo]):
            f.result()
    if spent > CAP[stage]:
        raise SystemExit(f'cost cap ${CAP[stage]} reached: ${spent:.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['draft', 'check'])
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--model')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    for v in ('ALL_PROXY', 'all_proxy'):
        os.environ.pop(v, None)
    key = os.environ.get('APILSIN_KEY') or (Path.home() / '.config/apilsin/key.txt').read_text().strip()
    out = Path(a.paths[-1]); out.mkdir(parents=True, exist_ok=True)
    logf = (out / f'{a.stage}.log').open('a', encoding='utf-8')

    def log(msg):
        line = time.strftime('%H:%M:%S ') + msg
        with LOCK:
            print(line, flush=True); logf.write(line + '\n'); logf.flush()

    if a.stage == 'draft':
        frags = json.loads(Path(a.paths[0]).read_text())[:a.limit]
        (out / 'fragments.json').write_text(json.dumps(frags, ensure_ascii=False, indent=1))
        items = [(f['id'], DRAFT_PROMPT % {'types': ' and '.join(f['types']), 'examples': EXAMPLES,
                                           'source': f['source'], 'title': f['title'], 'text': f['text']},
                  {'chunk_id': f['id'], 'types': f['types']}) for f in frags]
        run('draft', items, out / 'drafts.jsonl', a.model or 'gpt-6.2-sol', key, log)
    else:
        frags = {f['id']: f for f in json.loads((out / 'fragments.json').read_text())}
        items = []
        for d in map(json.loads, (out / 'drafts.jsonl').open()):
            for i, q in enumerate(d['parsed'].get('questions') or []):
                f = frags[d['chunk_id']]
                items.append((f'{d["chunk_id"]}::{i}', CHECK_PROMPT % {
                    'type': q.get('type'), 'question': q.get('question_ru'), 'source': f['source'],
                    'title': f['title'], 'text': f['text']},
                    {'chunk_id': d['chunk_id'], 'q': i, 'question': q,
                     'quote_in_fragment': norm(q.get('answer_quote', ''))[:200] in norm(f['text'])}))
        items = items[:a.limit]
        run('check', items, out / 'checks.jsonl', a.model or 'kimi-k3.1-pro', key, log, workers=12)   # Kimi: 1-2 min per call


if __name__ == '__main__':
    main()
