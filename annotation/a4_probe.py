#!/usr/bin/env python3
"""A4 probe: the same question-drafting prompt on a few corpus chunks, several API drafters.

Output is for the user to pick a question style and a drafter; nothing here is a benchmark result.
Resumable: finished (model, chunk) rows are skipped. Errors are recorded and raised, never scored.
Usage: python3 -I a4_probe.py CHUNKS_JSON OUT_DIR MODEL [MODEL ...]
"""
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

API = 'https://apils.in/v1/chat/completions'
PRICES = Path.home() / 'ai-lab/reference/apilsin-models.json'
MAX_COST = 0.30  # USD for the whole probe

PROMPT = """You help build a retrieval benchmark: a person types a question in Russian, and a search system must
find the English documentation fragment below. Write questions that a REAL Russian-speaking Linux user would
type into a search box or ask a chat assistant, whose answer is fully contained in this fragment.

Question types (use only types this fragment really supports; at most one question per type; 3 questions total):
- howto: wants to do something ("как сделать X")
- error: pastes or paraphrases an error / warning / unexpected behaviour they saw
- option: asks what a specific flag / setting / parameter does, its default or units
- concept: asks what something is or how two things differ
- vague: a newcomer describes the problem in their own words, without knowing the key term from the fragment

Rules:
- Natural Russian as people actually type: may be informal, lowercase, commands/option names in Latin letters.
- Do NOT copy the fragment's phrasing; for "vague" avoid its key terms entirely.
- No "according to the text/document", no questions about the document itself, no yes/no trivia.
- The question must make sense without seeing the fragment (name the program if the user would).
- If the fragment is junk (only a list, a table of numbers, navigation), return an empty list.

Return JSON only: {"questions": [{"type": "...", "question_ru": "...", "answer_in_fragment": "short quote or paraphrase",
"fragment_terms_used": ["words from the fragment that also appear in the question"]}]}

Fragment (source: %(source)s, title: %(title)s):
<<<
%(text)s
>>>"""


def cost(model, usage):
    for m in json.loads(PRICES.read_text())['data']:
        if m['id'] == model:
            return (usage.get('prompt_tokens', 0) * m['input_price_per_million_tokens']
                    + usage.get('completion_tokens', 0) * m['output_price_per_million_tokens']) / 1e6
    raise KeyError(model)


def call(key, model, prompt):
    # Streaming: the provider's proxy returns 504 on non-streamed answers that take over 60 s (2026-11-20).
    body = json.dumps({'model': model, 'messages': [{'role': 'user', 'content': prompt}],
                       'response_format': {'type': 'json_object'},
                       'stream': True, 'stream_options': {'include_usage': True}}).encode()
    req = urllib.request.Request(API, body, {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    t, parts, usage, served = time.time(), [], None, None
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith('data:') or line == 'data: [DONE]': continue
            ev = json.loads(line[5:])
            served = ev.get('model') or served
            usage = ev.get('usage') or usage
            for ch in ev.get('choices', []): parts.append(ch.get('delta', {}).get('content') or '')
    if not usage: raise TimeoutError(f'{model}: stream ended without usage (cost unknown)')
    if not ''.join(parts).strip(): raise TimeoutError(f'{model}: empty answer')
    return {'model': served, 'usage': usage, 'choices': [{'message': {'content': ''.join(parts)}}]}, time.time() - t


def main():
    chunks, out, models = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), sys.argv[3:]
    for v in ('ALL_PROXY', 'all_proxy'): os.environ.pop(v, None)
    key = os.environ.get('APILSIN_KEY') or (Path.home() / '.config/apilsin/key.txt').read_text().strip()
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / 'rows.jsonl'
    done = {(r['model'], r['chunk_id']) for r in map(json.loads, rows_path.open())} if rows_path.exists() else set()
    spent = sum(r['cost_usd'] for r in map(json.loads, rows_path.open())) if rows_path.exists() else 0.0
    for model in models:
        for c in chunks:
            if (model, c['id']) in done: continue
            if spent > MAX_COST: raise SystemExit(f'cost cap {MAX_COST} reached: {spent:.4f}')
            d = None
            for attempt in range(4):
                try:
                    d, sec = call(key, model, PROMPT % {'source': c['source'], 'title': c['title'], 'text': c['text']})
                    break
                except urllib.error.HTTPError as e:
                    if e.code in (402, 401, 400): raise
                    print(f'{model} {c["id"]} HTTP {e.code}, retry {attempt + 1}', flush=True); time.sleep(10 * (attempt + 1))
                except (TimeoutError, urllib.error.URLError) as e:
                    print(f'{model} {c["id"]} {e!r}, retry {attempt + 1}', flush=True); time.sleep(10 * (attempt + 1))
            if d is None:
                print(f'{model} {c["id"]} SKIPPED after retries (not recorded)', flush=True); continue
            msg, usage = d['choices'][0]['message'], d.get('usage', {})
            content = msg.get('content') or ''
            try: parsed = json.loads(content.strip().removeprefix('```json').removesuffix('```'))
            except json.JSONDecodeError: parsed = None
            row = {'model': model, 'served_model': d.get('model'), 'chunk_id': c['id'], 'seconds': round(sec, 1),
                   'usage': usage, 'cost_usd': cost(model, usage), 'parsed': parsed, 'raw': content}
            spent += row['cost_usd']
            with rows_path.open('a', encoding='utf-8') as f: f.write(json.dumps(row, ensure_ascii=False) + '\n')
            n = len(parsed['questions']) if parsed else 'PARSE-FAIL'
            print(f'{model} {c["id"]} {sec:.0f}s q={n} ${row["cost_usd"]:.4f} total ${spent:.4f}', flush=True)


if __name__ == '__main__': main()
