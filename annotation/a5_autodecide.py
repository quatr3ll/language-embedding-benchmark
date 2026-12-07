"""A5: разложить черновики по автопроверке Kimi без ручного просмотра всех 194.

Решение пользователя 2026-11-27 (ai-lab/decisions/2026-11-27-a5-review-by-sample.md):
- auto=reject  -> отклонить не глядя;
- auto=flag    -> принять, тип заменить на RETYPE (все 16 пометок — «тип не совпадает»);
- auto=ok      -> принять; пользователь проверяет случайную выборку SAMPLE_N (по типам пропорционально).
  Если в выборке плохих > MAX_BAD, принятие всех ok отменяется и порядок пересматривается.

Пишет в run-папку:
  auto-decisions.json  — {qid: {verdict, type, orig_type, by}}
  review-sample.json   — элементы выборки для страницы проверки (публикуется как review.json)
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "a5" / "run1")
SEED = 20261127
SAMPLE_N = 20
MAX_BAD = 2

# Тип по смыслу вопроса и заметке Kimi; проставлен Claude вручную 2026-11-27.
RETYPE = {
    "q022": "howto", "q023": "howto", "q024": "option", "q025": "option",
    "q026": "howto", "q027": "howto", "q028": "howto", "q029": "howto",
    "q030": "option", "q031": "howto", "q032": "concept", "q033": "concept",
    "q034": "howto", "q035": "option", "q036": "howto", "q037": "howto",
}


def main():
    items = json.loads((RUN / "review-published.json").read_text())
    flags = {q["qid"] for q in items if q["auto"] == "flag"}
    assert flags == set(RETYPE), f"пометки не совпали с RETYPE: {sorted(flags ^ set(RETYPE))}"

    dec = {}
    for q in items:
        a, t = q["auto"], q["type"]
        if a == "reject":
            dec[q["qid"]] = {"verdict": "reject", "type": t, "orig_type": t, "by": "auto-reject"}
        elif a == "flag":
            dec[q["qid"]] = {"verdict": "accept", "type": RETYPE[q["qid"]], "orig_type": t, "by": "flag-retyped"}
        else:
            dec[q["qid"]] = {"verdict": "accept", "type": t, "orig_type": t, "by": "auto-ok-pending-sample"}

    # Пропорциональная выборка по типам среди ok (метод наибольших остатков).
    ok = defaultdict(list)
    for q in items:
        if q["auto"] == "ok":
            ok[q["type"]].append(q)
    total = sum(len(v) for v in ok.values())
    raw = {t: SAMPLE_N * len(v) / total for t, v in ok.items()}
    quota = {t: int(r) for t, r in raw.items()}
    for t in sorted(raw, key=lambda t: raw[t] - quota[t], reverse=True)[: SAMPLE_N - sum(quota.values())]:
        quota[t] += 1
    rng = random.Random(SEED)
    sample = []
    for t in sorted(ok):
        sample += rng.sample(sorted(ok[t], key=lambda q: q["qid"]), quota[t])
    sample.sort(key=lambda q: q["qid"])
    for q in sample:
        dec[q["qid"]]["in_sample"] = True

    (RUN / "auto-decisions.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1))
    (RUN / "review-sample.json").write_text(json.dumps(sample, ensure_ascii=False))
    acc = [d for d in dec.values() if d["verdict"] == "accept"]
    print("выборка:", quota, "->", [q["qid"] for q in sample])
    print("принято:", len(acc), "отклонено:", len(dec) - len(acc))
    print("типы принятых:", dict(Counter(d["type"] for d in acc)))


if __name__ == "__main__":
    main()
