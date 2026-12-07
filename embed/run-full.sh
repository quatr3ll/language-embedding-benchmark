#!/usr/bin/env bash
# Полный эмбеддинг корпуса тремя моделями по очереди. Журнал: full.log
# Запуск в фоне, переживает закрытие сессии: systemd-run --user --unit=embed-all bash embed/run-full.sh
cd "$(dirname "$0")"
exec >> full.log 2>&1
echo "=== старт $(date '+%F %T')"
# дождаться конца пробных прогонов, чтобы не делить видеокарту
while pgrep -f "embed.py .* --limit" >/dev/null; do sleep 10; done; sleep 15
while pgrep -f "embed.py .* --limit" >/dev/null; do sleep 10; done
echo "=== пересборка Python и нарезка $(date '+%T')"
( cd ../rag-corpus && venv/bin/python build_docs.py python && venv/bin/python chunk.py 400 ) || { echo "СБОЙ нарезки"; exit 1; }
# точность: пониженная, если на пробе она не дала NaN и совпала с полной (косинус > 0.999)
pick() { venv/bin/python - "$1" "$2" <<'PY'
import sys, json, numpy as np, os
m, lo = sys.argv[1:3]; b = os.path.join(os.environ.get("RAG_CORPUS_DIR", "data/rag-corpus"), "vectors", "")
try:
    if json.load(open(b + f"{m}-{lo}/meta.json"))["nan_rows"]: raise ValueError("nan")
    a = np.load(b + f"{m}-{lo}/vectors.npy").astype(np.float32); f = np.load(b + f"{m}-fp32/vectors.npy").astype(np.float32)
    c = float((a * f).sum(1).mean())
    print(lo if a.shape == f.shape and c > 0.999 else "fp32"); print(f"{m} {lo}: косинус к fp32 {c:.5f}", file=sys.stderr)
except Exception as e:
    print("fp32"); print(f"{m} {lo}: проба негодна ({e})", file=sys.stderr)
PY
}
for spec in granite:fp16 harrier:bf16 gemma:bf16; do
  m=${spec%%:*}; d=$(pick "$m" "${spec##*:}")
  echo "=== $m $d старт $(date '+%T')"
  venv/bin/python embed.py "$m" --dtype "$d" 2>"full-$m.err" | grep '^{' || { echo "СБОЙ $m"; tail -3 "full-$m.err"; }
  echo "=== $m конец $(date '+%T')"
done
echo "=== всё $(date '+%F %T')"; du -sh "${RAG_CORPUS_DIR:-data/rag-corpus}/vectors/"*
