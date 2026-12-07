#!/usr/bin/env python3
"""Замер скорости и памяти модели эмбеддингов на CPU.
Запуск: bench.py <папка модели> <onnx|ov> <относительный путь к файлу модели> <файл для векторов .npy>
Печатает одну строку JSON."""
import json, os, resource, sys, time, statistics
import numpy as np
from tokenizers import Tokenizer

mdir, backend, relpath, outnpy = sys.argv[1:5]

QUERIES = [
    "как включить службу systemd при загрузке",
    "почему не монтируется ntfs раздел после windows",
    "настройка zram в arch linux",
    "как посмотреть журнал службы за последний час",
    "pacman ошибка подписи ключа что делать",
    "how to enable a systemd service at boot",
    "btrfs snapshot rollback root filesystem",
    "set default kernel parameters in limine",
    "как пробросить порт в docker compose только на локальный адрес",
    "python venv не видит установленный пакет",
    "what does swappiness do with zram",
    "как узнать какой процесс занимает порт 8080",
]
DOCS = [
    "To start a unit at boot, use systemctl enable unit. This creates symlinks in /etc/systemd/system so that the unit is pulled in by the target it is WantedBy. Use systemctl enable --now unit to enable and start it immediately. To check whether a unit is enabled use systemctl is-enabled unit.",
    "If Windows is hibernated or Fast Startup is enabled, the NTFS file system is left in an unsafe state and the ntfs3 driver refuses to mount it read-write. Disable Fast Startup in Windows power settings, or mount the partition read-only with the ro option.",
    "zram creates a compressed block device in RAM. With zram-generator, create /etc/systemd/zram-generator.conf with a [zram0] section and set zram-size and compression-algorithm. The device is then used as swap with a high priority.",
    "journalctl -u unit --since '1 hour ago' shows messages of the specified unit from the last hour. Use -f to follow new messages, -b to show messages from the current boot and -p err to show only errors.",
    "If pacman reports that a signature is of unknown trust or a key is invalid, refresh the keyring: update the archlinux-keyring package first, then run pacman-key --init and pacman-key --populate. Corrupted packages in the cache should be removed.",
    "Btrfs snapshots are subvolumes sharing data with the original through copy-on-write. To roll back the root file system, boot from a snapshot, then replace the default subvolume with a writable snapshot of the desired state and reboot.",
    "Limine reads its configuration from limine.conf. Kernel parameters are set with the cmdline option of a boot entry. After changing the file no regeneration step is required, the configuration is read on the next boot.",
    "В Docker Compose порт публикуется строкой вида адрес:порт_хоста:порт_контейнера. Если указать 127.0.0.1:8080:80, сервис будет доступен только с самого сервера, а при указании адреса локальной сети — только из неё.",
    "Виртуальное окружение Python изолирует пакеты проекта. Если пакет не виден, обычно он установлен другим интерпретатором: нужно вызывать pip из самого окружения или активировать его перед установкой.",
    "Параметр vm.swappiness задаёт, насколько охотно ядро вытесняет страницы в подкачку. При подкачке в zram чтение из неё быстрое, поэтому значение выше 100 оправдано: ядро предпочитает сжимать анонимные страницы, а не сбрасывать файловый кэш.",
    "Чтобы узнать, какой процесс слушает порт, используйте ss -tlnp и отфильтруйте по номеру порта. В столбце с процессом будет имя программы и её идентификатор. Для UDP используйте ключ -u вместо -t.",
]
PAIRS = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 0), (6, 5), (7, 6), (8, 7), (9, 8), (10, 9), (11, 10)]  # запрос -> верный документ

tok = Tokenizer.from_file(os.path.join(mdir, "tokenizer.json"))
tok.no_padding()
tok.enable_truncation(max_length=512)

def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024

t0 = time.time()
path = os.path.join(mdir, relpath)
if backend == "onnx":
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    pick = out_names.index("sentence_embedding") if "sentence_embedding" in out_names else 0
    def run(feed):
        return sess.run(None, feed)[pick]
else:
    import openvino as ov
    core = ov.Core()
    comp = core.compile_model(path, "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": 4})
    in_names = [i.get_any_name() for i in comp.inputs]
    req = comp.create_infer_request()
    def run(feed):
        res = req.infer(feed)
        return next(iter(res.values()))
load_s = time.time() - t0
rss_load = rss_mb()

QP = os.environ.get("QPREFIX", "").replace("\\n", "\n")   # префикс запроса
DP = os.environ.get("DPREFIX", "")                          # префикс документа

def embed(text, prefix=""):
    enc = tok.encode(prefix + text)
    ids = np.array([enc.ids], dtype=np.int64)
    feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
    if "token_type_ids" in in_names:
        feed["token_type_ids"] = np.zeros_like(ids)
    feed = {k: v for k, v in feed.items() if k in in_names}
    out = np.asarray(run(feed))
    vec = out[0, 0] if out.ndim == 3 else out[0]   # CLS-пулинг, если модель отдаёт все токены
    return vec / np.linalg.norm(vec), len(enc.ids)

embed("прогрев")
embed(DOCS[0])

# запросы
qt, qtok, qv = [], [], []
for _ in range(3):
    for q in QUERIES:
        t = time.perf_counter(); v, n = embed(q, QP); qt.append(time.perf_counter() - t)
        qtok.append(n)
qv = np.stack([embed(q, QP)[0] for q in QUERIES])

# чанки ~400 токенов
long_docs = [(" ".join(DOCS[i:] + DOCS[:i]))for i in range(len(DOCS))]
tok.enable_truncation(max_length=400)
dt, dtok = [], []
for d in long_docs:
    t = time.perf_counter(); v, n = embed(d, DP); dt.append(time.perf_counter() - t); dtok.append(n)
tok.enable_truncation(max_length=512)
dv = np.stack([embed(d, DP)[0] for d in DOCS])

sims = qv @ dv.T
top1 = sum(int(np.argmax(sims[q]) == d) for q, d in PAIRS)
np.save(outnpy, np.concatenate([qv, dv]))

print(json.dumps({
    "model": os.path.basename(mdir.rstrip("/")), "backend": backend, "file": relpath,
    "dim": int(qv.shape[1]), "load_s": round(load_s, 1),
    "rss_after_load_mb": round(rss_load), "rss_peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    "query_tokens_avg": round(statistics.mean(qtok), 1),
    "query_ms_median": round(statistics.median(qt) * 1000, 1), "query_ms_max": round(max(qt) * 1000, 1),
    "chunk_tokens_avg": round(statistics.mean(dtok)),
    "chunk_s_median": round(statistics.median(dt), 2),
    "chunks_per_min": round(60 / statistics.median(dt), 1),
    "sanity_top1": f"{top1}/{len(PAIRS)}",
}, ensure_ascii=False))
