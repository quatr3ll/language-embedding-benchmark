# Offline retrieval comparison

**Weak document-topic labels, NOT human chunk-level qrels.** A hit only means a retrieved chunk belongs to a named document/path subtree; it does not prove that the chunk answers the query. Unnamed documents may also be useful. English/Russian pairs are dependent; no significance claims or tuned winner.

Negatives are presumed out-of-domain probes, not exhaustively judged empty answer sets. They are excluded from MRR/hit metrics. Cosine is uncalibrated; no universal retrieval/rejection floor is inferred.

RRF: k=60, fixed candidate pool per retriever, 1-based ranks; weighted variants use dense/BM25 weights 0.75/0.25 and 0.25/0.75. FTS5 Unicode61 OR tokens, no translation, stemming or stopword removal. Rankings and metrics are at chunk level; multiple chunks from one document may occupy top positions.

| Model | Variant | n | MRR@10 | hit@1 | hit@5 | hit@10 |
|---|---|---:|---:|---:|---:|---:|
| granite | dense | 30 | 0.6692 | 0.5333 | 0.9000 | 0.9333 |
| granite | bm25 | 30 | 0.5659 | 0.4667 | 0.7000 | 0.7333 |
| granite | rrf_50_50 | 30 | 0.6583 | 0.5000 | 0.9000 | 0.9333 |
| granite | rrf_75_25 | 30 | 0.7056 | 0.6000 | 0.9000 | 0.9333 |
| granite | rrf_25_75 | 30 | 0.6028 | 0.5333 | 0.7333 | 0.7333 |
| harrier | dense | 30 | 0.5124 | 0.3333 | 0.7000 | 0.9333 |
| harrier | bm25 | 30 | 0.5659 | 0.4667 | 0.7000 | 0.7333 |
| harrier | rrf_50_50 | 30 | 0.5222 | 0.3667 | 0.7000 | 0.8667 |
| harrier | rrf_75_25 | 30 | 0.5003 | 0.3333 | 0.7667 | 0.8667 |
| harrier | rrf_25_75 | 30 | 0.5150 | 0.4000 | 0.7000 | 0.7333 |
| gemma | dense | 30 | 0.7889 | 0.6667 | 0.9333 | 1.0000 |
| gemma | bm25 | 30 | 0.5659 | 0.4667 | 0.7000 | 0.7333 |
| gemma | rrf_50_50 | 30 | 0.6418 | 0.5000 | 0.8000 | 0.9333 |
| gemma | rrf_75_25 | 30 | 0.7372 | 0.6333 | 0.9667 | 0.9667 |
| gemma | rrf_25_75 | 30 | 0.5948 | 0.5333 | 0.7000 | 0.7333 |
