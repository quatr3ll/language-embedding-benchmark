### nDCG@10

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9596 | 0.9491–0.9696 | 100.0% | 1–1 |
| Russian | 0.9025 | 0.8871–0.9172 | 0.0% | 2–2 |
| Slovak | 0.8647 | 0.8459–0.8826 | 0.0% | 3–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English − Russian | +0.0572 | +0.0460…+0.0691 | 124 / 761 / 15 | 0.0001 | 0.0003 ** |
| English − Slovak | +0.0950 | +0.0795…+0.1110 | 169 / 718 / 13 | 0.0001 | 0.0003 ** |
| Russian − Slovak | +0.0378 | +0.0232…+0.0522 | 135 / 687 / 78 | 0.0001 | 0.0003 ** |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.

### MRR@10

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9504 | 0.9379–0.9621 | 100.0% | 1–1 |
| Russian | 0.8806 | 0.8626–0.8980 | 0.0% | 2–2 |
| Slovak | 0.8378 | 0.8165–0.8583 | 0.0% | 3–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English − Russian | +0.0698 | +0.0560…+0.0840 | 124 / 761 / 15 | 0.0001 | 0.0003 ** |
| English − Slovak | +0.1126 | +0.0953…+0.1307 | 169 / 718 / 13 | 0.0001 | 0.0003 ** |
| Russian − Slovak | +0.0427 | +0.0261…+0.0599 | 135 / 687 / 78 | 0.0001 | 0.0003 ** |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.

### Recall@10

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9878 | 0.9800–0.9944 | 100.0% | 1–1 |
| Russian | 0.9689 | 0.9567–0.9800 | 0.0% | 2–2 |
| Slovak | 0.9489 | 0.9344–0.9622 | 0.0% | 3–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English − Russian | +0.0189 | +0.0100…+0.0289 | 18 / 881 / 1 | 0.0002 | 0.0004 ** |
| English − Slovak | +0.0389 | +0.0256…+0.0533 | 39 / 857 / 4 | 0.0001 | 0.0003 ** |
| Russian − Slovak | +0.0200 | +0.0067…+0.0344 | 30 / 858 / 12 | 0.0085 | 0.0085 ** |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.

### Recall@100

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| Russian | 0.9967 | 0.9922–1.0000 | 63.7% | 1–2 |
| English | 0.9956 | 0.9911–0.9989 | 36.3% | 1–2 |
| Slovak | 0.9878 | 0.9800–0.9944 | 0.0% | 3–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Russian − English | +0.0011 | -0.0000…+0.0033 | 1 / 899 / 0 | 1.0000 | 1.0000 |
| English − Slovak | +0.0078 | +0.0022…+0.0144 | 7 / 893 / 0 | 0.0159 | 0.0318 ** |
| Russian − Slovak | +0.0089 | +0.0033…+0.0156 | 8 / 892 / 0 | 0.0071 | 0.0213 ** |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.
