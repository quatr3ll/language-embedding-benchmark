### nDCG@10

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9580 | 0.9476–0.9678 | 100.0% | 1–1 |
| Russian | 0.8735 | 0.8556–0.8910 | 0.0% | 2–3 |
| Slovak | 0.8628 | 0.8436–0.8810 | 0.0% | 2–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English − Russian | +0.0845 | +0.0698…+0.0998 | 157 / 723 / 20 | 0.0001 | 0.0003 ** |
| English − Slovak | +0.0951 | +0.0792…+0.1118 | 173 / 702 / 25 | 0.0001 | 0.0003 ** |
| Russian − Slovak | +0.0106 | -0.0062…+0.0271 | 134 / 663 / 103 | 0.2100 | 0.2100 |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.

### MRR@10

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9471 | 0.9345–0.9589 | 100.0% | 1–1 |
| Russian | 0.8473 | 0.8267–0.8673 | 0.0% | 2–3 |
| Slovak | 0.8371 | 0.8159–0.8577 | 0.0% | 2–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English − Russian | +0.0997 | +0.0824…+0.1177 | 157 / 723 / 20 | 0.0001 | 0.0003 ** |
| English − Slovak | +0.1100 | +0.0914…+0.1287 | 173 / 702 / 25 | 0.0001 | 0.0003 ** |
| Russian − Slovak | +0.0103 | -0.0085…+0.0286 | 134 / 663 / 103 | 0.2881 | 0.2881 |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.

### Recall@10

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9911 | 0.9844–0.9967 | 100.0% | 1–1 |
| Russian | 0.9544 | 0.9400–0.9678 | 0.0% | 2–3 |
| Slovak | 0.9433 | 0.9278–0.9578 | 0.0% | 2–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English − Russian | +0.0367 | +0.0256…+0.0500 | 33 / 867 / 0 | 0.0001 | 0.0003 ** |
| English − Slovak | +0.0478 | +0.0333…+0.0622 | 44 / 855 / 1 | 0.0001 | 0.0003 ** |
| Russian − Slovak | +0.0111 | -0.0056…+0.0278 | 33 / 844 / 23 | 0.2330 | 0.2330 |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.

### Recall@100

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| Russian | 0.9978 | 0.9944–1.0000 | 60.8% | 1–2 |
| English | 0.9967 | 0.9922–1.0000 | 39.2% | 1–2 |
| Slovak | 0.9933 | 0.9878–0.9978 | 0.0% | 3–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Russian − English | +0.0011 | -0.0022…+0.0056 | 2 / 897 / 1 | 1.0000 | 1.0000 |
| English − Slovak | +0.0033 | +0.0000…+0.0078 | 3 / 897 / 0 | 0.2502 | 0.6461 |
| Russian − Slovak | +0.0044 | +0.0000…+0.0100 | 5 / 894 / 1 | 0.2154 | 0.6461 |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.
