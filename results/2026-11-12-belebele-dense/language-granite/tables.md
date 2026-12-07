### nDCG@10

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9312 | 0.9176–0.9442 | 100.0% | 1–1 |
| Slovak | 0.8450 | 0.8249–0.8649 | 0.0% | 2–3 |
| Russian | 0.8446 | 0.8254–0.8634 | 0.0% | 2–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English − Russian | +0.0866 | +0.0715…+0.1018 | 178 / 697 / 25 | 0.0001 | 0.0003 ** |
| English − Slovak | +0.0862 | +0.0710…+0.1019 | 161 / 716 / 23 | 0.0001 | 0.0003 ** |
| Slovak − Russian | +0.0005 | -0.0171…+0.0175 | 125 / 647 / 128 | 0.9571 | 0.9571 |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.

### MRR@10

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9168 | 0.9010–0.9322 | 100.0% | 1–1 |
| Slovak | 0.8199 | 0.7978–0.8421 | 0.0% | 2–3 |
| Russian | 0.8149 | 0.7922–0.8365 | 0.0% | 2–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English − Russian | +0.1019 | +0.0844…+0.1199 | 178 / 697 / 25 | 0.0001 | 0.0003 ** |
| English − Slovak | +0.0969 | +0.0799…+0.1145 | 161 / 716 / 23 | 0.0001 | 0.0003 ** |
| Slovak − Russian | +0.0050 | -0.0146…+0.0251 | 125 / 647 / 128 | 0.6203 | 0.6203 |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.

### Recall@10

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9756 | 0.9644–0.9856 | 100.0% | 1–1 |
| Russian | 0.9356 | 0.9189–0.9511 | 0.0% | 2–3 |
| Slovak | 0.9244 | 0.9067–0.9411 | 0.0% | 2–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English − Russian | +0.0400 | +0.0267…+0.0544 | 38 / 860 / 2 | 0.0001 | 0.0003 ** |
| English − Slovak | +0.0511 | +0.0356…+0.0678 | 50 / 846 / 4 | 0.0001 | 0.0003 ** |
| Russian − Slovak | +0.0111 | -0.0067…+0.0289 | 37 / 836 / 27 | 0.2584 | 0.2584 |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.

### Recall@100

| Model | Mean | 95% CI | P(rank 1) | 95% rank range |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9967 | 0.9922–1.0000 | 97.7% | 1–1 |
| Russian | 0.9922 | 0.9856–0.9978 | 2.3% | 2–3 |
| Slovak | 0.9878 | 0.9800–0.9944 | 0.0% | 2–3 |

| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English − Russian | +0.0044 | +0.0000…+0.0100 | 5 / 894 / 1 | 0.2124 | 0.4248 |
| English − Slovak | +0.0089 | +0.0033…+0.0156 | 8 / 892 / 0 | 0.0099 | 0.0297 ** |
| Russian − Slovak | +0.0044 | -0.0022…+0.0111 | 7 / 890 / 3 | 0.3511 | 0.4248 |

`**` = Holm-adjusted p < 0.05 across the 3 pairs of this metric.
