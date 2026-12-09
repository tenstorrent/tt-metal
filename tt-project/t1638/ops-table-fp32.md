# Task 1638: per-op replay of the attention half with the fp32 attention arm on, beside the base arm

Forward 0, seed 42, HyperFlow Flash, 4 s hedgehog start-picture request, 107 frames, 1344x768. Device dumps on the
project host's galaxy (blx04): fp32 arm job 462 (arm O with T1608_SDPA_FP32=1: fp32_dest_acc_en on the ring SDPA,
(q, k) chunks 128x512), base arm job 437 (task 1623). CPU replay with the authors' code in float32 and bf16 on the
device's own inputs, on f201's host CPUs; every 8th packed row (4362 of 34892: 4158 video, 45 audio, 159 text).
'own' = error at the op's own output, % of the float32 op on the same input. 'adds' = what the op adds at the
attention half's output, % of the float32 half on the device's x.

## Device block 0 (authors' block 0)

### Error at each op's own output, %

| op output | device, base arm | device, fp32 arm | authors' bf16 (base arm's inputs) | authors' bf16 (fp32 arm's inputs) |
|---|---|---|---|---|
| a n1 | 0.554 | 0.554 | 0.501 | 0.501 |
| b q | 0.166 | 0.166 | 0.165 | 0.165 |
| b k | 0.168 | 0.168 | 0.167 | 0.167 |
| b v | 0.167 | 0.167 | 0.166 | 0.166 |
| c qn | 0.238 | 0.238 | 0.300 | 0.300 |
| c kn | 0.239 | 0.239 | 0.300 | 0.300 |
| d att | 2.246 | 0.928 | 0.170 | 0.170 |
| e out | 0.578 | 0.583 | - | - |
| e gate | 0.229 | 0.229 | - | - |

### video rows (4158): the half on the device 1.779 % (base arm) and 0.912 % (fp32 arm); in the authors' bf16 0.451 % and 0.451 %

| op | base arm: device adds % | fp32 arm: device adds % | bf16 adds % (fp32 arm's inputs) | fp32 arm: ratio to bf16 | fp32 arm: share of the device's squared error | fp32 arm: share of the extra over bf16 |
|---|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.268 | 0.268 | 0.170 | 1.58 | 10.9 % | 9.9 % |
| b to_q/to_k/to_v | 0.048 | 0.048 | 0.047 | 1.01 | 0.3 % | 0.0 % |
| c RMSNorm + rotary | 0.218 | 0.218 | 0.279 | 0.78 | 7.3 % | -7.0 % |
| d attention (SDPA) | 1.690 | 0.451 | 0.044 | 10.32 | 31.0 % | 46.6 % |
| e to_out + gated residual | 0.576 | 0.575 | 0.335 | 1.72 | 50.4 % | 50.5 % |

### audio rows (45): the half on the device 1.902 % (base arm) and 1.415 % (fp32 arm); in the authors' bf16 0.340 % and 0.340 %

| op | base arm: device adds % | fp32 arm: device adds % | bf16 adds % (fp32 arm's inputs) | fp32 arm: ratio to bf16 | fp32 arm: share of the device's squared error | fp32 arm: share of the extra over bf16 |
|---|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.174 | 0.174 | 0.059 | 2.93 | 2.9 % | 2.9 % |
| b to_q/to_k/to_v | 0.032 | 0.032 | 0.029 | 1.08 | 0.1 % | 0.0 % |
| c RMSNorm + rotary | 0.269 | 0.269 | 0.169 | 1.60 | 6.9 % | 4.7 % |
| d attention (SDPA) | 2.424 | 0.730 | 0.029 | 25.30 | 50.6 % | 56.6 % |
| e to_out + gated residual | 0.654 | 0.646 | 0.282 | 2.29 | 39.6 % | 35.9 % |

### text rows (159): the half on the device 0.705 % (base arm) and 1.016 % (fp32 arm); in the authors' bf16 0.335 % and 0.335 %

| op | base arm: device adds % | fp32 arm: device adds % | bf16 adds % (fp32 arm's inputs) | fp32 arm: ratio to bf16 | fp32 arm: share of the device's squared error | fp32 arm: share of the extra over bf16 |
|---|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.135 | 0.135 | 0.053 | 2.53 | 2.7 % | 2.7 % |
| b to_q/to_k/to_v | 0.024 | 0.024 | 0.024 | 0.98 | 0.1 % | -0.0 % |
| c RMSNorm + rotary | 0.113 | 0.113 | 0.062 | 1.84 | 1.9 % | 1.6 % |
| d attention (SDPA) | 0.606 | 0.520 | 0.025 | 20.84 | 40.1 % | 47.8 % |
| e to_out + gated residual | 0.589 | 0.609 | 0.318 | 1.92 | 55.2 % | 47.9 % |

### all rows (4362): the half on the device 1.635 % (base arm) and 0.934 % (fp32 arm); in the authors' bf16 0.431 % and 0.431 %

| op | base arm: device adds % | fp32 arm: device adds % | bf16 adds % (fp32 arm's inputs) | fp32 arm: ratio to bf16 | fp32 arm: share of the device's squared error | fp32 arm: share of the extra over bf16 |
|---|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.248 | 0.248 | 0.155 | 1.60 | 9.3 % | 8.2 % |
| b to_q/to_k/to_v | 0.044 | 0.044 | 0.044 | 1.01 | 0.3 % | 0.0 % |
| c RMSNorm + rotary | 0.203 | 0.203 | 0.253 | 0.80 | 6.2 % | -4.9 % |
| d attention (SDPA) | 1.550 | 0.466 | 0.041 | 11.40 | 32.9 % | 46.9 % |
| e to_out + gated residual | 0.578 | 0.582 | 0.332 | 1.75 | 51.3 % | 49.8 % |

q, k channel layout mapping used: inverse of the device permutation (fit % inverse of the device permutation: 0.166, none: 132.412, device permutation: 131.839)

## Device block 24 (authors' block 27)

### Error at each op's own output, %

| op output | device, base arm | device, fp32 arm | authors' bf16 (base arm's inputs) | authors' bf16 (fp32 arm's inputs) |
|---|---|---|---|---|
| a n1 | 0.290 | 0.290 | 0.337 | 0.337 |
| b q | 0.167 | 0.167 | 0.166 | 0.166 |
| b k | 0.167 | 0.167 | 0.166 | 0.166 |
| b v | 0.169 | 0.169 | 0.166 | 0.166 |
| c qn | 0.233 | 0.233 | 0.274 | 0.274 |
| c kn | 0.233 | 0.233 | 0.275 | 0.275 |
| d att | 2.499 | 1.515 | 0.169 | 0.169 |
| e out | 0.361 | 0.360 | - | - |
| e gate | 0.188 | 0.188 | - | - |

### video rows (4158): the half on the device 0.773 % (base arm) and 0.638 % (fp32 arm); in the authors' bf16 0.265 % and 0.265 %

| op | base arm: device adds % | fp32 arm: device adds % | bf16 adds % (fp32 arm's inputs) | fp32 arm: ratio to bf16 | fp32 arm: share of the device's squared error | fp32 arm: share of the extra over bf16 |
|---|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.070 | 0.071 | 0.073 | 0.97 | 1.6 % | -0.1 % |
| b to_q/to_k/to_v | 0.037 | 0.037 | 0.036 | 1.01 | 0.4 % | 0.0 % |
| c RMSNorm + rotary | 0.093 | 0.094 | 0.096 | 0.97 | 2.8 % | -0.2 % |
| d attention (SDPA) | 0.651 | 0.389 | 0.036 | 10.76 | 49.3 % | 63.0 % |
| e to_out + gated residual | 0.377 | 0.375 | 0.228 | 1.65 | 45.8 % | 37.3 % |

### audio rows (45): the half on the device 0.220 % (base arm) and 0.216 % (fp32 arm); in the authors' bf16 0.139 % and 0.146 %

| op | base arm: device adds % | fp32 arm: device adds % | bf16 adds % (fp32 arm's inputs) | fp32 arm: ratio to bf16 | fp32 arm: share of the device's squared error | fp32 arm: share of the extra over bf16 |
|---|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.034 | 0.031 | 0.031 | 1.00 | 2.3 % | 0.0 % |
| b to_q/to_k/to_v | 0.016 | 0.017 | 0.019 | 0.90 | 0.6 % | -0.3 % |
| c RMSNorm + rotary | 0.023 | 0.036 | 0.023 | 1.57 | 2.9 % | 3.3 % |
| d attention (SDPA) | 0.178 | 0.113 | 0.011 | 10.35 | 29.1 % | 54.2 % |
| e to_out + gated residual | 0.165 | 0.169 | 0.136 | 1.24 | 65.1 % | 42.8 % |

### text rows (159): the half on the device 0.266 % (base arm) and 0.266 % (fp32 arm); in the authors' bf16 0.141 % and 0.140 %

| op | base arm: device adds % | fp32 arm: device adds % | bf16 adds % (fp32 arm's inputs) | fp32 arm: ratio to bf16 | fp32 arm: share of the device's squared error | fp32 arm: share of the extra over bf16 |
|---|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.034 | 0.034 | 0.036 | 0.94 | 2.0 % | -0.4 % |
| b to_q/to_k/to_v | 0.015 | 0.015 | 0.014 | 1.02 | 0.4 % | 0.0 % |
| c RMSNorm + rotary | 0.028 | 0.028 | 0.023 | 1.24 | 1.4 % | 0.7 % |
| d attention (SDPA) | 0.222 | 0.169 | 0.017 | 10.00 | 48.8 % | 70.7 % |
| e to_out + gated residual | 0.167 | 0.166 | 0.127 | 1.31 | 47.4 % | 29.0 % |

### all rows (4362): the half on the device 0.738 % (base arm) and 0.611 % (fp32 arm); in the authors' bf16 0.256 % and 0.255 %

| op | base arm: device adds % | fp32 arm: device adds % | bf16 adds % (fp32 arm's inputs) | fp32 arm: ratio to bf16 | fp32 arm: share of the device's squared error | fp32 arm: share of the extra over bf16 |
|---|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.068 | 0.068 | 0.070 | 0.97 | 1.6 % | -0.1 % |
| b to_q/to_k/to_v | 0.035 | 0.035 | 0.035 | 1.01 | 0.4 % | 0.0 % |
| c RMSNorm + rotary | 0.089 | 0.089 | 0.091 | 0.98 | 2.8 % | -0.2 % |
| d attention (SDPA) | 0.621 | 0.373 | 0.035 | 10.74 | 49.2 % | 63.1 % |
| e to_out + gated residual | 0.361 | 0.360 | 0.220 | 1.64 | 45.9 % | 37.2 % |

q, k channel layout mapping used: inverse of the device permutation (fit % inverse of the device permutation: 0.167, none: 124.829, device permutation: 124.503)
