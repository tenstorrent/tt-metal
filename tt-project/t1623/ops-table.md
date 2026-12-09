# Task 1623 Step C: per-op replay of the attention half (forward 0, seed 42, base arm; device dump blx04 job 437; CPU replay on f201, authors' code float32 and bf16 on the device's own inputs; every 8th packed row)

## Device block 0 (authors' block 0), 4362 query rows of 34892, forward 0, seed 42

### video rows (4158): the half on the device 1.779 %, in the authors' bf16 0.451 % (ops summed in squares: 1.819 % and 0.473 %)

| op | device adds % | bf16 adds % | ratio | share of the device's squared error | share of the extra over bf16 |
|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.268 | 0.170 | 1.58 | 2.2 % | 1.4 % |
| b to_q/to_k/to_v | 0.048 | 0.047 | 1.01 | 0.1 % | 0.0 % |
| c RMSNorm + rotary | 0.218 | 0.279 | 0.78 | 1.4 % | -1.0 % |
| d attention (SDPA) | 1.690 | 0.044 | 38.65 | 86.3 % | 92.5 % |
| e to_out + gated residual | 0.576 | 0.336 | 1.71 | 10.0 % | 7.1 % |

### audio rows (45): the half on the device 1.902 %, in the authors' bf16 0.340 % (ops summed in squares: 2.531 % and 0.335 %)

| op | device adds % | bf16 adds % | ratio | share of the device's squared error | share of the extra over bf16 |
|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.174 | 0.059 | 2.93 | 0.5 % | 0.4 % |
| b to_q/to_k/to_v | 0.032 | 0.029 | 1.08 | 0.0 % | 0.0 % |
| c RMSNorm + rotary | 0.269 | 0.169 | 1.60 | 1.1 % | 0.7 % |
| d attention (SDPA) | 2.424 | 0.029 | 84.00 | 91.7 % | 93.3 % |
| e to_out + gated residual | 0.654 | 0.280 | 2.33 | 6.7 % | 5.5 % |

### text rows (159): the half on the device 0.705 %, in the authors' bf16 0.335 % (ops summed in squares: 0.864 % and 0.329 %)

| op | device adds % | bf16 adds % | ratio | share of the device's squared error | share of the extra over bf16 |
|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.135 | 0.053 | 2.53 | 2.4 % | 2.4 % |
| b to_q/to_k/to_v | 0.024 | 0.024 | 0.98 | 0.1 % | -0.0 % |
| c RMSNorm + rotary | 0.113 | 0.062 | 1.84 | 1.7 % | 1.4 % |
| d attention (SDPA) | 0.606 | 0.025 | 24.31 | 49.3 % | 57.6 % |
| e to_out + gated residual | 0.589 | 0.317 | 1.86 | 46.5 % | 38.6 % |

### all rows (4362): the half on the device 1.635 %, in the authors' bf16 0.431 % (ops summed in squares: 1.686 % and 0.449 %)

| op | device adds % | bf16 adds % | ratio | share of the device's squared error | share of the extra over bf16 |
|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.248 | 0.155 | 1.60 | 2.2 % | 1.4 % |
| b to_q/to_k/to_v | 0.044 | 0.044 | 1.01 | 0.1 % | 0.0 % |
| c RMSNorm + rotary | 0.203 | 0.253 | 0.80 | 1.5 % | -0.9 % |
| d attention (SDPA) | 1.550 | 0.041 | 37.94 | 84.5 % | 90.9 % |
| e to_out + gated residual | 0.578 | 0.332 | 1.74 | 11.8 % | 8.5 % |

Error at each op's own output, % of the float32 op output on the same input: a n1 device 0.554, b q device 0.166, b k device 0.168, b v device 0.167, c qn device 0.238, c kn device 0.239, d att device 2.246, e out device 0.578, e gate device 0.229, a n1 bf16 0.501, b q bf16 0.165, b k bf16 0.167, b v bf16 0.166, c qn bf16 0.300, c kn bf16 0.300, d att bf16 0.170

q, k channel layout mapping used: inverse of the device permutation (fit % {'inverse of the device permutation': 0.1664171533490989, 'none': 132.4115082595951, 'device permutation': 131.83907121998305})

## Device block 24 (authors' block 27), 4362 query rows of 34892, forward 0, seed 42

### video rows (4158): the half on the device 0.773 %, in the authors' bf16 0.265 % (ops summed in squares: 0.762 % and 0.262 %)

| op | device adds % | bf16 adds % | ratio | share of the device's squared error | share of the extra over bf16 |
|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.070 | 0.073 | 0.96 | 0.9 % | -0.1 % |
| b to_q/to_k/to_v | 0.037 | 0.037 | 1.01 | 0.2 % | 0.0 % |
| c RMSNorm + rotary | 0.093 | 0.096 | 0.97 | 1.5 % | -0.1 % |
| d attention (SDPA) | 0.651 | 0.036 | 17.98 | 73.0 % | 82.5 % |
| e to_out + gated residual | 0.377 | 0.227 | 1.66 | 24.4 % | 17.7 % |

### audio rows (45): the half on the device 0.220 %, in the authors' bf16 0.139 % (ops summed in squares: 0.247 % and 0.147 %)

| op | device adds % | bf16 adds % | ratio | share of the device's squared error | share of the extra over bf16 |
|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.034 | 0.030 | 1.10 | 1.8 % | 0.5 % |
| b to_q/to_k/to_v | 0.016 | 0.016 | 0.98 | 0.4 % | -0.0 % |
| c RMSNorm + rotary | 0.023 | 0.024 | 0.95 | 0.8 % | -0.1 % |
| d attention (SDPA) | 0.178 | 0.011 | 16.63 | 51.8 % | 80.2 % |
| e to_out + gated residual | 0.165 | 0.141 | 1.18 | 45.0 % | 19.5 % |

### text rows (159): the half on the device 0.266 %, in the authors' bf16 0.141 % (ops summed in squares: 0.282 % and 0.134 %)

| op | device adds % | bf16 adds % | ratio | share of the device's squared error | share of the extra over bf16 |
|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.034 | 0.037 | 0.93 | 1.5 % | -0.3 % |
| b to_q/to_k/to_v | 0.015 | 0.015 | 1.00 | 0.3 % | 0.0 % |
| c RMSNorm + rotary | 0.028 | 0.022 | 1.28 | 1.0 % | 0.5 % |
| d attention (SDPA) | 0.222 | 0.017 | 13.17 | 62.2 % | 79.9 % |
| e to_out + gated residual | 0.167 | 0.125 | 1.33 | 35.1 % | 19.9 % |

### all rows (4362): the half on the device 0.738 %, in the authors' bf16 0.256 % (ops summed in squares: 0.728 % and 0.252 %)

| op | device adds % | bf16 adds % | ratio | share of the device's squared error | share of the extra over bf16 |
|---|---|---|---|---|---|
| a norm1 + scale/shift | 0.068 | 0.070 | 0.96 | 0.9 % | -0.1 % |
| b to_q/to_k/to_v | 0.035 | 0.035 | 1.01 | 0.2 % | 0.0 % |
| c RMSNorm + rotary | 0.089 | 0.091 | 0.98 | 1.5 % | -0.1 % |
| d attention (SDPA) | 0.621 | 0.035 | 17.88 | 72.8 % | 82.5 % |
| e to_out + gated residual | 0.361 | 0.219 | 1.65 | 24.6 % | 17.7 % |

Error at each op's own output, % of the float32 op output on the same input: a n1 device 0.290, b q device 0.167, b k device 0.167, b v device 0.169, c qn device 0.233, c kn device 0.233, d att device 2.499, e out device 0.361, e gate device 0.188, a n1 bf16 0.337, b q bf16 0.166, b k bf16 0.166, b v bf16 0.166, c qn bf16 0.274, c kn bf16 0.275, d att bf16 0.169

q, k channel layout mapping used: inverse of the device permutation (fit % {'inverse of the device permutation': 0.16732942082330013, 'none': 124.85430309299778, 'device permutation': 124.51910193202862})
