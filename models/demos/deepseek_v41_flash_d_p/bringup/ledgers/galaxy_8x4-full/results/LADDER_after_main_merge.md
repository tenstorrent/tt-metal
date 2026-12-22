# Final ladder (FK.1 gate, head after the chain) vs PL.13 (12-07, pre-merge)

## 1x8k
| history | steady b2b wall ms (PL.13 -> now) | steady tok/s now | resumed b2b wall ms (PL.13 -> now) | steady device ms (PL.13 -> now) |
|---|---|---|---|---|
| 51200 | 86.3 -> 85.4 | 95925.1 | 87.7 -> 88.1 | 77.08 -> 75.12 |
| 131072 | 87.1 -> 85.2 | 96150.2 | 87.2 -> 86.2 | 79.54 -> 76.89 |
| 262144 | 91.2 -> 89.9 | 91123.5 | 90.1 -> 88.4 | 82.79 -> 81.06 |
| 1024000 | 105.9 -> 104.4 | 78467.4 | 107.1 -> 104.1 | 95.98 -> 94.42 |

## 4x2k
| history | steady b2b wall ms (PL.13 -> now) | steady tok/s now | resumed b2b wall ms (PL.13 -> now) | steady device ms (PL.13 -> now) |
|---|---|---|---|---|
| 51200 | 90.8 -> 89.5 | 91530.7 | 89.4 -> 88.1 | 77.49 -> 75.48 |
| 131072 | 89.9 -> 87.7 | 93409.4 | 89.1 -> 90.0 | 78.79 -> 76.94 |
| 262144 | 95.3 -> 93.7 | 87428.0 | 96.2 -> 97.0 | 84.12 -> 83.47 |
| 1024000 | 109.7 -> 108.4 | 75572.0 | 107.3 -> 106.7 | 99.98 -> 95.12 |

## 4x1792s
| history | steady b2b wall ms (PL.13 -> now) | steady tok/s now | resumed b2b wall ms (PL.13 -> now) | steady device ms (PL.13 -> now) |
|---|---|---|---|---|
| 51200 | 92.0 -> 88.3 | 92774.6 | 89.2 -> 87.5 | 78.6 -> 76.45 |
| 131072 | 89.3 -> 88.0 | 93090.9 | 88.4 -> 86.2 | 78.83 -> 76.85 |
| 262144 | 95.7 -> 93.3 | 87802.8 | 96.3 -> 94.1 | 83.0 -> 81.16 |
| 1024000 | 111.4 -> 109.9 | 74540.5 | 110.2 -> 107.5 | 99.12 -> 96.32 |

## 8x1k
| history | steady b2b wall ms (PL.13 -> now) | steady tok/s now | resumed b2b wall ms (PL.13 -> now) | steady device ms (PL.13 -> now) |
|---|---|---|---|---|
| 51200 | 92.9 -> 89.5 | 91530.7 | 91.6 -> 87.8 | 80.83 -> 77.37 |
| 131072 | 93.5 -> 89.1 | 91941.6 | 92.2 -> 87.4 | 80.53 -> 76.93 |
| 262144 | 96.8 -> 94.9 | 86322.4 | 95.0 -> 93.7 | 84.04 -> 82.02 |
| 1024000 | 115.1 -> 113.6 | 72112.7 | 112.7 -> 110.6 | 102.58 -> 101.3 |

no_rebuild {'program_builds_after_warmup_lanes2x3k': 0, 'program_builds_after_warmup_lanes4x1600s': 0, 'program_builds_after_warmup_lanes4x2k': 0, 'program_builds_after_warmup_lanes6mix': 0, 'program_builds_after_warmup_lanes8mix': 0, 'program_builds_after_warmup_lanes8x1k': 0, 'program_builds_after_warmup_one1600': 0, 'program_builds_after_warmup_one4k': 0, 'program_builds_after_warmup_serving': 0, 'program_builds_after_warmup_single8192': 0}
err_final_hidden_c8192_from0 0.1387470026021835 MO.1/MG.1 0.1387470026021835/0.13377364837023156
err_final_hidden_c8192_last 0.13377364837023156 MO.1/MG.1 0.1387470026021835/0.13377364837023156
top5_overlap_c8192_from0 1.0 MO.1/MG.1 0.1387470026021835/0.13377364837023156
top5_overlap_c8192_last 1.0 MO.1/MG.1 0.1387470026021835/0.13377364837023156
