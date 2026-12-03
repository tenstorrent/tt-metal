arena a core 1415168 B (1382 KB) from the L1 bank 1452096; flat arena 1054720 B (mt 2, hbuf 3); combine cells 19, ports 8
  flat free: gate/up         x 64: [994, 1020) KB, [1030, 1382) KB
  flat free: down            x 32: [1030, 1382) KB
  flat free: primary relays  x  2: [0, 460) KB, [732, 1020) KB, [1030, 1382) KB
  flat free: helper relays   x  2: [460, 1020) KB, [1030, 1382) KB
  flat free: idle / spare    x  1: [0, 1382) KB
  bf16         wire row 16384 B + 32 trailer = 16416 B (payload 15232: TOO BIG), slot 16448, pool slots 2408
  fp8          wire row 8704 B + 32 trailer = 8736 B (payload 15232: ok), slot 8768, pool slots 4755
  int8         wire row 8704 B + 32 trailer = 8736 B (payload 15232: ok), slot 8768, pool slots 4755
  bf16 halves  wire row 8192 B + 32 trailer = 8224 B (payload 15232: ok), slot 8256, pool slots 4985

## Fit table (Ergo H 8192, gated-I-2048 flat proxy)

| stage | T | o | format | landing (picked) | A | MAXT | D | QP / QL | sums | landing | CBs | state | local + inj rings | total KB / 1382 | fits | binding | comb us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8x4 | 2560 | 80 | bf16 | auto (flat) | 11 | 8 | 7 | 64 / 16 | 256 | 0 | 107 | 44 | 257 | 664 | yes | ports apart: A 11 (19 cells - 8 ports) | 277 |
| 8x4 | 2560 | 80 | bf16 | rings (rings) | 11 | 8 | 1 | 64 / 8 | 256 | 867 | 71 | 44 | 128 | 1366 | yes | ports apart: A 11 (19 cells - 8 ports); landing D 1 | 277 |
| 8x4 | 2560 | 80 | bf16 | flat (flat) | 11 | 8 | 7 | 64 / 16 | 256 | 0 | 107 | 44 | 257 | 664 | yes | ports apart: A 11 (19 cells - 8 ports) | 277 |
| 8x4 | 2560 | 80 | fp8 | auto (flat) | 19 on ports | 5 | 8 | 64 / 16 | 160 | 0 | 141 | 50 | 685 | 1036 | yes | A 19 (every free cell) | 147 |
| 8x4 | 2560 | 80 | fp8 | rings (rings) | 11 | 8 | 3 | 64 / 8 | 256 | 925 | 88 | 44 | 68 | 1381 | yes | ports apart: A 11 (19 cells - 8 ports) | 147 |
| 8x4 | 2560 | 80 | fp8 | flat (flat) | 19 on ports | 5 | 8 | 64 / 16 | 160 | 0 | 141 | 50 | 685 | 1036 | yes | A 19 (every free cell) | 147 |
| 8x4 | 2560 | 80 | int8 | auto (flat) | 19 on ports | 5 | 8 | 64 / 16 | 160 | 0 | 79 | 50 | 685 | 974 | yes | A 19 (every free cell) | 147 |
| 8x4 | 2560 | 80 | int8 | rings (rings) | 11 | 8 | 3 | 64 / 8 | 256 | 950 | 57 | 44 | 68 | 1376 | yes | ports apart: A 11 (19 cells - 8 ports) | 147 |
| 8x4 | 2560 | 80 | int8 | flat (flat) | 19 on ports | 5 | 8 | 64 / 16 | 160 | 0 | 79 | 50 | 685 | 974 | yes | A 19 (every free cell) | 147 |
| 8x4 | 2560 | 80 | bf16 halves | auto (flat) | 11 | 8 | 7 | 64 / 16 | 256 | 0 | 118 | 88 | 258 | 719 | yes | ports apart: A 11 (19 cells - 8 ports) | 277 |
| 8x4 | 2560 | 80 | bf16 halves | rings (rings) | 11 | 8 | 1 | 64 / 8 | 256 | 822 | 77 | 88 | 129 | 1372 | yes | ports apart: A 11 (19 cells - 8 ports); landing D 1 | 277 |
| 8x4 | 2560 | 80 | bf16 halves | flat (flat) | 11 | 8 | 7 | 64 / 16 | 256 | 0 | 118 | 88 | 258 | 719 | yes | ports apart: A 11 (19 cells - 8 ports) | 277 |
| 8x4 | 5120 | 160 | bf16 | auto (flat) | 11 | 15 | 7 | 64 / 16 | 480 | 0 | 107 | 44 | 257 | 888 | yes | ports apart: A 11 (19 cells - 8 ports) | 554 |
| 8x4 | 5120 | 160 | bf16 | rings (rings) | 11 | 15 | 1 | 64 / 8 | 480 | 659 | 71 | 44 | 128 | 1382 | yes | ports apart: A 11 (19 cells - 8 ports); landing D 1 | 554 |
| 8x4 | 5120 | 160 | bf16 | flat (flat) | 11 | 15 | 7 | 64 / 16 | 480 | 0 | 107 | 44 | 257 | 888 | yes | ports apart: A 11 (19 cells - 8 ports) | 554 |
| 8x4 | 5120 | 160 | fp8 | auto (flat) | 19 on ports | 9 | 8 | 64 / 16 | 288 | 0 | 141 | 50 | 685 | 1164 | yes | A 19 (every free cell) | 294 |
| 8x4 | 5120 | 160 | fp8 | rings (rings) | 19 on ports | 9 | 3 | 16 / 2 | 288 | 796 | 88 | 50 | 154 | 1377 | yes | A 19 (every free cell) | 294 |
| 8x4 | 5120 | 160 | fp8 | flat (flat) | 19 on ports | 9 | 8 | 64 / 16 | 288 | 0 | 141 | 50 | 685 | 1164 | yes | A 19 (every free cell) | 294 |
| 8x4 | 5120 | 160 | int8 | auto (flat) | 19 on ports | 9 | 8 | 64 / 16 | 288 | 0 | 79 | 50 | 685 | 1102 | yes | A 19 (every free cell) | 294 |
| 8x4 | 5120 | 160 | int8 | rings (rings) | 19 on ports | 9 | 3 | 16 / 2 | 288 | 831 | 57 | 50 | 154 | 1380 | yes | A 19 (every free cell) | 294 |
| 8x4 | 5120 | 160 | int8 | flat (flat) | 19 on ports | 9 | 8 | 64 / 16 | 288 | 0 | 79 | 50 | 685 | 1102 | yes | A 19 (every free cell) | 294 |
| 8x4 | 5120 | 160 | bf16 halves | auto (flat) | 11 | 15 | 7 | 64 / 16 | 480 | 0 | 118 | 88 | 258 | 943 | yes | ports apart: A 11 (19 cells - 8 ports) | 554 |
| 8x4 | 5120 | 160 | bf16 halves | rings (rings) | 11 | 15 | 1 | 64 / 8 | 480 | 597 | 77 | 88 | 129 | 1371 | yes | ports apart: A 11 (19 cells - 8 ports); landing D 1 | 554 |
| 8x4 | 5120 | 160 | bf16 halves | flat (flat) | 11 | 15 | 7 | 64 / 16 | 480 | 0 | 118 | 88 | 258 | 943 | yes | ports apart: A 11 (19 cells - 8 ports) | 554 |
| 8x4 | 10240 | 320 | bf16 | auto (flat) | 11 | 30 | 7 | 64 / 16 | 960 | 0 | 107 | 44 | 257 | 1368 | yes | ports apart: A 11 (19 cells - 8 ports) | 1108 |
| 8x4 | 10240 | 320 | bf16 | rings (rings) | 19 on ports | 17 | 1 | 8 / 2 | 544 | 546 | 71 | 50 | 161 | 1372 | yes | A 19 (every free cell); landing D 1 | 1108 |
| 8x4 | 10240 | 320 | bf16 | flat (flat) | 11 | 30 | 7 | 64 / 16 | 960 | 0 | 107 | 44 | 257 | 1368 | yes | ports apart: A 11 (19 cells - 8 ports) | 1108 |
| 8x4 | 10240 | 320 | fp8 | auto (flat) | 11 | 30 | 8 | 64 / 16 | 960 | 0 | 141 | 44 | 137 | 1282 | yes | ports apart: A 11 (19 cells - 8 ports) | 589 |
| 8x4 | 10240 | 320 | fp8 | rings (rings) | 19 on ports | 17 | 2 | 16 / 2 | 544 | 539 | 88 | 50 | 154 | 1376 | yes | A 19 (every free cell); landing D 2 | 589 |
| 8x4 | 10240 | 320 | fp8 | flat (flat) | 11 | 30 | 8 | 64 / 16 | 960 | 0 | 141 | 44 | 137 | 1282 | yes | ports apart: A 11 (19 cells - 8 ports) | 589 |
| 8x4 | 10240 | 320 | int8 | auto (flat) | 19 on ports | 17 | 8 | 64 / 16 | 544 | 0 | 79 | 50 | 685 | 1358 | yes | A 19 (every free cell) | 589 |
| 8x4 | 10240 | 320 | int8 | rings (rings) | 19 on ports | 17 | 2 | 16 / 2 | 544 | 574 | 57 | 50 | 154 | 1379 | yes | A 19 (every free cell); landing D 2 | 589 |
| 8x4 | 10240 | 320 | int8 | flat (flat) | 19 on ports | 17 | 8 | 64 / 16 | 544 | 0 | 79 | 50 | 685 | 1358 | yes | A 19 (every free cell) | 589 |
| 8x4 | 10240 | 320 | bf16 halves | auto (flat) | 11 | 30 | 7 | 64 / 13 | 960 | 0 | 118 | 88 | 210 | 1375 | yes | ports apart: A 11 (19 cells - 8 ports) | 1108 |
| 8x4 | 10240 | 320 | bf16 halves | rings | 12 max | 27 | - | - | 864 | | | | | need >= 1690 | NO | sums 864 KB at A 12 | 1108 |
| 8x4 | 10240 | 320 | bf16 halves | flat (flat) | 11 | 30 | 7 | 64 / 13 | 960 | 0 | 118 | 88 | 210 | 1375 | yes | ports apart: A 11 (19 cells - 8 ports) | 1108 |
| 8x4 | 20480 | 640 | bf16 | auto | 19 max | 34 | - | - | 1088 | | | | | need >= 1406 | NO | sums 1088 KB at A 19 | 2217 |
| 8x4 | 20480 | 640 | bf16 | rings | 19 max | 34 | - | - | 1088 | | | | | need >= 1867 | NO | sums 1088 KB at A 19 | 2217 |
| 8x4 | 20480 | 640 | bf16 | flat | 19 max | 34 | - | - | 1088 | | | | | need >= 1406 | NO | sums 1088 KB at A 19 | 2217 |
| 8x4 | 20480 | 640 | fp8 | auto (flat) | 19 on ports | 34 | 8 | 8 / 3 | 1088 | 0 | 141 | 50 | 94 | 1374 | yes | A 19 (every free cell) | 1178 |
| 8x4 | 20480 | 640 | fp8 | rings | 19 max | 34 | - | - | 1088 | | | | | need >= 1577 | NO | sums 1088 KB at A 19 | 1178 |
| 8x4 | 20480 | 640 | fp8 | flat (flat) | 19 on ports | 34 | 8 | 8 / 3 | 1088 | 0 | 141 | 50 | 94 | 1374 | yes | A 19 (every free cell) | 1178 |
| 8x4 | 20480 | 640 | int8 | auto (flat) | 19 on ports | 34 | 8 | 16 / 3 | 1088 | 0 | 79 | 50 | 163 | 1380 | yes | A 19 (every free cell) | 1178 |
| 8x4 | 20480 | 640 | int8 | rings | 19 max | 34 | - | - | 1088 | | | | | need >= 1546 | NO | sums 1088 KB at A 19 | 1178 |
| 8x4 | 20480 | 640 | int8 | flat (flat) | 19 on ports | 34 | 8 | 16 / 3 | 1088 | 0 | 79 | 50 | 163 | 1380 | yes | A 19 (every free cell) | 1178 |
| 8x4 | 20480 | 640 | bf16 halves | auto | 12 max | 54 | - | - | 1728 | | | | | need >= 2094 | NO | sums 1728 KB at A 12 | 2217 |
| 8x4 | 20480 | 640 | bf16 halves | rings | 12 max | 54 | - | - | 1728 | | | | | need >= 2554 | NO | sums 1728 KB at A 12 | 2217 |
| 8x4 | 20480 | 640 | bf16 halves | flat | 12 max | 54 | - | - | 1728 | | | | | need >= 2094 | NO | sums 1728 KB at A 12 | 2217 |
| 4x4 | 2560 | 160 | bf16 | auto (flat) | 11 | 15 | 8 | 64 / 16 | 480 | 0 | 107 | 23 | 257 | 867 | yes | ports apart: A 11 (19 cells - 8 ports) | 426 |
| 4x4 | 2560 | 160 | bf16 | rings (rings) | 11 | 15 | 3 | 64 / 2 | 480 | 771 | 71 | 23 | 32 | 1377 | yes | ports apart: A 11 (19 cells - 8 ports) | 426 |
| 4x4 | 2560 | 160 | bf16 | flat (flat) | 11 | 15 | 8 | 64 / 16 | 480 | 0 | 107 | 23 | 257 | 867 | yes | ports apart: A 11 (19 cells - 8 ports) | 426 |
| 4x4 | 2560 | 160 | fp8 | auto (flat) | 19 on ports | 9 | 8 | 64 / 16 | 288 | 0 | 141 | 27 | 685 | 1141 | yes | A 19 (every free cell) | 227 |
| 4x4 | 2560 | 160 | fp8 | rings (rings) | 11 | 15 | 6 | 64 / 2 | 480 | 771 | 88 | 23 | 17 | 1379 | yes | ports apart: A 11 (19 cells - 8 ports) | 227 |
| 4x4 | 2560 | 160 | fp8 | flat (flat) | 19 on ports | 9 | 8 | 64 / 16 | 288 | 0 | 141 | 27 | 685 | 1141 | yes | A 19 (every free cell) | 227 |
| 4x4 | 2560 | 160 | int8 | auto (flat) | 19 on ports | 9 | 8 | 64 / 16 | 288 | 0 | 79 | 27 | 685 | 1079 | yes | A 19 (every free cell) | 227 |
| 4x4 | 2560 | 160 | int8 | rings (rings) | 11 | 15 | 6 | 64 / 2 | 480 | 796 | 57 | 23 | 17 | 1374 | yes | ports apart: A 11 (19 cells - 8 ports) | 227 |
| 4x4 | 2560 | 160 | int8 | flat (flat) | 19 on ports | 9 | 8 | 64 / 16 | 288 | 0 | 79 | 27 | 685 | 1079 | yes | A 19 (every free cell) | 227 |
| 4x4 | 2560 | 160 | bf16 halves | auto (flat) | 11 | 15 | 8 | 64 / 16 | 480 | 0 | 118 | 47 | 258 | 902 | yes | ports apart: A 11 (19 cells - 8 ports) | 426 |
| 4x4 | 2560 | 160 | bf16 halves | rings (rings) | 11 | 15 | 3 | 64 / 2 | 480 | 742 | 77 | 47 | 32 | 1378 | yes | ports apart: A 11 (19 cells - 8 ports) | 426 |
| 4x4 | 2560 | 160 | bf16 halves | flat (flat) | 11 | 15 | 8 | 64 / 16 | 480 | 0 | 118 | 47 | 258 | 902 | yes | ports apart: A 11 (19 cells - 8 ports) | 426 |
| 4x4 | 5120 | 320 | bf16 | auto (flat) | 11 | 30 | 8 | 64 / 16 | 960 | 0 | 107 | 23 | 257 | 1347 | yes | ports apart: A 11 (19 cells - 8 ports) | 853 |
| 4x4 | 5120 | 320 | bf16 | rings (rings) | 19 on ports | 17 | 2 | 8 / 8 | 544 | 482 | 71 | 27 | 257 | 1380 | yes | A 19 (every free cell); landing D 2 | 853 |
| 4x4 | 5120 | 320 | bf16 | flat (flat) | 11 | 30 | 8 | 64 / 16 | 960 | 0 | 107 | 23 | 257 | 1347 | yes | ports apart: A 11 (19 cells - 8 ports) | 853 |
| 4x4 | 5120 | 320 | fp8 | auto (flat) | 11 | 30 | 8 | 64 / 16 | 960 | 0 | 141 | 23 | 137 | 1262 | yes | ports apart: A 11 (19 cells - 8 ports) | 453 |
| 4x4 | 5120 | 320 | fp8 | rings (rings) | 19 on ports | 17 | 3 | 32 / 2 | 544 | 428 | 88 | 27 | 291 | 1378 | yes | A 19 (every free cell) | 453 |
| 4x4 | 5120 | 320 | fp8 | flat (flat) | 11 | 30 | 8 | 64 / 16 | 960 | 0 | 141 | 23 | 137 | 1262 | yes | ports apart: A 11 (19 cells - 8 ports) | 453 |
| 4x4 | 5120 | 320 | int8 | auto (flat) | 19 on ports | 17 | 8 | 64 / 16 | 544 | 0 | 79 | 27 | 685 | 1335 | yes | A 19 (every free cell) | 453 |
| 4x4 | 5120 | 320 | int8 | rings (rings) | 19 on ports | 17 | 3 | 32 / 8 | 544 | 411 | 57 | 27 | 342 | 1381 | yes | A 19 (every free cell) | 453 |
| 4x4 | 5120 | 320 | int8 | flat (flat) | 19 on ports | 17 | 8 | 64 / 16 | 544 | 0 | 79 | 27 | 685 | 1335 | yes | A 19 (every free cell) | 453 |
| 4x4 | 5120 | 320 | bf16 halves | auto (flat) | 11 | 30 | 8 | 64 / 15 | 960 | 0 | 118 | 47 | 242 | 1366 | yes | ports apart: A 11 (19 cells - 8 ports) | 853 |
| 4x4 | 5120 | 320 | bf16 halves | rings (rings) | 11 | 30 | 1 | 64 / 2 | 960 | 258 | 77 | 47 | 32 | 1374 | yes | ports apart: A 11 (19 cells - 8 ports); landing D 1 | 853 |
| 4x4 | 5120 | 320 | bf16 halves | flat (flat) | 11 | 30 | 8 | 64 / 15 | 960 | 0 | 118 | 47 | 242 | 1366 | yes | ports apart: A 11 (19 cells - 8 ports) | 853 |
| 4x4 | 10240 | 640 | bf16 | auto (flat) | 19 on ports | 34 | 8 | 8 / 2 | 1088 | 0 | 107 | 27 | 161 | 1382 | yes | A 19 (every free cell) | 1706 |
| 4x4 | 10240 | 640 | bf16 | rings | 19 max | 34 | - | - | 1088 | | | | | need >= 1587 | NO | sums 1088 KB at A 19 | 1706 |
| 4x4 | 10240 | 640 | bf16 | flat (flat) | 19 on ports | 34 | 8 | 8 / 2 | 1088 | 0 | 107 | 27 | 161 | 1382 | yes | A 19 (every free cell) | 1706 |
| 4x4 | 10240 | 640 | fp8 | auto (flat) | 19 on ports | 34 | 8 | 8 / 6 | 1088 | 0 | 141 | 27 | 120 | 1376 | yes | A 19 (every free cell) | 906 |
| 4x4 | 10240 | 640 | fp8 | rings | 19 max | 34 | - | - | 1088 | | | | | need >= 1417 | NO | sums 1088 KB at A 19 | 906 |
| 4x4 | 10240 | 640 | fp8 | flat (flat) | 19 on ports | 34 | 8 | 8 / 6 | 1088 | 0 | 141 | 27 | 120 | 1376 | yes | A 19 (every free cell) | 906 |
| 4x4 | 10240 | 640 | int8 | auto (flat) | 19 on ports | 34 | 8 | 16 / 5 | 1088 | 0 | 79 | 27 | 180 | 1374 | yes | A 19 (every free cell) | 906 |
| 4x4 | 10240 | 640 | int8 | rings | 19 max | 34 | - | - | 1088 | | | | | need >= 1386 | NO | sums 1088 KB at A 19 | 906 |
| 4x4 | 10240 | 640 | int8 | flat (flat) | 19 on ports | 34 | 8 | 16 / 5 | 1088 | 0 | 79 | 27 | 180 | 1374 | yes | A 19 (every free cell) | 906 |
| 4x4 | 10240 | 640 | bf16 halves | auto | 12 max | 54 | - | - | 1728 | | | | | need >= 2054 | NO | sums 1728 KB at A 12 | 1706 |
| 4x4 | 10240 | 640 | bf16 halves | rings | 12 max | 54 | - | - | 1728 | | | | | need >= 2255 | NO | sums 1728 KB at A 12 | 1706 |
| 4x4 | 10240 | 640 | bf16 halves | flat | 12 max | 54 | - | - | 1728 | | | | | need >= 2054 | NO | sums 1728 KB at A 12 | 1706 |
| 4x4 | 20480 | 1280 | bf16 | auto | 19 max | 68 | - | - | 2176 | | | | | need >= 2470 | NO | sums 2176 KB at A 19 | 3411 |
| 4x4 | 20480 | 1280 | bf16 | rings | 19 max | 68 | - | - | 2176 | | | | | need >= 2675 | NO | sums 2176 KB at A 19 | 3411 |
| 4x4 | 20480 | 1280 | bf16 | flat | 19 max | 68 | - | - | 2176 | | | | | need >= 2470 | NO | sums 2176 KB at A 19 | 3411 |
| 4x4 | 20480 | 1280 | fp8 | auto | 19 max | 68 | - | - | 2176 | | | | | need >= 2430 | NO | sums 2176 KB at A 19 | 1812 |
| 4x4 | 20480 | 1280 | fp8 | rings | 19 max | 68 | - | - | 2176 | | | | | need >= 2505 | NO | sums 2176 KB at A 19 | 1812 |
| 4x4 | 20480 | 1280 | fp8 | flat | 19 max | 68 | - | - | 2176 | | | | | need >= 2430 | NO | sums 2176 KB at A 19 | 1812 |
| 4x4 | 20480 | 1280 | int8 | auto | 19 max | 68 | - | - | 2176 | | | | | need >= 2368 | NO | sums 2176 KB at A 19 | 1812 |
| 4x4 | 20480 | 1280 | int8 | rings | 19 max | 68 | - | - | 2176 | | | | | need >= 2474 | NO | sums 2176 KB at A 19 | 1812 |
| 4x4 | 20480 | 1280 | int8 | flat | 19 max | 68 | - | - | 2176 | | | | | need >= 2368 | NO | sums 2176 KB at A 19 | 1812 |
| 4x4 | 20480 | 1280 | bf16 halves | auto | 12 max | 107 | - | - | 3424 | | | | | need >= 3750 | NO | sums 3424 KB at A 12 | 3411 |
| 4x4 | 20480 | 1280 | bf16 halves | rings | 12 max | 107 | - | - | 3424 | | | | | need >= 3951 | NO | sums 3424 KB at A 12 | 3411 |
| 4x4 | 20480 | 1280 | bf16 halves | flat | 12 max | 107 | - | - | 3424 | | | | | need >= 3750 | NO | sums 3424 KB at A 12 | 3411 |

## Largest T that fits (multiples of 32 N), planner's landing choice / rings only / FlatCores only

| lever set | 8x4 auto | 8x4 rings | 8x4 flat | 4x4 auto | 4x4 rings | 4x4 flat |
|---|---|---|---|---|---|---|
| fp8 rows (branch), today's planner | 20480 | 16384 | 20480 | 10240 | 9728 | 10240 |
| int8 rows (branch), today's planner | 21504 | 16384 | 21504 | 10752 | 9728 | 10752 |
| bf16 H-halves (2 combines of 4096) | 12288 | 7168 | 12288 | 6144 | 5120 | 6144 |
| bf16 rows (NOT runnable: 16416 B > 15232 payload) - reference | 19456 | 10240 | 19456 | 10240 | 8192 | 10240 |
| fp8 + kAccMax 64 + kHandoffDests 64 | 20480 | 16384 | 20480 | 10240 | 9728 | 10240 |
| fp8 + bf16 sums | 40960 | 32768 | 40960 | 20992 | 19456 | 20992 |
| fp8 + 24 down cores (27 cells) + kAccMax 64 / handoff 64 | 28672 | 22528 | 28672 | 14848 | 13824 | 14848 |
| fp8 + 16 down cores (35 cells) + kAccMax 64 / handoff 64 | 37888 | 29696 | 37888 | 19456 | 17920 | 19456 |
| fp8 + 16 down cores (35 cells), kAccMax 32 / handoff 32 | 27648 | 21504 | 27648 | 13824 | 13312 | 13824 |
| fp8 + chunk_splits 2 | 40960 | 32768 | 40960 | 20992 | 19456 | 20992 |
| fp8 + combine norm: g table shard 34 KB + g row CB 32 KB + row + scratch | 18432 | 14336 | 18432 | 9728 | 8704 | 9728 |
| fp8 + combine norm: g rows (DRAM / flat-cell table) 32 KB CB + row + scratch | 19456 | 14336 | 19456 | 9728 | 8704 | 9728 |
| int8 + combine norm: g rows 32 KB CB + row + scratch | 20480 | 16384 | 20480 | 10240 | 9728 | 10240 |

## GLM-5.3 (H 6144) with the same arena: what runs today on the Galaxy

GLM 8x4 T 5120: fits True A 11 D 3 QP 64 QL 16 landing flat total 680 KB
GLM 8x4 T 7680: fits True A 11 D 3 QP 64 QL 16 landing flat total 848 KB
GLM 8x4 T 10240: fits True A 11 D 3 QP 64 QL 16 landing flat total 1040 KB
GLM 8x4 T 15360: fits True A 11 D 3 QP 64 QL 16 landing flat total 1376 KB
GLM 4x4 T 5120: fits True A 11 D 6 QP 64 QL 16 landing flat total 1019 KB
GLM 4x4 T 7680: fits True A 11 D 6 QP 64 QL 16 landing flat total 1355 KB
GLM 4x4 T 10240: fits True A 19 D 3 QP 32 QL 5 landing flat total 1372 KB
GLM 4x4 T 15360: fits False A 19 D None QP None QL None landing rings total 1607 KB
