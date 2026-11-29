# core_split: how many cores, which cores, pages per core (g6_slice, BH p150b, 110 cores, 1350 MHz)

Experiment copy of g6_slice at HEAD 0a25a44dfe3 in `exp/` (kernels byte-identical to the op; diff of the host
files in `exp_vs_op.diff`). Knobs are env vars, read at call time and part of the plan-cache key:

| env | meaning | default (= real op) |
|---|---|---|
| G6CS_MAX_CORES | cap on cores | 0 (grid) |
| G6CS_MIN_PAGES | pages-per-core floor: cores = ceil(pages / floor) | 1 |
| G6CS_MIN_BYTES | page-bytes-per-core floor | 0 |
| G6CS_ROW_WISE | 0 = column-major core order | 1 |
| G6CS_SPREAD | 1 = the n cores spread over the grid order, not the first n | 0 |
| G6CS_WP_ROWS / G6CS_WP_COL | whole-page path (row begin % 32 == 0 -> page_copy; narrow last column copied whole) | 0 / 0 |

Scripts: `cs_sweep.sh <tag> <new|stock> <ids> [VAR=VAL..]` (one sweep.sh process, writes results/<tag>_<side>.json
= {id: [median ns launches 2..12, cores, ok]}), `dom.sh <cfg> <side> [VAR=VAL..]` (D loss ids in 2 chunks + 34
guards: ids_D1/D2/G.txt), `table.py <cfg>...` (side-by-side table + geomeans).

## Curve (MAX_CORES), median ns

Current path / whole-page path (WP); cores actually used are min(cap, pages).

| cell | pages | 2 | 4 | 8 | 16 | 32 | 64 | 110 |
|---|---|---|---|---|---|---|---|---|
| d1929 cur | 136 L1 | 9887 | 6789 | 4030 | 2715 | 2046 | 1707 | 1599 |
| d1929 WP | | 4013 | 2734 | 1741 | 1519 | 1353 | 1239 | 1199 |
| d1474 cur | 272 DRAM | 15987 | 9736 | 6579 | 4521 | 4427 | 4330 | 4082 |
| d1474 WP | | 6804 | 4333 | 4080 | 3696 | 3153 | 3123 | 2996 |
| b1160 cur | 9 | 1883 | 1574 | 1353 | 1242 (9) | | | 1236 |
| b1160 WP | | 1095 | 990 | 902 | 879 (9) | | | 858 |
| b1454 cur/WP | 2 | 1185 / 804 (2) | | | | | | 1179 / 805 |
| w1953 | 144 | 4320 | 2902 | 2460 | 2371 | 2151 | 1924 | 2063 |
| w191 | 8 | 1913 | 1596 | 1418 (8) | | | | 1429 |
| w1390 | 1940 | 94127 | 48843 | 25948 | 14563 | 11428 | 11227 | 10212 |

Small cells: every extra page on a core costs more (55-70 ns page_copy, 150-250 ns row_runs) than the
per-core fixed chain + launch skew of one more core, so 1 page per core (full spread) is the fastest point;
mid/large DRAM page_copy: flat within +-5 % from 24 to 110 cores, pattern-dependent (DRAM/L1 bank mapping).

## Domain sweep (77 D loss ids + 34 guards, one run each, same session)

Geomean vs current op: D: stock 1.041, WP 0.954, WP+mc64 0.958, WP+min_pages=2 0.965.
Guards: stock 1.331, WP 0.976, WP+mc64 0.986, WP+min_pages=2 0.990. Every run ok=True.
Column-major order and spread placement (15 cells): mixed, -5 % .. +11 %, no consistent sign.
