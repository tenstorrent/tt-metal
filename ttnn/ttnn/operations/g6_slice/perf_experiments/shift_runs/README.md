# shift_runs — make the row-shift (row_runs / col_realign) path cheap

Box: Blackhole p150b, 1350 MHz, 110 workers, chip 0. HEAD 0a25a44dfe3. One session.

`exp/` is a copy of the op (`__init__.py`, `g6_slice.py`, `g6_slice_program_descriptor.py`, `kernels/`).
`exp.diff` is the full diff against the real op. Everything is env-switchable, and the defaults are
byte-identical to the real op (`G6_SHIFT_MODE=device`, every other knob 0).

| env | meaning |
|---|---|
| `G6_SHIFT_MODE=device` | run lists built on the device in G6_SETUP (the op today) |
| `G6_SHIFT_MODE=ct` | `static constexpr` run lists from the `G6_OFF`/`G6_COFF` defines, with no setup and no copies. One program per (off, c) |
| `G6_SHIFT_MODE=rt` | lists built on the host and read in place from common RT args (6 reader + 4 writer lists x 17 words). One program for every offset |
| `G6_MERGE_GAP` / `G6_MERGE_GAP_W` | reader / writer span coalescing. Two runs of one tile with the same shift become one NoC transfer when the gap between them is <= N bytes and lands on no other run's destination, so it is junk in the staging page or padding in the output |
| `G6_ALIGN_R` / `G6_ALIGN_W` | widen runs to N-byte destination alignment over junk or padding bytes |
| `G6_BASE_ADDR=1` | one `get_noc_addr` per page or tile; each run adds its offset |
| `G6_BLOCK_CAP`, `G6_MAX_CORES`, `G6_SWAP_NOCS`, `G6_ROW_WISE` | env overrides of the existing knobs (experiments only) |

Recommended: `G6_SHIFT_MODE=ct G6_MERGE_GAP=496 G6_MERGE_GAP_W=0 G6_ALIGN_W=64 G6_BASE_ADDR=1`.
`rt` with the same knobs is the one-program-for-all-offsets alternative.

Tools (in `tools/`, which has no `__init__.py` so `ttnn.operations` does not auto-import them):
`sweep77.sh <tag> <side> <chunk>` runs the 77 off != 0 row_runs ids, `table.py` summarizes them,
`zcores.py` gives the per-core zone distribution, and `test_shift_correctness.py` is the bitwise check.
Run that check from a copy outside `ttnn/ttnn`: pytest under that tree imports ttnn twice.

## Why w191 and w1390 "lost" to stock

Stock `ttnn.slice` on these TILE cases is **3 programs per launch**:
UntilizeWithUnpadding (13.2 us, 108 cores) + a ROW_MAJOR Slice (4.5 us, 1 core) + TilizeWithValPadding
(35 us, 108 cores) = ~53 us on w1390. `run.sh` uses `median.py`, which keeps only the rows whose OP CODE
contains `Slice`, so it timed only the 4.5 us middle program. `sweep.sh`/`sweep_parse.py` add up all
programs of a launch. This session's stock, all programs: w1390 group median 58.0 us, w191 group 13.7 us.
The current op (10.3 us / 1.56 us) already beats stock on all 77 ids.

## Where the time goes (zones, w1390, 1940 pages, rv = 1)

- device: NCRISC FETCH_ISSUE 6.9 us + READ_BARRIER 6.1 us (max over cores). BRISC waits 8 us. SETUP is ~0.55 us per RISC.
- Per-core spread is 5x. Cores at y=11 finish in ~1.9k cycles, cores at y=2..3 take ~9.7k. The reader is slow, not the writer.
- Number of cores: 16 / 40 / 64 / 110 cores give 10.4 / 8.2 / 8.2 / 8.2 us. The limit is system-wide (DRAM request rate), not the per-core issue cost.
- Reader: one 544 B span per page (face0 row r .. face1 row r) beats 2 x 32 B or 2 x 64 B-aligned reads (6.5 vs 9.3 us). The request count is what costs.
- Writer: 2 x 64 B-aligned writes (each face row widened over the padding row next to it) beat 2 x 32 B (partial DRAM atoms, 10.8 us) and 1 x 544/576 B (6.8-6.9 us).
- ct removes the device build and the RunList copies. On w191 (1 page per core) that is ~650 ns of 1.56 us.

## Results (ns, DEVICE KERNEL DURATION, median of launches 2..12)

See `results/`. Every variant ran under the same op contract (bit copy; no precision knobs).
Every swept id had ok=True.

```
group                                    stock_stock  base_new     ctrec_new    rtrec_new    ctmw_new
(1,1,{2,8,16},62080)->1 row, 1940 pg     57993        10303        6187         6677         6833
(1,1,256,256)->1 row, 8 pg               13682        1558         896          921          875
(1,H,5120)->1 row, 160 pg                31768        2188         1232         1344         1194
p1392                                    10022        1746         1159         1055         1131
p1746                                    29978        2793         1593         1664         1682
p1618                                    115613       3170         1800         1956         1804
p735                                     403909       3738         2221         2325         2634
p1191                                    57131        4365         2490         2648         3353
p966                                     227259       5274         3016         3252         3659
p587                                     794097       6718         4090         4244         4725
stock_stock all ok wins_vs_stock 0 / 77 geo ratio vs base 9.384 max ratio vs base 118.204
base_new all ok wins_vs_stock 77 / 77 geo ratio vs base 1.0 max ratio vs base 1.0
ctrec_new all ok wins_vs_stock 77 / 77 geo ratio vs base 0.582 max ratio vs base 0.664
rtrec_new all ok wins_vs_stock 77 / 77 geo ratio vs base 0.612 max ratio vs base 0.656
ctmw_new all ok wins_vs_stock 77 / 77 geo ratio vs base 0.597 max ratio vs base 0.768
```
