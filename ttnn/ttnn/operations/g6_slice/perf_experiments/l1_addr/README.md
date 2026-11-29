# l1_addr: per-page NoC issue cost of g6_slice (BH p150b, 110 cores, 1350 MHz, chip 0)

Verdict: NULL. Per-page address generation is not where e12's time goes, and neither is the issue cost.

Layout
- `exp/`: a copy of the op at HEAD 0a25a44dfe3. The real op is untouched. `exp_vs_op.diff` holds the kernel diff;
  the .py files are identical. The variants are kernel defines, set with `G6_SLICE_DEFINES=...`:
  - `L1A_PRECOMP` (ablation): computes every address of the block first (zone G6_ADDR), then issues (zone G6_ISSUE_ONLY).
  - `L1A_INCR`: `g6_slice::BankCursor` tracks (bank, in-bank offset) incrementally. No per-page divide.
  - `L1A_RAW`: the cursor plus a raw one-packet issue. LEN (and the write NOC_CTRL) is set once per block,
    leaving 4 register writes per transfer. This is the stateful-API idea with a per-transfer coordinate.
  The variants apply only to whole-page interleaved programs (page_copy without stagger, coalesce or shard). Row-run,
  stick and sharded programs compile the original code byte for byte.
- `tools/zdist.py` gives each zone's min, median and max across cores. `tools/zcore.py` gives the per-core values of a
  zone in each launch. `tools/zstart.py` gives the spread of kernel start times in each launch.
- `data/z_*_e12.csv` holds the zoned device logs (G6_SLICE_ZONES=1).

Run: `BENCH_OP_MODULE=ttnn.operations.g6_slice.perf_experiments.l1_addr.exp.g6_slice [G6_SLICE_DEFINES=L1A_RAW]
generated/meta/g6_slice/bench/p1/run.sh <tag> new e12`

Zoned breakdown on e12 (19 pages per core, one block; values are ns of the median core / max core)
- base: FETCH_ISSUE 696 / 2841, READ_BARRIER 3808 / 4244, WRITE_ISSUE 1151 / 2393, writer CB_WAIT 4650.
- PRECOMP: G6_ADDR (walk + get_noc_addr, 19 pages) 363 ns, which is about 26 cycles per page. ISSUE_ONLY is 378 ns,
  about 27 cycles per read.
- INCR: FETCH_ISSUE 726. The cursor does not shorten issue. The divide by 110 is a mulhu plus shifts, which is cheap.
- RAW: FETCH_ISSUE 661 (-5%), WRITE_ISSUE 1144 (flat).
- The "150 ns per read" figure comes from 3 cores, (2,6), (2,8) and (5,6), whose read cmd buf is back-pressured
  (1.1-3.9 us, different in every launch). The other 107 cores issue 19 reads in 661-713 ns in every launch.
- Issuing 19 reads takes about 0.7 us. The data then needs about 3.8 us to land, so read throughput under the
  all-to-all L1 burst (110 cores x 20.6 KB) is the limit, not the issue.

The launch-to-launch spread on e12 (span 6.8-8.9 us)
- It is not the output address: BENCH_KEEP=last (every launch gets the output address of launch 1) gives median
  7676 with the same spread.
- It is not core-start skew: kernel starts span 166-177 ns in every launch (238 ns in launch 1).
- It is not issue: the issue time on the 107 normal cores is constant to the ns.
- It is the read completion, and it moves for every core in the launch together. READ_BARRIER on the slowest cores
  goes 3.4 us in one launch and 4.8 us in the next, all cores together. Then the writer's store phase (all 110 cores
  writing 19 pages to all 110 banks at the same moment, WRITE_ISSUE 0.6-2.5 us per core) adds its own straggler.
  Both phases are all-to-all NoC bursts with nondeterministic arbitration.
- Stock is stable at 6.79 us, which points at the burst-then-burst shape (one block per core, no read/write
  overlap). That belongs to the block_pipeline idea, not to the per-page issue cost.
