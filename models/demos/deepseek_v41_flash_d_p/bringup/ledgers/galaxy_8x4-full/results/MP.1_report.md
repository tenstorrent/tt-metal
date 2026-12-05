# MP.1: mhc_post to its DRAM floor (WD.1 pick 5), stopped at the probe (no gain)

Verdict: **no_gain at probe** (OV-125: realistic gain under ~1 ms a chunk, so stop and report). No kernel was built.
No model code changed and there is no MHC_POST_KERNEL switch. The fork is unchanged: the temporary diagnostic knobs
were reverted and the build was redone. Probe record: `results/probes/MP.1.json`.

## Probe (op level, 8x4, FABRIC_2D_TORUS_XY, device profiler)

Setup:
- Shape: [256, 5120] bf16 a chip (the packed 8192 chunk), n = 4, as the model calls it: fast + v2, collapse_pre +
  norm, HiFi2 fp32 DEST, 11 x 10 cap.
- ffn call: no feed. attn call: feed with 2 links, ports beyond the cap.
- Numbers: slowest chip, median of 4 calls.
- Tests: `tests/perf/test_mhc_post_probe.py` (MHCP_FAST=v2 MHCP_PORTS=beyond MHCP_T=256) and the new
  `tests/perf/test_mp1_mhc_post_probe.py` (adds the latest unit partial by grid row).

| call | span (us) | units' phase ends (slowest core) | tail after it |
|---|---|---|---|
| ffn | 156.1 | 131 | ~24 us root chain: partials wait, c_root 7-11, Sinkhorn c_hc 6.6, rstd send / layout, norm, y write |
| attn | 210.3 | 125 | the same root chain, then the feed's fabric sends end ~55 us after the last y write |

### What bounds the units' phase

Each core runs 2 units: 27 blocks of B = 6 columns x 8 row tiles = 216 units on 110 cores. The core grid is not the
limit.

The DRAM read service order follows the core's NoC row y, the same on every column:

| row y | latest partial end (us) |
|---|---|
| 11 | 78 |
| 10 | 78 |
| 9 | 84 |
| 8 | 83 |
| 7 | 94 |
| 6 | 103 |
| 5 | 111 |
| 4 | 119 |
| 3 | 135 |
| 2 | 125 |

Per core:
- A row-11 core's first unit (6 columns, F + 4 X tiles each) lands in ~10 us.
- A row-2 core's first unit takes ~75 us; its second takes 3 us, once the others are done.
- All reads have landed by ~92 us. The slowest cores then run their whole second unit's SFPU mix (~23 us) plus the
  partial.

What does not bound it:
- The fp32 stats part: c_mm is 3.5 us a unit, the partial 0.4 us.
- The writer.

### Levers tried (temporary fork diagnostics, removed)

| variant | ffn (us) | attn (us) | note |
|---|---|---|---|
| base | 156.1 | 210.3 | |
| stats reader on NoC 1, writer on NoC 0 | 173.9 | 238.4 | the slow cores move to the right-hand columns; worse overall |
| columns in flight by row (5 / 3 / 1 for rows 2-5 / 6-8 / 9-11) | 156.5 | 210.8 | unchanged, the same row pattern |
| uniform columns in flight 1 / 3 / 6 | (lost) | (lost) | outputs bit-identical to base; the profiler readback aborted at the close (marker mismatch, several env variants in one process) |

Read depth does not change who is served first. On NoC 1 the reads are slower overall.

## Reachable saving (why the pick stops here)

The DRAM service order is not under the kernel's control: neither the NoC choice nor the read depth moved it. What a
kernel could still remove:
- part of the post-data mix: a faster SFPU mix, ~-10 us a call;
- part of the serial root chain: ~-5 us a call.

That is about -15..-20 us a call, over 20 attn + 20 ffn calls a chunk (the 4 engram calls are small): **~0.6-0.8 ms
a chunk**, below OV-125's 1 ms bar.

WD.1's in-model ffn call is 140 us, so less is left there. The attn call's last ~55 us are the feed's fabric sends
(DS41-355; 4352 B payload, P = 2 tiles a packet). That is a fabric item, not the DRAM floor. The DRAM floor per call
is ~70-75 us for ~28.8 MB (reads X 10.5 + F 2.6 + W 2.6, writes X' 10.5 + y 2.6 MB).

## WD.1's floor, corrected

WD.1 uses 64 us a call (26 MB at 410 GB/s). As measured here, a call's time is:
- the units' phase: DRAM, limited by the row service order, ~92 us for the reads;
- plus the last unit's compute, ~30 us;
- plus the ~24 us root chain;
- plus, on the attn call only, the sends: ~55 us.

## Bytes

Unchanged: no code change. The diagnostic variants were bit-identical to base on every output (x_out, stats, hc, y,
feed).

## Owner rules

- Device opens: 4 own opens through the safe runner. The device profiler must be on at the open, which the resident
  runner cannot do.
- No model load.
- No MoE change.
- No per-chunk value touched.

## Next levers, if the owner wants this section

These are separate picks:
1. **The attn feed's sends** (~55 us a call): fewer bytes on the busy side, or a payload larger than 2 tiles a
   packet.
2. **A row-aware unit plan**, which might help: give the late rows' cores 1 unit and the early rows' 3. The order is
   systematic on this box, but it would be a per-box measured table.
3. **The rows' root chains moved off the critical path**: map a row's units onto the early grid rows so its root
   finishes early.
