# Dispatch-engine Tensor prefetcher: L1 footprint against bandwidth

How many bytes of stage ring the dispatch-engine (DE) Tensor prefetcher needs to deliver full bandwidth, measured on
the Quasar ZEBU emulator, and what was changed to lower it. Every hardware number below is marked **measured** (an
emulator run: E1–E33 on the Quasar emulator, H1–H3 on the Horizon emulator) or **cited** (a spec or RTL
configuration file).

Branch `jbauman/tensor-prefetcher-l1-diet`. Raw logs and tables: `/proj_sw/user_dev/jbauman/claude-scratch/`
(`emu_e4.log` … `emu_e13.log`, `emu_h1.log` … `emu_h3.log`, and a `*_table.txt` for each).

## Summary

- **The pusher's cost per run sets the stage size.** Each run (one write of several blocks to one receiver, then one
  credit) costs a fixed time, whatever its size: ~1300–2300 emulator cycles of pusher time and latency before the fixes below. Bandwidth is
  therefore run bytes / per-run time, and run bytes come out of the stage ring. Little's law gives the stage ring a
  pusher needs: about B × L, where B is the bandwidth and L the time one share takes to go round (read, write,
  credit, reuse).
- **The largest cost was instruction fetch.** The DM core's L1 I$ is 4 KiB, two-way (cited, RTL config). The
  pusher's loop was inlined into a 9.2 KiB `kernel_main`. Hardware counters showed 549 of 1728 cycles per run blocked
  on the I$ (21 misses per run), at IPC 0.40 (measured, E5).
- **Fix: hot/cold layout.** `push_tensor` and `credit_sent` are hot functions of their own and the per-request paths
  are cold, so the loop's code is one 3.9 KiB stretch (at -O2). With fake DRAM, 2 receivers, delivery rose to 86–89
  B/cycle at 256 KiB of stage and to 194 B/cycle at 1 MiB (measured, E6). The same measurement with the old layout
  was 57 and 134 B/cycle in the closest build that was measured (E5, which also carried the profile hooks; see
  "What each change bought").
- **Fix 2: a direct per-run path.** The pusher wrote and credited through the generic `PrefetcherPipe` calls, which
  find the receiver's ring, cursor, counters and NoC address again on every call. It now keeps one 64 B record per
  receiver (ring NoC address, credit-word addresses, credit counts, stage counters) and issues the write, the
  flush-tagged last packet and the credit atomic itself, with the pipe's protocol unchanged
  (`PrefetcherPipe::receiver_ring` documents it). `credit_sent` went from 1096 to 420 B of code. In the profile build,
  pusher cycles per run fell from 1374 to 1041 and busy cycles from 1198 to 854 (E6 → E8). With fake DRAM, delivery
  rose 25–65% below 1 MiB: 2 receivers at 256 KiB of stage 86 → 113–123 B/cycle, at 512 KiB 99 → 162–168 (256 KiB
  receiver rings) and 150 → 184–189 (512 KiB rings); 1 receiver at 512 KiB 129 → 198 (E8).
- **Minimum stage at full bandwidth.** With the pusher setting the pace (fake DRAM), after both fixes (E8):
  - 2 receivers reach 113–123 B/cycle at 256 KiB, 162–168 at 512 KiB with 256 KiB receiver rings, and 184–189 at 512
    KiB with 512 KiB rings.
  - 1 receiver reaches 123 B/cycle at 256 KiB and 198 at 512 KiB.
  - See "Clock conversion" for what these are at the target part's clocks: 210 GB/s needs 105–150 emulator B/cycle,
    depending on how much of the per-run time scales with the DM clock. 256 KiB of stage now meets 105 with either
    receiver count, and 512 KiB with 256 KiB receiver rings meets 150.
- **Real DRAM on the emulator** tops out near 108–112 B/cycle (one DRAM bank); the direct path adds 15–20% below
  512 KiB of stage there (E8). Below 384 KiB of stage it reaches only
  ~60 B/cycle, because each share holds one run and its read and write do not overlap. Cutting shares into 2 runs
  (E7) buys 10–18% there with real DRAM and loses up to 25% with fake DRAM; 4 runs always loses. The default stays
  1 run per share.
- **The per-run cost achieved is ~650–800 emulator cycles: 0.33–0.4 µs at the target's 2 GHz DM clock, 2.6–3.2× the
  plan's 125 ns** (it was ~1000–1400 before the direct path; the tile-counter handoff takes about another 10% off in
  the profile build, E11). The planning budget (256 KiB, two 14–36 KiB runs per
  receiver) assumed 125 ns. At the measured cost, a 210 GB/s pusher needs runs of B × F ≈ 68–84 KB, and the stage ring,
  split per receiver, holds one such run per receiver: R receivers need about R × 68–84 KB.
- **A second pusher halves the stage ring, as long as the ring is split per receiver.** Each pusher then carries half
  the bandwidth at the same cost per run, so its runs can be half as long. One pusher has the bandwidth (184–198
  emulator B/cycle at 512 KiB, against 105–150 needed), so a second pusher would be for L1, not for speed. It was not
  measured (the emulator has 2 receivers and the build has one pusher). See "Clock conversion and a second pusher".
- **Tile counters for the stage handoff** (E11, H3). The DE has no semaphore registers, but each DM reaches 64
  overlay tile counters over RoCC: 10 cycles to read against 38 for an uncached L1 word at the target's clock ratio,
  and a cross-DM round trip 3.1× faster (measured on Horizon). Counting each receiver's unpushed stage bytes in one
  cut the profile build's cycles per run 1123 → 946 and raised fake-DRAM delivery by a median 5.2% (up to 19% at 512
  KiB of stage).
- **Clock split, measured at the target's ratio** (Horizon, H1/H2). NoC issue, cache maintenance and tile counters
  are all DM-clocked; an uncached L1 load is 16 DM + 15 NoC cycles. So the per-run cost scales mostly with the DM
  clock, and 105 B per DM cycle is the target at 2 GHz. Horizon's NoC sets the pace of every point there, so the
  whole per-run cost could not be split by measurement.
- **Slow points are single stalls the dispatch engine does not see** (E12, E13): one 10k–100k-cycle gap, at a tensor
  boundary, on every receiver at once, during which the DE's own cycle counters barely advance. The cause is not
  found; a stall inside the kernels' handshakes is ruled out. See "Slow points".
- **One run per share at the target's share size** (E16, E17). 256 KiB of stage for 3 receivers leaves ~78 KiB
  shares after the header, so 72 KiB runs of 8 KiB blocks. Measured with 2 receivers and 72 KiB single-run shares:
  95–96 B/cycle (772 cycles per run) once each tensor is a whole number of shares; two runs per share reach 118–127
  (~600 cycles per run). With 3 receivers each share has two other receivers' runs to hide its turnaround behind,
  which the 2-receiver measurement puts within the pusher's time (projected, not measured): ~120 B/cycle, ~240 GB/s
  at 2 GHz, against 105 needed. The test's own 256 KiB tensors (32 blocks, not a multiple of a 9-block share) had
  cut runs to 5.2 blocks and delivery to 64 B/cycle. See "One run per share at the target's share size".
- **Two more per-run costs removed** (E25–E33). The pusher added each write to NoC counters that sit in a cache
  line all DM cores of the engine share, so the line moved between pusher and reader once per run each way (a
  run's first write took 79–98 cycles without the line against 23–27 with it); it now counts per tensor. And a
  run's last packet goes out in the same pass as the run, setting three registers. Together, with fake DRAM:
  +9% at 72 KiB single-run shares (103 B/cycle), +16% to +23% where the pusher sets the pace, +25% where the
  receiver's acks do. See "Changes 4 and 8 in the pull request's pusher".
- **The region header is sized for 32 receivers on every lane:** 7.6 KiB plus 10.6 KiB per DRAM lane (18.3 KiB at 1
  lane, 135 KiB at 12). Sized for 12 receivers it would be 5.1 KiB plus 5.4 KiB per lane.

## How it was measured

- **Emulator:** ZEBU `emu-quasar-2x3_DISPATCH`: 1 DE, 2 workers, 1 DRAM bank, so at most 2 receivers. Every clock is
  100 MHz, so one DM cycle = one NoC cycle here. The Horizon emulator (H1–H3) runs the same layout at the target's
  DM:NoC ratio; see "Clocks". `PERF_L1_HASH=1` (the default) is on. With the hash on, one worker
  core writes 228 B/cycle to a neighbour; with it off, about 61 (measured, E2, `MeasuresWorkerNocBandwidth`).
- **craq-sim (functional checks only):** its cycle counts mean nothing. It has 4 receivers on 2 banks. Every change
  ran the production functional tests there (`Delivers*`, `Trades*`, `RelaysOut*`: 8 tests, all pass).
- **Bench builds:** `TT_METAL_TENSOR_PREFETCHER_BENCH=<items>` (rtoptions) compiles the DE kernels with:
  - `MICRO`: microbenchmarks at kernel start;
  - `PROFILE`: per-phase cycle counters, instructions retired, and four Rocket hardware event counters that the host
    selects per sweep point;
  - `FAKE_DRAM=2`: the reader reads 64 B per run instead of the run, so neither DRAM nor the NoC's read side sets the
    pace;
  - `OPT=Os|O3`: the kernels' optimization level (default -O2).

  A mode word in the bench area switches features per tensor (counters off, real DRAM in a `FAKE_DRAM` build, single
  optimizations off in the builds before E8). Production builds have none of this: the mode is a constant 0 and the hooks compile out.
- **Several builds in one emulator session:** `TT_TP_BUILDS="b1|b2|..."` with `--gtest_repeat` gives each repeat its
  own bench string, so one ZEBU slot (often a 1 h queue) measures several builds.
- **Delivery number:** `SweepsStageRingForDelivery`. Receivers run `prefetcher_pipe_arrival_timer.cpp`, which stamps
  each batch of ring/pop entries as it arrives and pops it unread. B/cycle = receivers × block bytes / the slowest
  receiver's steady cycles per block. All points use 8 KiB blocks and 4 MiB per receiver.
- **Caveat on the profile builds:** compiling `PROFILE` in costs 25–35% of delivery even with the counters switched
  off (E6: e.g. 86.3 → 66.4 B/cycle at 256 KiB), because the hooks grow the hot loop's code. Breakdowns come from
  profile builds; bandwidths come from builds without it.

## Microbenchmarks (DE DM core)

Cycles for one op, mean of 32. All measured (E4; E2 within 10% except where noted), except the rows marked cited.

| Op | Cycles |
|---|---|
| Cached load, L1 D$ hit (dependent chain) | 3.0 |
| Cached store, L1 D$ hit | 2.0 |
| Uncached load (dependent chain) | 34.0 |
| Two independent uncached loads, both used | 69.2 (they serialize: the L1 D$ is blocking) |
| Uncached store | 12.2 |
| Uncached store then uncached load of it | 62.3 |
| `fence` | 1.9 |
| Cached store + `flush_l1_dcache(line)` | 42.4 |
| `flush_l1_dcache(line)`, clean line | 7.2 |
| `invalidate_l1_dcache(line)` | 9.8 |
| Invalidate L1 D$ line + cached load (L2 hit) | 35.6 |
| Cached store + `flush_l2_cache_line` | 147.2 |
| `flush_l2_cache_line`, clean line | 32.6 |
| `invalidate_l2_cache_line` (fenced) / async | 32.4 / 14.1 |
| Invalidate L2 + L1 D$ lines + cached load (from L1 SRAM) | 111.8 |
| `remuw` / `divuw` by a run-time value (dependent) | 8.0 / 8.1 |
| Write trid sent query / read trid flushed query | 17.7 / 17.9 |
| Posted `noc_fast_atomic_increment` issue | 21.4 |
| 64 B NoC write issue | 16.3 |
| 8 KiB NoC write issue, command buffer idle | 9.2 |
| Flush tags + 8 KiB write + tags back, idle | 12.2 |
| 8 KiB write issue right after a 64 KiB write | 50.2 |
| Flush-tagged 8 KiB write right after a 64 KiB write | 57.0 |
| Posted atomic issue right after a 64 KiB write | 49.2 |
| `noc_set_packet_tags` to flush and back | 3.1 |
| 16 KiB NoC write issue | 27.1 |
| 64 B NoC write, issue to sent / to acked | 60.2 / 81.1 |
| 16 KiB NoC write, issue to acked | 172.2 |
| 64 KiB NoC write, issue to sent | 375.3 (175 B/cycle, loopback) |
| 64 B NoC read of own L1, issue to landed | 83.8 |
| Ping-pong round trip with another DM, cached / uncached words | 150.5 / 109.8 |
| L1 I$: 4 KiB, 2-way (32 sets × 64 B) | cited: overlay RTL config `TTOverlayConfig.scala` (`WithL1ICacheSets(32)`, `WithL1ICacheWays(2)`); Overlay spec §4.14 says 2-way |
| L1 D$: 4 KiB, 2-way, blocking | cited: same file; Overlay spec §4.9 gives 4 KiB |
| 4 hardware event counters per core, Rocket event sets | cited: same file (`WithNPerfCounters(4)`), `RocketCore.scala` event list; counting works (measured, E5) |

## Coherence findings

All measured (E2 and E4 agree).

- **DM ↔ DM through the cached path is coherent.** A cached load of a line another DM just stored to through its
  cache saw the new value 32 of 32 times (0 stale).
- **Cached and uncached views do not see each other.** An uncached load of a line another DM stored to through its
  cache was stale 32 of 32 times: the store stays in that DM's write-back D$. A cached load after another DM's
  uncached store to a line this DM had cached was stale 32 of 32 times: uncached stores do not invalidate other DMs'
  copies.
- **NoC writes are not seen through the cached path without an invalidate.** After a NoC write to a line this DM had
  cached, a cached load returned the old value. Invalidating the L1 D$ line alone was enough to see the new value
  here; a cached poll loop without invalidates never saw it.
- **NoC reads do not see dirty D$ data.** A NoC read of a line dirty in the L1 D$ returned the old value, and still did
  after `flush_l1_dcache`; it saw the new value only after `flush_l2_cache_line`.
- **A shared line is safe to flush.** A line written both by a cached store and by a NoC write lost no NoC word when
  the D$ flushed it.

So the pipes' credit words must stay on the uncached alias (or be invalidated before each read), as they are.

A NoC write that carries the packet snoop tag is the exception (cited: the Quasar RTL's NoC snoop configuration
defaults to writing the data into the L2 as clean). The receivers' acks use it, so the pusher reads the acked word
through its cache; a cached copy can lag an ack still in flight but never lead it, so the pusher re-reads the uncached
word before it waits.

## Where the per-run time goes

Profile build, fake DRAM, 2 receivers, 512 KiB stage, 256 KiB receiver rings, pop 8 (16 blocks = 128 KiB per run).
Per run, measured:

| | E5, -O2, old layout | E5, -Os, old layout | E6, -Os, hot/cold layout | E8, -Os, direct path | E9, -Os, runs planned once | E11, -Os, tile-counter handoff |
|---|---|---|---|---|---|---|
| Cycles in `push_tensor` | 1728 | 1574 | 1374 | 1041 | 858 (13.1 blocks per run) | 946 |
| Busy cycles (credit + issue + scan + space) | — | — | 1198 | 854 | 715 | 754 |
| Instructions retired | 691 | 743 | 725 | 598 | 478 | 533 |
| IPC | 0.40 | 0.47 | 0.53 | 0.57 | 0.56 | 0.56 |
| I$-blocked cycles | 549 | 225 | 283 | 144 | 120 | 149 |
| I$ misses | 21 | 7 | 10 | 5 | 4 | 5 |
| D$-blocked cycles | 138 | 241 | 58 | 31 | 39 | 54 |
| Long-latency interlock cycles | 82 | 89 | 90 | 83 | 58 | 40 |
| Delivery, this build (B/cycle) | 69.3 | 75.8 | 82.6 | 110.2 | 97.8 | 108.1 |

Runs are 16 blocks except in E9, where this point ran shorter runs; per block, E8, E9 and E10 all cost 65–70 cycles
and E11 59. The same point varies by up to 10% between passes of one build (E10: 1123 cycles per run in the first
counter pass, 1018 in the second), so compare per block and across both passes. E11 against E10, both passes: 1123 →
946 and 1018 → 915 cycles per run; the reader's long-latency interlock cycles per pass fell 166 → 82.

In E11 the busy 754 cycles split into credit 148 (atomic 28), issue 194, scan 340 and space 72. The scan now reads
every receiver's tile counter on every visit (10 cycles each) instead of an uncached word only when the share looked
short.

In E9 the busy 715 cycles split into credit 145 (atomic 23), issue 181 (tail 62), scan 312 and space 77. Its delivery
at this point came in below E8's although the pusher's cycles per run fell 18%: the reader waited for the pusher on 42
passes, and the same point varies by 10–15% between runs (see "Bandwidth against stage bytes").

In E8 the phase counters split the busy 854 cycles into credit 193 (of it the credit atomic 27), issue 234 (of it the
held-back last packet 60), scan 345 and space checks 82; the second counter set gives 5 D$ misses, 53 load-use
interlock cycles, 13 replays and 16 mispredicts per run. The instruction counts in these builds include the profile
hooks themselves (a cycle-counter read and an add per phase, several per loop pass), so they overstate what the
production build runs.

In E6 the phase counters split the same 1374 cycles into credit 265 (of it the credit atomic 113), issue 366 (of it the
held-back last packet 142), scan 400 and space checks 167. Other measured facts that shaped the work:

- Per-run time hardly depends on run size: 1–16-block runs all cost ~800–1650 cycles (E2). So bandwidth rises almost
  in proportion to run size, and run size is capped by the stage share and by half the receiver ring.
- In E4, the pusher made only 18 loop passes for 32 runs (~3100 cycles per pass), while the ops a pass issues add up
  to a few hundred cycles by the microbenchmarks. That gap is what pointed at instruction fetch.
- The reader is not the limit: it spends most of its idle passes waiting for the pusher to free a share (E4–E6).

## What each change bought

| Change | Where | Measured effect |
|---|---|---|
| Cache each receiver's NoC base in the pipes (no 2 uncached config loads per write and credit) | `prefetcher_pipe.h`, pusher | No measurable change in E4 (A/B by mode bit: within ±3%), while fetch stalls dominated. Kept in 9a0d2d9b1e0; superseded by the direct path below. |
| Keep the last acked count read; reload only when the cached one does not show room | `prefetcher_pipe.h`, pusher | Space-check cycles 245 → 159 per run; delivery unchanged in E4 (same reason). Superseded by the direct path below. |
| `owns_receiver` skips the division with one thread | `prefetcher_pipe.h` | Removes a ~8-cycle `remuw` per call; not measurable alone. Kept. |
| Build the pusher at -Os (old layout) | bench `OPT=Os` | Cycles per run 1728 → 1574, I$-blocked 549 → 225, delivery +12–17% (E5, profile builds). |
| Hot/cold layout: `push_tensor`, `credit_sent` hot and out of line; `serve`, `finish`, `abandon`, `drain` cold | pusher | Hot code 3.9 KiB contiguous at -O2 (was spread over a 9.2 KiB `kernel_main`). With the layout, -O2 and -Os deliver the same (E6), so production stays at -O2. Against the old layout: +0–10% in the -Os profile builds (E5 → E6, same build flags); +35–50% against the -O2 old-layout bench build (E5 → E6). A clean A/B of the production build with fake DRAM was not run (see below). |
| Direct per-run path: one 64 B record per receiver, write, flush-tagged tail and credit atomic issued by the pusher (`PrefetcherPipe::receiver_ring`); replaces the NoC-base and acked caches above | pusher, `prefetcher_pipe.h` | Profile build: 1374 → 1041 cycles per run, I$-blocked 283 → 144, `credit_sent` 1096 → 420 B. Fake DRAM, production build: +25–65% below 1 MiB of stage (E6 → E8), e.g. 2 rx at 512 KiB 99 → 162–168 B/cycle. Real DRAM: +15–20% below 512 KiB. Kept. |
| Plan each run once, when the last one is written, instead of on every receiver visit | pusher | E9: per block 65 → 65.5 cycles in the profile build (this point's runs were shorter); fake-DRAM delivery within noise of E8. Kept (fd1322e26da). |
| Throttle the pusher's terminate poll and plan the reader's reads once per pass | pusher, reader | E10: delivery +0.3% (fake DRAM) and +0.8% (real DRAM) median against E9; the reader's instructions per pass rose 704 → 819. Reverted. |
| Stage counts through overlay tile counters (one per receiver, RoCC) instead of uncached L1 words | `tensor_prefetcher_fifo_device.h`, pusher, reader | E11 against E10: profile build 1123 → 946 cycles per run, pusher long-latency interlocks 101 → 40, reader 166 → 82; fake-DRAM delivery median +5.2% over 29 points (+7.8% in the profile build), up to +18–19% at 512 KiB of stage; real DRAM −0.3% (one bank sets the pace). Horizon (H3 against H2, NoC-bound): pusher busy cycles −10%, delivery +1–5%. Kept. |
| Receivers ack with their new total in a snooped write (Quasar, one credit lane); the pusher reads the acked word through its cache and re-reads the uncached word only when the cached one shows too little room | `prefetcher_pipe.h`, pusher | E14 profile pair, 6 points: space check 92.8 → 88.0 cycles per run, lower at 4 of 6 points, so within noise. Delivery within noise (below). Kept: no cost measured, and it takes the uncached load out of most ring checks. |
| Set the write command buffer's constant registers (transaction type, request and response VCs) once per tensor; each write sets only its trid, source, destination and length | pusher | E14 profile pair: issue 146.5 → 130.3 cycles per run, lower at 6 of 6 points (by 6 to 30). Delivery within noise (below). Kept. |
| Several runs per share (overlap read and write) | host runs-per-share setting | E7: real DRAM +10–18% at 256–384 KiB with 2 runs; fake DRAM 0 to −25%; 4 runs always loses. Default stays 1. |

E14 delivery, fake DRAM, 2 receivers, 8 KiB blocks, pop 1/8 (B/cycle; "old" reads the acked word uncached and sets
every write register, as the PR head before these two changes did; two passes of old and new, one of each change alone):

| Stage / receiver ring | Old | New | Write trim only | Snooped ack only |
|---|---|---|---|---|
| 256 / 256 KiB | 118.1, 107.3 | 128.8, 126.7 | 125.5 | 109.8 |
| 512 / 256 KiB | 169.8, 149.8 | 154.3, 153.1 | 75.0 (stall) | 175.0 |
| 1024 / 256 KiB | 181.6, 200.9 | 207.6, 176.7 | 175.5 | 183.4 |
| 256 / 512 KiB | 119.0, 121.0 | 122.9, 122.7 | 123.2 | 116.7 |
| 512 / 512 KiB | 192.0, 20.6 (stall) | 189.1, 137.7 | 186.5 | 178.2 |
| 1024 / 512 KiB | 192.2, 193.0 | 197.8, 203.7 | 188.0 | 195.1 |

Two passes of one build differ by up to 15%, more than either change's expected 1–2%, so delivery does not separate
them; the profile pair does (table above). The sweep ran 8 builds with receivers acking by snooped total and never
hung, which also shows the hardware takes an inline write's LEN register as its size in bytes (see craq-sim below).

Receiver credit loop (E4, E5, measured):

- **Receiver ring size:** runs are capped at half the receiver ring, so it matters when the stage share is larger
  than that. At 1 MiB of stage, 2 receivers: 128 KiB rings → 37–39 B/cycle, 256 KiB → 68–74, 512 KiB → 123–150.
- **Pop size:** freeing more of the ring at a time helps a little: pop 2 → 8 gave +10–20% (E4: 49.5 → 58.1 at 256 KiB;
  123 → 150 at 1 MiB with 512 KiB rings).
- **Crediting earlier:** each run is already credited as soon as its trid shows sent, and its last packet carries the
  NoC flush tag so the receiver commits the data first. There is nothing earlier to credit at without splitting runs,
  which raises the per-run count.

## Bandwidth against stage bytes

Fake DRAM (the pusher sets the pace), the direct per-run path at -O2, 8 KiB blocks, pop 8. B/cycle, measured, E8
(E6, the hot/cold layout with the generic pipe calls, in brackets):

| Stage ring | 2 rx, 256 KiB rings | 2 rx, 512 KiB rings | 1 rx, 512 KiB ring |
|---|---|---|---|
| 64 KiB | — | — | 43.5 (37.0) |
| 128 KiB | 66.8 (50.7) | 64.3 (49.6) | 73.5 (58.5) |
| 192 KiB | 73.5 (56.7) | 69.4 (56.4) | 82.6 (60.8) |
| 256 KiB | 122.9 (86.3) | 113.2 (88.4) | 123.3 (109.8) |
| 384 KiB | 116.5 (90.5) | 108.7 (86.5) | 121.1 (97.1) |
| 512 KiB | 168.2; 162.3 (99.2) | 184.0; 188.8 (150.4) | 198.2 (129.4) |
| 768 KiB | 158.9 (119.3) | 160.1 (126.3) | — |
| 1 MiB | 184.8; 189.0 (123.1) | 184.7; 189.0 (194.0) | — |

The second number, where there is one, is the same point in the counter pass of the same build (`mode=0;pmc=1`).

Real DRAM (1 bank), production build, E8 (E6 in brackets):

| Stage ring | 2 rx, 256 KiB rings | 2 rx, 512 KiB rings | 1 rx, 512 KiB ring |
|---|---|---|---|
| 64 KiB | — | — | 29.7 (26.6) |
| 128 KiB | 45.9 (38.6) | 45.8 (41.4) | 45.4 (38.8) |
| 192 KiB | 55.4 (47.4) | 56.8 (48.7) | 61.4 (54.1) |
| 256 KiB | 70.1 (59.5) | 70.9 (59.3) | 64.5 (60.6) |
| 384 KiB | 81.4 (69.2) | 75.5 (64.5) | 77.1 (78.5) |
| 512 KiB | 94.0; 95.6 (96.6) | 98.4; 87.2 (83.0) | 93.7 (91.9) |
| 768 KiB | 105.3 (99.7) | 108.9 (102.2) | — |
| 1 MiB | 111.5; 111.7 (109.2) | 110.2; 110.9 (107.7) | — |

Reading the tables:

- Steps, not a smooth curve: a run is at most min(share, half the receiver ring), and runs do not cross a share's
  end. When the share equals one run, read and write of that share take turns (single-buffered); once the share
  holds two runs, they overlap. 384 KiB with 2 receivers (192 KiB shares, 128 KiB runs) is no better than 256 KiB
  because its shares split into a 128 KiB and a 64 KiB run.
- Real DRAM flattens near 110 B/cycle: one emulator DRAM bank. The direct path moves the real-DRAM numbers less
  than the fake ones (10–20% below 512 KiB, 0–5% above), because the bank, not the pusher, sets the pace there.
- Real DRAM flattens near 108 B/cycle in E6 for the same reason. At small stages it is well under the fake-DRAM
  number, because single-buffered shares wait for each DRAM read.

E7, several runs per share, before the direct path (B/cycle, measured; "real" is the production build, "fake" the `FAKE_DRAM=2` build):

| Stage ring, receivers, rings | real 1 / 2 / 4 runs | fake 1 / 2 / 4 runs |
|---|---|---|
| 128 KiB, 2 rx, 256 KiB | 41.8 / 27.6 / 22.8 | 51.3 / 38.5 / 22.9 |
| 256 KiB, 2 rx, 256 KiB | 60.2 / 61.9 / 42.4 | 86.8 / 66.9 / 42.6 |
| 384 KiB, 2 rx, 256 KiB | 70.1 / 74.0 / 37.7 | 88.2 / 77.4 / 54.3 |
| 512 KiB, 2 rx, 256 KiB | 95.4 / 90.3 / 74.8 | 116.2 / 116.0 / 73.8 |
| 256 KiB, 2 rx, 512 KiB | 57.1 / 65.7 / 43.4 | 87.4 / 65.2 / 40.4 |
| 384 KiB, 2 rx, 512 KiB | 34.7* / 70.9 / 56.6 | 85.1 / 77.2 / 52.0 |
| 512 KiB, 2 rx, 512 KiB | 69.9* / 88.0 / 75.7 | 149.5 / 112.5 / 72.6 |
| 128 KiB, 1 rx, 512 KiB | 40.0 / 39.5 / 33.4 | 60.4 / 52.3 / 36.9 |
| 256 KiB, 1 rx, 512 KiB | 58.8 / 69.7 / 62.2 | 107.0 / 86.4 / 64.0 |
| 384 KiB, 1 rx, 512 KiB | 74.5 / 84.4 / 73.1 | 93.2 / 89.3 / 74.4 |
| 512 KiB, 1 rx, 512 KiB | 92.0 / 23.7* / 93.9 | 133.7 / 135.4 / 110.7 |

\* Below the same point in E6 (34.7 vs 64.5, 69.9 vs 83.0) or its neighbours: the intermittent slow points listed
under "What could not be verified".

- With the pusher setting the pace (fake), more runs per share never wins: each extra run is another fixed cost.
- With real DRAM, 2 runs per share gains 10–18% where a share holds one run (256–384 KiB), because the reader fills
  one run while the pusher sends the other; 4 runs per share loses everywhere.
- The fake-DRAM points repeat E6 within 3% (86.8 vs 86.3, 149.5 vs 150.4, 107.0 vs 109.8), so the tables are stable
  outside the slow points.

## One run per share at the target's share size

The target part's DE budget is 256 KiB for 3 receivers. After the region header (18.3 KiB at 1 lane) and a 2 KiB ack
ring, each share is ~78 KiB: 9 blocks of 8 KiB, so single-run shares carry 72 KiB runs. The emulator has 2 receivers,
so E16 and E17 measure 72 KiB shares with 2 receivers. Fake DRAM, the production kernels of the bench tree
(afd3cf35948), 8 KiB blocks. B/cycle, measured, two passes of the same build; blocks per run from the profile build;
real DRAM from the production build:

| Share | Receiver ring, pop | Blocks per receiver per tensor | Fake DRAM | Blocks per run | Real DRAM |
|---|---|---|---|---|---|
| 72 KiB, 1 run | 144 KiB, 1/3 | 32 (E16) | 63.7, 64.7 | 5.2 | 51.4 |
| 72 KiB, 1 run | 288 KiB, 1/6 | 32 (E16) | 68.5, 67.6 | 5.1 | 53.0 |
| 72 KiB, 1 run | 144 KiB, 1/3 | 36 | 85.0, 85.3 | 9.0 | 54.2 |
| 72 KiB, 1 run | 144 KiB, 1/3 | 72 | 95.4, 94.8 | 9.0 | 61.4 |
| 72 KiB, 1 run | 288 KiB, 1/6 | 36 | 87.2, 86.6 | 9.0 | 55.1 |
| 72 KiB, 1 run | 288 KiB, 1/6 | 72 | 96.2, 95.8 | 9.0 | 60.9 |
| 144 KiB, 2 × 72 KiB | 144 KiB, 1/3 | 32 (E16) | 84.3, 84.1 | 5.4 | 69.4 |
| 144 KiB, 2 × 72 KiB | 144 KiB, 1/3 | 36 | 114.6, 108.7 | 7.8 | 77.9 |
| 144 KiB, 2 × 72 KiB | 144 KiB, 1/3 | 72 | 126.6, 118.4 | 8.2 | 84.0 |
| 128 KiB, 1 run | 256 KiB, 1/8 | 32 | 124.9, 115.5 (E16: 127.3, 117.1) | 16.0 | 72.7 |
| 128 KiB, 1 run | 256 KiB, 1/8 | 64 | 138.0, 144.4 | 10.9 | 75.1 |

- **Tensor boundaries split runs.** A run ends at its share's end and at its tensor's end. The delivery test's tensors
  are 256 KiB per receiver, 32 blocks, which 9-block shares do not divide, so runs came out 9, 9, 9, 5, then 4, 9, 9,
  9, 1, and so on. Once a share is split, it stays split: the share frees space in the pieces the pusher wrote it in,
  the reader stages those pieces as they free, and the pusher sends what is staged rather than wait for its planned
  run. Runs averaged 5.2 blocks with the pusher, not the reader, setting the pace (the reader waited on the pusher 68
  times, the pusher on the reader 14). With tensors a whole number of shares (36 or 72 blocks) runs are 9.0 blocks and
  delivery rises 33–50%. The 256 KiB tensors cost 128 KiB shares nothing because 32 blocks is two shares.
- **The receiver ring does not matter here:** 144 and 288 KiB rings deliver within 3%.
- **With one run per share, 2 receivers leave the share's turnaround exposed.** A 72 KiB run takes 772 cycles with one
  run per share and ~600 with two (delivery, 72-block tensors). In the profile build the difference is waiting: busy
  882 against 659 cycles per run, of which scan 515 against 294, and idle 80 against 10. The share can be refilled
  only after its write has left L1, and with 2 receivers the pusher is back after one other run.
- **3 receivers (projected, not measured).** Call T the time from a share's write to that share being staged again.
  With 2 receivers and one run per share the pusher waits for it, so a round of 2 runs takes T: T ≈ 2 × 772 = 1544
  cycles. With 3 receivers a round is the longer of 3 runs at the pusher's own cost, 3 × ~600 = 1800, and T. If T does
  not grow with the third receiver, the pusher sets the pace with ~15% to spare: ~120 B/cycle, ~240 GB/s at 2 GHz if
  the per-run cost scales with the DM clock, against 105 B/cycle (210 GB/s) needed. 105 B/cycle needs a 72 KiB run
  every 702 cycles. The floor, if the third receiver hid nothing, is the 2-receiver number, 95 B/cycle (191 GB/s).
- **The source must keep up within the same window.** With real DRAM, single-run shares deliver 54–61 B/cycle against
  78–84 with two runs per share, because each share's refill waits for its own write (one emulator DRAM bank caps
  delivery near 110). On the target the refill has about two other runs' time, ~1200 DM cycles (0.6 µs at 2 GHz): a
  72 KiB read at 210 GB/s takes 0.35 µs, so the source's round trip has to stay within ~0.25 µs. Not measured.
- **Real tensors.** Each tensor boundary costs about one short run per receiver, so the loss shrinks as tensors grow
  per receiver; matmul weight slabs of several MB per receiver would barely notice it. Letting a run wrap a share's
  end (two writes, one credit) would keep a split from carrying into the next tensor. Not built.

## Chosen configuration and its L1 footprint

Production code: the direct per-run path at -O2 (this branch's last commit), 1 run per share. The host still gives
the stage ring all unused DE L1, as before. A cap belongs in the target's dispatch-engine L1 plan, sized from the
numbers below, because the right size depends on how many receivers a request names there.

L1 footprint = region header + stage ring. The header (`RegionLayout`, `tensor_prefetcher_fifo.hpp`, computed from
its constants) is:

| Part | Bytes | Sized by |
|---|---|---|
| Control block (terminate, FIFO pointers, ring size, runs, signal slots) | 1152 | fixed |
| Request FIFO, 16 slots | 16 × (128 + 128 × lanes) | lanes (DRAM banks) |
| Staged / pushed counters | 4096 | kMaxReceivers = 32, one line each |
| Pipe sender state, 2 pages per lane | 8832 × lanes | kMaxReceivers = 32 |
| Kernel state (reader's selector scratch) | 512 | fixed |
| **Total** | **7808 + 10880 × lanes** | 18.3 KiB at 1 lane, 92.6 KiB at 8, 135 KiB at 12 |

Sizing `kMaxReceivers` to 12 would make it 5248 + 5504 × lanes (10.5 KiB at 1 lane, 48.1 KiB at 8). Not done: 32
receivers per request is the host's documented limit today.

Configurations, emulator (1 lane), fake DRAM, B/cycle measured in E8:

| Configuration | Stage ring | L1 total | B/cycle | Meets 105 (2 GHz) | Meets 150 (1.4 GHz) |
|---|---|---|---|---|---|
| 2 rx, 256 KiB rings | 256 KiB | 274 KiB | 123 | yes | no |
| 2 rx, 512 KiB rings | 256 KiB | 274 KiB | 113 | yes | no |
| 1 rx, 512 KiB ring | 256 KiB | 274 KiB | 123 | yes | no |
| 2 rx, 256 KiB rings | 512 KiB | 530 KiB | 162–168 | yes | yes |
| 2 rx, 512 KiB rings | 512 KiB | 530 KiB | 184–189 | yes | yes |
| 1 rx, 512 KiB ring | 512 KiB | 530 KiB | 198 | yes | yes |
| 2 rx, 512 KiB rings | 1 MiB | 1042 KiB | 185–189 | yes | yes |

So the smallest measured configuration that carries 210 GB/s is a 256 KiB stage ring (274 KiB of L1 at 1 lane) with
one or two receivers, if the per-run time scales with the DM clock, and a 512 KiB stage ring (530 KiB) if it scales
with the NoC clock. Before the direct path the second case needed 512 KiB receiver rings and only just met 150; now
256 KiB receiver rings meet it too. 384 KiB is no better than 256 KiB here, for the run-splitting reason above.
Above 512 KiB with two receivers the pusher is no longer the limit (the 1 MiB points equal the 512 KiB ones).

## Clocks: what the emulators run, and a split measured at the target's ratio

**Why the Quasar emulator's clocks are 100 MHz.** Emulator MHz are virtual time: ZEBU steps every clock domain from
one base period, and integer multiples of that period emulate fastest. The Quasar `2x3_DISPATCH` testbench
(`tb_emu_clks.sv`) runs DM = NoC = AI = 100 MHz and AXI at 71.43 MHz (cited). The 1:1 DM:NoC ratio is a testbench
choice, not the part's. One DM cycle there is one NoC cycle, so E1–E10 cannot split the per-run time between the two
clocks.

**Horizon at two clock profiles.** The Horizon emulator (`emu-horizon`, same 2x3 layout, 2 workers, so 2 receivers)
has selectable clock profiles (cited, `flavour.yml`): `build` runs NoC/AXI/AI at 100 MHz and DM at 200 MHz (DM:NoC
2.0); `perf` runs NoC/AXI/AI at 1400 MHz and DM at 2000 MHz (1.43, the target part's ratio). H1 ran `build`, H2
`perf`, same kernels (fd1322e26da), same tests. Neither profile prints its clocks; the NoC-bound ops below fell by
1.37–1.39× from H1 to H2, against 1.40 expected, which confirms the profile took effect (measured).

With cycles counted on the DM clock (`rdcycle`), an op that costs `a` DM cycles plus `b` NoC cycles reads
a + b × (f_dm / f_noc). Two ratios give `a` and `b` (measured, H1 and H2; microbenchmarks repeat within ~2%):

| Op | H1 (2.0) | H2 (1.43) | DM part `a` | NoC part `b` |
|---|---|---|---|---|
| Uncached load (dependent chain) | 46.8 | 38.0 | 16 | 15 |
| Uncached store | 16.3 | 11.6 | 0 | 8 |
| Ping-pong round trip with another DM, uncached words | 155.4 | 133.6 | 79 | 38 |
| Ping-pong, cached words | 152.7 | 150.1 | ~145 | ~5 |
| 64 KiB NoC write, issue to sent | 2136 | 1542 | 58 | 1039 (63 B per NoC cycle) |
| Pusher credit phase per run (profile build, 128 KiB stage) | 276 | 240 | 150 | 63 |
| NoC write/atomic issue, trid queries, `remuw`, cache flushes and invalidates | same | same | all | 0 |

- **An uncached L1 access is half DM, half NoC/L1 clock:** at the target ratio a dependent uncached load costs
  16 + 15 × 1.43 ≈ 38 DM cycles (19 ns).
- **Issue costs are all DM-clocked.** Writing a NoC command buffer, querying a transaction id and the cache maintenance
  ops did not change between the profiles.
- **So the per-run instruction work (the bulk of F) scales with the DM clock**, and the 105 B per DM cycle target
  applies; the uncached loads in the credit and scan phases carry about half their cost on the NoC clock.

Horizon's NoC is much slower than Quasar's emulator NoC: a 64 KiB write takes 1039 NoC cycles from issue to sent (63
B per NoC cycle) against 375 on Quasar (175 B per cycle). Every Horizon sweep point is therefore NoC-bound (24–43 B
per DM cycle), and delivery there says nothing about the pusher. H1 → H2 delivery rose by a median of 30% (fake
DRAM) and 37% (production), close to the 40% the NoC clock rose.

## Semaphores, tile counters and scratch registers for the stage handoff

The reader and the pusher pass staged and pushed byte counts through uncached L1 words: one store on one side, one
uncached load on the other, per run and per scan reload. Other cross-DM paths on the DE:

- **Semaphore registers: none on the DE** (cited). The NEO semaphore registers (0x0184_0000) sit in the Tensix
  register block. The generated Quasar dispatch-engine register map has EDC/BIU at 0x0180_0000 and no semaphores, and
  tt-metal's DE watcher already uses an L1 atomic in place of semaphore 31.
- **Overlay tile counters** (cited, `tt_llk_interface.rdl`): 4 interfaces × 16 counters at 0x0300_3000, reachable
  from each DM by RoCC instruction (`overlay::fast_llk_intf_*`) or MMIO. A POSTED write adds to posted, an ACKED
  write adds to acked; a read returns occupancy (posted − acked), 16-bit.
- **cluster_ctrl scratch registers** (cited): 32 words at 0x0300_0080 on the DE (the Tensix copy is at 0x40).

Measured on Horizon (DM cycles; identical in H1 and H2, so all DM-clocked; `MICRO` build, mean of 32):

| Op | Cycles |
|---|---|
| Tile counter occupancy, RoCC read (dependent) | 10.1 |
| Tile counter posted increment, RoCC | 2.6 |
| Tile counter RoCC increment + RoCC read | 6.5 |
| Tile counter occupancy, MMIO load / posted increment, MMIO store | 38.2 / 24.0 |
| cluster_ctrl scratch register load / store | 20.4 / 8.6 |
| Ping-pong round trip with another DM: tile counters / scratch regs / uncached L1 words | 42.7 / 94.9 / 133.6 |

At the target's clock ratio a tile-counter read is 3.8× cheaper than an uncached L1 load (10 vs 38 cycles), an
increment is 4× cheaper than an uncached store, and a cross-DM round trip is 3.1× faster. The RoCC path matters: the
same counters through MMIO cost as much as L1. Scratch registers sit in between. craq-sim models the tile counters
(the ping-pong completes) but not the DE scratch registers (`tt_cluster_ctrl_wr32` throws), so the bench's
`NO_SCRATCH` item skips them there.

## Clock conversion and a second pusher

The emulator runs every clock at 100 MHz; the target part runs the DMs at 2 GHz and the NoC at 1.4 GHz. 210 GB/s is
105 B per DM cycle or 150 B per NoC cycle. Which applies depends on where the per-run time goes (E8 counters, -Os
profile build, ring 512 KiB, 256 KiB receiver rings, per run of 1041 cycles):

- DM-clocked: 598 instructions at IPC 0.57, of which 144 cycles I$-blocked (I$ refills come from the DMs' L2), and
  mispredicts (16 per run).
- L1/NoC-clocked: D$-blocked 31 and about half of the long-latency interlocks 83 (uncached loads of credit and
  staged words: 34 cycles each at 1:1, of which ~15 NoC cycles, measured on Horizon).
- NoC issue (the credit atomic's 27, the held-back packet) is DM-clocked: issue costs did not move with the NoC clock
  on Horizon.

So most of the per-run time is DM-clocked, and the 105 B/cycle (2 GHz) target is the one that applies (measured op
split, "Clocks"). The data path
is not the limit at either clock: one core writes 228 B per NoC cycle (measured, E2), 319 GB/s at 1.4 GHz.

**Per-run cost.** The production build was not profiled (the hooks cost 25–35%). From the profile build, 847–1041
cycles of pusher time per 128 KiB run (598 and 498 instructions, hooks included). From delivery: 2 rx, 512 KiB stage,
256 KiB rings carries 168 B/cycle, a 128 KiB run every 780 cycles; 1 rx, 512 KiB stage carries 198, a 256 KiB run
every 1324 cycles with its NoC transfer overlapped. Call it F ≈ 650–800 emulator cycles: 0.33–0.4 µs at 2 GHz
(0.46–0.57 µs if it scaled with the NoC clock). That is 2.6–3.2× the plan's 125 ns, down from 4–5.6× before the
direct path (F ≈ 1000–1400).

**Stage ring for R receivers.** The ring is split evenly between a request's receivers, and the pusher visits them in
turn at F per run. Each share then has to hold the bytes its receiver needs for one round of R runs: B/R × R × F =
B × F. So:

- run ≥ B × F = 210 GB/s × 0.33–0.4 µs ≈ 68–84 KB;
- stage ring ≈ R × B × F: 2 receivers ≈ 136–168 KB, 4 ≈ 272–336 KB, 8 ≈ 544–672 KB.

Steps in run size round these up: a share holds whole runs and two of them overlap read with write, so the measured
2-receiver point that first meets 105 is 256 KiB (128 KiB shares), and the one that meets 150 is 512 KiB. The 256 KiB
planning budget with two 14–36 KiB runs per receiver carries only 35–90 GB/s per pusher at this per-run cost.

**A second pusher.** With two pushers, each serving half the receivers at half the bandwidth, each share needs
B/2 × F, and the stage ring halves: R × B × F / 2 (2 receivers ≈ 68–84 KB, 8 ≈ 272–336 KB). That is the case for a
second pusher. Speed is not the reason: one pusher already reaches 184–198 emulator B/cycle. Costs: one more DM (the
DE has 12, of which about 2 go to other work), and NoC transaction ids (the reader and pusher take 10 of the
prefetcher's 12, so two pushers would share 6). Not measured: the emulator has 2 receivers and the kernels have one
pusher.

**What would lower the stage ring further, in order of expected effect (not measured):**

1. A stage ring shared by all receivers instead of split per receiver. The reader stages runs in the order the
   pusher sends them, so the ring needs about 2–3 runs in all (≈ 140–250 KB at 210 GB/s) whatever R is. It costs
   head-of-line blocking when one receiver's ring is full.
2. A lower per-run cost. The receiver scan is still the largest part (340 of 946 cycles per run in E11). With the
   tile counters each visit costs a 10-cycle RoCC read instead of an uncached load, but the scan still visits every
   receiver and grows with R. A ready mask the reader posts (one more tile counter, or a bit per receiver) would let
   it skip receivers with nothing staged.
4. Cheaper tensor boundaries: 1.1k pusher and 1.5–1.9k reader cycles per tensor (see "Slow points").
3. A second pusher (above).

## Slow points

Every sweep since E5 has had a few points 2–10× below their neighbours and below the same point in another pass: 19
points under 35 B/cycle across E5–E11 alone, in every counter mode, with 1 or 2 receivers, at 256 KiB to 1 MiB of
stage, in fake-DRAM and real-DRAM builds. E12 logged each receiver's gaps between batches, and E13 added the DE's own
cycle counts per request and per tensor boundary (`PROFILE` builds).

What a slow point is (measured, E12 and E13):

- **One stall, not a slower rate.** Batches arrive at the usual pace (median gap ~100 cycles, longer gaps at run and
  tensor boundaries), except for a single gap of 10k–100k cycles. A point looks uniformly slow only when that gap falls
  in the timed second half.
- **Both receivers stall together**, at the same batch.
- **It always starts at a tensor boundary.** All 17 stalls over 9k cycles in E12's fake-DRAM passes and E13 fell
  between two layers, where the pusher spends about 20% of its time.
- **The DE does not see it.** Over a stalled point the receivers' span grew by 30k–100k cycles, while the pusher's
  and the reader's request cycles, which enclose every push, did not (512 KiB stage, 512 KiB rings: span 128,630
  against 35,494 in the normal pass, pusher request 52,418 against 48,384 cycles). So during the stall the DE's
  cycle counter advanced far less than the workers'.
- **Frequent:** 4–7 of 22 points in each profile-build pass, 1 of 22 in a plain `FAKE_DRAM=2` pass, and more in
  production (real DRAM) passes.

Ruled out:

- A missed or late credit recovered by a later poll, and any other wait inside the kernels: either would add to the
  pusher's or reader's own cycles, which stay normal.
- The reader's plan: the pusher waits 350–650 cycles per request for it, in stalled and normal points alike.
- DRAM: fake-DRAM builds stall too.
- Host request writes: the 8 layers are one request, written once before delivery starts.
- The group selector read: the sweep names no selector.

Not ruled out: the emulator stopping or slowing the dispatch engine's clock relative to the workers'. Its trigger
would have to be something the DE does at a tensor boundary. The next step is a common time base readable by both the
DE and the workers, or the emulator's clock-control trace, around one stall. Until then, comparisons in this report
skip the stalled points, and bandwidth tables list them as measured.

Separate from the stalls, **every tensor boundary costs 1.1k pusher cycles and 1.5–1.9k reader cycles** (E13: 9–11k
and 12–16k over 8 tensors, first tensor's layout included). At the receivers, a tensor boundary shows as a 3–5k-cycle
gap against 1–1.5k for a run boundary within a tensor (E12). With 256 KiB per receiver per tensor that is about a fifth
of the pusher's request time at these sizes, and it falls as tensors grow. Not optimized here.

## Share-end splits, and what a faster reader buys (E18–E24)

**Splits persist.** A 32-block tensor does not divide a 9-block share (runs of 9, 9, 9, 5), so the next tensor
starts mid-share and every later run stops at the share's end. The share then frees in pusher-run pieces, the reader
refills each piece with one read, and the pusher sends what is staged, so the pieces never merge. The kernels keep
the share layout from one sweep point to the next while the ring size does not change, so a point inherits the split
of the point before it. Measured in one session (E22, fake DRAM, 144 KiB ring, 72-block tensors): 94.7 B/cycle with
whole-share runs (9.0 blocks/run), 72.3 after a 32-block point split the shares (4.9 blocks/run). E20 and E21 ran
the 32-block tensors first on each ring; the gap to E17 that looked like session drift was this.

**Carrying a run across the share's end (E18–E21, not adopted).** A pusher that carries a run on from the share's
start (two writes, one credit) was 5–15% slower than the pusher above at 5 of 6 points and equal at one. Runs grew
only from 4.9 to 5.4 blocks, because the reader's piecewise staging, not the share's end, is what cuts them. Making
it wait for the whole planned run gave 9-block runs but needed two reads and two writes per run, and no net gain.

**A faster reader (E22–E24, not adopted, kept as bench items).** Two rewrites of the reader's loop, each compared
with the reader above in the same emulator session:

- `READER_V2`: a pass reads every run that fits, so the reads on both sides of a share's end share a pass and an id;
  one record per receiver; a pass's share bytes are recorded when it is issued rather than replayed when it lands.
- `READER_V3`: V2, plus the wait as a loop of its own. A receiver whose next run does not fit records the pusher
  count that makes room for it, and the wait asks only for the oldest pass's id and each waiting receiver's counter
  (about 45 instructions and three RoCC queries a turn, against about 185 instructions for an idle trip of the full
  loop). It also publishes landed passes between the steps of a tensor boundary.

B/cycle, pusher as above, E24 (one session); "split" points follow the 32-block point on the same ring:

| Ring / tensor blocks | fake DRAM: reader above | V3 | V3 without boundary publishing | real DRAM: reader above | V3 |
|---|---|---|---|---|---|
| 144 / 36, aligned | 86.1 | 89.4 | 85.8 | 54.9 | 57.2 |
| 144 / 72, aligned | 94.2 | 97.3 | 94.6 | 58.9 | 60.1 |
| 256 / 32 | 124.8 | 133.8 | 125.7 | 75.6 | 72.4 |
| 144 / 32, split | 65.8 | 61.7 | 63.7 | 51.4 | 49.7 |
| 144 / 36, split | 66.2 | 65.7 | 67.4 | 56.6 | 56.2 |
| 144 / 72, split | 73.2 | 70.0 | 71.3 | 60.4 | 60.6 |
| 288 / 32 | 86.2 | 85.6 | 85.6 | 70.5 | 64.4 |
| 288 / 72 | 104.0 | 103.1 | 103.2 | 81.7 | 80.9 |

V2 against the reader above (E22): +0.4% to +3.0% on the aligned, 256 and 288 points with fake DRAM, −1% to −5% on
the split points, and −4% to −8% on four of the eight real-DRAM points (within 2% on the others).

What the numbers say:

- The reader is not what limits delivery. In the profile build at 144 / 72 aligned, V3 makes 760 wait turns for 120
  passes: about six turns of waiting for the pusher per pass. The reader above already idled about once per pass in
  a loop several times as long. The time a split read's extra pass took was slack.
- What a split costs is the pusher's extra run, which a cheaper read does not remove: the pusher's per-run cycles
  move little with the reader (1157 with the reader above, 1105 with V3, at 144 / 72 aligned, profile builds).
- Publishing between the steps of a tensor boundary is worth 3–6% with fake DRAM where tensors are a few runs long
  (the first three rows). The reader's boundary is about 1.5k cycles of uncached slot reads per tensor, during which
  a landed pass used to wait.
- With real DRAM, V3 loses 4% and 9% at the two points whose tensors are one or two runs of a large share. The
  reads of two receivers, or of both sides of a share's end, that share a pass are published only when the last of
  them lands; with a slow source that is later than one read per pass. Not confirmed with a profile run.
- Waiting until the whole planned run fits (`WHOLE_RUNS`, a V2/V3 bench item) heals a split within a tensor: +12%
  at 144 / 32 (E22), level on aligned shares, and −2% and −7% at 288, where the receiver ring holds the pusher to
  6-block runs and the reader waits for a whole 18-block share. Lingering at a tensor's end for its last passes to
  land gained nothing and cost 26% at 144 / 32 split; it is not in V3.

So the levers left are the pusher's per-run cost and the number of runs, not the reader's loop.

## The pusher's pass, step by step, and a leaner one (E25–E30)

All of this is the pusher above (`OLD_PUSHER` in the bench: the pull request's kernel before changes 4 and 8 below
went into it) with bench items compiled in. Changes 4 and 8 are now in the pull request's pusher; see the next
section for that kernel's own measurements.

**Method.** `TRACE` has each kernel record its events (a word each: cycle, event, receiver, count) into cached lines
of its own, 256 events after the first `TT_TP_TRACE_SKIP`, and copy them out when the request finishes. `TRACE=2`
adds the steps inside a pusher pass and `TRACE=3` the steps inside each write's issue. A recorded event costs about
10 cycles, so a trace build delivers 15–35% less than its plain build; step times below include that. The static
instruction counts are from the same builds' disassembly.

**Where a pass's cycles go** (measured, `TRACE=2`, fake DRAM, emulator; cycles include about 10 per recorded step):

| Step | Instructions | Cycles |
|---|---|---|
| Pass start to credit check done, nothing in flight | 29 | 31–36 |
| Read a receiver's staged count (one `llk_intf_read`) | 52 | 62–66 |
| A receiver with nothing staged | | about 60 |
| Ring space, from the acked count it has / after reading it again | | 45–54 / 85–114 |
| Issue the held-back last packet | | about 45 |
| Issue a run's head | 60 | about 70 |
| Book the run and plan the next | 75 | 95–110 |
| A run seen sent to its credit issued | 51 | 58 |
| An idle pass | | 200–290 |

Cycles track instructions at 1.2–1.4 cycles each everywhere but one place.

**The one place: the first write after the reader has been active** (measured, `TRACE=3`). From a write's issue to
its packets counted is 23–27 cycles when the line is in the pusher's cache and 79–98 when it is not. The line is
the dispatch engine firmware's: `.firmdata` is at L1 0x8e00 in the reader's ELF and in the pusher's, one copy for
every DM core of the engine, and the 64 B line at 0x8e00 holds `noc_posted_writes_num_issued` (0x8e08),
`noc_nonposted_writes_acked` (0x8e10), `noc_nonposted_writes_num_issued` (0x8e18), `noc_reads_num_issued` (0x8e20),
`my_y`, `my_x` and `bank_to_dram_offset` (0x8e38) (cited: the two ELFs' symbol tables). The pusher adds to the two
write counters on every write; the reader adds to the read counter on every `noc_async_read` and loads
`bank_to_dram_offset` to form each DRAM address. So the line moves between the two cores once per run in each
direction, and the pusher pays 55–70 cycles for it on a run's first write.

The standard NoC API keeps these counters for every write, tagged with an id or not (cited:
`noc_nonblocking_api_v3.h`). On this NoC mode the barriers do not read them back: they wait on
the RoCC's own count of outstanding transactions (cited: `noc_cmd_buf_common.h`, the dedicated-NoC barriers). Other
readers of the counters were not searched for exhaustively (firmware between kernels, the watcher, another NoC
mode), so the lean pass below delays the counts and never drops them. Their updates are also plain `+=` from
several cores, which is a hazard of the shared copy, not of this kernel.

**A leaner pass (`LEAN`, bits of `LEAN_MASK`).**

1. Ask whether the oldest run has left before calling anything to credit it.
2. Read the terminate word (an uncached read) once in 64 idle passes.
4. Count a write's packets in a word of the kernel's own, and add them to the shared counters when the pusher stops
   issuing: at a tensor's end, before it waits for the next tensor's block count, in `finish` and `abandon`, and
   after 32 idle passes in a row. Any wait that could be for another core therefore starts with the counters right.
8. Issue a run's flush-tagged last packet as soon as the run is booked, not a pass later, writing only the three
   registers that differ from the head's write.

B/cycle, E28 (one emulator session, measured). The baseline ran first and last; its 256 / 32 point in the first run
had one 127k-cycle stall (see "Slow points") and is left out. Gains are against the mean of the two baseline runs.

| Ring / tensor blocks | fake DRAM: pusher above (two runs) | 4 | 4 + 8 | all four | real DRAM: pusher above | 4 + 8 | all four |
|---|---|---|---|---|---|---|---|
| 144 / 36, aligned | 87.2, 86.4 | 84.1 (−3%) | 93.2 (+7%) | 95.2 (+10%) | 53.1 | 51.8 (−2%) | 52.4 (−1%) |
| 144 / 72, aligned | 95.4, 92.9 | 95.4 (+1%) | 101.6 (+8%) | 96.7 (+3%) | 58.4 | 64.4 (+10%) | 58.5 (+0%) |
| 256 / 32 | 118.3 | 122.4 (+3%) | 124.3 (+5%) | 122.2 (+3%) | 75.8 | 66.6 (−12%) | 74.2 (−2%) |
| 144 / 32, split | 64.5, 64.6 | 70.0 (+8%) | 73.2 (+13%) | 73.1 (+13%) | 51.1 | 54.6 (+7%) | 56.3 (+10%) |
| 144 / 72, split | 72.8, 74.3 | 82.0 (+11%) | 90.5 (+23%) | 90.2 (+23%) | 61.6 | 66.6 (+8%) | 65.1 (+6%) |
| 288 / 72 | 117.1, 119.3 | 133.6 (+13%) | 137.6 (+16%) | 134.2 (+14%) | 82.3 | 86.0 (+4%) | 87.0 (+6%) |

What the numbers say:

- **Changes 4 and 8 carry the gain; 1 and 2 add nothing.** Alone, 1 and 2 were within ±7% with no pattern (E27),
  and all four together are level with 4 + 8 here.
- **The gain is largest where the pusher is the limiter**: the split points (two runs per share, pusher never
  idle) and the 288 KiB ring. On the aligned 144 KiB points, where the pusher waits for the reader, it is 7–8%.
- **Deferring the counts keeps most of what dropping them gave.** E27 measured change 4 as "never count": +10%,
  +21% and +22% at the last three rows, against +8%, +11% and +13% deferred. Only the deferred form is correct for
  the rest of the engine.
- **With real DRAM the gain is 4–10% at four points and absent at 144 / 36.** One point lost 12% with 4 + 8 (256 /
  32) with no long gap in its record, and was level with all four changes; one sample each, so not explained.
- **A run's last packet can go out early because the wait is short.** With the last packet issued right after the
  booking (`TAIL_EARLY`, E26: +5% to +13% at five of six fake-DRAM points, level with real DRAM), head to last
  packet is 140–150 cycles: the command buffer takes the next write once the head's packets are handed to the NoC,
  not once they have left.
- `TIGHT_WAIT` (an idle pass that polls only the oldest run's id and the short receivers' counts) lost 4–37% at
  five of six fake-DRAM points (E26) and is not pursued; the cause was not found.

Against the target's need of 105 B/cycle at 72 KiB single-run shares (the two aligned 144 KiB rows): 93–102 B/cycle
with fake DRAM, up from 86–95.

Checks (measured): craq-sim, pusher above with all four changes, the dispatch-engine suite 15 of 15; with change 4
alone, 4 + 8 and 2 + 4 + 8, the 7 delivery tests each; emulator, every build above through the six sweep points.

**A stall that only trace builds hit (E25, E27–E30; cause not found).** Five deliveries never finished, all in
`TRACE` builds: 5 of 66 trace deliveries across E25–E30, against none of 150 plain ones in the same sessions. Two
were with the lean pass, two with the pusher above unchanged, one with `READER_V3`; they fell on three different
sweep points, and the same build and point passed in another session. `TRACE_RING` (each kernel keeps its newest
256 events and dumps them with its state when the host asks) and the test's watchdog (`TT_TP_STALL_S`) caught three
of them (E28–E30): the kernels' state in all three, the receivers' in the last two, the host's threads in the last.
What they showed (measured):

- Both prefetcher kernels were waiting for the next request, with nothing in flight: every block of the point
  pushed and credited, the reader's staged and issued counts equal. Their cycle counters kept running (161k
  cycles between two dumps 33 s apart), and in E28 their last events were 0.76M cycles before the first dump.
- Each receiver had acked everything it was sent (the pusher's acked words, read cached and uncached, equal its
  sent counts), and each receiver core's go message read done.
- The host's main thread was in `FDMeshCommandQueue::finish`, waiting for outstanding reads, and the
  completion-queue reader was in a read of the completion queue's word in DRAM (one gdb sample per stall, so a
  read that never returns and a poll that never sees the event look the same).

So the delivery completes and the host is never told. The kernels measured here are idle by then; what is left is
the dispatch kernels' completion path or the emulator's host channel. Why only trace builds is not known. What
they add is a burst of up to 256 uncached L1 stores from each prefetcher core as a request ends, which is also
when the receivers finish; `PROFILE` builds, which store 64 uncached words per tensor, are the ones with the most
slow points (above). That is a correlation, not a finding. Ruled out as the stall's cause (cited,
`noc_cmd_buf_common.h`): the shared NoC counters, since on this NoC mode the barriers wait on the RoCC's count of
outstanding transactions and never read them.

Seen in the same sessions: two slow points whose one long gap was nearly the same length, 127.3k and 127.7k cycles
at the two receivers of a plain build with the pusher above (E28, 256 / 32) and 127.9k in a lean trace build (E30,
144 / 32), both at the boundary after the sixth tensor. A stall of one fixed length points at a wait that times out
rather than at a slower rate; which wait was not found.

## Changes 4 and 8 in the pull request's pusher (E31–E33)

The pull request's pusher now counts its writes per tensor (change 4) and sends a run's last packet in the same pass
as the rest of the run (change 8). It is the pusher the bench builds when neither `OLD_PUSHER` nor `WRAP_PUSHER` is
set, and it carries no bench hooks, so `PROFILE`, `TRACE` and `MICRO` cover the pusher only with `OLD_PUSHER`.
With the last packet no longer held back, the held-packet state and its checks in the credit loop, the idle path,
`finish` and `abandon` are gone from the kernel.

B/cycle, E33 (one emulator session, measured; each build ran twice, second run after all the first runs). "Before"
is `OLD_PUSHER`; "bench form" is `OLD_PUSHER` with `LEAN_MASK=12`, one run.

| Ring / tensor blocks | fake DRAM: before | now | gain | bench form | real DRAM: before | now | gain |
|---|---|---|---|---|---|---|---|
| 144 / 36, aligned | 27.8\*, 59.2\* | 95.6, 96.1 | see below | 92.4 | 53.4, 53.0 | 54.8, 55.2 | +3% |
| 144 / 72, aligned | 93.1, 95.4 | 103.4, 102.8 | +9% | 102.2 | 58.6, 58.7 | 61.2, 58.7 | +2% |
| 256 / 32 | 128.7, 128.8 | 128.6, 129.5 | 0% | 118.2 | 75.4, 76.7 | 77.5, 77.8 | +2% |
| 144 / 32, split | 61.9, 68.1 | 76.2, 74.7 | +16% | 70.2 | 50.7, 51.6 | 57.2, 58.2 | +13% |
| 144 / 72, split | 73.7, 72.7 | 90.9, 88.5 | +23% | 89.7 | 59.6, 61.0 | 67.1, 68.6 | +13% |
| 288 / 72 | 121.0, 119.5 | 139.1, 140.8 | +16% | 140.5 | 82.1, 83.3 | 86.0, 86.4 | +4% |

\* Both "before" runs of this point had one long gap at the same tensor boundary at both receivers (56k and 13.5k
cycles; see "Slow points"). Against E28's 87.2 and 86.4 for the same build and point, the gain is about +10%.

- The pull request's pusher matches its bench form, and E28's gains hold: largest where the pusher sets the pace
  (split points, 288 KiB), none at 256 / 32 where the reader does.
- E28's one loss (256 / 32, real DRAM, −12%) did not recur: +2% in both runs.
- Against the target's need of 105 B/cycle at 72 KiB single-run shares (the two aligned 144 KiB rows): 96 and 103
  B/cycle with fake DRAM.
- **Where the receiver's acks set the pace** (144 KiB ring, 36-block tensors, the receiver popping one block at a
  time, fake DRAM; measured, two runs each): with 16 KiB receiver rings 26.3 and 26.2 B/cycle against 20.9 and 21.0
  before (+25%); with 32 KiB rings 40.4 and 40.5 against 32.1 and 32.1 (+26%). Runs here are 1–2 blocks, so the
  fixed cost per run is most of the time.

Checks (measured): the dispatch-engine suite with no bench items, 15 of 15 on the emulator (E33) and on craq-sim;
craq-sim also 7 of 7 delivery tests each with `OLD_PUSHER`, `OLD_PUSHER` + `LEAN_MASK=12` and `WRAP_PUSHER`.

**Why three registers are enough for the last packet, and why issuing it early costs nothing extra** (cited: the DM
core's RoCC accelerator RTL). The accelerator accepts no RoCC command, a bare register write included, while a
command buffer, the simple buffer or an address generator is busy with an earlier issue; a write is busy until its
last packet's header is accepted (about 5 cycles per 8 KiB packet; E4 measured an atomic at 49 cycles behind a 64
KiB write against 21 alone). So the pass has to wait out the head's packets before any next RoCC command, whichever
it is. The pusher books the run between the head's issue and the last packet's registers, which uses that wait for
work with no RoCC command in it. That the booking covers the whole wait is inferred from E26's 140–150 cycles from
head to last packet, not observed directly.

Not built: a DM core has two full command buffers (cited: `noc_nonblocking_api.h`; by convention one for writes,
one for reads), and registers written before the head's issue do not wait. The last packet could be programmed on
the second buffer first, leaving one issue after the booking. That would save about two register writes per run
(an estimate of ~10 cycles, not measured), and whether two buffers' packets leave in issue order was not tested.

**The trace-build stall's host side is a poll, not a hung read** (measured, E31–E33): during a healthy long test
the completion-queue reader thread's voluntary context switches rise about 18 per second in the same read. So the
E30 sample is a reader that polls and never sees the completion.

**Slow points again fell on one tensor boundary.** E33's two long gaps (56k and 13.5k cycles, both in "before"
runs at 144 / 36) were at the boundary where E28's and E30's 127k gaps were, at both receivers at once. Three
lengths rule out the single fixed timeout suggested above. What that boundary has in common across builds is the
host's side: the request FIFO and the emulator's host channel. Not verified.

## Pusher and reader hot-path, boundary and idle-poll changes (E34–E36)

Two observations drove a combined pusher + reader pass:

- **Back-to-back request slots drained the reader's pipeline.** Each lane's FIFO page (`kLanePageBytes == 128`) fits
  one layout (64 B), one header (12 B) and two entries (40 B), so an 8-layer delivery arrives as four back-to-back
  `PREFETCH` slots. The reader previously called `land_all_passes()` unconditionally at the end of every slot,
  draining its in-flight reads three extra times per delivery even when `requests.next_slot()` was already another
  `PREFETCH` slot.
- **Uncached polls and per-tensor overhead set the floor on small shares.** Both kernels polled the uncached
  `terminate` word (~38 cycles, measured earlier) on every idle pass, and the reader polled `stage_counts::unpushed()`
  (10 cycles per receiver) even while in-flight reads already filled the share. On every tensor, both kernels also
  re-ran `plan_tensor()` (uncached config-page and layout loads), and the pusher bounced out of hot text through cold
  `serve()`.

Changes promoted to production:

- **Pusher (`tensor_prefetcher_pusher.cpp`, hot text ~3.3 KiB — fits the 4 KiB I$):**
  - Pre-program the constant `scmdbuf` registers for posted credit atomics once when `LanePipes` opens (`issue_credit`
    writes 3 RoCC registers on V2, 2 on V3, plus issue; requires 16 B-aligned `sent_noc_addr`, asserted).
  - Free the stage share (`stage_counts::add_pushed`) before `issue_credit()`, and update `Rx`/queue state after
    `scmdbuf_issue_trans` to overlap with the accelerator's busy window.
  - Fix `ring_space()` so `want_bytes == to_end` takes the fast path (previously missed half of aligned runs), early-
    return after a snooped cached ack refresh, and return the payload length to avoid a second multiply.
  - Keep `serve()` and `push_request()` hot; reuse open `LanePipes` metadata and per-`layout_offset` geometry across
    tensors and continuing slots; credit completed runs at tensor boundaries before uncached loads; replace
    `Rx::{written, pushed}` and the 128 B stack `blocks_sent[]` array with `Rx::{inflight_stage_bytes, blocks_left}`
    and `tensor_max_run` (keeping `sizeof(Rx) == 64`), pad `Run` to 16 B; guard `credit_sent()` inline; accumulate
    write packet counts in a local register (once per run); and check `terminate_requested()` / flush write counts
    every 32 idle passes.
- **Reader (`tensor_prefetcher_reader.h`, `tensor_prefetcher_reader.cpp`, `stage_tensor` ~1.7 KiB):**
  - Keep read passes in flight across back-to-back `PREFETCH` slots (draining before layout change, non-`PREFETCH`
    slots, or exit) and publish landed passes at slot and tensor boundaries before uncached loads.
  - Cache pipe topology across slots and deduplicated layout geometry per `layout_offset`; load `num_groups` and
    `selector_mode` in one 32-bit uncached read and skip layout loads when `selector_mode == NONE`.
  - Precompute per-receiver `slab_noc_base_` once per tensor, pre-program `read_cmd_buf` VC registers once, cache
    `SRC_COORD` across reads (3 RoCC writes/read instead of 6 on V2), and defer `noc_reads_num_issued` updates.
  - Set read `trid` only when a pass issues a read; skip `stage_counts::unpushed()` when in-flight reads alone fill
    the share or `pushed_seen == staged`; and check `terminate_requested()` every 32 idle passes.

B/cycle, E35 (one emulator session, measured; each build ran twice, second run after all the first runs). "Before"
is the E33 production build (`132b5fcd932`); "now" is the promoted build above (`OPT_PUSHER + OPT_READER + OPT_V2`).

| Ring / tensor blocks | fake DRAM: before | now | gain | real DRAM: before | now | gain |
|---|---|---|---|---|---|---|
| 144 / 36, aligned | 92.5, 97.7 | 110.4, 112.0 | +17% | 52.8, 54.0 | 76.1, 72.3 | +39% |
| 144 / 72, aligned | 105.6, 103.1 | 121.1, 119.3 | +15% | 59.2, 60.4 | 78.8, 78.5 | +32% |
| 256 / 32 | 122.7, 125.7 | 155.4, 160.4 | +27% | 77.7, 78.3 | 93.5, 93.2 | +20% |
| 144 / 32, split | 77.8, 73.2 | 88.1, 86.2 | +15% | 58.5, 59.4 | 64.6, 64.1 | +9% |
| 144 / 72, split | 88.5, 89.2 | 96.4, 93.1 | +7% | 66.2, 66.7 | 75.3, 76.2 | +14% |
| 288 / 72 | 146.5, 141.3 | 164.0, 164.4 | +14% | 85.0, 73.7\* | 91.7, 91.7 | +8% |
| 144 / 36, 16 KiB rx rings, pop 1 | 25.9, 25.9 | 28.7, 28.8 | +11% | 25.9, 26.0 | 28.7, 28.7 | +11% |
| 144 / 36, 32 KiB rx rings, pop 1 | 39.9, 39.7 | 44.8, 44.7 | +12% | 39.8, 39.2 | 44.6, 44.7 | +13% |

\* One "before" run had a boundary stall; gain is against the clean 85.0 run.

- Both 72 KiB single-run aligned points clear the 105 B/cycle target with fake DRAM (111 and 120 B/cycle average),
  and real-DRAM throughput at those points rises +32% to +39% (the idle-poll throttling alone added +14–15% on top of
  the E34 boundary/RoCC changes because single-run 72 KiB shares spend most of each pass polling for the read to land).
- **Ruled out (E34, measured):** waiting for a whole planned run in the reader (`OPT_WHOLE_RUNS`, capped at the
  receiver pipe's half-ring). It matched or trailed on aligned points and regressed real-DRAM split points by −7% to
  −11% (64.0 → 51.4–54.0 at 144 / 32; 70.5–72.8 → 61.0–63.2 at 144 / 72) by removing DRAM-read / pusher-write overlap.
- **Verification (measured):** the promoted production kernels pass all 15 `DispatchEngineTensorPrefetcherFixture`
  functional tests on craq-sim (15 of 15, plus `MeasuresWorkerNocBandwidth`) and on the emulator (E36, 15 of 15,
  4,817 s).

## What could not be verified

- **Clock scaling of the whole run.** The DM/NoC split of single ops is measured (Horizon at two ratios, see
  "Clocks"), but the pusher's per-run cost F at the target's clocks is not: Horizon's slower NoC sets the pace of
  every point there, so its delivery does not show F, and the Quasar emulator, where the pusher sets the pace, runs
  1:1. F at 2 GHz is estimated from the Quasar runs and the op split.
- **More receivers.** The emulator has one bank and two workers, so at most 2 receivers; the Horizon emulator has the
  same 2 workers. A simulation of the target part with its 3 workers and one DE exists but was not run. The stage-ring sizes for more
  receivers, and the effect of a second pusher, come from the per-receiver share model, not from runs. The scan's
  cost with many receivers is unknown.
- **The target part's memory.** Real-DRAM numbers here are bounded by one emulator DRAM bank (~108 B/cycle).
- **A clean A/B of the layout change in production.** Fake-DRAM builds without the profile hooks were measured only
  with the new layout (E6). The before numbers come from profile builds (E5), which carry the hooks' own cost.
- **Intermittent slow points: not explained.** See "Slow points" for what E12 and E13 measured and ruled out. In
  short: each is one stall of 10k–100k receiver cycles, it starts at a tensor boundary, and the dispatch engine's own
  cycle counters do not see it.
- **craq-sim hang across pipe sets.** On craq-sim, a second set of pipes in one device session (any change of block,
  receiver ring or stage ring between sweep points) hangs in `TensorPrefetcherManager::stop` →
  `wait_for_fifo_retired`, also with the production build. It did not happen on the emulator. The sweep test reuses
  pipes across points to avoid it. Not investigated further.
- **`Delivers*` under a FAKE_DRAM build** hung on craq-sim (FAKE_DRAM leaves stage data unwritten, so those
  correctness tests are not meant for it); production builds pass.

## craq-sim gaps found

- **Inline writes land one byte.** craq-sim decodes an inline write's LEN register as a byte-enable mask even without
  MISC.BYTE_ENABLE, so tt-metal's LEN=4 (the documented transfer size) writes only the low byte. Values under 256
  hide it. Acking with a total exposed it: the first test hung once a total passed 255. With LEN read as a size (a
  local craq build), all 12 functional tests pass; the emulator agrees with the size reading (E14).
- **Snoop tag.** craq-sim aborts on PACKET_TAGS.snoop_bit by design. The functional runs used
  `TTSIM_QSR_CACHE_LEGACY_COHERENCE=1`, which snoops every L1 write, so craq checks the ack protocol but not the
  snoop path; the emulator runs check that.

## Reproducing

```bash
# inside an IRD container, worktree tt-metal-wt-52893, after building unit_tests_ttnn
GTEST_REPEAT=2 TT_TP_BUILDS="FAKE_DRAM=2|" \
TT_TP_SWEEP="ring=128,256,512,1024;block=8;rx=2;rxring=256,512;pop=8" \
  bash /proj_sw/user_dev/jbauman/claude-scratch/l1diet_emu_run2.sh <log> DispatchEngineTensorPrefetcherFixture.SweepsStageRingForDelivery 16200
```

`tblocks=N` in a sweep spec sets each tensor to N blocks per receiver (E17 used 36 and 72 with 9-block shares). Add `PROFILE` to a build and `mode=0;pmc=1` (I$/D$ blocked, long-latency interlock, I$ misses) or `pmc=2` (D$ misses,
load-use, replays, mispredicts) to a sweep spec for the per-run breakdown. `parse_sweep.py <log>` tabulates the
points.
