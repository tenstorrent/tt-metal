# Changelog: relu2_expert_ffn

## Phase 0 — Core implementation

- **SUPPORTED**: dtype [bfloat16], weight_dtype [bfloat8_b], x_layout [ROW_MAJOR], fp32_dest_acc_en [False], geometry [mappable]. EXCLUSIONS: none.
- **Scheme**: one generic-op dispatch for all 16 experts. I-split weight-stationary: 14 groups × 8 compute cores each hold their expert's W1[:, 2 cols] and W2[16 rows, 6 cols] slices in L1 (read once per expert, prefetched one expert ahead); 8 prep cores read row-major x, tilize, multicast each [4×8]-tile block (rotating `ttnn.Mcast`); `a` gathered within each 8-core group (rotating `ttnn.Mcast`), mm2 partials reduce-scattered 14-way to owner cores (TileSum). Offsets/counts read on device only.
- **Accuracy**: PCC 0.9996, relative RMS 0.029 (limit 0.995 / 0.06) on model shapes.
- **Golden**: 8 / 8 pass (supported_pass 8).
- **Perf (device ns)**: typical 1600 rows 1 790 000 (target 1 333 000); hot 4000 rows 2 620 000 (target 2 933 000).
- **Issues**: rotating-sender `ttnn.Mcast` needs rectangular receiver groups (mcast.cpp:85-89) → gather groups are rows of 8 + 4×2 blocks and the x multicast covers the full compute+prep rectangle; `matmul_block` spill/reload under 16-bit DEST never reconfigures the packer to a bf8 out CB → mm1 uses packer L1 accumulation.
- **Tests added**: `test_relu2_expert_ffn.py` (acceptance, 4 cases), `test_relu2_expert_ffn_precision_baseline.py`, `test_relu2_expert_ffn_perf.py` (profiling bench).

## Refinement 1 — Keep the x pipeline flowing across expert boundaries (typical profile)
- Date: 2026-12-24
- What was done: W_DEPTH 2→3 (weight slices for the next expert are reserved without waiting for compute to finish the previous one, so the reader keeps acking x multicast rounds across expert boundaries); MAX_BLOCK_K_TILES 8→16 (KB=16: 3 x rounds per chunk instead of 6, 3 mm1 K-blocks). L1 footprint ≈ 1.23 MB per compute core.
- Perf (device ns, golden metrics): typical 1 790 000 → 1 264 253 (target 1 333 000 ✓); hot 2 620 000 → 1 971 839; 16×32 rows 1 630 000 → 1 130 332; 1×2048 760 000 → 684 797.
- Accuracy achieved: PCC 0.9995–0.9998 on all golden shapes (tolerance 0.995 / rel-RMS 0.06).
- Golden test progress: 8/8 passing
- Issues encountered: one transient profiler exit (70) on a --profile run; a re-run passed.
- Tests added: none (perf bench `test_relu2_expert_ffn_perf.py` reused).

## Refinement 2 — Per-chunk compute and rendezvous cost (hot profile)
- Date: 2026-12-24
- What was done: (1) WEIGHT_ISSUE_SPREAD knob (default 1): the reader reserves the next expert's weight slots up front but issues the 192 tile reads in one piece per x round of the current expert, so the bandwidth-paced issue loop no longer blocks x acks. (2) MM2_LAG knob (default 0): optional lag-1 software pipeline — compute runs mm2 + owner sum of chunk i−1 after mm1 of chunk i, writer publishes owner "ready" before the gather and reduces chunk i−1 after gathering chunk i; W1/W2 slots are now fronted/released independently. Measured neutral → parked at 0.
- Perf (device ns, golden metrics): hot 1 971 839 → 1 807 463; typical 1 264 253 → 1 157 237; 16×32 1 130 332 → 1 179 994 (noise band); 1×2048 684 797 → 687 010.
- Accuracy achieved: PCC 0.9995–0.9998 on all golden shapes.
- Golden test progress: 8/8 passing
- Issues encountered: one unit-directory run showed 3 failed / 4 errors (107 s vs ~38 s, log overwritten); 3 repeat runs, 20 dev-mode stress calls and 16 acceptance repeats all passed — treated as a transient of the shared board, not reproduced.
- Tests added: none.

## Perf 1
- Reference (instrumented op after Refinement 2; golden metrics plugin, one run): typical 1600 rows **1 157 237 ns**, hot 4000 rows **1 807 463 ns**. Zone kernel spans (`--profile`, perf bench): typical 1 121 µs, hot 1 868 µs.
- Breakdown (cumulative ablation, whole-op kernel span µs; temporary switches, removed after):

  | variant | typical | hot |
  |---|---|---|
  | full | 1 121 | 1 868 |
  | no weight DRAM reads | 745 | 1 492 |
  | no compute (SKIP_COMPUTE + raw mm2 + SFPU) | 1 078 | 1 664 |
  | no weights + no compute | 765 | 1 525 |
  | + x multicast token payload (sync floor) | 559 | 1 124 |

  Part SOLs: weights 731 / 685 µs (DRAM 512 GB/s), matmul 134 / 308 µs. Compute is hidden (removing it after the weights saves nothing). Weights alone ≈ their SOL, so typical's 1 121 µs is the 559 µs synchronization floor plus overlap loss; hot is floor-dominated (≈ 29 µs per chunk of pure handshakes: 3 lockstep x rounds over 120 cores, 8 sequential in-group gather rounds, a 14-way ready/arrival reduce rendezvous). Ranked bottleneck: sync floor (gather rounds, reduce rendezvous, x rounds), then x multicast payload (≈ 200 / 400 µs).
- Portfolio (3 perf-part-optimizers, isolated benches in `perf_experiments/`):

  | idea | verdict | isolated measurement | domain |
  |---|---|---|---|
  | parallel_group_gather: one parallel unicast phase per chunk (each write on the non-wrapping NoC) instead of 8 rotating Mcast rounds | **WIN** | 40 chunks, all 14 groups: 408 k → 176 k ns (9.8 → 4.1 µs/chunk); 4-/8-/16-tile slices 3.0× / 2.3× / 1.7×; bit-identical | everywhere tested; needs DM_DYNAMIC_NOC on compute-core reader + writer |
  | reduce_rendezvous: credit ring (D=3), flush instead of barrier, contiguous writes, pull | NULL (pull REGRESSION +20 %) | 8.1 → 6.6 µs/chunk alone, ≤ 1.3 % (noise) with op-like work + skew | owner-sum wait is skew/imbalance, not protocol |
  | x_mcast_stream: dual-NoC split payload + pre-ack/sender token chain | WIN (not graduated this round) | hot 441 → 282 µs, typical 217 → 137 µs isolated; 1.28× when the consumer holds a block 2.2 µs, flat at 4.4 µs | raw protocol, 11 semaphores, X_DEPTH=2 only |
- Graduated: parallel_group_gather, as the op's only gather path (ttnn.Mcast `amc` channel and the per-rectangle writer kernels deleted; compute-core reader/writer in DM_DYNAMIC_NOC; two counter semaphores `sem_a_free` / `sem_a_data`; zone `w-gather-a` kept). No carve-out.
- Whole op after (golden metrics plugin): typical 1 157 237 → **1 118 619** ns, hot 1 807 463 → **1 552 674** ns (−14 %), 16×32 1 179 994 → 1 081 891, 1×2048 687 010 → 584 022, small 185 421 → 146 374 / 95 795 → 76 271. Zone spans: typical 1 121 → 1 121 µs (weights/overlap-bound, flat), hot 1 868 → 1 564 µs.
- Guard set: all 8 golden cells pass (PCC 0.9995–0.9998), unit directory 11/11; no cell slower.
- x_mcast_stream deferred to round 2 to be weighed against the re-measured breakdown (its gain depends on how long mm1 holds a cb_x slot, and it costs 11 of the 16 semaphores).

### Helper bypasses

| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `ttnn.Mcast` / `McastArgs` (rotating sender) | capability | a channel carries one sender at a time; its rotating mode serializes the S senders with a handshake per round. An all-to-all with S concurrent senders sharing one free/data counter pair, each write routed on the non-wrapping NoC, is not expressible | 9 800 / chunk | 4 100 / chunk | `relu2_expert_ffn_writer.cpp` gather lambda |
