# Fused decode-block programs (`tt/fused`)

One program per block (sublayer) per chip, built on `ttnn.generic_op` + `MeshProgramDescriptor`: the same kernels on
every chip, per-chip runtime args for the TP slices and the fabric connections. Every stage is a *role* on its own
cores; stages hand data over by NoC writes into the consumer's L1 plus a semaphore increment. No host reads, all
buffers persistent: the programs run inside ttnn trace capture.

## Files

| file | what |
|---|---|
| `program.py` | `FusedProgram` (CB / semaphore pools, roles, per-chip descriptors, trace buffer), `Role`, `Variant`, `cb_addr` |
| `streamer.py`, `kernels/streamer.hpp`, `kernels/streamer_role.cpp` | STREAMER: table-driven matvec next to the DRAM banks |
| `hub.py`, `kernels/hub.hpp`, `kernels/sfpu_hub.h`, `kernels/hub_role.cpp` | HUB: wide residual (read+RMSNorm, write), persistent fp32 streams |
| `ccl.py`, `kernels/ccl.hpp`, `kernels/ccl_role.cpp` | CCL: line all-gather of partial sums over the fabric (reduced by the hub) |
| `dense_ffn.py` | the dense-FFN sublayer program (first complete block) |
| `moe_ffn.py` | the MoE FFN sublayer program (hub pre-read u + head write + read g; J_gate / J_down / shared w1 / [W2s, 0, W_up] streamer jobs around the tt/moe roles) |
| `../decode.py` | DecodeStep: embed -> sublayer programs (head-write chain, alternating parity) -> LM head |
| `gdp_block.py` | the GDP mixer sublayer program (hub -> projection streamers -> GDP role (tt/gdp/role.py) -> relay -> wo streamers -> CCL -> hub) and its core layout search |
| `lm_head.py`, `embed.py` | final readout+norm + LM head (bf16 logits [32, V/TP] per chip in DRAM); token embedding into the residual |
| `resident.py` | model-lifetime grid-wide L1 landings (`Landings`): the same address on every core, for multicasts over cores whose CB ids are all taken |
| `kernels/custom_mm_hifi2.h` | custom_mm at HiFi2 (the stock one is LoFi only) |
| `kernels/fused_common.hpp` | `ArgCursor`, `Tracer`, `Dest`, address/semaphore encodings (shared by all stages) |
| `kernels/send.hpp`, `kernels/feeder_role.cpp` | test feeder/sink roles |
| `kernels_layout.py` | constants shared with the kernels (keep in sync) |
| `mesh.py` | open/close of the model's mesh (tt/common.py, FABRIC_1D_RING), the TP `Line` |
| `tests/` | device tests (run through `tools/devjob.sh`) |

## Roles and kernels

A role = one kernel source compiled three times (`COMPILE_FOR_NCRISC` / `COMPILE_FOR_BRISC` / `COMPILE_FOR_TRISC`),
the deepseek_v3_b1 unified-kernel pattern. Configuration is by *named* compile-time args (`get_named_compile_time_arg_val`)
plus `trace_addr` (added by the builder). A role may have variants: core subsets with other named args or the other
NoC (`Variant.ncrisc_noc`; BRISC always gets the other NoC). Roles may not share cores (`add_role` checks).

Runtime args: `Role.common[risc]` (list or `callable(chip)`) and `Role.per_core[risc]` (`callable(chip, core)`).
Kernels read them through `ncf::ArgCursor{index, common}`. Fabric connections: `Role.fabric(chip, seed)` calls
`ttnn.setup_fabric_connection(...)` on the seed descriptor (it adds semaphores) and returns
`{risc: {(x, y): args}}`, appended to that core's per-core args.

## CBs, semaphores, addresses

* `prog.cb(name, cores, dtype, pages, tile=(R, 32), tensor=None)` gives the lowest CB id free on every core of the
  set (max 32: custom_mm and most compute APIs take 0..31); roles on disjoint cores reuse ids. An explicit `cb_id`
  that clashes on shared cores raises; `AliasCB.ids` (tt/gdp/role.py) count as taken. A CB is one descriptor over its core set, so it has **one L1 address on all its cores**.
  Tensor-backed CBs (`tensor=`) sit at the tensor's address (persistent state: residual streams, landings).
* A landing buffer written by a multicast must exist on every core of the rectangle (put landings on the bounding
  box of the program's cores; `dense_ffn.py` does).
* Address fields in runtime args: plain L1 address, or `cb_addr(cb_id, offset)` (bit 31 set) resolved on the
  *producer* core as that CB's base + offset (valid because the CB has the same address on the consumer).
* Semaphore fields: `< 1024` = program semaphore id (`prog.sem`, same address on every core), else an L1 address
  (global semaphore). `NO_SEM = 0xFFFFFFFF`. Program semaphores reset at each launch; global ones do not (the
  consumer resets after its wait).
* **Program landings** (`prog.landing(name, dtype, pages, tile, consumers=cores)`, `resident.Landings.cb/raw`): data
  produced and consumed inside one program (activations, partial stagings, gathers) lives in static CBs of that
  program, not in residents (L1 contract, doc/DESIGN.md). Landings are emitted before every other CB and cover every
  kernel core of the program, so landing k sits at `cb_base(mesh) + sum of the sizes before it` (64 B aligned, as
  tt-metal's `allocate_dfb` places static CBs): the host knows the address and passes it to remote writers like a
  resident's. Consumer cores get a CB id < 32 (counted down from 31); the program's other kernel cores get a
  padding CB of the same size with an id >= 32 (Blackhole has 64), so a multicast over any rectangle of kernel
  cores lands in bounds. `NCF_LANDINGS=resident` restores the grid-wide resident tensors (A/B checks).
  Only same-chip writers, or cross-chip writers under the entry handshake below: a peer may run one program ahead.
* **One-core landings** (`prog.local_landing(name, core, nbytes)` -> handle, `prog.landing_addr(handle)` -> address):
  a static CB on ONE core, placed after the program-wide landings (address = base + all program-wide landings + the
  earlier one-core landings of that core; ids counted down from 63 below the padding ids). For buffers only one core
  receives: the CCL staging (CCL core, `LineAllGather.buf_base`, lazy) and the GDP gather (relay core). The first
  `landing_addr` freezes the program-wide set (a later `landing` raises). B=16 GDP program: program-wide landings
  464 -> ~120 KB, which the StepTrace + resident-MoE diagnostics build needs (decode_b16tl2: CB clash at 1138624 >
  1111552). **Default on** since decode_combo (after locland2, decode_loc); `NCF_LOCAL_LANDINGS=0` = program-wide
  landings on every kernel core, as before eecefcf.
* `ncf::Dest` (11 words): `kind` (0 unicast, 1 multicast), x0 y0 x1 y1 (virtual NoC coords, NOC0 orientation;
  swapped for NOC1 in the kernel), addr, sem, `ndest | loopback << 16`, first, count, row_stride. A producer writes
  output tiles `[first, first+count)` of its slice to `addr + (t - first) * tile + rt * row_stride`, then raises
  `sem` once (after a write barrier).

## Streamer

Per-core weight stream from the DRAM bank nearest the core (`dram_bank_cores`: optimal core per bank, then right
along its row). One DRAM HEIGHT_SHARDED tensor per role and chip, one shard per bank; a bank shard concatenates the
streams of its cores; a core's stream is, job after job, `for group g (ct out tiles): for K block (kb tiles): kb x ct
tiles [k][c]`. Tiles are `W[n-block, k-block]` of the nn.Linear weight (`transposed=True`, custom_mm transposes on
unpack), so bfp8 shared exponents run along K (aligned with the MX 32-element K blocks).

Job table (common args of BRISC and TRISC): `[num_jobs]` + 10 words per job: `KT, NT, CT, KB, ACT_CB, ACT_SEM,
ACT_COUNT, OUT_CB, EPI, FLAGS` (`kernels/streamer.hpp`). NCRISC per-core: `[num_segments]` + 6 words per segment:
`addr, bank, blocks, idx_sem, idx_addr, idx_step` (`idx_sem = NO_SEM`: static; else the segment base is indexed by a
value in L1, for routed experts). BRISC per-core: per job `ndest` + `ndest` Dest entries (<= 4).

The reader runs ahead across jobs (ring of `ring_blocks` blocks of `block_tiles` tiles, `max_inflight` reads in
flight with transaction ids). Compute: `custom_mm` (LoFi, fp32 DEST, `rt * ct <= 4` tiles), epilogue (clamped
squared ReLU in fp32 SFPU), `pack_block_contiguous` to the job's out CB.

**Precision rule (every matvec input).** LoFi multiplies the top 1+6 mantissa bits of srcB (the activation; the
weight is srcA, 1+4 bits: fp8 e4m3 / MXFP4 checkpoint values are exact). A bf16 activation has 1+7, so LoFi would
truncate one bit toward zero and every output would shrink (gain 0.953-0.9935 measured); with no norm after w2 / wo
/ up-proj / LM head that bias accumulates in the residual. So every *producer* of a matvec input rounds its fp32
value to nearest at 1+6 bits before the bf16 pack (`kernels/sfpu_round.h` `round_srcb`, streamer epilogue bit
`EPI_ROUND`, the hub's norm output, GDP `p`); host model `streamer.round_srcb`. srcB keeps 1+6 bits at LoFi and HiFi2 alike (HiFi3/4 add the low srcB bits at 3-4x FPU cycles), so the rounding
makes the activation side exact; the weight side needs HiFi2 (below). Tests report the
least-squares gain against an fp64 golden of the device-held inputs and against the fp32 model; both must be within
`GAIN_TOL` = 1e-3 of 1.

**HiFi2 for BF16-checkpoint weights (`Job.hifi`, `kernels/custom_mm_hifi2.h`).** Measured with
`tests/probe_fidelity.py`: LoFi multiplies 1+4 mantissa bits of the weight (srcA, truncated) and 1+6 of the activation
(srcB, truncated). fp8/e2m1 checkpoint weights (dense FFN, shared experts, MQA wq/wk/wv/wo/wq_b, routed experts) are
exact at LoFi; BF16 checkpoint weights (every GDP layer, MQA indexer wk / weights_proj, MoE gate and routed up/down,
LM head) are not: random bf16 weights at LoFi give gain 0.978 (bf16) / 0.987 (bfp8). Even LoFi-exact weights keep a bias (dense FFN chain
with fp8 weights: gain 0.997 at LoFi, 1.00001 at HiFi2; weights cut to 1+4 bits: 0.998-0.999 at LoFi), and HiFi2 costs
no time (B=1 42.6 vs 42.5 us, B=16 49.5 vs 50.1: DRAM-bound), so `Job.hifi` defaults to True. The
stock custom_mm is LoFi-only, so `custom_mm_hifi2.h` reprograms its math (address mods with fidelity increments,
replay buffer, MOP) for two phases per tile, phase-major (all 4 face MVMULs in phase 0, back to the tile start, the 4
again in phase 1, as the stock HiFi matmul does), on the non-split Default DEST layout, which packs like
DefaultSplitAcc. Unpack and pack are the stock calls. Phase 1 adds the low srcA bits, so a 1+6-rounded activation
times a bf16/bfp8 weight is exact. `NCF_HIFI=0/1/2` overrides every job (LoFi / HiFi2 / the experimental phase-pair
variant, which issues both phases of a face back to back and measured wrong on accumulation).

`Streamers.tile_map(job)` gives (bank, tile index) of every weight tile of a static job, for readers outside the
streamers (prefill re-layout: one DRAM copy of the weights).

## Hub

Activation layout for batch B: `R` rows per `[R, 32]` tile (1, 2, 4, 8), `RT` row tiles. A row tile of 3072 is
`3R` "flat" 32x32 tiles (same bytes as 96 `[R, 32]` tiles); hub core h of H owns flat tiles `[h F, (h+1) F)` of
each row tile. Element-wise work is layout-free; row sums use `P @ (sq @ J)` (batch row = flat row mod R).

Persistent state (`ResidualState`, created once per mesh before trace capture): `x` fp32 `[h][s][rt][f]` on the hub
cores; `z[parity]` fp32 `[chip][rt][f]` landings of the four chips' partial updates; one global semaphore per parity.
Consecutive sublayer programs alternate parity (races between chips otherwise).

The stats constants J and P are resident (`ResidualState.consts`). Hub per-core args: NCRISC `zsem, zcount,
parts_sem, gamma_addr, nbanks, gamma_page0`; BRISC `H` parts Dests (unicasts to every hub core's parts slot h), then
the activation Dests. The activation goes through a relay core (`Hub.act_via_relay`): every hub core unicasts its
slice into the relay's copy of the landing, the relay multicasts the whole landing once. H multicasts to a large
rectangle serialise at ~1.5-4 us each (B=16, H=12: ~50 us for the parts and ~50 us for the activation before). TRISC common args: alpha[3], beta[3], c[3] (fp32 bits: retention, 2 sigmoid(write), sigmoid(read)),
1/D, eps.

## All-reduce

`LineAllGather`: one CCL core per chip; the partial-producing stage writes its output both into the local hub `z`
slot (this chip's rank) and into the CCL core's buffer (same `[h][rt][f]` layout). CCL BRISC sends forward (ranks
above), NCRISC backward, each as line-multicast fused write + atomic-increment packets (`fabric_multicast_noc_fused_
unicast_with_atomic_inc`, start 1, range = chips in that direction), into the peers' hub `z` slot of this rank. The
hub waits `local entries + 3 x packets` and sums in fp32.

## Adding a stage

1. Write `kernels/<stage>.hpp` with `reader/writer/compute` functions taking `ArgCursor`s and named CT args
   prefixed with the stage name; signal consumers through `Dest`.
2. Host side: allocate CBs/semaphores through the program, return a `Role` with per-core arg callables.
3. Test it alone with a feeder/sink (`tests/test_streamer.py` pattern), then inside the block.

## Tracing

`prog.enable_trace()` allocates an L1 buffer on every core (320 words: 64 per RISC); kernels call
`tr.mark(event)`; `prog.read_trace()` returns `{chip: {(x, y): {risc: [(event, wall_clock)]}}}`. Event ids:
streamer reader 0x1xx, writer 0x2xx (job), hub 0x1x/0x2x/0x3x, CCL 0x5x.

## Device jobs

`tools/snapjob.sh NAME TIMEOUT STALL -- cmd` (same arguments and `LANE` as `devjob.sh`) runs the job from a
detached worktree of HEAD (`$SNAP`), so the tree can be edited while the job waits for the device: the JIT compiles
kernels from the files on disk at run time, and an edit made while a job is queued changes what it runs.
`KERNEL_DIR` is absolute (from `__file__`) for this reason.

## Measured (card lane, TP=2, trace replay; floor = weight bytes per chip / 512 GB/s)

| program | B | us | floor us | ratio | accuracy |
|---|---|---|---|---|---|
| streamer w1+w2 (20 MB/chip) | 1 / 16 | 42.6 / 49.5 | 39.2 | 1.09 / 1.26 | gain 1.00001 / 1.00006 (HiFi2) |
| dense FFN sublayer (40 MB/chip at TP=2) | 1 / 16 | 86.1 / 114.6 | 78.3 | 1.10 / 1.46 | update PCC 0.999994, gain(fp32) 1.0001 / 1.0003 (was 1.001: the unpacker truncates the fp32 sum-of-squares operands to TF32; now rounded to TF32 first, norm gain 1.0005 -> 1.00015) |
| GDP mixer sublayer (16.4 MB/chip) | 1 / 16 (upc 2) | 71.9 / 143.2 (gathered; 187 direct) | 32.0 | 2.24 / 4.47 | update PCC 0.999998+, gain 1.0000 +- 1e-4 over 3 steps |
| MoE FFN sublayer (17.6 MB/chip streamed + routed experts) | 1 / 16 | 101.8 / 446.9 | 66.9 / 435.7 | 1.52 / 1.026 | z PCC 1.000000 / 0.99999 vs device model, gain 1.00003 / 1.00016; routes = device model's 16/16 |
| LM head (65536 vocab/chip, bfp8) | 1 | 456.7 | 418 | 1.09 | PCC 0.999996, gain 1.0004 |
| LM head (4096 vocab/chip) | 16 | 42.3 | 26.1 | 1.62 | |

Gaps (trace marks are AICLK cycles at 1.35 GHz; `summarize_trace` prints us since 2026-12-18 09:30): the GDP mixer
is serial (B=1: hub act 6.9 us, projection DRAM done 32.7, landing 33.9, p 47.9, wo 49.7-51.7, CCL 52.4-53.3; B=16
item ~15 us each). At B=16 the projection outputs reached the GDP cores as ~1000 small multicasts (landing complete
at 99.7 us); gathered on the relay and sent as one multicast per head column (default for B > 1) it is 56.7 us and the
program 143 us. Host time per program exceeds the kernels' span by ~16-30 us (B=1 72 vs 53-58; B=16 204 vs 169-177
at 4 chips): dispatch, see "Dispatch gap" below. Per-sublayer programs leave the DRAM idle during the
hub, GDP and tail phases: the fix is one program per block (mixer + FFN) with the streamers' rings deep enough to keep
loading the next job's weights through those phases.

## Whole step at B=16 (decode_b16diag, 9edcbb3, interim MQA, NCF_LOCAL_LANDINGS=1, StepTrace; us per program, start to next start)

| kind | n | ctx 21 | row 0 at 32K | total ms (ctx 21) | floor |
|---|---|---|---|---|---|
| GDP mixer | 32 | 122.7 | 121.6 | 3.93 | 32.0 |
| MoE FFN | 28 | 437.6 | 438.6 | 12.25 | 435.7 (123 distinct experts) |
| MQA interim (pre + wo) | 8 | 391.9 + 160.3 | 611.9 + 160.4 | 4.42 | ~21 + KV |
| dense FFN | 4 | 92.3 | 97.3 | 0.37 | 39.2 |
| step | | 21.29 ms | 23.02 ms | | |

16 distinct prompts (test_decode_step since 39eaaa1). Before it the test cycled 4 prompts over the rows (4 distinct
route sets in step 1, fewer distinct experts): 17.2-17.4 ms then. NEMO_NPROMPTS=4 reproduces the old load (b16bisect).

Real-route floor (decode_routes, 65b03d0, MoEResident mode="routes"; routes_b16_21.npy, tools/roofline.py --routes):
116.0 unique experts per MoE layer over the 16 rows (min 97, max 134), step floor 13.83 ms. Measured 21.19 ms gives
DRAM utilization 0.65. The uniform-random estimate was 138.6 experts and 16.67 ms. Gaps vs floor:
- interim MQA: 4.4 ms vs about 0.7 ms
- GDP: 3.93 ms vs 1.41 ms
- MoE: 12.25 ms vs 11.14 ms (1.10x)

## Dispatch gap between programs (tests/probe_dispatch.py, card, NOP programs back to back in a trace)

| program shape | us per program beyond the kernel |
|---|---|
| 1 core, or the whole grid as 1 range | 1.0-1.1 |
| grid as 8 contiguous groups (~16 ranges) | 7.8 |
| 55 scattered single cores (55 ranges), 1 kernel | 21.8 |
| same + 30 CBs on those cores | 43.0 |
| grid 1 range, 30 CBs on 55 scattered cores | 22.3 |
| grid as 8 / 32 / 110 strided groups (110 ranges) | 42.7-43.0 |
| grid, 16 / 64 / 200 rt words x 3 RISCs per core | 4.7 / 5.3 / 7.9 |
| grid, 200 common words; 30 CBs; 15 semaphores (1 range) | 1.8 / 1.8 / 1.8 |
| grid, 20 us kernel | 0.9 (hidden behind the previous program) |

About 0.4 us per core range for each kernel group or CB set placed on it. Unique runtime args cost a few us
per 100 words. A program can hide this cost behind the previous one only if its binaries fit in the
kernel-config ring next to the running program's. The dense FFN pair (33 ranges, small binaries) shows a 0.5 us
gap. GDP mixers (39 / 60 ranges; gdp_role about 43 KB of binaries per core against a 69 KB ring) show
15.5 us at B=1 and 23.5 us at B=16, which is about 0.4 us x ranges. With the ring enlarged by 64 KB
(NCF_KCFG_EXTRA_KB=64), the GDP B=1 gap drops to 0.9 us and the program from 71.4 to 56.9 us; +160 KB gives the same.

## Cross-program prefetch (Streamers.prefetch_into, resident.Rings)

The streamer reader of program i loads the first `pre` blocks per core of program i+1 into i+1's resident ring
after its own blocks; i+1 starts with them pushed. The rings are two L1 tensors on the streamer cores, used
alternately. Dense FFN pair, B=1, card, us per program by blocks per core: 0: 86.1; 8: 81.9; 12: 81.6 (491 GB/s,
1.04x the floor); 16: 83.9; 24: 88.5 (the pre blocks fill the whole 24-block ring). DecodeStep: NEMO_DECODE_PREFETCH=blocks
(GDP and dense programs; MoE streamers sit on other bank positions). L1 contract (doc/DESIGN.md): every decode
resident lies in the top 320 KB of each core (asserted in DecodeStep), so the two rings must fit next to the
landings in that share.

## Decode L1 residents (L1 contract: top 320 KB of each core; DecodeStep._check_l1 prints the map)

L1 top = allocator base (`address_at_first_l1_cb_buffer`) + L1 bank size (1548288 B with the +64 KB kernel-config
ring and 24 KB L1_SMALL). L1 buffers are allocated in lockstep (a buffer reserves its range on every core), so:
* data produced and consumed inside one program is a **program landing** (above), not a resident;
* data that crosses programs stays resident: hub X and Z (per parity), hub constant tiles, MoE buffers that peers
  write (until their entry handshake), global semaphores;
* residents of a few cores reuse the range other few-core residents reserve elsewhere: `resident.Shadow` hands out
  the hub X/Z range (~176 KB at B=16) on non-hub cores. The GDP constant tiles live there (tensor-backed CBs on the
  Z tensor with `address_offset`, loaded once from DRAM by `load_role.cpp`).

B=16 map at 398140f: 1032 KB (landings 276, unused GdpDecode.out 64, a stale scratch region 150, scratch 192 = MQA
staging 156 + CCL staging + GDP gather, hub 186, MoE 102, GDP 62.5). Landings, GDP landing/gather, CCL staging,
GdpDecode.out, GDP constants (shadow) and MQA staging (program landing + entry handshake, e6731abf2a3) leave hub 186 +
MoE 102 + small; the MoE entry handshake takes it to ~190 KB.
Measured (decode_b16land3, 03a7b34, interim MQA, B=16): residents 188.0 KB of 320; largest program landings MoE FFN
526 KB (below the residents, inside the CB region). With NEMO_STEP_TRACE and the resident MoE of the routes dump:
221 KB (B=1 fused MQA, decode_mqaf32k2).

Static CB regions (since 8bf7bf0): every program's static CBs end at or below top - 320 KB = 1220608 on every core,
checked at build (`FusedProgram.static_cb_end` emulates tt-metal's `allocate_dfb`; tt-metal itself checks only at
the first enqueue against the L1 buffers alive then, so bucket 16, built before bucket 1's residents, passed its own
check and the served decode warm-up threw at 1M). Job l1ctx (4e502db), highest end per bucket, margin to 1220608:

| build | bucket 1 (fused MQA) | bucket 16 |
|---|---|---|
| B=16 64K, buckets 1,16 | 1013248 (+202.5 KB) | 970624 interim stage (8,0) (+244.1 KB) |
| 256K | 1021440 (+194.5) | 1025920 (+190.1) |
| 512K | 1033728 (+182.5) | 1099648 (+118.1) |
| 1M | 1058304 (+158.5) | 1247104 (-25.9: fails) |
| 1M, NEMO_MQA_EXP=kring | 1026560 (+189.5) | 1001344 (+214.1); build + traced step PASS |
| 1M fused B=16 | | 1470336 mqa_mixer.p1 (0,0) (-243.9) |
| 256K fused B=16 | | 1249152 (-27.9) |
| 1M fused B=16, kring | | 1224576 (-3.9) |

Cross-check: the served throw (smoke_sampling2, 05676b6, interim, program-wide MQA staging) reported 1431424 = the
emulated 1247104 + 184320 B (the 180 KB staging, one-core since b1ea1f0).

## Entry handshake (cross-chip writes into a program landing)

A chip can be one program ahead of a peer (it leaves program N as soon as its own inputs are complete). A remote
write into a *program landing* (a static CB: valid only while the destination core runs that program) must
therefore wait until the destination core has entered the program. Buffers that receive cross-chip writes for the
*next* program (hub Z) stay resident; buffers written and read inside one program (MQA staging, MoE
cand/x/acc/stats/logits) become program landings under this protocol:

1. **Semaphore.** `resident.entry_sem(mesh, writer_cores)` -> L1 address of one global semaphore on the writer
   core set (created once per core set, zero, shared by every program using the protocol on those cores). Global
   (not a program semaphore): an announcement may arrive before the writer's own program has launched, and a launch
   would reset a program semaphore.
2. **Announce (receiver).** Each core that owns a landing peers write into, at the start of its program (its CBs
   are then live), sends one fabric atomic increment of 1 to `entry_sem` on the writer core of every peer chip that
   writes to it: `ncf::ccl::entry_announce(connection, header, range, writer_x, writer_y, entry_sem)` (kernels/
   ccl.hpp), a line multicast over `range` chips, once per direction (BRISC forward, NCRISC backward) on a core that
   holds the fabric connections. If the landing owner is not the fabric core, the fabric core announces after a
   local program-semaphore signal from the owner (sent by the owner at kernel start): same chip, same program, safe.
3. **Wait (writer).** Before its first remote write of the program, the writer waits for one announcement per
   destination chip and consumes them: `ncf::ccl::entry_wait(entry_sem, npeers)` (wait >= npeers, then atomic
   decrement by npeers; a peer's announcement for the next program may already be in flight and is kept). One RISC
   per writer core waits; others on that core follow a local program semaphore.
4. **Data semaphores.** After the handshake the destination is inside the program, so the data-arrival semaphores
   may be program semaphores (`prog.sem`, reset at launch); existing global data semaphores still work.
5. **Leaving.** No exit handshake: a receiver leaves the program only after all writes it expects have arrived
   (it waits for them), and a writer's writes are flushed before its semaphore increments.

Cost: one fabric hop (~2-3 us), issued at program start and overlapped with the work before the first remote write
(projections, router), so ~0 on the critical path. Every program that writes into a peer's landing must use it;
mixing protocols on one `entry_sem` breaks the counts.

## Write chain (decode)

Every decode program writes the PREVIOUS sublayer's update at its hub's head (head write, fused with its read) and
leaves its own update in z[parity] for the next program: no program waits at its tail for the all-reduce. MoE blocks
need it: the shortcut u reads the block-start X, which is X before the mixer's write; the MoE FFN program's hub reads
u (pre-read), then writes the mixer's update, then reads g. The first program after the embedding writes nothing
(head="first"); the LM head writes the last sublayer's update. Safety: a chip can run at most one program ahead of a
peer (each head waits for every chip's previous partials), so a partial never lands in a z slot still being read.

## Floors at TP=4 (the QB2 target; bfp8 weights, 1.0625 B per element; 512 GB/s per chip)

| program | streamed MB/chip | floor us | notes |
|---|---|---|---|
| GDP mixer | 16.4 | 32.0 | 6 heads per chip at TP=2 and 4 alike (card numbers are TP=4 numbers) |
| dense FFN | 20.05 | 39.2 | (40.1 MB / 78.3 us on the TP=2 card) |
| MoE FFN, streamed part | 8.77 | 17.1 | gate 128 + down 192 + shared w1 1024 (+64 zero rows) + [W2s, 0, W_up] 3072 x 1280 |
| MoE routed experts | 1.67 per expert | 3.26 per expert | B=1: 10 experts 32.6 us; B=16: ~123 distinct ~400 us (card runs read the same per chip) |
| MQA mixer (interim), weights | 10.5 | 20.6 | q/kv/k_I/w_I 5.5 MB + wq_b (ttnn) 1.7 MB + wo 3.3 MB; plus the selected KV rows |
| LM head | 213.9 | 417.8 | 65536 x 3072 |

Per step at B=1: 32 x 32.0 + 4 x 39.2 + 28 x (17.1 + 32.6) + 8 x ~21 + 418 = ~3.16 ms (DRAM floor; context adds the
MQA KV reads).

## Prefill: served compiles and batched rows (framework agent)
**Post-warm-up compiles** (served_warm classes 2-4). Causes: the last-token `ttnn.slice` at row T-1 (slice keys its
program on the start: one program per prompt length) and `logits_rows`' `ttnn.concat` (its program hash carries an
input-aliasing signature; one zero tensor repeated for absent rows made each set of present slots a new program).
NEMOCHONK_PREFILL_RTLAST (default since 203d0c1): head read over all rows + EntryCopy of row T-1 (runtime index),
distinct persistent zero rows, both warmed by warm_prefill. Job warmcheck (5f4ba2d, tests/prefill_warmcheck.py: served
flags, 1M, the adapter's warm-up order, the B=1 / B=16 bench pattern and served_warm's 123 post-warm-up prefill calls
replayed): after warm-up 0 new programs and 0 re-captures (54 programs / 35 re-captures with the slice path); hidden
bit-identical. Remaining: one re-capture at the first decode after warm-up (the adapter's second warm-up pass runs
after the decode capture); class 1 (37 programs at the first served B=16 decode) does not reproduce off-server.

**Batched rows** (NEMOCHONK_PREFILL_BATCH=1, opt-in): prefill_batch3 (bf12ffc) 6 rows 634 -> 335 ms, but not
bit-identical (logits KL 0.8-6.7e-3, one greedy flip); pad rows never reach the caches (unowned blocks unchanged).
prefill_batch_diag (c433b85): block 0's mixer output is identical; the first difference is FFN 0's input at bf16
rounding (all-reduce: direct one-shot below 512 KB per chip vs ring), amplified by MoE routing. NEMOCHONK_PREFILL_ROWINV=1
(opt-in, 095e683 + MoE c420fe0): ring all-reduce at every size, T-independent matmul K blocking (DenseFFN, MoE).
L1_SMALL caveat (l1s_bound1): ROWINV's all-reduce as all_gather [T, 3072] + fp32 sum (0fcb559aba6) compiles one stock
all_gather per prefill T bucket and dtype, 128 B of L1_SMALL per bank each for the process lifetime, which
NEMOCHONK_AR_SEMS does not cover. Rerun tests/l1s_bound with ROWINV=1 before making it a default (limit 16384 of 24576).
Pending: pbatch_rowinv3. Also pending: the per-row mixer slice at offset o is keyed on o (a program per offset).
Served gap (B=16 bench at the RC config): TTFT mean 1.70 s at 128-token prompts, serial per-row prefill
(prefill_batch3: burst 16 x 128 per-row 1.30 s; a fresh 2048-token prefill 0.265 s). Floor of one batched
16 x 128 call (tools/roofline.py prefill --len 2048): FPU 0.029 s (hifi2, 950 MHz), weights 25.1 GB/chip if every
expert is touched -> 0.049 s, so ~0.05 s; per-row serial has 16 x 0.049 = 0.79 s of weight reads alone. Expected
batched: ~0.3-0.4 s for 16 x 128 (the 2048-token time plus per-row mixer slices), TTFT mean ~0.5 s.
Build estimate 6 h: row invariance (pbatch_rowinv4 decides ROWINV=1, 1 h), mixer slice offset as a runtime argument
instead of a program per offset (1.5 h), adapter batches a prefill call's rows (total tokens bucketed, warm-up
coverage, 0 post-warm-up programs; 2 h), served checks (batched vs solo bound, determinism probe, bench; 1.5 h).

## Decode B=16 inactive rows (rc_decode3)
test_decode_step's inactive phase (free-running, odd rows -1 one step then resumed) failed its KL max < 0.05 bound at
one position for fused (0.114) and sel24 (0.112 fused / 0.294 interim); interim 0.009. Main decode-vs-prefill accuracy
fused == interim (KL mean 0.0015). Not comparable past greedy splits: tests/decode_inactive_ab.py (teacher-forced;
(b) odd rows -1 vs (a) all active bit for bit, paused rows' GDP state and MQA KV / indexer blocks unchanged, determinism,
cross-variant KL; interim / fused / qlnx): job inactive_ab2 (ca6e9b9), pending.

## Served DRAM accounting (served_mem, 60abb7a, RC config: 1M, 16 seqs, 64 snapshots, pool 8208 blocks)
GiB free per chip = min(free, largest block) x 8 banks, from tt/memwatch.py:
| point | free | largest interleaved | step |
|---|---|---|---|
| weights loaded | 5.930 | 5.930 | |
| KV pool (8208 x 320 KB) + GDP state | 3.304 | 3.303 | -2.626 |
| decode build (both buckets' DecodeSteps) | 3.304 | 3.303 | 0 (L1 only) |
| prefix snapshot pool (64) | 2.880 | 2.880 | -0.424; **check_reserve runs here** (passes vs 1.2) |
| warm-up prefill | 2.555 | 2.387 | -0.325 left allocated (persistent prefill tensors), fragmentation -0.17 |
| warm-up decode traces (buckets 1, 16) | 1.063 | 1.059 | **-1.492: trace buffers** |
| ready / after the 128/128 request | 1.061 | 1.057 | |
The trace buffers are the largest item after the weights and the pool, and they set the prefill headroom: the server
runs with 1.06 GiB free, below the 1.2 GiB reserve and below kv_budget's predicted 1.172 (FREE_AFTER_BUILD 4.10 was
measured with traces; the check runs before them). Lead (08:3xZ): known limit for the RC (1.06 GiB covers the capped
stable MQA path to ~128K keys, the key-chunked path beyond); after the RC, check_reserve moves after the warm-up decode
traces. Per-phase peaks: not measured in this run (post-op hook skipped in fast runtime mode; fixed in bfd4af40096).
128/128 at B=1: TTFT 145 ms, 5.91 ms/token, 1 re-capture (63 ms).

## Served hang: fused B=16 MQA (rc_served, 02944439a60, 08:38Z)
The fused free-core B=16 MQA hung a traced decode the first time it was served, about 1 min into the API tests. B=16
is back on interim by default since 2458279b3ff. What the step log shows (tests/served_hang_repro.py logic, run as a
host dry-run):
* Plugin row order (vllm_tt_plugin model_runner, TT_DECODE_SLOT_ORDER off): a prefill step removes the decoders, the
  new request takes row 0 and the decoders are re-added behind it, so a slot_remap gather follows every prefill.
  Releasing oldest-first matches all 1649 active counts and slot_remap flags (youngest-first misses 2); this also uses
  slot evidence (a fresh prefill into a slot a live request owns) and releases logged after their decode. The 15 block
  crossings this model predicts are exactly the 15 logged page-table refreshes.
* Last flushed step (1648; the log flushes every 0.5 s): rows [115, 125, 243, 306, 911], 11 rows at -1, all dense,
  host-sampled, 5 active for 900+ steps. The last prefill, remap and re-capture were 3.7 s earlier. In the <= ~14
  unflushed steps, row 1 crosses 128 (+3) and rows 0 and 2 cross 128 and 256 together (+13). 15 single and 6 multi-row
  block crossings had passed earlier in the run. Nothing is new at the hang, so the cause is either a rare race (about
  1 in 1000 fused B=16 steps) or a dependence on the data (MoE routes).
* What only serving did: 88% of steps were host-sampled with reload_inputs every step (tokens and positions written
  from the host before each trace replay) plus the async readback. Offline fused B=16 runs used device sampling. The
  replay drives exactly that path and then mixes host- and device-sampled steps at bucket 16.
* rc_served's tt-triage has no callstacks (inspector data None), so jobs that may hang set TT_METAL_INSPECTOR_RPC=1.
* served_hang_r1: the whole log replayed through the adapter, the inferred end states swept, a 3000-step soak and
  1500 mixed-sampling steps. inactive_ab2 runs after it with NEMO_DECODE_MQA=fused.
* rc_served2 (interim B=16, 2458279b3ff) hung too (09:54Z), so the hang is not fused-MQA-specific. Both triages fail
  check_cb_inactive on the same single core and nothing else: "Device 1: functional_workers [13-2 (8,0)]: NOC1 CB0
  active" (the NOC1 write command buffer, a NoC write that never completes). None of the other 17 triages in joblogs
  show it. Owners of (8,0) in the served decode_layout(B=16) (host run with a stub ttnn, 11x10 grid): in both
  EPB16 values GDP (head 0, g 2) and, in the fused MQA program, user 1's leader; with NEMO_MOE_EPB16=4 (a654a425f8d,
  in both RC commits) the MoE CCL core (fabric writes over link 0; red (6,0), relay (9,0)); with EPB16=2 a MoE
  combine core (red (5,0), ccl (6,0)). test_moe_ffn's own hub puts EPB16=4's red core there instead. Suspect: the
  EPB16=4 MoE CCL role (new since served_b16, which served B=16 cleanly); GDP not excluded. EPB16 default back to 2
  (9f798fb7e57). served_hang_bis (EPB16=2 vs 4, inspector RPC on) and rc_served3 (EPB16=2) decide.

* served_hang_bis (stalled in the prefill warm-up, chip 1 op RUNNING, no stuck CB) was not a hang: its filter
  (`python ... | grep -vE ...`) block-buffers into the log, and in a new snapshot path every kernel compiles cold
  (warm_p0_shapes ~95 s per T0 bucket vs ~0.6 s hot), so the log looked silent and the stall killer fired. mqaf16_e3's
  soak died the same way (triage: all chips idle). Job filters are line-buffered since (grep --line-buffered,
  stdbuf -oL). rc_served3 (interim, EPB16=2) served 2.5 h without a device hang; it ended on a host RuntimeError in
  prefix.prepare_rows ("prefix hit at 8192 without a GDP snapshot", fixed in fad8742fa3f).
* mqaf16_e3 (00fd8d1a642, fused B=16 default): teacher-forced KL max vs interim fused 0.563 (step 6 row 4), fused +
  qlnx 0.018, so B=16 fused goes with qlnx (mqa/decode.mqa_exp; side commit f1af3eef5ab); with qlnx test_decode_step
  B=16 KL max 0.020, top-1 64/64, 17.6 ms/step; buckets at 1M PASS (B=16 17.14 ms/step at 32K). Soaks: mqaf16_e4.

## Post-warm-up compiles in serving (rc_served step log)
After the warm-up, 32 prefill calls (fresh prompts of 21-43 tokens, 1-5 rows per call) added 0 programs, so
served_warm's classes (b) and (c) do not appear, as warmcheck predicted. Still present: 37 programs at the first B=16
decodes (+13 at 4 active, +8 at 11, +16 at 16, all with slot_remap; served_warm's class 1, sampling agent) and 12
re-captures (one per remap or prefill transition, 66-78 ms each).
