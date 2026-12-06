# Fused decode layer design (v1) — "qmk"

Goal: each decode layer (GDN+MoE, QSA+MoE; layer 1 adds PLE) is ONE `ttnn.generic_op` program per chip (a
`MeshProgramDescriptor` over the 1x4 mesh), designed for its DRAM floor. Batch B = 1..32 users (rows), M <= 32.
Architecture facts: doc/ARCH.md. Floors: tools/roofline.py.

## Sharding (TP=4, chip c = 0..3)
- Residual stream r [B, 8192] fp32 is REPLICATED on every chip (bitwise identical: every all-reduce sums in the same
  order on every chip). Each chip computes both gated-residual (GR) reads of a layer redundantly from full GR weights
  (W_down [8192->256], W_up [256->8192], W_inj [8192->4]): no collective inside GR. (Branch-sharded GR needs 2 more
  all-reduces per sub-block; revisit once the all-reduce latency is measured.)
- GDN: chip c owns k-heads 4c..4c+3 and v-heads 8c..8c+7 (v-head h uses k-head h//2). in_proj columns per chip:
  q 512 | k 512 | v 1024 | z 1024 | a 8 | b 8; conv channels local; state [B, 8, 128, 128] fp32 in DRAM; out_proj rows
  1024 per chip -> partial y [B, 2048] -> all-reduce.
- QSA: chip c owns q-heads 4c..4c+3 (+ their gates); KV head c//2 (chips 0,1 -> kv0; 2,3 -> kv1): each chip computes and
  caches its KV head (k/v proj columns duplicated on 2 chips). Indexer computed fully on every chip (replicated, small)
  -> identical top-k selection everywhere. o_proj rows 1024 per chip -> partial -> all-reduce.
- MoE: router replicated (bf16 weights, fp32 logits, identical on every chip). Every routed expert is TP-split along
  its intermediate dim: chip c holds gate/up columns [128c, 128c+128) and down rows [128c,128c+128) of EVERY expert
  (balanced bytes per chip). Shared expert split the same way; shared gate replicated. One all-reduce for
  (sum_k w_k expert_k + sigmoid(g) shared).
- So: 2 all-reduces of [B, 2048] per layer (one per sub-block), 80 per step, + LM head top-k candidate exchange.
- LM head vocab-split 4 ways (62080 rows per chip), top-k on device, candidates exchanged, sampling identical on every
  chip.

## Program structure (per chip)
- Roles: READERS (~24–32 cores, ~3–4 next to each of the 8 DRAM banks) run every weight matvec of the layer;
  WORKERS (a few to tens of cores) run the glue (norms, GDN recurrence, attention, routing, residual update);
  AR LANES (1–2 cores) run the fabric all-reduce.
- Weight stream: each reader's BRISC streams the weights of ALL matvec stages of the layer, in stage order, from its
  bank into a ring CB, never waiting for activations (only for ring space): the next stages' weights land in L1 while
  the current stage computes, all-reduces run, and glue runs. Routed-expert weights are the only stream that depends on
  activations (expert ids from the router -> addresses from a device table).
- Stages run in order; hand-offs by semaphores (producer: data write + barrier, then noc_semaphore_inc on consumers;
  consumer: wait count, reset). A global barrier costs ~0.8 µs: use point-to-point hand-offs where possible.
- Composition: every stage is a C++ header `kernels/stages/<name>.hpp` exposing, per RISC
  (`#if defined(COMPILE_FOR_BRISC) / NCRISC / TRISC`), a function `void <name>(const <Name>Args& a)` (or templated on
  compile-time constants). The builder (tt/mk/builder.py) generates one kernel source per (role, RISC) that calls the
  stages in order, with all compile-time constants emitted as `constexpr` in the generated text (SOURCE_CODE kernels are
  hashed by text, so edits recompile) and runtime args (buffer addresses, core coords) in one per-core arg array whose
  per-stage offsets are emitted as constexpr. CB indices are assigned by the builder (each stage declares its CBs: role,
  data format, page size, pages); stages whose lifetimes do not overlap may share an index (same format and page size).
  A Blackhole program has 64 CB ids; 16 semaphore ids per core.
- Every stage also runs STANDALONE (its own generic_op program with the stage alone, inputs/outputs in L1/DRAM tensors,
  hand-off waits disabled) for its unit test against torch, and has a timing harness (loop the stage N times inside one
  program, per-core timestamps) to compare with its own floor.

## Stage list and floors (batch 1, per chip, bf8 weights at 512 GB/s; K x N per chip)
GR read (x2 per layer): W_down 8192x256 (2.2 MB), W_up 256x8192 (2.2 MB), W_inj 8192x4 -> ~8.7 µs DRAM each
GDN in_proj 2048 x (512+512+1024+1024+16) (6.6 MB) -> 13 µs; out_proj 1024x2048 (2.2 MB) -> 4.3 µs
QSA q(+gate) 2048x2048, k,v 2048x256 each, indexer 2048x640, o 1024x2048 (~10.6 MB) -> 21 µs
MoE router 2048x256 bf16 (1 MB) -> 2 µs; shared 2048x256 + 128x2048 (0.8 MB); routed 8 x (2048x256 + 128x2048)
(6.7 MB) -> 13 µs (cannot start before the router)
All-reduce [1,2048] bf16 over 1x4: to be measured (hardware.md: stock CCL 18–23 µs; own fabric kernels cheaper).

## Composition contract (builder v1: tt/mk/builder.py; refinements of the above, owner: the builder)
Status: matvec / broadcast / experts stages built on it (tt/mk/matvec.py, tt/mk/experts.py); measured numbers in
"Builder measurements" below. Other stages plug in the same way.
- Program = `MkBuilder(mesh, batch=B)`, `b.add(stage)` in execution order, `prog = b.build()`, `prog.run()` (one
  `ttnn.generic_op(io_tensors, MeshProgramDescriptor)`, one ProgramDescriptor per chip: only runtime args may differ per
  chip). Trace-capturable: every buffer is a persistent tensor created at build (`b.l1_sharded(...)`), no host work in
  run().
- Activation tiles: [TR, 32] with TR = 16 (B <= 16), 32 (B <= 32) (`b.tr`; FPU time scales with TR). Rows >= B are
  zero and must stay zero (no garbage in padding rows a later matmul reads). `MkBuilder(tiny=True)` (opt-in): TR =
  the smallest of 1 / 2 / 4 / 8 / 16 / 32 >= B for the bf16 activations (x, matvec outputs, expert act): an 8192-wide
  x at B = 1 is 16 KB instead of 256 KB. fp32 tiles that are unpacked to DST (UnpackToDestFp32: stream-K partials,
  expert partials / accumulators) stay [`b.ptr` = max(TR, 16), 32]: a tiny fp32 tile unpacked to DST comes back with
  its second face (columns 16-31) misplaced (TR 8 measured; 16 / 32 exact). Mixing tile shapes in one kernel needs
  `reconfig_full_operand<SrcOrder::Reverse>(in0, in1)` / `reconfig_full_operand_srca(cb)` before the unpack and
  `pack_reconfig_data_format<true>(cb)` (the <true> also reconfigures the tile dims) before the pack. A stage that
  assumes a [TR, 32] tile = the first TR rows of a 32x32 tile (e.g. GR) must check `b.tr >= 16` or handle tiny tiles.
  With PTR 16 (TR <= 16), the SFPU ops on fp32 tiles run with VectorMode::R (rows 0-15 only).
- Roles: named DISJOINT core sets (`b.role(name, cores)`). "readers" is created by the builder (ReaderSet:
  `place_readers(mesh, rpb)`); its NoC-0 "row" placement puts reader (bank b, j) at the first logical column east of
  bank b's DRAM column on EVERY chip (max over chips of the optimal NOC0 worker) + j along the row. With rpb = 3 the
  readers occupy logical columns 0-2 and 7-9 (rows = the banks' rows). The READER RECTANGLES (`b.readers.rects`: the
  full columns spanned by readers, here x 0-2 and 7-9, all rows; `b.rect_cores`) are reserved: broadcasts write into
  every core of them, so no other role may live there. Workers / producers: logical columns 3-6 (and 10).
- Per (role, RISC) the builder generates ONE kernel source: `kernels/mk/qmk_common.hpp` + the stage headers inlined
  (`Stage.headers`, paths under kernels/, e.g. "stages/matvec.hpp"), then for every call a
  `struct S<stage>_<fn>_<i> { static constexpr uint32_t NAME = ...; RT = <runtime-arg offset>; CT = <compile-time-arg
  offset>; MARK = <stage index>; }` and `kernel_main() { <prologue>; fn<S...>(); ... }`. A stage function is a
  template `template <class C> FORCE_INLINE void fn()` reading `C::NAME` and `get_arg_val<uint32_t>(C::RT + i)`.
  TRISC prologue: `compute_kernel_hw_startup<SrcOrder::Reverse>(C::HW_A, C::HW_B, C::HW_OUT)` of the role's FIRST
  call (give HW_A / HW_B / HW_OUT in the first compute call's consts). Compute config: fp32_dest_acc_en, HiFi4 default
  (stages template their own fidelity; Matvec / Experts: HiFi4 for bf16 / bf8 weights, LoFi for bf4, `fidelity=`
  overrides: HiFi2 on bf16 weights biases the gain low by 0.2-0.4% at the same speed, the matvec is DRAM-bound), UnpackToDestFp32 on every CB declared with fp32_dest=True.
- Python side of a stage: `class X(Stage)`: `setup(b)` (at add: roles, CBs, semaphores, tensors, sem targets),
  `finalize(b)` (after every setup: sizes that depend on other stages), `calls(b)` -> [Call(role, risc, fn, consts,
  rt=lambda chip, core: [...], ct=[...])], `tensors()` (kept alive and passed to generic_op).
- CBs: `b.cb(key, cores, dtype, pages, tile_rows=.., fp32_dest=.., page_bytes=..)` -> index. SAME KEY = SAME CB (size =
  max request): that is how stages share an index by lifetime (each user leaves it empty, or as documented: e.g. the
  "x_land" CB is pushed/popped by whole capacity so its pointers return to the base). Different keys never share an
  index on overlapping cores. `b.cb_tensor(key, cores, ...)` + `b.bind_cb(key, tensor)`: a CB backed by an L1 sharded
  tensor (address known on the host: remote writers use it).
- CB aliasing: `b.cb(key, cores, ..., alias=group)`: every CB with the same alias key (same core set, checked) shares
  ONE L1 region (one CB descriptor carrying several indices). The stage guarantees the members' lifetimes do not
  overlap on any RISC of the core (each user is done with the region before the next writes it). Region = the
  largest member rounded up to a multiple of every member's page (lcm): a member's capacity is region / page >= its
  request, so wrap logic must use counts, not fifo_size. `b.cb_bytes(core)` = static CB bytes (groups once).
  Test: tests/test_mk_builder.py.
- L1 budget (1.46 MB per core): the L1 tensor allocator is LOCKSTEP over all cores (a sharded tensor on one core takes
  its address range on every core), and each core's static CB region must end below the lowest L1 tensor address. So:
  per-core scratch = a program CB (`b.cb`, only that core pays), not `b.l1_sharded([core], ...)`; L1 tensors only for
  what remote writers address (landings). Reader cores at B = 32: x_land up to 512 KB (K = 8192) + ring 400 KB + stage
  CBs. A DRAM-sourced broadcast stages through a 2 x 32 KB CB on the producer.
- Semaphores: `b.sem(key, cores)` -> id (same rule as CBs; 16 per core). Semaphores are re-initialised to 0 at every
  launch and only grow inside one: a waiter waits for a CUMULATIVE target, `b.sem_add(key, core, n)` returns it (count
  every increment the core will receive, in program order). Hand-off = data write, `noc_async_write_barrier()`, then
  `noc_semaphore_inc` (qmk::sem_inc); consumer `qmk::sem_wait_ge(id, target)`. Never reset a semaphore mid-program.
- Weight stream (reader BRISC): stage functions call `qmk::stream_chunk<CB, TB, CAP, MAXTX>(dram, addr, tiles, vc)`;
  one ring CB per weight format (key ("ring", dtype), ~400 KB split over the formats in use); a chunk never crosses the
  ring end (both sides skip, qmk::ring_take; the consumer waits skip + n, pops the skip pages first, then indexes the chunk from 0: tile indices past the CB end do not wrap); the last chunk of a stage stays in flight into the next stage. RULE: a
  BRISC stage that waits for anything activation-dependent must call `qmk::stream_flush()` first (otherwise the
  previous stage's last chunk is never pushed and the compute that would produce the awaited data deadlocks).
- x broadcast (Bcast / XFeed, kernels/stages/bcast.hpp): x [TR, K] bf16 lands in the "x_land" buffer (L1 tensor, same
  address on every rectangle core, width = the largest K of the program); the producer multicasts it to the rectangles,
  then multicasts the value EPOCH into semaphore "x_epoch". Consumers wait `x_epoch >= EPOCH`. The first reader stage
  of an epoch pushes the whole "x_land" CB, the last pops it. A producer must not overwrite x_land while an earlier
  epoch is still being read: by data dependence (the next x is computed from this epoch's outputs, which every reader
  helped produce) or by an explicit credit. Producers live outside the rectangles.
- Matvec outputs (OutL1): tiles [n0, n1) of y written to `addr + (n - n0) * tile_bytes` on each destination core, then
  EVERY reader increments the destination's semaphore once per stage (target: `out.targets[core]`, cumulative).
- Top-k contract (router -> experts): uint32 [512] "topk" landing on every rectangle core: ids [B][8] at word 0,
  routing weights (fp32 bits, normalised) [B][8] at word 256, then semaphore "topk_epoch" = epoch (TopkFeed is the test
  stand-in; a router stage writes the same layout and multicasts it like Bcast).
- Probe: `MkBuilder(probe=True)`: `qmk::mark(i)` stores the wall clock in a 512-word per-core L1 array; legacy words
  for i < 32: BRISC 0-31, NCRISC 32-63, TRISC pack 64-95 (word 127 = NoC id); EVERY i < 128 (a whole layer's stage
  indices, no wrap) also at `MkProgram.mark_word(risc, i)` = 128 / 256 / 384 + i for "br" / "nc" / "tr";
  `prog.marks()` -> {chip: {core: words}}. Every stage function marks its stage index at its end. TRISC marks are the
  pack thread's issue time (a pack's tile push may land ~1-2 us later: measured on the experts GU).
  Words 96 / 97 = BRISC / NCRISC kernel start (the device-span reference).
- Broadcast RISCs (Bcast.risc, default "split"): NCRISC / NOC 1 multicasts the rectangles west of the producer, BRISC /
  NOC 0 those east of it, in parallel, each with its own epoch word. A NOC-0-only feed shares links with the readers'
  DRAM traffic (8192-wide x: 23 us vs 15 us on NOC 1 vs ~11 us split, B = 1).
- An x epoch's users must be CONSECUTIVE reader stages (checked at build): the first pushes the whole x_land CB, the
  last pops it.
- Every DM kernel ends with a write + atomic barrier (no semaphore increment of a launch may land in the next one).
- Shared working tree: other agents' pre-commit hooks stash unstaged files (edits vanish for a while or are lost;
  a device job in that window runs HEAD code). Commit small and often.

## Builder measurements (QB2, AICLK 1350, device wall clock; tests/probes/dram_probe.py, tests/test_mk_*.py speed)
- DRAM read per chip, 8 banks, 16 KB transactions, 2 in flight per reader: NOC 0 "row" placement (reader (b, j) at
  the first column east of bank b's DRAM column + j) 490-500 GB/s best case for 1-4 readers per bank (medians 470-498
  with a warm-up; host timing is noisy, use device marks). All-NOC 1: ~335 GB/s; NOC 0/1 mixes worse; "col"
  placement 275-440. Contiguous vs chunk-interleaved per-reader layout: same.
- Matvec chain (12 bf8 matvecs of one layer's dense shapes, 27.6 MB/chip, floor 54.0 us), x from producer L1, B = 1,
  tiny tiles (TR 1), split-RISC broadcast, HiFi4: device span rpb 4 59.8 us (90% of 512 GB/s, 1.11x floor; HiFi2 was
  58.5, rpb 3 61.4); trace replay 87 us. The 8192-wide x broadcast at TR 1 (16 KB) ends at 1.3 us (was ~11 us at
  TR 16). Earlier TR 16: 62.4 us.
  B = 32 (x DRAM-staged through the producer: an L1 x buffer does not fit next to the 512 KB landing): 146 us, bound
  by the 12 x broadcasts (2048-wide 128 KB, 8192-wide 512 KB at TR 32), not by the matvecs. OPEN: multicast only the K
  range each reader needs / x from the producing stage's L1.
- Experts stage (bf8, rpb 4, HiFi4, tiny tiles): defaults ks = 2 (pair split: bank b holds gate / up column pair
  b % 4 over K half b / 4), block = 4 (one exchange round per 4 experts), 8 owners (expert parity picks bank j or
  j + 4 for RED), SFPU on rows 0-15 when PTR 16, reduce-scatter of the group partials.
  B = 1, 8 experts (6.7 MB/chip, floor 13.1 us): 22.2-22.7 us (1.7x; was 37 us). Weights all streamed by 16.2 us;
  the tail is GU push (~13.5) -> RED (fp32 SFPU, ~0.8 us / expert) -> act (16.4) -> D (HiFi4 3 us, LoFi 1.5 us) ->
  group sum -> out. B = 32, 73 experts (61 MB, floor 119 us): 165 us (1.39x; was 274 us), block 2: 179 us.
  ks = 8 (K split over 8 banks) block 4: B = 1 36 us, B = 32 245 us (kept as an option).
- Experts tail, qmk agent (expected vs measured; B = 1 chain, max over cores: gu 11.3 -> hp 13.5 -> RED 15.8 ->
  act 16.1 -> D 19.1 -> yg 20.4 -> out 21.6 -> end 22.0 us):
  - D(s - L2) before RED(s - L1) in each pipeline step (compute and mover; 3a162931fe9, 3ec88309125): expected -1.5 us
    at B 1; measured B 1 22.3 -> 22.0 (none: at B 1 each group has 2 experts = ONE block, nothing to overlap),
    B 32 165 -> 152 us (-8%: D hides the partner-partial wait).
  - Each group writes its own reduced output tiles to the output directly (no hop through group 0; 296ad46774b):
    expected -0.7 us; measured out -> end unchanged (0.4 us; the hop was not on the critical path).
  - B 1 critical path is one block's serial chain: D of 2 experts x 4 K tiles x 8 N tiles per reader at HiFi4 3 us,
    GU pack -> mover sees it 2.2 us, D pack -> group exchange 1.3 us.
  - Fidelity (bf8 weights, test_mk_experts fidcmp, vs the fp32 reference, rel rms B 1 / B 32): HiFi4 7.6e-4 /
    1.33e-3, HiFi3 7.4e-4 / 1.34e-3, HiFi2 9.6e-3 / 1.05e-2, LoFi 5.2e-2 / 5.5e-2. HiFi2 saves 1.5 us at B 1 (D 3.0 ->
    1.9 us) but is 10x less accurate: not taken. Block 2 = block 4 at B 1; block 1 +1.6 us (one exchange per expert).
    HiFi3 (same accuracy, not bit-identical): B 1 21.8 -> 21.3 us (D 19.0 -> 18.4), B 32 unchanged; not the default
    (an accuracy-for-speed change needs the model-level KL check first).
  - The MoE mover (xpm_io) is generated from xp_io (moe_xp_gen.py): an xp_io change must keep test_mk_moe green
    (296ad46774b broke its lane write until c07f55d9abd).
  Fidelity at B = 1: LoFi 21.9 / HiFi2 22.2 / HiFi4 22.7 us (D only).

- Program launch cost (tests/time_mk_boundary.py: N = 20 back-to-back generic_ops of one program per trace,
  replayed; no-op kernels): the dispatch cost grows with the number of (kernel x core range) entries, not with CBs or
  text. 1 core: 1.4 us; 64 contiguous worker cores, 3 RISCs: 2.7 us; + the readers (scattered rows, NOC 0 / 1 kernel
  groups): 11.4 us; the same worker cores split into 4 roles of interleaved cores: 23 us (4 contiguous roles: 6.4,
  16 contiguous: 10.3). Roughly 2 us + 0.075 us per kernel x core range. Runtime args: +64 words / core +2.7 us. CB
  count 1 -> 32: none. Text +8 KB / RISC: +0.2 us. This launch work OVERLAPS the previous program's execution: a 20 us
  program costs 21.8 us per launch back to back (40 us: 44 us with 9 KB text per RISC), i.e. the boundary is ~2-4 us
  once the previous program runs longer than its successor's dispatch. Kernel config window 69 / 96 / 141 KB: no
  change. A GDN layer program: 30 kernels, 108 kernel x core ranges, 55 CBs over 532 core ranges, 38 semaphores, 67
  cores (MkBuilder.dispatch_stats; QMK_DISPATCH_STATS=1 prints it at build).
  Real layers (tests/time_mk_layer_launch.py: one layer program N times in a trace, B = 1 tiny): back to back
  (N = 8) a program costs its in-program time + 6-7 us (L0 GDN 129.2 -> 135.4 us, L3 QSA 112.9 -> 120.1 us). A
  1-program trace costs +53 us: single-program trace timings overstate the boundary (matvec chain: N = 1 84.8 us,
  N = 10 62.0 us per program for a 58.9 us program). builder.crs merges row runs into 2D rectangles: kernel ranges
  108 -> 66 / 63, CB ranges 510 -> 335 (L0) / 740 -> 369 (L3); exposed boundary 8.1 -> 6.1 us (L0), 7.9 -> 7.3 us
  (L3). The rest is ~2 us base + the 8 reader row runs x 3 RISCs (+ NOC groups) + per-core runtime args.
- Kernel config window (text + runtime args + CB / semaphore config per core, per program): tt/mk/mesh.py opens the
  mesh with a 96 KB window (QMK_KERNEL_CONFIG_KB; tt-metal default ~69 KB), costing 27 KB of L1 on every core.

## GDN stage (tt/mk/gdn_stage.py, kernels/stages/gdn*.hpp; owner: GDN stage)
- Builder stage `GdnMk(gdn, cores, rec_t=, s_t=, in_buf=, in_core=, in_key=, in_target=, out_buf=, out_core=,
  out_key=, split=None)` (headers stages/gdn.hpp + stages/gdn_mk.hpp; role "gdn"). Input = the in_proj Matvec's
  OutL1 into an L1 buffer on ONE core (`in_core`, tiles [0, 97) of [TR, 32] bf16, column order q 512 | k 512 | v 1024
  | z 1024 | a 8 | b 8 per chip, as in Sharding above); GDN readers poll that core's `in_key` semaphore over the NoC
  until `in_target` (OutL1.targets[in_core]); state and conv reads are issued BEFORE the wait (they overlap in_proj).
  Output = o rows [TR, 1024] bf16 into `out_buf` on `out_core` (face-row writes, rows >= B untouched), then every
  GDN core adds 1 to `out_key` there: the out_proj XFeed waits `in_target=gdn.out_target`.
- DST full sync: the GDN compute needs 8 fp32 DST tiles. GdnMk adds its role to `b.state["dst_full_sync"]`;
  MkBuilder._kernels sets `dst_full_sync_en` on the compute config of every role in that set.
  GDN should be the only compute stage on its role (full sync would serialize other stages' math/pack).
- Persistent state per chip (gdn.make_state): conv records [B*8, 1152] fp32 RM DRAM (compact plane layout, q/k
  duplicated per v-head pair, 4.6 KB/item), state [B, 8, 128, 128] fp32 TILE DRAM (16 pages/item), both updated in
  place; head constants [8, 2304] fp32 (taps, -exp(A_log), dt_bias, norm w, reader scatter table).
- Work split: item (b, head); SPLIT 1/2 cores per item (value-column blocks, o planes exchanged for the gated norm);
  default SPLIT 2 for B <= 2. Cores: the worker columns (3-6, 10) minus producers = 48 on the test layout.
- Measured in a builder program (in_proj -> GDN -> out_proj, 1x4 mesh, probe marks, µs after the in_proj end):
  B=1 16 cores 19.6, B=2 32 cores 24.0, B=4 32 cores 28.2, B=32 48 cores 136.9 (DRAM floors 2.2 / 4.4 / 8.8 / 70.1).
  Standalone (all 110 cores): B=1 11-20, B=4 22, B=32 101 (104 cores). B >= 8 is compute-bound on 48 cores
  (~18k cycles per item per core): more cores (e.g. the reader rectangles once the weight stream is idle, L1 budget
  ~200 KB per GDN core) is the main lever; at B=1 the critical path is input arrival (~2.6k cycles) -> reader scatter
  (~6k) -> prologue + pass 1 (~5-7k) -> pass 2 (~3-4k) -> norm (~2.5k).
- Speed work (GDN files owned by the GDN/GR agent from here). Measured standalone (time_mk_gdn --timeline, cycles at
  ~1.35 GHz; abl = gdn.hpp GDN_ABL):
  B 1, 16 cores, SPLIT 2: input in 3.0k -> reader scalar scatter 6.0k -> W1 (prologue + pass 1) 6.6k -> pass 2 4.4k
  -> gated norm + o exchange 2.5k -> rows written: 23.5k (18.6 us; looped 15.0 us/step). Ablations: no SFPU math
  -5.6 us of which pass 1 / 2 only -2.2 us (the per-item prologue, mid and norm math dominate at B 1).
  B 8, 48 cores, SPLIT 1: 18.6k cycles per item; 16 cores take 2 items -> 2 items + the first input (~13k: the
  state DMA of all cores goes first) + scatter; looped 35.3 us/step (DRAM floor 16.4: B 8 reads + writes 8.4 MB).
  Ablations (in_perm): no SFPU math -5.6, no pass 1/2 -3.1, no state DMA -2.9 us/step: ~2/3 of an item is tile
  movement (fp32 unpack-to-DEST copies: the state is unpacked twice, pass 1 and pass 2, plus VEC2 / DELTA per key
  tile) under DST full sync (unpack, math and pack of a window never overlap).
- in_perm (4264a603c7e, test 59db3741dfd): the in_proj output fp32 with its columns permuted per 128-segment
  (gdn_layout.in_proj_perm: chunk j of a segment = one VEC row in word order), so the reader DMAs 64-B row chunks
  straight into the compact VEC tile: no scalar scatter. Expected -6k cycles; measured B 1 23.5k -> 18.2k cycles,
  looped 15.0 -> 11.9 us; B 8 looped 35.3 -> 31.6 us; test_mk_gdn --perm PASS B 1 / 8 / 32 (pcc 0.999999). Layer
  side (integration, batched with the next weight-cache change): w_in[:, in_proj_perm()], in_buf + in_proj out_dtype
  fp32, GdnMk(in_perm=True).
- Next, with expected gains: (1) B 1: SPLIT 4 on 32 cores now that the scatter (which did not shrink with SPLIT) is
  gone: pass 1 / 2 halve, exchange +1 peer -> expected -2.5 us (to ~9.5 standalone). (2) the per-item prologue math
  (conv + silu + l2 norms + gates, ~3.4 us at B 1): computed once per item, today on every core of the item ->
  compute it on the block-0 core and ship the VEC2 tile (4 KB) to the peers, expected -1 us at SPLIT 4.
  (3) B >= 8: fold VEC2 and DELTA into one tile (one unpack less per key tile) and unpack the 4 state tiles of a key
  tile with one copy_init; expected -10 % per item; the state-twice unpack stays (DST holds 8 fp32 tiles, an item 16).
  (4) B 8 balance: 64 items on 48 cores; an item per core needs 64 cores (the rectangles are busy with weights).
- GDN speed, qmk agent (expected vs measured):
  - SPLIT 4 at B 1 (GR agent's job): expected -2.5 us; measured standalone 12.0 -> 11.1 us (-0.9 looped, -1.8 on the
    critical path). Default SPLIT 4 at B 1 when 32 cores fit (9bdf48f6f04).
  - TR 1 input fixes: bf16 [1, 32] tiles (32-B face rows) read face 0 twice (pcc 0.23) -> landing offset per half
    (f37c0c19428); GdnMk fp32 in_buf without in_perm was read as bf16 (NaN) -> format from in_buf.dtype (76f19b7a1a5).
    test_mk_gdn_builder --tiny --inmode bf16 / fp32 / perm PASS at B 1 TR 1.
  - Core budget (the layer's GDN gets ~24 cores outside the reader rectangles: B 8 = 3 items per core; in-layer L0
    B 8 GDN 55.8 us after the in_proj end). test_mk_gdn_builder B 8, GDN end after the in_proj end: 24 cores 53.7,
    48 cores 46.4 (expected ~38), 64 cores (48 + rectangle idle cores, MkBuilder.rect_idle_cores) 37.0 (expected
    ~22), 64 + in_perm 32.9 us. Per-core ends spread 22 -> 37 us at one item per core: state DMA (4.2 MB read, 4.2 MB
    written) shares DRAM with the in_proj / out_proj weight streams. Layer change sent to integration.
  - State reads pipelined per key-tile group (trid 4 + mi, compute waits (mi + 1) NV pages): expected -1 us
    (state load hidden behind W1); measured standalone B 8 30.6 -> 29.7, B 1 11.1 -> 10.9; builder B 8 perm 32.8
    (no change: the in-layer GDN is DRAM-contention bound, not load-latency bound).
  - Delta planes folded into VEC2 (planes 0-7, 9-11, 26-30 after mid; pass 2 no longer unpacks a DELTA tile per key
    tile): expected -0.5..1 us; measured standalone B 1 10.9 -> 9.9, B 8 29.7 -> 31.2 (single runs; B 8 run-to-run
    noise is +-1.5), builder B 8 32.8 -> 32.4 us. All PASS.
  - Inactive rows (GdnMk pos_t: int32 [1, 32] positions, -1 keeps the row's state and conv record; the writer skips
    the write-back): e1ead859242, test_mk_gdn_builder --inactive.
  - OPEN, B 1 in the builder: GDN writers end 10.3..17.9 us after the in_proj end (floor 2.2 us DRAM): per-core spread,
    not per-item compute (standalone 9.9 us).
  - Builder-probe phases (gdn.hpp marks 104-112, test_mk_gdn_builder --time PHASES; us after the in_proj end, first
    item, min..max over the GDN cores): B 1 tiny (32 cores): input in 1.7..9.0, then W1 +4.3, W2-5 +2.0, W6 +1.5,
    written 9.6..17.0; B 8 (64 cores): input in 2.8..18.1, written 17.1..32.3. The input ARRIVAL spread (7 / 15 us)
    is the GDN critical path in the program; once in, an item takes ~8 us (B 1). Cause: every GDN core makes ~33 64-B
    reads of the single holder core (the producer): the spread grows ~8.5 ns per read with the core count. Not the
    semaphore polling: poll back-off 32 / 512 / 4096 loop iterations -> input 9.0 / 9.7 / 30.7 us (B 1).
    Fix: the input split over H holder cores (IN_MODE 2, gdn_stage.gdn_input; c28db01adf2): expected input spread / H.
    Measured H 8 (test_mk_gdn_builder perm rect): B 1 input 1.6..2.8, GDN end 17.5 -> 10.8 us, out_proj done 22.9 ->
    16.5; B 8 input 1.6..4.3, GDN end 32.6 -> 27.8, out_proj 38.6 -> 34.1 (B 8 then compute-bound: pass 2 / norm
    14.7..26.5). PASS B 1 / 2 (inactive) / 8. Layer adoption: integration (build_gdn_layer). Hours ~1.
- Timing ablation QMK_ABL_GDN (tt/mk/abl.py scheme QMK_ABL_<STAGE>=<bitmask>, default 0; output INVALID, timing
  only; C::ABL compile-time, so each mask is its own JIT build; one "[abl] ..." line per process when set; served
  paths call abl.assert_off): 1 all SFPU math, 2 recurrence pass1 / pass2 math, 4 reader input scatter, 8 state DMA
  (read + write back), 16 conv / gate math (gdn_pre conv / silu / g / beta, gdn_prep, gdn_norm). Every CB wait / push
  / pop, barrier and semaphore is kept. Recurrence bound = 10, all GDN-internal = 31.
  Measured (gdn_abl, snapshot 338c9a93a51, 2026-12-06; gate ABL 0: test_mk_layer L0 B 1 / 8 tiny PASS, 120.5 / 199.2
  us). Per bit, test_mk_layer L0 B 1 tiny (gdn stage end / layer, us; base 50.8 / 120.5; FAIL vs golden expected,
  none hung): 1 47.8 / 117.9 (-3.0 / -2.6, FAIL); 2 49.7 / 119.6 (-1.1, FAIL); 4 50.8 / 120.8 (no-op: the layer
  build uses IN_PERM, which bit 4 does not gate; PASS); 8 50.7 / 120.4 (-0.1: state DMA hidden at B 1, FAIL); 16
  49.7 / 119.3 (-1.1, FAIL). The GDN stage spans in_proj end 39.6 -> 50.8 (11.2 us) but all its math is ~3 us: the
  rest is input / output latency and sync.
  Traced test_decode_stack 40 layers (us/step; base / 10 recurrence / 16 conv-gate / 31 all):
  B 1 4K 6035 / 5975 / 6020 / 5918 -> GDN-internal work is ~0.12 ms (2 %) of B 1's 6.0 ms (agrees with 30 GDN
  layers x ~3 us). B 1 32K 6479 / 6325 / 6808 / 6706; B 16 4K 12778 / 12226 / 13034 / 11697; B 16 32K 14671 /
  16471 / 17275 / 15948; B 32 4K base 21794, 8 21562 (-0.23 ms), 10 21574 (-0.22 ms).
  Caveat: with a bit set the GDN output is garbage, and data-dependent downstream stages change cost (MoE expert
  selection: distinct experts at B >= 8; QSA block selection at 32K), so only B 1 4K is a clean bound; the 32K and
  B >= 16 cells (several slower than base) are confounded. A clean bound there needs the routing / selection pinned
  (e.g. a QMK_ABL_MOE / QSA bit that fixes top-k), not more GDN bits. Verdict: GDN internals are not a B 1 lever.

## Gated-residual stages (tt/mk/gr_stage.py, kernels/stages/gr.hpp + gr_sfpu.hpp; owner: GDN/GR stages)
v2 (flat glue + gathered feeds). API (frozen; layer.py, head_stage.py, the PLE / layer tests use it):
`GrStream(mesh, B, cores)` (`Layout(B).NG` cores: 16 for B <= 8, 32 for B <= 16), `rd = add_gr_read(b, name,
stream, GrWeights, wdtype="bf16", fidelity="hifi4", wait=None)` -> `rd.xfeed`, `add_gr_write(b, rd, ar_out= | y=)`.
`wait=(sem_key, target)`: the norm starts once that semaphore (on every glue core) reaches target (PLE updating r
earlier in the same program); NCRISC waits, then releases the TRISC through a 1-page gate CB.
- r [B, 8192] fp32 lives in L1 on the NG glue cores in a FLAT layout: RB = B rounded up to a power of 2; core s owns
  T = 64 / NG column tiles of each branch as chunks of 32 RB values (a tiny [RB, 32] tile), back to back in NQ fp32
  pages. All glue math is fp32 SFPU on the flat layout (gr_sfpu.hpp), so its cost scales with RB, not 32 rows.
- One read: norm (per-core r^2 sums per (branch, row) -> 256 B all-gather over the NG cores, same summation order
  everywhere -> rsqrt -> n = r (1 + w) S, fp32 kept for x) -> n feed -> W_down|W_inj (OutL1: core s < 8 gets tiles
  s..8, the others tile 8 = inj) -> mid (every core: c = 2 sigmoid(inj / 4), kept for the write; core s < 8: h chunk
  s = silu(d_s / 4)) -> h feed -> W_up (core s gets its 4 T tiles) -> x = 1/4 sum_b sigmoid(u_b) n_b -> x feed.
- Feeds (n, h, x): every glue core writes the RB valid rows of its landing tiles into the leader's gather buffer
  (CB G, 256 landing tiles, same address on every glue core) and incs the leader's semaphore; the leader's NCRISC
  (NOC 1, rectangles west of it) and BRISC (NOC 0, east) each multicast the whole buffer to their rectangles once and
  set the x epoch there. 16 glue cores multicasting their own pieces (v2 first cut) took 10-40 µs per feed even for
  256 B (16 x 2 rects x 4 multicasts into rectangles whose readers stream weights at the same time).
- Measured, tests/test_mk_gr.py (chain 2, steps 3, r ready -> x ready of the 2nd read, bf16 W, hifi4; x pcc
  0.999998, mid pcc 1.0, same bars as v1): non-tiny TR 16: B 1 / 4 / 8: 32.0 / 36.4 / 43.4 µs (v1: ~53 at B 1);
  tiny tiles (MkBuilder(tiny=True), TR = RB): B 1 / 4 / 8 / 16: 22.1 / 27.0 / 35.5 / 46.1 µs. bf8 W_down / W_up:
  same time (the weights sit in the readers' rings before x arrives; the read is latency-bound here) and the bf16
  bars fail (stream_mid |gain - 1| 3.1e-2, x 2.3e-3): GR stays bf16 (doc/PRECISION.md).
  B 1 tiny breakdown (µs): norm 3.7 (r^2 partials + 256 B exchange 1.7, total + rsqrt + apply 2.0), n gather 0.4,
  n multicast 1.4, W_down|inj 6.4, mid + h feed 2.1, W_up 5.2, x glue 1.1, x gather + multicast 1.6.
  B 16 tiny: norm 8.3, n gather 2.5, n multicast 7.8 (256 KB of real rows), down 7.5, mid 3.5, up 7.1, x glue 6.3,
  x feed 3.1. The two matvecs (latency after x lands: reduce + OutL1 writes) are 11.6 µs of the 22 at B 1: the
  12 µs target needs their latency cut (matvec owner) and the norm off the critical path (below).
- Ideas, expected -> measured (B 1, 2nd read): feeds split by NoC direction: 2x -> 1.1x (91 -> 91, non-tiny 100 ->
  91); gather to the leader + one multicast per rectangle: ~3x -> 2.8x (91 -> 32); tiny tiles (1 row multicast,
  not 16): -6 µs -> -10 µs (32 -> 22); h spread over 8 cores: B 16 mid 8.0 -> ~3 expected -> 3.5 measured (B 1:
  2.8 -> 2.1). Not done: norm off the critical path (multicast r (1 + w) at once and apply the per-group s_g after
  W_down) needs W_down to emit 4 K-group partial outputs (one per 2048 branch) - a matvec feature (owner: matvec);
  expected -3 µs at B 1, -8 µs at B 16. Faster sigmoid in x / mid (B 16 x glue 6.3 µs: 128 sigmoid planes per core).
- B 17..32 (TR 32; Layout.HV = 2): two 16-row halves on the same 32 glue cores (commit 7c25894b130): every glue
  function loops over the halves (r / NF / C hold both, the other CBs cycle per half); a half's flat chunk = faces
  2-3 of the [32, 32] landing tile (gather at +1 KB, to_flat from row 16 on), the exchange uses one inbox region
  and NG semaphore incs per half. The n feed then gathers in 4 rounds of one branch (gather buffer 128 KB, not 512;
  the leader frees it per round: GFREE / LDONE semaphores; forced at B 1 / 16 with QMK_GR_NRN=4: PASS, +4 µs).
- L1 at TR 32 (B 17..32), diagnosed on test_mk_gr --B 32 --tiny (allocation log per tensor, scratch l1diag.py):
  the 897 KB "allocated" were r 32 + mask 4 + test y stub 128 + per read (1 + w) 32, d landing 36, u landing 32 +
  probe 2 (+ x_land 512); but the lowest buffer sat ~520 KB lower than that: `ttnn.from_torch(TILE, device=,
  L1 sharded)` tilizes ON DEVICE through a row-major L1 temporary of the same size, and the allocator is top-down, so
  every such tensor leaves a hole of its size above it (x_land: 512 KB). Fixes: host tilize then `to_device`
  (gr_stage a3e27af9da7, MkBuilder.l1_sharded b9104be1761); (1 + w) in DRAM, read by the norm NCRISC into one
  static CB per program (36670d6981c); x_local W_down (f5ac8d03fce, 9ec3697f672: matvec kgroups 4 + x_local, each
  reader one 2048-column K group at x landing tile 0, the n feed lands group g on its own rectangles with a per-group
  epoch, gr_mid sums the 4 fp32 partials with gr2_gsum; one-word grouped OutL1 dests) -> x_land is as wide as the
  widest other matvec K (2048 .. 3200), not 8192; one d / u landing pair per program shared by its reads
  (a172e7e101c). Default x_local for B > 16 (QMK_GR_XL=1 forces it for RB >= 2).
- TR 32 fit plan for a full layer (lockstep KB per bank; everything L1-tensor is lockstep over all 120 banks):
  GR r 32 + mask 4 (persistent), d landing 144 (4 partials x 9 tiles fp32) + u landing 32 (per program), x_land
  128..200, probe 2 -> ~350 KB; the glue cores' static CBs ~354 KB (G 128 = one n-feed round) on 32 cores only.
  Still lockstep and single-core today: GDN in_buf [32, 97 x 32] (194 KB bf16, 388 KB fp32 with in_perm) and
  out_buf 64 KB on PRODUCER, the QSA fp32 x, top-k / expert landings: these should become program CBs on their own
  core(s) (builder: OutL1 / XFeed buf into a CB region whose address the builder lays out) or per-core allocations
  (HYBRID allocator, TT_METAL_ALLOCATOR_MODE_HYBRID=1 + MemoryConfig.experimental_set_per_core_allocation; needs the
  addresses to agree inside each role and generic_op io without per-core tensors). The y stub (128 KB) is test-only
  (layers use ArOut). The weight rings take what is left (builder _fit_rings).
- OutL1 outputs use the builder's compact OutL1.dests (W_down absolute ranges, W_up relative; commit b4de6fb6911).
- Branch-sharded GR (built: d5262f6a7cd, 79d2c6a9c00; opt-in GrStream(mesh, B, cores, sharded=True), mesh from
  tt/mk/mesh.py; tiny tiles required). Chip c holds branch c (r_c [B, 2048] fp32). Per read: norm of branch c (glue
  NBR = 1: gr_sfpu loops take an NBR template arg) -> n feed 2048 wide -> W_down rows [2048 c, 2048 c + 2048) of
  [W_down | W_inj] -> partial d_c at dland -> AR1: glue core s < 9 writes landing tile s into the lanes (far fp32
  mode: own CBs "far32_*", [32, 32] fp32 pages unpacked to DST, fp32 sum ((p0 + p1) + (p2 + p3)), no rounding; d
  padded to 10 (mcast) / 16 (rs) tiles), the lanes multicast the sum back over the glue cores' rectangles (rects_of)
  -> mid (h, c for all 4 branches) -> W_up columns of branch c (natural order) -> x_c = sigmoid(u_c) n_c / 4 bf16 ->
  AR2 (bf16, producers = the glue cores, packed rows = the tiny landing tile) whose lanes multicast x straight into
  the readers' x landing and inc the glue leader's feed semaphore; the leader sets the x epoch -> write r_c += c_c y
  (c_c picked by a one-hot branch selector in the chip's mask page, planes 8..11). Every all-reduce of a program uses
  one schedule (far_mk sets the fabric routes up once per launch; checked). Weights per chip: W_down / W_up slices,
  batch-independent; (1 + w) (both paths) one batch-independent DRAM layout: pages of one chunk in the flat layout of
  rbw = min(RB, 4) rows, cached on GrWeights (gr_stage.w_dram; gr2_apply maps r planes to w planes).
  Measured (tests/test_mk_gr.py --sharded --tiny --chain 2, chip 0, steady read; all PASS, x bitwise equal on the 4
  chips): GR read 24.2 / 28.8 / 39.0 / 54 / 67.0 us at B 1 / 4 / 8 / 16 / 32 vs replicated 23.0 / ~29 / 36.4 / 47.7
  / 88. The two all-reduces eat the weight saving below B 32: AR1 (tiny fp32) 4.5 / 10 / 13 us at B 1 / 8 / 32, AR2
  6 / 15 / 24 us (of which x delivery into the reader rectangles ~1.4 / 7 us at B 1 / 8; the rest is the rs
  schedule's two fabric rounds + reduce, as tests/test_mk_far.py: 1.4 / 6.6 / 13.4 us). DRAM per GR read 8.4 -> 2.1
  MB per chip; the weight rings run ahead into in_proj / router during the glue and all-reduces (builder), so the
  freed DRAM time shows up as an earlier in_proj only where the read is DRAM-bound. Verdict: use at B 32 (-21 us per
  read, x 80 reads); at B <= 16 the latency is equal or worse. Next: AR1 on the mcast schedule (one fabric round:
  needs far_mk to set up both route sets), AR2 delivery split by NoC direction (lane BRISC east / NCRISC west, as the
  glue leader does), fewer producer hops (W_down OutL1 straight into the lanes). Integration needs (when adopted):
  DeviceState r per chip = its branch (GrStream.set / get take / return [B, 8192]), the head's final mixer and PLE's
  r update on the sharded layout.
- Hours (GR speed task): estimated 4, actual ~5.5 so far (v2 design + bring-up 2, feed diagnosis + gather 2, mid,
  tiny, wait hook, sweeps 1.5). B = 32 L1 task: estimated 2, actual ~3 (diagnosis 1.5, DRAM w / host tilize /
  x_local GR side 1.5). GDN speed so far: estimated 3 for in_perm + design, actual ~1.5.
- v1 numbers (for reference, test_mk_gdn_layer.py, non-tiny, B 1): n broadcast 7.5, mid 9.2, x glue 16.8, GR read
  ~53 µs before in_proj gets x. GDN sub-block: B 1 ~52 / B 4 ~27 µs over its weight floor (unchanged, not worked on).
- Glue details: fp32 in DST, SFPU only (no FPU: matmul row sums lost precision). The compute pack thread owns the
  persistent tensor-backed CBs (R, MM): it does their reserve/push. copy() reconfigures the srcA format (y is bf16).
  Runtime args: the NCRISC and leader-feed calls carry the NoC map (4 + 2 NG + 6 per rectangle words); the others 2
  words (program-size limit at NG 32 with two reads per program).
- Norm exchange race (b0a57834b5d): per half v each glue core writes its 256 B partials to every core's inbox, then
  incs SEM_P on all NG cores; half v waited for TGT_P - (HV - 1 - v) NG. The senders' half-0 and half-1 incs share
  SEM_P, so at HV 2 (B > 16) half 0 could be released by fast senders' half-1 incs while a slow sender's half-0
  partial was still in flight: half 0 summed a stale inbox slot (sporadic; rows / chips disagree; B 32 only, HV 1
  is one half). Fix: every half waits for all HV NG incs (no deadlock: TRISC pushes both CB_PT halves before any
  CB_INB wait, NCRISC sends both halves before it waits). Validation (grfix_val, snapshot 5d812cf878f, tiny, + AR
  slicing default): test_mk_layer L0 / L3 B 8 / 16 / 32 PASS, identical rows 8 extra steps; L3 B 32 x3 16 rows steps
  identical; L11 B 32 QMK_LAYER_DBG 8 + 40 rows steps: rows and chips bitwise identical through t = 47 (fix off,
  20261205T103502_l11b32.log: rows differ from t = 11, max 4.8e-4 .. 2.7e-3, chips differ at t = 11 / 17 / 41).
  Cost: none measurable (L0 B 32 416.9 us, L3 B 32 422.5 us). IDDEAL 0 / 1 same snapshot, L3 B 8: 232.5 / 240.0 us
  (both rows identical). Hours: est 1 (fix) + 1 (validation), actual ~2.5 (including the B 32 race localisation). B 32 tie gate
  (integration, HEAD 7592e9065b6, fix + slicing): 0 / 320 (layer, step) row diffs, 19 accepted flips, KL 4.7e-4; the
  L11 rows 3 / 7 / 11 / 15 signature is gone (20261205T133207_tie32_grfix.log).
- Timing ablation QMK_GR_ABL (measurement tool, default 0; output is WRONG when set, timing only): a bit mask that
  skips a glue hop's payload but keeps all of its synchronisation (gathers, semaphore incs, epochs), so the traced
  40-layer step time bounds what removing that hop's data movement could gain. Bits: 1 x feed (gather + leader
  multicast), 2 n feed (gather + leader rounds / x_local multicasts), 4 norm partials exchange (256 B writes; SEM_P
  incs kept), 8 h feed. Compile-time (C::ABL), so a flag change rebuilds the glue kernels. Measured (traced
  test_decode_stack 40 layers, 4K, us/step; REPORT "not done"): B 1 base 6034, ABL 15 5795, 3 5865, 4 6009, 8 5987;
  B 8 base 9700, 15 9565, 8 9653. The direct-x-multicast (XDIRECT, 8391) and multicast exchange (XCHG_MC, 9241)
  experiments were slower and are removed (b93493c68b4 has the code).

## Fabric all-reduce stage (tt/mk/far_stage.py; kernels stages/fabric_ar.hpp + far_mk.hpp + far_mv.hpp)
- Mesh: open with `tt/mk/mesh.py open_mesh()` (default "torus": FABRIC_2D_TORUS_X + tools/qb2_1x4_ring_mgd.textproto,
  every chip <= 2 hops from every other). Every program of the model must use it (the fabric config is per process).
- API: `ar = FabricAllReduceStage(name, ArOut(cores, addr, sem_key), sched="auto")`, `b.add(FarMatvec(name, w, xfeed,
  ar))` (a Matvec with N = 2048 whose output IS the partial), then `b.add(ar)`. Consumers wait
  `qmk::sem_wait_ge(sem(sem_key), ar.out.targets[core])` (cumulative rule; +1 per lane per all-reduce).
- Result layout at `addr` on every consumer core: the full packed [B, 2048] bf16 result, column tile n (32 columns) at
  n * V: B <= 16: its B face-0 rows (cols 0-15) then its B face-1 rows (cols 16-31), V = 64 B; B > 16: the whole
  [32, 32] tile (4 faces), V = 2048.
- FarMatvec's NCRISC function (far_mv.hpp far_mv_io) is a copy of matvec.hpp mv_io with another destination: keep the
  two in step (and its runtime args: the first 7 of mv_io's). `qmk::far::unpack_rows` turns it into tiles; `ar.unpack()` on the host.
- Measured (tests/test_mk_far.py, logs/far_mk_*.json; exact vs bf16_rne of the fp32 sum of the device's own
  partials, bitwise identical on all chips, launches + trace replays): chain of 10 x (matvec 2048x2048 -> all-reduce ->
  x broadcast) vs the same chain with a local hand-off: the all-reduce adds 3.1 us (B = 1, mcast), 6.7 us (B = 8, rs;
  mcast 8.3), 13.4 us (B = 32, rs; mcast 22.9). Single shot, last chip's matvec end -> consumer: 1.3 / 6.5 / 13.4 us.
- Roles: "far_lanes" = 2 dedicated cores (default (10, 8), (10, 9): outside the reader rectangles, at the END of the
  free-core order; stages that pick "free" cores must skip b.roles). The SAME lanes for every all-reduce of every
  program: the 1-KB persistent sync block per lane (`far_sync`, the only L1 tensor) carries monotonic counters across
  programs, launches and trace replays (arrival waits are relative to per-counter "consumed" words, so programs with
  different batch sizes / schedules can share the lanes).
- L1: everything else is program CBs on the lanes only (landing 4 x NBUF x QP pages, own PT, red QP, res PT; <= ~400 KB
  at B = 32 on the 2 lane cores, nothing on other cores). A peer addresses our CBs with its own CB addresses (same
  program on every chip), and only writes into them while we run the same launch (credits; the last NBUF of a launch
  are deferred to the next launch's start).
- Producer hand-off is folded into the matvec: the readers write the packed rows of their output tiles straight into
  the lanes' CB_OWN (address published by the lane into the readers' "far_addr" semaphore at the first all-reduce of
  the launch), then +1 on the lanes' "far_own" semaphore (cumulative target).
- Semaphores used: lanes: far_own + 4 for the fabric connections (pinned ids); reader rectangles: far_addr; consumers:
  the ArOut key.
- Schedules: "mcast" (B < 8): one round, every chip multicasts its whole partial 2 hops east + 1 west and reduces all
  64 tiles. "rs" (B >= 8): reduce-scatter (chip p sends segment q = 16 column tiles to chip q) + all-gather of the
  reduced segments: 1/4 of the SFPU reduction, ~25% less link traffic, two fabric rounds.
- Exact: fp32 sum ((p0 + p1) + (p2 + p3)) of the bf16 partials in the SFPU, RNE to bf16: bitwise identical on every
  chip, equal to torch's bf16(fp32 sum).
- Sliced delivery (ArOut.slice_t, 4b4be6bf081; layer opt-in QMK_AR_SLICE=1, 6e478e4e482): the layer's two
  all-reduces deliver to the NG GR glue cores, and each glue core reads only its own T = 64 / NG column tiles
  (gr_write_br); the full delivery unicast all 64 tiles to every glue core (B 32: NG 32 x 128 KB = 2 MB of lane NoC
  writes per lane per all-reduce). Diagnosed from the B=32 roofline: ar_attn / moe_ar 56 / 59 us in layer vs 13.4 us
  test_mk_far (per-chip ends: the untraced test's ~160 us chip launch skew, but chip 0 starts last and still took
  56 us after its own out_proj). Expected -42 us per all-reduce at B 32 (to ~test_mk_far), ~-5 us at B 8.
  Measured (arslice, time_layer_cp, tiny): B 32 L0 out_proj end -> ar_attn 57.1 -> 16.0 us, moe_xp -> moe_ar 59.0 ->
  17.0 us, layer 504.9 -> 425.8 us (-79); L3 B 32 429.4 us PASS; B 8 L0 210.9 -> 205.3 us (ar 13.1 -> 8.8, moe_ar
  13.9 -> 9.9); B 1 unchanged; all PASS, test_mk_far B 8 / 32 PASS. ~-3.2 ms/step at B 32 (40 layers), ~-0.2 at B 8.
  Default since 296d9bbf9bd (tie gate B 8 / 16 traced identical to slicing off; QMK_AR_SLICE=0 restores full delivery).
  Hours: est 1, actual ~1.

## MoE block (tt/mk/moe_stage.py; kernels stages/moe_math.hpp + moe_route.hpp, experts mover generated by tt/mk/moe_xp_gen.py)
- `add_moe(b, MoeWeights.from_checkpoint(ck, layer), xfeed, ArOut(...))` adds: router Matvec -> RouterSelect ->
  MoeTopkFeed -> MoeExperts -> FabricAllReduceStage; returns a handle (.router, .select, .topk, .experts, .ar, .lbuf,
  .tbuf). x is the block input XFeed (the mlp GR read's x; tests feed it from DRAM).
- Router matvec: x @ [W_gate^T | w_sg^T] ([2048, 257], bf16 weights, HiFi4, fp32 out; the shared-expert gate logit is
  column 256), replicated on every chip, OutL1 into lbuf ([TR, 288] fp32) on the 8 router cores.
- RouterSelect on the router cores' BRISC + NCRISC (16 workers; roles `prod_x_y`, so the top-k feed runs on the
  leader's role). Integer math (moe_math.hpp; the DM RISCs have no FPU): top-8 by an exact orderable key of the fp32
  logit, ties -> lower expert id (torch.topk on the softmax probabilities defines no tie order, and probabilities can
  tie where logits differ in the last bit); weights exp(l_k - l_0) / sum over the 8 (= softmax over 256 then
  renormalised over the top 8); exp by Q24 logits + a degree-7 2^f polynomial in Q30 (mantissa / exponent kept), one
  64-bit reciprocal per row; sg = sigmoid(z) the same way. Host test vs float64: max relative error 1e-7 (fp32
  rounding). Limits: |logit| >= 128 saturates, weights below e^-80 of the largest are 0.
  The DM RISCs' L1 loads cost ~20 cycles (a 256-logit scan took 4-5 us even with 8 loads in flight): rows are split
  over P = 16 / 8 / 4 / 2 / 1 workers (B * P <= 16); each part sends its sorted top-8 (keys | ids) to the row owner,
  which merges the P lists (P + 8 head reads) and computes the weights; the last part computes sg.
- Top-k buffer (extends the experts contract): u32 [544]: ids [B][8] at 0, weights fp32 [B][8] at 256, sg fp32 [B] at
  512, gathered in the leader's tbuf and multicast by MoeTopkFeed (Bcast kind "topk", landing [1, 544]).
- Shared expert = expert id 256 of the experts stage (its per-chip slice has the routed experts' shapes): stored as the
  last slot, always in the union (last), routing weight sg[b]. So routed + sg * shared of this chip's TP slice
  accumulate in the same D accumulators: one stream, one output, ONE all-reduce, no separate shared matvecs (cost:
  one more expert in the stream, 0.835 MB/chip bf8). Every chip contributes its TP partial (both routed and shared
  are TP-split), the all-reduce sums them.
- Experts output: OUT_MODE 2 = packed bf16 rows straight into the all-reduce lanes' CB_OWN (as FarMatvec), then
  every reader signals every lane. The mover xpm_io is GENERATED at build time from the experts stage's xp_io
  (regex patches in tt/mk/moe_xp_gen.py: shared expert in the union / routing weight, lane output), so it follows
  xp_io's evolution; a patch that no longer applies raises. QMK_MOE_XP_REV=<rev> pins experts.hpp to a revision.
- Router cores: 8 (16 workers) for B <= 8, 16 for B > 8 (`router_cores=`); the matvec's OutL1 writes the logits to
  every router core (16 destinations cost ~0.6 us more than 8 at B = 1: a multicast output would remove it).
- Test: tests/test_mk_moe.py (host: `-k math`, the integer math vs float64 incl. the split/merge path; device:
  `--layers 0 3 --batches 1 8 32`, results logs/moe_block.json). x from mlp_gr.x of the goldens (B = 1: the 8 steps
  one by one; B = 8: the 8 steps as users; B = 32: layers 0-3's x through this layer's weights, vs an fp32 reference
  of reference/model.py moe, which reproduces the goldens to 5e-7).
- Results (bf8 experts, bf16 router, layers 0 and 3): router logits PCC 1.00000 (max abs err 0.002-0.009), top-8 sets
  identical to the goldens at B = 1 and 8 (B = 32 vs the fp32-x reference: 3 of 64 rows swap one boundary expert, from
  the bf16 x), weights max err 2e-4, sg max err 1e-4; y PCC 0.99999 (L0) / 0.99996 (L3), gain 0.9988-1.0007, rel err
  0.5% / 0.9%; vs the device model (same top-k, quantised weights) PCC 1.00000. All 4 chips bitwise identical.
- Device time per stage (us, median, after x lands; floors at 512 GB/s; B = 1: 8 / 16 router cores, else 16):

  | B | router mv (floor 2.3) | select | top-k bcast | experts: stream / end (floor) | all-reduce | x -> result |
  |---|---|---|---|---|---|---|
  | 1 (L0, 9 experts incl. shared) | 3.4 / 4.0 | 4.1 / 3.8 | 1.0 | 15.0 (502 GB/s) / 26.4 (14.7) | 1.1 | 36.6 |
  | 8 (L0, 53) | 4.0 | 4.6 | 1.3 | 113 (392 GB/s) / 123 (86.5) | 6.1 | 139 |
  | 8 (L3, 38) | 4.1 | 4.2 | 1.3 | 80 / 93 (62.0) | 6.2 | 109 |
  | 32 (L0, 113) | 4.8 | 6.1 | 1.3 | 341 (277 GB/s) / 354 (184) | 12.9 | 380 |
  | 32 (L3, 92) | 4.8 | 5.9 | 1.2 | 276 / 289 (150) | 12.9 | 314 |

  The all-reduce is timed on the last chip to finish (the others' own experts-end -> result includes the launch skew
  between chips, up to ~7 us). The experts stage dominates (its exchange tail ~11 us at B = 1, its stream rate at
  B >= 8: the experts stage's own open items). The router path (x -> top-k on the readers) is ~8.5 us at B = 1, during
  which DRAM is idle: the shared expert (known before the router) could be streamed then (not done: the experts
  streamer takes its list after the top-k).
- Ids-first top-k (opt-in QMK_MOE_IDS_FIRST=1, ad2727753b6; add_moe(ids_first=)). The select splits in two phases:
  moe_route_ids sends the row's 8 ids (32 B) to the leader once the top-8 is known (keys kept at TBUF word 768 + 8 r)
  and the ids feed goes out at epoch E; moe_route_wts then computes the integer-softmax weights and sg (~1.6 us at
  B=1: mark 24 top-8 known 89.8 -> mark 21 weights 91.4 us) and a second feed of the full buffer goes out at epoch
  E+1. The experts stream on the ids (S_TOPK >= E) and wait once for E+1 (TOPK_W) before their first routing-weight
  read; each feed has a single sender setting an absolute epoch, so no wait can be released by the other phase.
  Gates (idsval, snapshot e96245816ca, all PASS): test_mk_layer goldens and rows L0 / L3 at B 1 / 8 / 32 with the
  flag; default regression L0 / L3 B 1 / 8; the top-k landing poisoned (NaN bits) before every run, flag on at L0 B1,
  L0 B8, L3 B32 and off at L0 B8. Layer program (us, default -> ids-first): L0 B1 122.6-123.0 -> 121.1-121.3, L3 B1
  163.0 -> 161.5, L0 B8 201-204 -> 199.5-199.8, L3 B8 240.6 -> 238.4, L0 B32 ~416.9 -> 413.5, L3 B32 422.5 ->
  418.6. B=1 timeline: top-k end 92.6 -> ids feed end 90.7-90.9, experts end 115.4 -> 113.6. Expected -3 us/layer
  at B=1 (0.14 ms/step), measured -1.7 (~0.07 ms/step; the ids feed still needs the select's merge and the leader
  hop, ~1 us); B=8 -2 to -4, B=32 -3.4 to -3.9. Est 2-3 h, actual ~2 h (plus device time). Tie gate with the flag
  (tie_ids, snapshot 58ce2e8dfc7, 40 layers + head, 8 steps): B=1 19 accepted / 0 rejected, KL mean 0.00058; B=8 27 / 0,
  KL 0.00063, rows 0 of 320 unlike row 0; B=32 19 / 0, KL 0.00047, rows 0 of 320: PASS. Default on since then
  (QMK_MOE_IDS_FIRST=0 restores the one-phase select). Not done, (b): skip the leader hop (each owner multicasts its
  rows' ids itself): <= ~0.5 us at B=1 and needs a multi-owner gather for B>1.

## QSA stage (tt/mk/qsa_stage.py, kernels/stages/qsa_*.hpp; owner: QSA stage)
- One program, 64 cores (8x8). Phases per step: prologue (indexer q + compressed key = PIX on the owner; q/k, v,
  gates = PREST) -> barrier 1 -> score of the compressed keys + radix top-k (10/10/11-bit rounds, histograms
  as atomics on the owner, ties by contributor order) -> barrier 2 -> attention partials over the selected groups ->
  owner combine. Exact selection vs the oracle (incl. the --tie case); all tests in tests/test_mk_qsa.py.
- Small-batch speed work (2026-12-04), in order. Times: device µs/step from the looped program (test --time; up to
  p11 a QSA_DEBUG_TS build, p12 the plain build), floor = DRAM bytes at 512 GB/s:

  | run | change | B=1 4K | B=1 32K | B=32 4K | B=32 32K |
  |---|---|---|---|---|---|
  | start | (committed stage) | 125.0 | 149.7 | 380 | 658 |
  | p1 | top-k histogram sends iterate the touched bins only | 116.8 | 142.3 | 370 | 663 |
  | p10 | prologue split (PIX first, PREST overlapped with score + top-k), compressed-key prefetch before barrier 1, multicast barrier release + top-k digits, early final top-k round, combine folds 1/l into W, helper cores run PREST at B <= NC/4 | 90.0 | 108.3 | 340 | 629 |
  | p11 | attention gathers pipelined with NoC transaction ids, multicast over 1-2 rectangles, zero fills behind the input reads | 81.6 | 104.7 | 440 | 666 |
  | p12 | two helpers per user at B <= NC/8 (q/k part, v/gates part), q / q_idx reads of rows 0-3 only, digit multicast only for >= 16 contributors (fixes the p11 B=32 regression) | 80.7 | 96.2 | 353 | 655 |
  | p13 | out-of-line NoC semaphore increments (-1.2 KB DM text; timing via --phases build) | 81.3 | 96.6 | 354 | 657 |
  | p15 | helper cores follow the active slot span Bh = 1 + last active slot (with B = 32 slots, as in the tests and in serving, the helpers of p10 / p12 were never used); CB_KC prefetch never straddles the ring end (looped-run hang) | 69.6 | 94.4 | 359 | 656 |
  | floor | | 4.6 | 8.2 | 148 | 262 |

  Expected gains were stated in the working log before each run, not here; measured gains: touched bins -8 / -7;
  the p10 batch -27 / -34; p11 -8 / -4 (and +100 at B=32 from every owner multicasting); p12 -1 / -9 (B=1 4K
  phases were then dominated by the serial chain below, not by the parts p12 shortened).
- B=1 4K phase budget (p15, --phases build, µs from launch, latest core): plan/load + zero fills 4.1, indexer
  inputs 8.8, q_idx packed 14.6, prologue done 16.1, barrier 1 17.0, score issued 19.0, top-k rounds (h1 25.8, h2
  29.1, tie 32.0, selection 35.2), barrier 2 36.4, gathers 45.5, partials sent 56.1, combine done 69.6 (13 µs:
  partials in -> output packed 10 µs). 32K: same up to barrier 1, then top-k done 58.8 (score ~20 µs on 62 cores),
  combine done 94.4. At B=1 it is a chain of ~8 dependent phases, each a few µs of DRAM / NoC latency
  plus a sync; 25 µs needs fewer phases, not faster ones.
- Kernel config buffer: program = RT args + semaphores + CBs + the 5 kernel texts must fit 70688 B (the device's
  kernel config size, set globally by worker_l1_size at mesh open). The stage is at ~68 KB of text (builder
  programs define QSA_ONE_STEP: the timing loop compiles out; BRISC 8.9 KB, NCRISC 13.4 KB, TRISC 9.8 / 22.5 / 13.1
  KB): DM helpers are
  out of line (noinline: rd/wr, CB calls, plan lookups), NoC coordinates packed 3 per RT word; `noinline` on TRISC
  code costs (+12 KB on rmsnorm/rope), `optimize("Os")` breaks TRISC (ttinsn immediates). The debug timestamp
  build (QSA_DEBUG_TS, test --phases; TRISC marks only with env QSA_TRISC_TS=1; per-core dump with env
  QSA_PERCORE=c,c,..) fits again since p13; the plain --time build has no marks. Inside the layer program the
  readers' RT args (~2.4 KB, program-wide max) make it tight: any new feature needs text found first.
- Builder: CB groups are builder aliases (one L1 region per group): 988 KB static CBs per QSA core; x / out XL1 tiles
  of TR < 16 rows work (test --builder --builder-l1 --builder-tiny).
- Open: B=1 target 25 µs (stretch 15) not reached (69.6 / 94.4); B=32 32K at 0.40 of floor (target 0.6: score
  ~220 µs, top-k ~140 µs dominated by round 2's per-key loops, attention ~240 µs). Not done: 8-row Q tiles, hi/lo
  bf16 split of q_idx, per-core histogram reduction at B=32, score/top-k overlap, one-user-on-all-cores at B=1,
  TRISC init hoisting. |gain-1| up to 1.9e-3 (B=8 33K) after the W' = W * 1/l fold (double TF32 rounding), still
  within the checks.
- Next levers (estimates, not built): B=1 merge barrier 2 into the top-k final broadcast (owners already know the
  selection: send it with the final digit) -5 µs; score directly from the prefetched keys while PIX runs (needs
  q_idx first, so overlap only of the key reads) -3 µs; gathers straight into the partial cores' CBs from DRAM
  without the KVRM staging -5 µs; combine on the partial cores via a reduction tree -6 µs. Together ~20 µs: still
  ~50 µs at B=1 4K; the 25 µs target needs a different decomposition (one user's groups across all cores with
  no per-user owner chain: one score+select pass, one attention pass, one combine).
- Hours: estimate 2.5 h; actual ~2.1 h (14:42Z - 16:45Z) for p1-p15, the text-budget and test fixes, and the
  builder CB aliasing hookup.

## Decode head (tt/mk/head_stage.py, kernels/stages/head.hpp; owner: head/PLE agent)
- ONE program per chip: final mixer (`add_gr_read(GrWeights(inject=None))`, GR v2) -> x [B, 2048] -> LM head
  (`SplitOutMatvec`, chip c = vocab rows [62080 c, 62080 (c + 1)), 1940 column tiles, no padding, bf8 HiFi2, fp32
  out) whose output tiles go straight to the L1 of the top-k cores (contiguous tile ranges) -> `hd_topk` -> `hd_merge`
  -> candidate x [TR, 512] on the producer -> XFeed -> `FarMatvec` placement + `FabricAllReduceStage` (candidate
  all-gather) -> `hd_sample` (token, state row) -> `hd_embed` (next input into r).
- Top-k cores = the "hd" cores + the GR glue cores (`topk_on_glue=True`: they are idle once the mixer's x is out;
  roles cannot overlap, so the top-k calls are added to the "gr" role too). STREAMING: the LM head's output mover is
  `hd_mv_io` (head_mv.hpp, a fork of mv_io for `HeadMatvec`): tile n goes to top-k core n % NT at slot n / NT, then
  (after a write barrier) a ready flag 0x00010001 to the core's flag word slot n / NT (one halfword per RISC).
  hd_topk (BRISC + NCRISC, users split by parity) polls its flags (a 64-bit pending mask, <= 64 slots) and scans each
  tile as it lands, while the LM head is still streaming: per user a 32-entry heap (key = order-preserving u32 of the
  fp32 bits, ties -> lower vocab id; local id u16) in local memory, rows of 16 loaded back to back + one row-max
  compare against the heap root (the worst kept) rejects most rows; at the end an in-place heapsort and one write of
  the user's sorted list to its merge core's inbox (slot (u / M) NT + rank; one barrier, then the semaphores).
  hd_merge (BRISC of the merge cores: hd cores + glue cores, M = min(B, #, 16), user u on merge core u % M): a
  tournament heap over the NT sorted lists -> top-32 -> 6 bf16 integers 0..255 per candidate (key bytes 0-3, local id
  bytes 0-1) into row u of the candidate buffer.
- Candidate exchange: chip c's candidates go to columns 512 c .. of its partial (placement W_c[j, 512 c + j] = 1,
  bf8, HiFi4); the fabric all-reduce sums one value and three zeros: exact and bitwise identical on every chip, so
  every chip samples the same token with no further exchange. Reuses the far stage unchanged.
- Sampler (`hd_sample`, NCRISC of the merge cores; per user, reads its state row first, then decodes only the kk + 3
  candidates it needs from the 4 chips' sorted lists (4-way merge); reads only the user's own state row: batch-invariant,
  deterministic): k = min(top_k, 32) (0 -> 32; `max_device_top_k` = 32); temperature <= 0 -> greedy (argmax, ties
  -> lower id); else Q31 fixed-point weights 2^((l_i - l_0) / T log2 e) (257-entry compile-time table + linear
  interpolation), top-p keeps the prefix whose preceding mass < top_p (vLLM / HF rule), draw = 24-bit fmix32 hash of
  (64-bit seed, position): counter-based, no RNG state, seeds above 2^24 fine; unseeded requests need a per-request
  seed from the host (the plugin's own seed), never a fixed one.
- Decode state contract (DRAM [32, 16] u32, row u = user u, replicated, `DecodeState`): 0 TOK (the next step's input
  token), 1 POS (its position), 2-3 CTX0 / CTX1 (the 2 tokens before TOK, EOS-initialised: the PLE n-gram context),
  4-5 seed lo / hi, 6 temperature (fp32 bits), 7 top_k, 8 top_p (fp32 bits), 9 last sampled token, 10 tokens kept
  after top-p, 11 the draw. The head writes (ctx <- (CTX1, TOK), TOK <- token, POS + 1, 9-11); attention reads POS,
  PLE reads TOK / CTX; the host reads word 9 (or 0) per step and writes rows only at admission.
- Next-step input (`hd_embed`, BRISC + NCRISC of the NG r cores, users by parity): the sampler writes the token to
  every r core's slot (16 B) + 1 on its HD_EMB semaphore; each r core reads ITS 32 T columns of the embedding row
  (embed_tokens bf16 row-major DRAM, 1 GB/chip replicated, page = row) and writes them as fp32 into its part of r
  (4 branches, GrStream flat layout). The stream object must be the one layer 0's program reads.
- L1: logits landing [TR, wmax x 32] fp32 on the top-k cores (lockstep: ~84 KB at TR 16 with 47 top-k cores), inbox
  [ceil(B / M) x NT x 2 x 64] u32 on the hd cores, candidate x [TR, 512] bf16 on the producer, packed exchange
  result (64 x V), token slots 512 B and the 16 KB scratch CB.
- B: 1..32 (B > 16: the GR read's two halves; hd_embed writes r in the half layout, user u at half u / 16).
- Test: tests/test_mk_head.py (goldens decode_P200_T8: final.pt + layer_39 stream_out, user u = step u % 8):
  logits vs golden (pcc, max err, top-1, top-32 overlap), candidates == own top-32 and equal on all chips, T = 0
  token == argmax == golden argmax, state row, r == embedding; T = 1 repeat determinism; batch invariance over B;
  stat check (--stat N: N launches x B users) for (T 1, top_k 20, top_p 0.95) and (T 2, top_k 20, top_p 1)
  vs the float64 rule (chi-square, Wilson-Hilferty p, total variation); per-stage ends; top-k profile words.
- Results (QB2, bf8 LM head, bf16 mixer): logits pcc 0.999964-0.999975 vs fp32 golden (max |err| <= 0.086), top-1 =
  golden on all 8 steps, top-32 overlap 32/32 (31/32 at one step); candidates exact; tokens = argmax = golden
  [2, 641, 18, 1904, 1120, 318, 248044, 262]; determinism and batch invariance (B 1 / 8 / 16) hold; B = 16 x 100
  launches: (T 1, k 20, p 0.95) 1600 samples over the 3 kept tokens, chi2 1.3 (df 2) p 0.52, TV 0.014; (T 2, k 20,
  p 1) 20 tokens, chi2 20.8 (df 19) p 0.35, TV 0.036.
- Speed (µs, stage ends from the chip's first kernel start, max over chips; B = 32 blocked). Before (commit
  20c2b995302: scan after the LM head, quickselect, 2 NT-list merge) and now (9df06bfc747: streaming scan, heaps,
  tournament merge on the glue cores, K-way sampler):

  | stage end | B=1 before | B=1 | B=8 before | B=8 | B=16 before | B=16 |
  |---|---|---|---|---|---|---|
  | gr_x_mix (mixer x out) | 33.5 | 34.4 | 42.7 | 41.2 | 49.2 | 46.9 |
  | lm_head | 296.3 | 295.2 | 305.1 | 303.0 | 312.3 | 308.7 |
  | hd_topk (scan + send + merge) | 343.2 | 308.5 | 507.6 | 328.7 | 713.6 | 349.6 |
  | hd_ar (exchange, incl. inter-chip launch skew) | 365.1 | 327.7 | 522.3 | 349.4 | 738.4 | 402.7 |
  | hd_sample | 386.5 | 328.6 | 549.3 | 350.5 | 792.8 | 404.9 |
  | hd_embed (program end) | 387.6 | 329.7 | 554.5 | 355.6 | 810.6 | 411.2 |

  Floors: LM head 135.1 MB bf8 at 512 GB/s = 264 µs (measured ~262: at floor); mixer GR read 8.4 MB bf16 = 16.4 µs;
  exchange (one [B, 2048] all-reduce + a 1 MB matvec) ~5 µs. So the head floor is ~285 µs at every B <= 16; target
  1.1 x = 313 µs. Now 330 / 356 / 411 = 1.16 / 1.25 / 1.44 x.
- Per idea, expected vs measured (µs, program end B 1 / 8 / 16; before: 388 / 555 / 811):
  1. streaming scan (tiles scanned as they land, flags; 5b3c1a6c1b0): expected ~305 / 315 / 325 (scan hidden under
     the LM head: per RISC 1940 / 94 tiles x B / 2 rows x ~30 cycles spread over ~260 µs of streaming); measured
     360 / 391 / 489: the scan kept up (scan end 294 / 303 / 311) but the quickselect + list sends (B 16: ~3.5 µs per
     user per RISC, serial), the 2-list merge and the sampler's 128-candidate decode (21 µs) stayed.
  2. heaps (no buffer / quickselect), one barrier for all list sends, sampler decodes only kk + 3 candidates (4-way
     merge of the chips' sorted lists) (8ca0b7ecf09; follow-ups of 1, estimated together with it): measured 340 / 371 / 443 (sample 21
     -> 1 µs).
  3. in-place heapsort, tournament merge over the NT lists (cbd86e6b487): measured 330 / 356 / 420.
  4. merge on the hd + glue cores, M = min(B, 16) (one user per merge core at B <= 16; 9df06bfc747): measured 330 /
     356 / 411.
- What is left (B 16, after lm_head 308.7): scan tail + sends ~27 µs (heapsort + 64 stores per user, serial per RISC),
  merge ~10, exchange 4 + inter-chip launch skew (hd_ar measured 11 - 49 µs end-to-end for an intrinsic ~3 µs all-reduce:
  the chips' programs start up to ~45 µs apart in this standalone test; inside a decode stack the chips are already
  synchronised by the previous layer's all-reduces), sample + embed ~8.
  B = 32 with the 2-RISC scan (h14): scan busy 465-481 µs per RISC over a ~260 µs stream (2x short), scan end 580,
  sends 53, merge 18: hd_topk 651, program end 717.
- Round 3 (2026-12-04 evening), expected vs measured:
  5. The per-group-max idea, estimated before building: a per-core top-32 over only ~41 tiles per core keeps most
     rows (a row survives when its max beats the root: 1 - e^(-32/i) for the i-th row, ~0.54 even at the last), so a
     TRISC row max would skip few rows; the pushes (~150 per user per core, ~100 cycles each) and the row loads
     (~400 cycles per 32-element row on a DM RISC) are the cost. A global threshold (32nd largest row max of the
     chip) would cut both but needs a chip-wide exchange during the stream and a serial per-user final scan
     (~1000 rows of fp32 on one RISC, ~6-10 µs) or a 2-hop round trip: not built.
  6. Built instead: the scan on 5 RISCs of each top-k core (BRISC, NCRISC + the three TRISC threads, idle in this
     program after the mixer glue; users u -> RISC u % 5; TRISC heaps and sorted lists in L1 (`hd.tl`), BRISC sends
     the TRISC lists; flags cleared by BRISC once every scanning RISC is done; 643a2f023c1). Expected: scan busy
     x 2/5 at B >= 8 (B 32: ~200 µs, keeps up), sends x 2/5 (B 16 27 -> ~11, B 32 53 -> ~24). Measured (h15,
     program end B 1 / 8 / 16 / 32): 328.6 / 353.8 / 382.5 / 481.0 (from 329.7 / 355.6 / 411.2 / 717); hd_topk
     308.9 / 322.0 / 335.1 / 406.8; scan busy B 32 199-208 µs, scan end 356 (= LM head end + 1); sends 3 / 10 / 15
     / 29 µs; merge 9.4 / 9.6 / 9.5 / 19.8.
  7. Merge users split over the merge core's BRISC and NCRISC (B 32: 2 users per merge core, a033324e250) and the
     byte -> bf16 encode as a table (93727b1f96f): expected B 32 merge 20 -> ~10 µs, ~-1 µs at every B.
     Measured (h17): merge 8.4 / 8.6 / 8.6 / 8.6 µs (B 32 from 19.8); program end 326.7 / 353.0 / 382.7 / 470.1,
     hd_topk 309.0 / 321.1 / 335.6 / 396.0.
  8. A deeper LM-head weight ring (`ring_tiles`, 160 tiles; 879b9cf9751): expected up to -10 µs (prefetch while the
     mixer runs); measured no change (lm_head - gr_x_mix 261 µs either way): the readers' BRISC streams the mixer's
     weights first and the LM-head stream starts with its x, so there is nothing to prefetch into. Option kept, off.
- Where the time goes now (B 16, h17): mixer x 49.4 (GR read), LM head 259 µs after it (= the DRAM floor), scan end
  +2, sends 15, merge 8.6, candidate exchange 4 + launch skew (hd_ar 35 µs end-to-end standalone), sample + embed 8.
  At B 1 the head is 327 µs = 1.15 x the 285 floor (B 8 / 16 / 32: 353 / 383 / 470); without the standalone launch
  skew (hd_ar ~11 µs for an intrinsic ~3) ~318. The parts
  above the floor: the mixer (35 µs vs 16 floor; GR owner), the merge (~8.5 µs, one user's 32-pop tournament over
  47 lists + encode on one DM RISC), the sends (heapsort + 64 stores per user, 3.3 µs each). B = 32 adds the GR
  read's halves (mixer x 94 vs 49 at B 16; GR owner) and a longer all-reduce result (2 KB tiles).
- Inactive rows (decode state POS = 0xFFFFFFFF, generator contract): hd_sample leaves the row's state exactly as is
  (no TOK / CTX shift, no POS + 1) and writes the embedding of its own pending TOK into r (finite, unused); the PLE
  glue keeps its ring rows (451f3390bde).
- QMK_HEAD_LOGITS_DRAM=1 (off by default; 339922015b5, validated h24 at B 1 / 8 / 32 both ways): each top-k core's
  BRISC copies its logit tiles to a DRAM [TR, VCHIP] fp32 tensor per chip after its semaphores, and read_logits reads
  that (one to_torch per chip) instead of the hd cores' L1 (at TR 32 lbuf is an L1-arena slice). For host-sampling
  accuracy runs at B 32 (tests/test_generator_accuracy.py). The DRAM copy equals the L1 logits bitwise. Cost (head
  end): B 1 +1.8 µs, B 8 +3.9, B 32 +36 (466 -> 503: ~165 KB per core at B 32 delays the same BRISC's hd_merge;
  merge_inbox_full 382 -> 419). Acceptable for accuracy runs; served decode samples on device and leaves it off.
  Estimated 3 h, actual ~0.7 h.
- Estimated 2.5 agent-hours for the head (of the 5 for head + PLE); actual ~0.8 (incl. the sampler, the stat test and three rounds of top-k speed work). Streaming top-k round: estimated ~2 h, actual ~2 h. Round 3 (5 RISCs, B = 32, merge split): estimated ~2 h, actual ~1.5 h.

## PLE stage (layer 1 only; tt/mk/ple_stage.py, kernels/stages/ple.hpp, tools/ple_table_convert.py; owner: head/PLE agent)
- Table: 16 heads x ~1e7 rows (primes 10000019 .. 10000339, total 160003086) x 128, sharded BY HEAD: chip c holds
  heads 4c .. 4c + 3 as 4 row-major bf16 DRAM tensors [10000339, 128] (page = row; 10.24 GB per chip), uploaded from
  the converter's cache (`PleTable(mesh)`, ~1 s per slot file when page-cached).
- DRAM budget (tests/probes/dram_free.py): 4,272,341,376 B allocatable per bank x 8 = 34.18 GB per chip (8 x 2.56 GB
  tensors allocate; a round trip past 2 GB per bank is correct). Planned use: weights ~10.8 GB (bf8 experts) + PLE
  bf16 10.24 + KV for 1M tokens ~10.9 + GDN states ~0.5 = ~32.4 GB: bf16 PLE fits with ~1.7 GB slack, so the bf8
  table (5.1 GB less) and its CPU precision study were not needed. If the KV pool needs the room: bf8 table first.
- Converter (tools/ple_table_convert.py, ref_env, no ttnn): checkpoint -> /home/ubuntu/bringup/ple_cache/slot{j}.bin
  (.npy uint16 [4 chips, 10000339, 128]: slot j of chip c = head 4c + j, zero padded) + meta.json; 72 s, 41.0 GB
  (10.24 GB per slot file). Disk: 1.4 TB free.
- Per step (one program; B users; "pl" cores = 4 lookup cores, NW = 32 glue workers):
  `ple_ids` (BRISC + NCRISC of the pl cores): state row (TOK, CTX0, CTX1) -> n-gram rows of this chip's 4 heads
  (reference rule: sh0 = TOK, sh1 = CTX1, sh2 = CTX1 == EOS ? EOS : CTX0; mixed = XOR_j sh_j mul_j, products < 2^63
  so no wrap; row = mixed % size_h; checked against the golden rows) -> 4 table rows (256 B DRAM pages) -> row u of
  the local x [TR, 512] on the producer -> all-gather over the 4 chips (FarMatvec placement + all-reduce, exact, as
  the head's exchange) -> `ple_unpack` (packed result -> x tiles, one NoC copy per (tile, face)) -> XFeed ->
  key_proj [2048 -> 8192] and value_proj [2048 -> 2048] (`SplitOutMatvec`, bf8, replicated on every chip, outputs
  straight into the glue workers' L1: worker w gets key column tiles [8w, 8w + 8) and the matching value tiles) ->
  `ple_glue` -> r += out (in place, GrStream flat layout).
  Why all-gather + replicated projections and not a K-split: see ple_stage.py (one all-reduce instead of five; the
  projection outputs are complete and identical on every chip, so the glue runs replicated and r stays replicated).
- `ple_glue` (default `glue="sfpu"`, kernels/stages/ple_sfpu.hpp): on the NG r cores themselves (role "gr", before
  the GR calls), exact fp32 on the SFPU in the GR flat layout (RB rows, chunk j = b T + t; HV = 2 halves of 16 rows
  when B > 16). The key projection's columns are permuted core-major (r core s gets key tiles b 64 + s T + t, value
  tiles s T + t, compact `OutL1.dests`); the BRISC turns the [TR, 32] landing tiles into flat chunks.
  TRISC: o1 cv0 = w0 h[t-9] + w1 h[t-6] + w2 h[t-3] (taps read from DRAM at the start: done before the projections
  land) -> partials per (branch, row) A = sum k^2, D = sum k r wkq, Q = sum r^2, V = sum v^2 (packed vectors, lane 0
  of each lane group) -> NCRISC all-gathers them to every r core (inbox slot s, fixed summation order: every core
  computes the same gate) -> gate g = D rsqrt(A/H + eps) rsqrt(Q/H + eps) / sqrt(H), signed sqrt, s = sigmoid(g),
  a = s rsqrt(s^2 V/H + eps) as S vectors -> o2 per page: gn = v (1 + wc) a, cv = cv0 + w3 gn, r += v s + silu(cv) in
  place (own CB index on stream.r), gn -> CB -> BRISC: DONE +1 (this core's r is final) and the ring write.
  Weights (wkq = (1 + wk)(1 + wq), 1 + wc, w0..w3) fp32, flat with min(RB, 4) replicated rows (<= 48 KB per core).
  The rotation row sums leave the same sum in a different order on each lane: partials take lane 0's (exact
  broadcast) for every vector, else batch rows of different k round differently (found by the users-equal check).
- Conv state contract (sfpu glue): DRAM fp32 [9 NG, HV NQ 1024] (`pl.ring`, replicated): row slot NG + s = r core s's
  flat page set of h at that slot; slot = a device step counter (`pl.step`, one word per r core, +1 mod 9 per run,
  batch-uniform): taps read slots c, c + 3, c + 6 (= h[t-9], h[t-6], h[t-3]), then h[t] goes to slot c.
  `set_ring(pl, [ring_rows(conv_state_u, pos_u)], pos)` rotates every user's ring onto counter 0 and resets the
  counter (pos is required: a call without it raises). A user admitted mid-run: rotate its rows onto `read_step(pl)`.
  (glue "dm": the old per-user slot = POS % 9 contract, int32 F24.)
- Integration: PLE runs inside layer 1's program before the attention GR read: `add_gr_read(..., wait=(pl.done_key,
  pl.done_target))` (done_target = 1: each r core's own DONE, after its r pages are packed).
- B: 1..32 (GR v2 halves for B > 16).
- Test: tests/test_mk_ple.py (golden decode_P200_T8 layer_01: 8 decode steps, ring from cache_after_prefill carried
  on device): rows exact and emb exact on all chips; out = r_after - r_in vs golden ple.out (pcc, gain), gate, value,
  key (vs emb @ key_proj^T); equal on all chips and users. --gr: + the attention GR read / write in the same program
  (x vs golden attn_gr.x, r vs stream_mid); --both: both per B in one mesh open; --sigf 0 1: silu sigmoid variants.
- Results (sfpu glue, 443de587141): B = 1 / 8 / 16 / 32 ALL PASS: out pcc >= 0.999963, |gain - 1| <= 5.5e-4, gate max
  |err| <= 9.1e-4, value pcc >= 0.999954, key pcc >= 0.99999 (bf8 projections); bitwise equal on all chips and users.
- Speed (µs, stage ends from the chip's first kernel start, max over chips; own program). DM glue (62ad9afca21) vs
  sfpu glue (443de587141); "r final" = the BRISC's DONE (sub-mark), the program end adds the ring's DRAM write:

  | | B=1 | B=8 | B=16 | B=32 |
  |---|---|---|---|---|
  | pl_val (projections end) | 58.8 | 67.4 | 78.6 | 106.2 |
  | DM glue end | 108.7 | 375.1 | 668.6 | (~1.2 ms projected) |
  | sfpu: cv0 done (before the projections) | 4.0 | 9.6 | 12.6 | 25.5 |
  | sfpu: partials done | 53.5 | 66.2 | 74.0 | 108.7 |
  | sfpu: partials all-gathered | 55.0 | 67.7 | 78.5 | 113.3 |
  | sfpu: r final (DONE) | 58.7 | 80.6 | 94.7 | 144.9 |
  | sfpu: glue end (ring written) | 66.3 | 89.6 | 108.9 | 160.0 |

  Glue after the projections (r final - pl_val): ~0 / 13.2 / 16.1 / 38.7 µs (target <= 15). The o2 pass is ~2.6 µs
  per [32, 32] page (B 8 / 16: 4 pages, B 32: 8): 6 tile copies, ~16 SFPU ops per plane, then silu with the fp32
  sigmoid per plane (~half), 2 packs. Expected for the whole sfpu glue: ~10 µs after the projections at any B
  (estimate 5-6 agent-hours); measured 0 / 13 / 16 / 39.
  Floor: projection weights 22.3 MB bf8 = 43.5 µs (+ 16 table rows of 256 B and one [B, 2048] all-reduce ~3 µs):
  ~47 µs. The projections end at 59 / 67 / 79 / 106 µs (B 1 / 8 / 16 / 32).
- L1 (b723ba35ab9): the glue's CBs are ONE pool CB (pages: 6 tap pages, key / value flat chunks, cv0, partials,
  inbox, 2 gn pages; `Pool<C>` offsets in ple_sfpu.hpp) in the alias group "glue_scratch", which the GR read's G CB
  joins (`b.state["gr_g_alias"]`, GR owner's hook ee5de949bef: G is written only after the norm all-gather, when the
  glue is done) + 16 B token CBs (T_H / T_K / T_V / T_PT / T_INB / T_GN) for the RISC hand-offs; the pages are
  addressed by index (pack_tile<true>, one reserve / push of the whole pool). Taps stream per page (2 slots), gn per
  page (2 slots). DONE is raised after the ring write barrier (the next GR read may follow at once). Fixes the
  PLE + GR B=16 clash (static CBs 148 KB -> pool + tokens). silu uses the fast sigmoid (sigf=1, default: out pcc
  unchanged, -1..2 µs).
- Results (pool version, e832d80cd48, s7: `--B 1 8 16 32 --both`): ALL PASS at B 1 / 8 / 16 / 32, standalone and
  with the attention GR read / write in the same program (x pcc vs golden attn_gr.x and stream_mid as before).
  Stage ends (µs, standalone | with GR): pl_val 60.8 / 67.4 / 86.9 / 109.9 | 64.6 / 70.9 / 80.7 / 100.7; ple_glue
  (ring written, DONE) 67.7 / 85.4 / 111.7 / 154.1 | 71.6 / 88.8 / 105.5 / 145.0; GR write after it 104.9 / 132.2
  / 154.8 / 235.8. Glue after the projections: 6.9 / 18.0 / 24.8 / 44.2 µs (B 16: gate at 91.8, o2 done 100.0,
  ring write + DONE 111.7; the ring write now sits before DONE: +7..11 µs vs s4's DONE-before-write).
  Left for <= 15 µs at B >= 8: the ring write after the last o2 page (start it per gn page, DONE after the last
  barrier), o2 ~2.4 µs per page (B 32: 8 pages), the gate's all-gather skew (~5 µs at B 16).
- Not done: K-split projections (bounded 2026-12-05, dropped by the coordinator: ~35-40 µs/step at B 1 = 0.6 % of
  the 5.87 ms step for ~5 h, marginal at B 32). Critical path now (s13, standalone, µs): B 1 ids 6.3 -> local rows 7.2
  -> placement 10.3 -> emb all-gather 20.3 -> key 50.5 -> value 58.3 -> glue DONE / ring 65.1 (B 8: 8.6 / 25.5 / 64.4
  / 82.7; B 32: 43.6 / 74.4 / 124.5 / 169.2). The replicated projections are 22.3 MB bf8 per chip (43.5 µs floor);
  the per-chip quarter is 5.6 MB (11 µs). Idea: each chip projects its own 4 heads' emb columns with its K-slice
  (no emb all-gather), 5 FarMatvec partials of N 2048 + 5 fabric all-reduces -> k, v (bf16) on every chip, same
  glue. Bound: B 1 ~22-30 µs (lookup 7, 5 serial ARs 7-15, glue 7) vs 65; B 8 ~60 vs 83; B 32 ~155 vs 169 and the
  AR results (5 x 128 KB per r core) do not fit L1 at TR 32. Estimate 5 h.
- Estimated 2.5 agent-hours for PLE; actual ~0.9 (incl. the DRAM probe, the converter run and the fixed-point glue rewrite).
  SFPU glue: estimated 5-6 agent-hours, actual ~3.5 (incl. the pool rewrite for the GR B=16 L1 clash).
- B=1 restructure (design before building; 2026-12-04, from 16:45Z). Measured critical path at p15 with all marks
  (--phases, QSA_TRISC_TS=1; µs, latest core; 4K | 32K): barrier 1 16.9 | 16.6; score TRISC done 19.8 | 23.2;
  round-1 histograms complete at the owner 25.8 | 39.5; round 2 29.1 | 48.9; tie reports 31.9 | 52.2; selection
  at the owner 35.2 | 56.5; barrier 2 36.3 | 57.7; KV gathered 45.4 | 66.8; partial on TRISC (tilize + S, max |
  exp, sum | P V) 49.6 / 52.8 / 54.3 | 71.0 / 74.2 / 75.6; partials at the owner 57.2 | 78.3; combine 1/l 63.1 |
  84.1, output 67.2 | 88.1, done 69.9 | 90.8. One user's work is already spread over all 62 score / 64 attention
  cores; what is serial is the owner as the reduction root (histograms, selection) and the TRISC op latency of
  the partial and the combine. The score itself is cheap (TRISC 0.9 µs at 4K); the histogram exchange is not
  (6 µs at 4K, 16 µs at 32K: every core's per-bin atomics converge on ONE owner core).
  Ideas, in order (expected, 4K | 32K):
  - D1 histogram reduction off the single owner endpoint (bins striped over reducer cores, block totals + the
    threshold block's bins to the owner; or a coarse-first exchange): round 1 -3 | -12, round 2 -1 | -6.
  - D2 attention reads without serial hops: the filler row's block-table entry and Q prefetched before barrier 2,
    the selection list pushed by the owner with the barrier-2 release instead of read after it: -3 | -3.
  - D3 TRISC partial: init hoisting / fewer reconfigs (exp, max and sum inits per tile): -2 | -2.
  - D4 combine: fewer, larger stacks at B=1 and the 1/l fold without the extra matmul: -4 | -4.
  - D5 q_idx multicast with the barrier-1 release (no per-core read hop): -1.5 | -1.5.
  Expected after D1-D5: ~55 | ~60 µs (from 69.9 | 90.8). 25 µs is not reachable with this structure: it would
  also need the partial and combine TRISC paths at ~1/3 of their current op latency. Estimate 5 h for D1-D5;
  B=32 must stay within noise (D1 also helps B=32 round 2, D2-D5 are B-independent or B=1-only).

## GDN layer critical path (owner: head/PLE agent; measurements only, changes go through the stage owners)
- B=1 timeline from the stage ends (qmk agent, paper; idsval, snapshot e96245816ca, ids-first on, median over steps,
  chip 0, µs from kernel start). Every stage waits on its predecessor's output, so the layer is one serial chain; the
  gap from one stage's end to the next stage's end is that stage's own time after its input (no measured idle
  between them beyond what is in each stage).

  | segment | L0 (GDN) | L3 (QSA) | part | floor |
  |---|---|---|---|---|
  | start -> gr_norm_attn | 7.7 | 10.2 | GR glue (incl. program start) | - |
  | attn_down / gr_mid / attn_up / gr_x | 7.4 / 2.2 / 6.0 / 2.8 | 7.3 / 2.2 / 6.0 / 2.8 | matvec / glue / matvec / glue | 4.2 (both reads) |
  | in_proj (qkv_proj) after x | 13.5 | 13.4 | matvec | 13.1 (13.6) |
  | gdn + o (QSA) | 11.9 | 50.5 | core | ~1 (state) / KV |
  | out_proj | 5.2 | 5.0 | matvec | 4.3 |
  | ar_attn | 2.7 | 2.8 | AR | - |
  | gr_norm_mlp / mlp_down / gr_mid / mlp_up / gr_x | 5.8 / 7.3 / 2.2 / 6.0 / 2.8 | 5.7 / 7.2 / 2.2 / 5.9 / 2.8 | glue + matvecs | 4.2 |
  | router / select / top-k (ids) | 3.6 / 2.7 / 1.0 | 3.5 / 2.8 / 1.4 | MoE route | 0.5 |
  | experts after top-k | 22.9 | 22.3 | experts | 14.7 (incl. shared) |
  | moe_ar | 7.4 | 7.5 | AR | - |
  | layer | 121.1 | 161.5 | | ~42 (GDN) |

  By part (L0): matvecs after x 49.0 (attn_down/up, in_proj, out_proj, mlp_down/up, router), GR glue 23.5, experts
  22.9, GDN core 11.9, all-reduces 10.1, select / top-k 3.7.
  - Where DRAM idles: the readers' weights (GR 4.3 + in_proj / out_proj 8.9 + router 0.3 = 13.5 MB, 26 µs) stream
    from kernel start into the rings (24 x 400 KB = 9.6 MB in flight), so they are mostly in L1 before each x lands:
    the matvecs after x are bound by the readers' unpack (~64 cycles per bf8 tile, ~100 per bf16 GR tile; LoFi =
    HiFi4), not by DRAM. Evidence: in_proj 13.5 µs = 259 tiles x 64 cycles on each of 24 readers; the rpb 4 trial
    (32 readers, same attn_down end 14.8) moved the in_proj end 39.1 -> 35.5 µs (-3.6 of ~13.5, close to 24/32) and
    the mlp_down end 71.7 -> 65.5. The
    experts' 7.5 MB (15 µs) cannot start before the ids (90.8). So DRAM is busy ~42 of 121 µs; the longest idle
    windows are 39.6-59.4 (GDN core, out_proj from the ring, ar_attn), 59.4-83.5 (the MLP GR read, its 2.1 MB long
    in L1), 83.5-90.8 (router / select) and 113.7-121.1 (moe_ar). DRAM is not what limits B=1; the serial chain of
    compute-bound matvecs and glue is.
  - Fix 1 (owner: builder / matvec, qmk agent; after the rpb4 fix): spread the matvec compute over more cores.
    Step a: rpb 4 (32 readers), trial -7.4 µs/layer (~0.3 ms/step), 2-3 h once the owner-state fault is fixed.
    Step b: helper cores. Readers forward the weight tiles from their rings into helper cores' L1 before x lands
    (the data is idle in L1 anyway), x is multicast to the helpers, and the stream-K reduction takes the extra
    partials. Bound: the 49 µs of matvecs after x at ~3x the cores with ~1 µs fixed cost per matvec (7 matvecs):
    ~23 µs, i.e. -15..-25 µs/layer at B=1 (-0.6..-1.0 ms/step; B=8 similar, the unpack cost per tile does not
    depend on B with tiny tiles). Est 12-16 h. Risks: L1 on the QSA cores (808 KB in use on up to 64 cores), the
    x multicast to more cores, more owner reductions per group.
  - Fix 1b design (qmk agent, 2026-12-05, paper; build only if rpb 4 lands by ~01:00Z 12-06, else REPORT not-done).
    All bounds in fix 1 / 1b are probe-build estimates (test_mk_layer stage marks, one program). The AR slice-idx
    fix was predicted 1.4 ms/step from the same marks and measured 0.17 ms/step traced, so whether 1b is built
    is decided only from a traced-stack measurement of rpb 4 (40 layers, B=1 / 8).
    Two forms, the cheaper first:
    (i) More readers: rpb 5 / 6 (40 / 48 readers inside the 80 reader-rectangle cores, 10 per bank). No new data
    path: the stream-K split, rings and owners are as at rpb 4 (so it waits on the rpb 4 owner fix), the ring per
    reader shrinks so the total stays ~9.6 MB (400 -> 240 / 200 KB). Cost: DRAM rate past the ~24-33-reader optimum,
    which does not bind at B=1 (DRAM ~42 of 121 µs) but does at B=32 (keep rpb 3 / 4 there: a per-B rpb). Bound at
    B=1: rpb 3 -> 4 measured -7.4 µs/layer for +33% readers (~60% of linear); 24 -> 48 readers at the same
    efficiency: -12..-18 µs/layer in total (rpb 4 included). Est 3-5 h after rpb 4 (lanes / role placement, the
    owner audit (tools/mv_owner_audit.py) at the new R, gates).
    (ii) Forwarding helpers: the readers stay at 24-32 and forward each helper's tiles from their ring into a CB on
    an idle core before x lands; x is multicast to the helpers; the helpers join the stream-K ranges. New mover code
    on the reader NCRISC and a helper role; est 12-16 h; bound as (i) plus whatever (i) loses to DRAM contention.
    L1 budget for the cores either form takes (1.46 MB per core; L1 tensors are lockstep over all cores, CBs per
    core):
    - Readers are not QSA cores: QSA takes the free cores less 8 router cores, then rectangle idle cores up to
      max(B, 23). At rpb 6 the rectangle idle pool is 80 - 48 = 32 cores: enough for B <= 23 and exactly B = 32, so
      rpb 6 at B=32 would leave QSA no slack (another reason for rpb 3 / 4 at B=32). GDN guests use the same idle
      pool, but in a different phase.
    - A form-(ii) helper on a QSA core: QSA CBs 808 KB + helper staging CB (its share of the largest matvec:
      in_proj / qkv 6.7-7.0 MB over 24 readers + H helpers, e.g. H = 48: ~95 KB) + the lockstep tensors (x_land:
      ~32 KB at B=1 tiny, up to 512 KB at B=32 for K = 8192) -> ~0.95 MB at B=1 (fits), ~1.45 MB at B=32 (does not
      fit with any other stage CB): helpers on QSA cores only at B <= 8.
    - A reader at rpb 6 that also hosts a GDN guest: ring 200 KB + matvec CBs + GDN guest CBs; to be checked with the
      builder's L1-overlap check before the first device run.
    Est vs actual for this design note: est 1 h, actual ~0.6 h.
  - Fix 2 (owners: the GR glue split, all-reduce agent glue side / head agent reader side; listed, not taken
    here): take the glue hops off the chain. gr_mid and gr_x (2.2 + 2.8 per read, 10 µs/layer) are hops between
    two matvecs; the W_down owners can apply mid and multicast straight to the W_up readers, and the W_up owners
    can write x straight to the next matvec's readers. The norms (7.7 at program start, 5.8 after ar_attn) can
    take the partial sum of squares on the AR delivery cores. Bound -6..-10 µs/layer at B=1 (-0.25..-0.4 ms/step);
    est 6-10 h.
  - Not chosen: speculative expert prefetch (only the shared expert is known early: 0.84 MB, <= -1.6 µs); the
    experts tail (22.9 vs 14.7; worked through above, B=1 is one block's serial chain); 2-layer programs to
    prefetch across the program gap (DRAM is not the bound at B=1). integration's gaps_b1 (after swe100) measures
    the gaps between programs and per part; this note covers only inside one layer program.
  Hours: est 1 h, actual ~0.7 h (paper).
- B=1 layer 2 (rpb 3, ring_kb 400): layer 122.4-122.8 µs = matvec after x 48.3 + GR glue 23 + experts after top-k
  22.6 + ARs 10.6 (moe_ar 7.6, ar_attn 3.0) + GDN core 11.7 + router/sel/top-k 5.2. Ruled out: bigger rings (flat),
  reader load balance (tight, <= 1.8 µs spread), matvec fidelity (LoFi = HiFi4: compute is the bf8 unpack and
  per-call overhead, not the FPU).
- Open (owner: builder, after the B=32 AR slicing lands; est 1.5 h): rpb 4 (32 readers). Indicative trial
  (tests/time_ring_sweep.py --rpb 4 --lanes auto, snapshot 2c29d1bf13c): B=1 attn_down 14.8 -> 14.8, in_proj
  39.1 -> 35.5, mlp_down 71.7 -> 65.5, layer 122.8 -> 115.4 (-7.4 µs/layer, ~0.3 ms/step), AR lanes moved to
  (6,8),(6,9) (DEFAULT_LANES (10,8),(10,9) fall inside the reader rects). Output NaN at B 1 and 8, gdn read_state
  asserts ('duplicated q/k record', 1, 1, 1), so the timing is not validated.
  PARKED (2026-12-05, est 2.5-3 h, actual ~2.5 h, cause not found). Evidence (QMK_LAYER_DBG, tiny, B 1):
  the first projection after the attention GR read is garbage (~1e37-1e38) in BOTH layer kinds (L2 in_proj, L3
  qkv_proj); everything downstream NaN. The bad output comes from 9 of 32 readers, the SAME set in both layers:
  ranks 0, 3, 7, 10, 14, 17, 21, 24, 28 = cores (0,9) (3,9) (3,0) (2,7) (2,3) (8,9) (8,1) (7,6) (7,4) (every
  3.5 ranks: the pattern of empty stream-K ranges of a 23-unit matvec over 32 readers, or another per-rank
  property); every tile those readers own is bad, including complete tiles (no partial reduction), so their x or
  weights are wrong when they compute. Ruled out: the auto-lane hack (explicit QMK_LANES 6,8;6,9 identical), the
  GDN holders (QMK_GDN_HOLDERS 0 / 3 / 8 bit-identical garbage), the rect-idle cores (QSA on free cores only,
  QMK_QSA_MIN_CORES=1: still bad), the weight ring size (ring_kb 800: same reader set), the builder's tensor
  overlap check (silent). Each piece passes alone at rpb 4: the matvec 2048x3088 / 3200 bf8 fp32 out to DRAM and
  to L1 (scratchpad mv_rpb4*.py), test_mk_gr (B 1 / 8 PASS, GR read 21.5 vs 24.4 us at rpb 3) with the x landing
  identical on all 80 rect cores. Control: rpb 3, same lanes, PASS. Next: which earlier stage leaves those readers'
  x_land CB pointer / contents (or ring) different (a per-reader mark of the in_proj X_WAIT and a dump of x_land
  per reader right before in_proj, e.g. a program cut after gr_x_attn); test_mk_layer prints the bad column tiles
  and their readers (25c4a5f4147).
  Lead (integration, 2026-12-05, paper; device check rpb4own pending): the 9 bad ranks are exactly the stream-K
  OWNERS of the attention GR's W_down|W_inj matvec (8192 x 260: nt 9, only nc 1 fits, 9 groups of kt 256 over 32
  readers: owner of group g = floor(32 g / 9) = 0, 3, 7, 10, 14, 17, 21, 24, 28). At rpb 3 its owners are 0, 2, 5,
  ... 21 and pass: there W_up (256 x 8192) is split on every reader (16 owners, the rest contributors), at rpb 4 it is
  complete-only (16 units of kt 8 per reader). So the failing sequence is owner add (copy of fp32_dest CB_OWN /
  CB_INBOX PTR-row tiles + SFPU add) -> >= 1 complete-only matvec (attn_up, bf16) -> a matvec of another format
  (in_proj / qkv_proj, bf8): state the owner path leaves is not restored by the next stage's reconfig_full_operand +
  mm_init (the same calls attn_up already makes). Discriminator: QMK_GR_XL=1 moves the attn_down owners to 28 of 32
  readers (all but 7, 15, 23, 31). Fix (builder, matvec.hpp): a full unpacker / math re-init after the owner path,
  with a rpb 3 unit repro (owner -> complete-only bf16 -> bf8; mv_chain).
  mv_chain (scratchpad, 2026-12-05 14:10Z log mv_chain; A 8192x260 bf16, B 256x8192 bf16, C 2048x3088 bf8, all fp32
  out, x from DRAM, one program): rpb 4: C after A, B max rel 9.6e37 (bad on readers 0, 1, 3, 4, 7, 8, ...), B 9.0e34
  (complete-only, every tile), C alone 2.8e-4 PASS; rpb 3: C after A, B 3.6e-4 PASS. Reproduces the layer symptom
  outside the layer (owner path -> complete-only matvec -> garbage). Caveat: A itself reads rel 0.21 (rpb 4) / 3.4
  (rpb 3) in this harness and B 1.4 at rpb 3, which the layer goldens rule out at rpb 3, so the chain harness (three
  XFeeds from one producer) has its own defect to fix before it can serve as the regression test.
  mv_reinit (2026-12-05 19:41Z, snapshot 937d9c9b8d1, log mv_reinit): the owner-state lead is REFUTED.
  test_matvec_owner_chain (one shared x: 2048x288 with the attn_down owner set, 2048x1024 complete-only bf16,
  2048x3088 bf8) passes at rpb 3 and at rpb 4 with QMK_MV_REINIT 0 / 1 / 2 / 4 / 7 (max rel 3e-4). In the layer at
  rpb 4, REINIT 7 (unpack + math + pack hw re-configure on the owners after the reduction, 7442584ebd8) changes
  nothing: L2 B1 in_proj the same 28 bad tiles / readers, L3 B1 qkv_proj garbage, B8 all NaN and the gdn
  'duplicated q/k record' assert. So the owner path leaves no state in those configs; the old mv_chain failure was
  its harness (separate DRAM XFeeds racing on the shared x landing). Ingredients only the layer has: a separate x
  epoch per matvec through the glue, W_down at K 8192 (kt 256), W_up nc 4, the glue / lane / QSA L1 layout at
  rpb 4. Next: test_matvec_relay_chain (bdc48c760a8; each x its own epoch through the producer, the B=1 GR shapes)
  and integration's rpb4own (QMK_GR_XL 0 vs 1: does the bad set follow the owners at all).
  Hours on 1a: est 2-3 h, actual ~2.5 h so far.
  ROOT CAUSE (2026-12-06, mv_relay 23:51Z + mv_relay2 02:26Z, test_matvec_relay_chain): CB_OUT ("mv_out", one
  8-page CB per out dtype shared by every matvec) receives NC tiles per segment that starts a group (complete or
  owner). An NC-tile block never wraps inside a CB, so a reader that enters an NC 2 / 4 matvec at an offset that is
  not a multiple of NC packs the block past the CB's end into the next L1 region. In the layer: the attn_down owners
  leave an odd offset, attn_up (NC 4 at rpb 4; split NC 1 at rpb 3) overwrites the next region = the next matvec's
  prefetched ring chunk -> the first in_proj / qkv segment on exactly those readers is garbage. Bisect at rpb 4
  (relay chains): owners -> NC 4 -> bf8 BAD (gr, nogr), B NC 1 clean, A without owners clean, owners -> bf8 clean,
  owners -> NC 2 -> NC 4 BAD inside the NC 4 matvec (its block's tiles 2-3 on one reader); everything clean at rpb 3.
  The hw re-init (REINIT) could not help (memory, not state). Fix (fa830f81800, opt-in QMK_MV_OUT_ALIGN=1 until its
  gates pass, 6e012cc0fcb): after each matvec the TRISC pushes and the NCRISC (mv_io, far_mv_io) pops pad =
  (-pushed) mod 4 pages, computed locally from u0, u1, KT, NC. Latent at rpb 3 as well (any unaligned offset at an
  NC 2 / 4 matvec); integration audits the defaults with the offset rule. Gates: mv_align (relay / owner chains,
  test_mk_matvec, layers L2 / L3 B 1 / 8 at rpb 4 and 3), then ties B 1 / 8 / 32, then the flip and a traced rpb 4
  stack measurement (decides 1b). Hours on 1a: est 2-3 h, actual ~4 h.
  STATUS (12-06 05:30Z, coordinator decision): OUT_ALIGN stays opt-in (QMK_MV_OUT_ALIGN=0 default). The CB_OUT audit
  with the release shapes finds every matvec at nc 1 at rpb 3, B 1 / 8 / 16 / 32. So the default has no overrun, and
  ALIGN would only add dummy pages there. Its tie gate (tie_align: rpb 3 ties B 1 / 8 / 32 with ALIGN=1) was cancelled
  to give the board to the hang investigation. The flip is pending its ties at rpb 3 and rpb 4. rpb 4 is NOT done: it
  needs ALIGN=1, the ties at rpb 4 (~50 min of board with rpb 3) and the traced 40-layer measurement that decides it
  and 1b. mv_align (chains / test_mk_matvec / layers L2-L3 B 1 / 8 at rpb 3 and 4, ALIGN=1) and mv_default
  (test_mk_matvec, ALIGN unset) results: see below when they land.
  mv_align (05:24Z, snapshot fa0b775a502, QMK_MV_OUT_ALIGN=1): ALL PASS. Relay chains at rpb 4 (gr, nogr,
  gr_c2048nc4, gr2048) and rpb 3 (gr), and the owner chains at rpb 3 / 4: 0 bad tiles, max rel <= 0.0025. Before the
  fix, gr / nogr / gr_c2048nc4 were bad at rpb 4. Layers at ring_kb 400, P200, 4 steps, all PASS (pcc >= 0.999991):
  | layer | rpb 4 (lanes 6,8;6,9) | rpb 3 |
  |---|---|---|
  | L2 GDN B=1 | 113.4 us | 120.5 us |
  | L2 GDN B=8 | 183.4 us | 199.1 us |
  | L3 QSA B=1 | 152.0 us | 161.0 us |
  | L3 QSA B=8 | 217.1 us | 238.0 us |
  Before the fix, L2 had 28 bad in_proj tiles and L3 B=8 was NaN at rpb 4. rpb 4 is -7..-21 us per layer program
  [in-program marks, not traced; the traced stack measurement decides]. The test_mk_matvec summary line in this job
  was lost to the tail filter: device teardown logs print after pytest's summary. It is rerun with a grep in
  mv_default for both ALIGN unset and 1.
- GR feed landing vs QSA L1 (decode hang review, 12-06): x_land (X_LAND, e.g. 0x16B800, 32 KB at B=8) is a live
  ttnn L1 tensor sharded on exactly b.rect_cores. That is the same reader rectangles the GR feeds multicast / unicast
  into, QSA idle cores included, held for the whole program. QSA's buffers are allocator tensors (lockstep over all
  cores, so disjoint), and tt-metal validate_circular_buffer_region fails a launch whose static CBs reach the lowest
  occupied L1 address. So no QSA CB or tensor can overlap it; only an unchecked raw-address write could, and QSA's
  runtime args take every address from buffer_address(). No L1 map run (coordinator: the structural argument suffices).
- QMK_GR_MCAST_UNICAST (68eba3120f7, opt-in, default off) is a decode-hang discriminator. Every GR feed rectangle
  multicast (x / n / h feed data and the x-epoch semaphore sets, S0 / S4 / S7 / S14 / S18 / S21) becomes one unicast per
  core, with the same landing address, semaphore and barrier. Bitwise equal to the multicast path (uni_smoke: L2 / L3,
  B 1 / 8, row 0 and intermediates, 4 steps).
  - Cost, in-program layer program: L2 B=1 120.7 -> 136.3 us (+13 %), B=8 198.2 -> 226.2 (+14 %); L3 B=1 161.1 -> 176.6
    (+10 %), B=8 238.4 -> 265.7 (+11 %). Far over a 1 % release bar, so it is not a release fix (no flip; traced cost
    and ties not run).
  - Cheaper release-fix candidates, if the loop with the flag on runs clean. Costs and hours are estimates, not
    measured. Each needs its own ~600K-step hang loop to validate.
    (a) Unicast only on S7's x feed (the stuck multicast in the dump), the other feeds left as multicasts: ~1 h code +
        smoke. Cost: roughly the x feed's share of the +10-14 %, so a few %.
    (b) More, smaller rectangles (per column or half column, fewer destinations per multicast): ~2 h. Cost <~1 %
        (a few more multicast issues per feed). Helps only if the fault depends on destination count or rectangle shape.
    (c) Barrier before each unlinked multicast (wait for the previous multicast's acks before issuing the next, as
        tt-metal's dispatcher does): ~1 h. Cost <~1-2 % (the 2 rectangles per RISC and the rounds of a feed
        serialize).
  Audit of the default configs (tools/mv_owner_audit.py, paper): rpb 3 at B 1 / 8 / 16 / 32, GDN and QSA layers and
  the head (mix GR + lm_head): NO reader has owner -> complete-only -> format change. Where it would bite: any rpb
  (or matvec shape) that makes the GR W_up complete-only on a reader that owned in W_down: rpb 4 at every B (GDN /
  QSA: every attn and mlp read; head at B 1); also any new matvec inserted after an owner-producing one. Also
  modelled, clean at rpb 3 for every B: the PLE program (pl_gather [512, 2048], pl_key [2048, 8192], pl_val [2048,
  2048], all bf8) and the head's hd_xchg; the branch-sharded GR (W_down [2048, 260] / W_up [256, 2048] per chip; not
  the stack default: decode.py builds GrStream(mesh, B, cores), sharded=False) is clean at rpb 3 and exposed at rpb 4
  like the replicated one. Prefill does not use matvec.hpp (ttnn.matmul).
  PARKED (integration, 2 h box 14:05-16:05Z; estimate 2 h, actual 2 h, with no device time inside the box): cause
  located on paper and reproduced outside the layer by the builder's mv_chain; not confirmed in the layer. The QMK_GR_XL
  discriminator (rpb4own) did not run in the box; it is queued behind gaps_b1 and runs after swe100 if it misses the
  pre-swe100 window. Next: the builder's bisect of the state the owner path leaves (which unpacker / math config
  reconfig_full_operand + mm_init does not rewrite), then the full re-init fix with an rpb 3 unit test. The mv_chain
  harness defect comes first, so it can serve as that test.
  CB_OUT audit (integration, 2026-12-06, tools/mv_owner_audit.py out_align_audit; the builder's cause, fa830f81800):
  one 8-page CB_OUT per output dtype shared by every matvec of a program, NC pages pushed per segment that starts a
  group, an NC-page block straddling the CB's end = overrun. Old code (QMK_MV_OUT_ALIGN=0): rpb 3 has NO overrun in
  any program (GDN / QSA / head / PLE, replicated and branch-sharded GR) at B 1 / 8 / 16 / 32 (every matvec nc 1 at
  R 24). rpb 4 B=1 GDN: attn_up (NC 4) overruns on exactly readers 0, 3, 7, 10, 14, 17, 21, 24, 28 = the observed bad
  set (the overrun hits the in_proj ring chunk, where the damage was seen); mlp_up (NC 4) overruns on every reader
  (what follows it was not checked on the device); head mix_up readers 0, 4, .., 28. Shapes as released (corrected by
  the builder: in_proj and lm_head out fp32, qkv_proj N 3200; the first version of this note had them wrong).
- All-reduce latency in the layer (tests/time_ring_sweep.py QMK_PERCHIP=1: per chip, aligned on each chip's ar_attn
  end; layers 0 and 2, PASS). "moe_ar 7.6 vs ar_attn 3.0 µs" is a measurement artifact: in test_mk_layer chip c+1
  launches ~160 µs after chip c (chips 1-3 end out_proj 161 / 318 / 475 µs before their ar_attn result), so ar_attn
  on chip 0 is only the tail with the other partials already landed. After ar_attn the chips are within 0.2 µs (experts
  ends). moe_ar is the synchronized latency: B=1 6.5 / 4.7 / 3.4 / 4.7 µs on chips 0-3 (L0: 6.1 / 4.5 / 3.6 / 5.0),
  B=8 13.1 µs on every chip, vs test_mk_far's synchronized chain 3.1 (B 1 mcast) / 6.7 (B 8 rs). Open, bound (b):
  -3.4 µs/layer at B=1 (gated by chip 0), -6.4 at B=8 (~0.14 / 0.26 ms/step over 40 layers; more if ar_attn pays
  the same in the stack). Next: sub-marks in far_mk (producer far_own wait, fabric round, reduce, result writes, the
  chip 0 vs chip 2 asymmetry), held until the B>=8 race is localised (owner: integration).
- Open (owner: builder): program-start ring-fill straggler at the first read. The layer program's first matvec
  (attn_down, W_down of the attention GR read) waits on the readers' cold weight stream: at B=8 one reader (a
  different core each step: (8,1), (0,0), (1,0)) ends its weight reads late (CP rd_br_end 28.5 us; 39.0 when x arrives
  5 us earlier with QMK_GR_NOFF=2, as the other readers race ahead), and its output gates attn_down (reader spread
  11 us; 27 us with NOFF). The slow GR norm used to hide it. QMK_GR_NOFF=1 therefore skips the program's first read.
- GR norm off the critical path (QMK_GR_NOFF, gr_stage / gr.hpp / gr_sfpu.hpp, off by default; needs x_local W_down):
  the n feed is r (1 + w) before the r^2 reduction, gr_mid scales the 4 K-group partials by S (gr2_gsum_s). Gate PASS
  (L0/L2 B 2/8, goldens, router ties, identical rows; pcc equal to the flag-off run). B=2 (NOFF=2, x_local forced):
  x -> top-k -3.5 us/layer (mlp read -3.4, first read -0.4); B=8: mlp read -4.6, first read +8 (straggler above).
  QMK_GR_NOFF=1 (every read but the program's first; same-snapshot A/B, L0 / L2, steps 8, rows-steps 2, all PASS,
  router flips accepted near-ties only, pcc 0.9999757 -> 0.9999756 / 0.9999922 -> 0.9999921), layer program per layer:
  B 1 123.2 / 123.0 -> 119.7 / 119.5 (-3.5); B 2 -3.3; B 8 -4.3 / -5.5; B 16 -5.1 / -5.7 (x -> top-k B 16 -7.3 / -6.2).
  B 1 uses x_local at RB 1 (gr_gsum_rb1: the K-group chunks' lane groups folded by two 4 x 4 transposes; QMK_GR_XL=1
  alone at B 1: PASS, layer 122.9 / 122.7). gr_x_local is the single source of the weight cache's key (QMK_GR_XL /
  QMK_GR_NOFF folded in): B 1 / 2 load the existing ng16x W_down variant (integration: no capture, no extra disk).
  TRIED AND REJECTED (2026-12-05, coordinator): stays off by default, no B <= 8 variant. ng16x cache vs checkpoint
  capture at RB 1 / 2: bitwise equal. Traced 40 layers + head, steps 8, one snapshot (hdbatch_3, ec7b8c213e7):

  | B | off us/step | on us/step | change | mean KL vs golden off -> on |
  |---|---|---|---|---|
  | 1 | 5855 | 5722 | -133 (-2.3 %) | 0.0060 -> 0.0088 (step 3: 0.0022 -> 0.0207) |
  | 8 | 9066 | 8898 | -168 (-1.9 %) | 0.0085 -> 0.0244 (step 6: top-1 golden <eot> -> "\n", KL 0.014 -> 0.154) |
  | 16 | 11368 | 11443 | +75 (+0.7 %) | 0.0055 -> 0.0058 |

  Tie gate with NOFF on: B 8 20 accepted / 0 rejected (KL 5.3e-4), B 16 18 / 0 (KL 7.7e-4). Rejected: no gain at
  B 16, and ~2 % at B 1 / 8 is not worth the visible KL rise (the S scale applied to the fp32 K-group partials after
  W_down instead of to the n feed before it changes the rounding). The layer-program gain (-3.5 to -5.7 us) did not
  carry into the traced step at B 16. Code kept behind the flag (glue side owned by the GDN decode agent).
- Experts after top-k (a), B=1: weight stream ends 14.8 µs after top-k (floor 14.7, at floor), then a 7.7 µs serial
  chain. Bound ~-2 µs/layer: shared expert streamed during the router window (DRAM idle ~11.5 µs; -1.6) + HiFi3
  (-0.5, needs the KL check). Not started: (b) bounds larger.

## Layer programs and the decode stack (tt/mk/layer.py, tt/decode.py; owner: layer integration)
- `build_gdn_layer` / `build_qsa_layer`: one program per layer and chip. Order: attn GR read -> projection (GDN: in_proj
  -> GdnMk; QSA: qkv|indexer proj, fp32 out into the L1 of QSA core 0 -> QsaMk, x / out as XL1) -> o feed -> out_proj
  (FarMatvec) -> all-reduce -> attn GR write -> mlp GR read -> MoE (add_moe) -> mlp GR write. Projections hifi4.
  Layer 1: `build_ple_program` (PLE alone) runs right before the layer program: in one program the reader kernel text
  (every matvec instance of the layer + 3 PLE matvecs) is 7.5 KB over the kernel config buffer.
- Probe marks: a layer has > 32 stages and qmk::mark keeps 32 per RISC (i & 31): `dense_marks` renumbers MARK densely
  over the stages with calls (h.mark_slot).
- Both all-reduce results count on one glue semaphore ("gr_y", cumulative targets): layer 1 ran out of semaphore ids.
- Kernel config buffer (70688 B, Tensix): runtime args are sized by the PROGRAM-WIDE largest per-core-group total
  (dispatch.cpp finalize_rt_args), so the GR glue cores' args (two reads + writes) count on the QSA cores, whose kernel
  text is ~68 KB. Fixed by compact OutL1 args (40ae85f2059) and GR NoC maps only where used (ac983306381).
- L1: at TR 16 the lockstep L1 tensors of a QSA layer are ~680 KB (x_land 256 KB, the fp32 x 204 KB, ...), too many
  for QsaMk's ~1 MB of CBs: the QSA layer runs with tiny tiles (MkBuilder(tiny=True), TR = B rounded up to 2^k;
  far_mv_io / the MoE lane writes take FACE1 = 32 TR).
- Decode stack (tt/decode.py DecodeStack): per layer weight_cache.load_layer + lw.inject() + the builders above over
  DeviceState (tt/device_state.py); the programs run back to back over the persistent GrStream and are captured as
  one ttnn trace. Layer programs share their L1 scratch tensors (`use_l1_pool`, one pool per layer kind): 40 programs'
  lockstep L1 allocations would not fit otherwise.
- Weight cache (tt/weight_cache.py, /home/ubuntu/bringup/cache/qwen4_weights_v1): 40 layers + head 38.5 GB. Full
  rebuild after a recipe change (GDN in_perm, 5175aa01903): 175 s for all 40 layers (one devjob, head fresh and
  skipped); the first build was 141 s. Any change to GdnLayerWeights / QsaLayerWeights.load or a stage's weight layout
  makes load_layer raise StaleCache until rebuilt (`python -m ...tt.weight_cache build`).
  The cache is shared and follows HEAD: a device job from an older snapshot fails with StaleCache as soon as any
  agent rebuilds it for a newer layout. So an A/B or gate series (on vs off, tie gates) runs as ONE devjob on one
  current snapshot (a driver that runs the cases back to back under the one board lock, e.g. snap_hd/hdbatch.py),
  not as separate jobs pinned to an old rev; separate jobs also each wait for the (non-FIFO) lock and can straddle a
  rebuild. The fingerprint (layout_probe) must not depend on env switches that only pick another cached variant: the
  2026-12-05 NOFF failures (StaleCache 'pg_down.b1' in every QMK_GR_NOFF=1 job, first blamed on a cache rebuild)
  were the bt 1 probe turning x_local under the flag; fixed in a6b60db0375 (the probe clears the GR layout switches).
- GDN in the layer: in_perm (fp32 in_buf, w_in columns permuted: no reader scatter, ~4 us); GDN also on the reader
  rectangles' idle cores (MkBuilder.rect_idle_cores; the MoE router's cores reserved first). Tiny tiles at B = 1
  (TR 1): the GDN reader's 64-B chunks hold both bf16 face rows (fixed in f37c0c19428 / 76f19b7a1a5).
- Measured (decode_P200_T8, B = 1 unless noted; tests/test_mk_layer.py, tests/test_decode_stack.py, logs/layer_*.json,
  logs/decode_*.json): GDN layer L0 / L2 PASS at B = 1 / 8 (stream_out pcc >= 0.999976, GDN state pcc >= 0.99998,
  top-8 agreement 1.0); program 146.5 us at B = 1 (x of the attn GR read at 35, in_proj 47, gdn 66, out_proj 72, AR +
  write 75, mlp GR x 107, router 111, top-k 116, experts 139, end 146.5), 225 us at B = 8 (gdn 55 us). Chain of layers
  4-6 traced: pcc 0.99995, 503 us / 3 layers. 29 GDN layer programs traced back to back: 4313 us/step = 148.7 us per
  layer (vs 146.5 us inside one program: the inter-program gap in a trace is ~2 us).
- Decode stack end to end (2026-12-04 evening; tests/test_decode_stack.py; B = 1, tiny, decode_P200_T8, 8 steps):
  - 40 layers + PosSync + PLE + head, traced: top-1 = golden at 8 / 8 steps, KL(fp32 || dev) mean 0.006 (max 0.033).
    Logits pcc vs the golden 0.964 at t0: discrete drift where a layer's MoE takes the other side of a near-tie
    (--per-layer --forced: every layer >= 0.9998 on golden input).
  - Tie-aware gate (--tie-e2e + tests/tie_ref.py in ref_env): the fp32 reference follows the device's routing only at
    near-ties (gap < 2 x 0.0095, judged on the device's own input to the layer); against it logits pcc 0.99946-0.99973
    at every step, top-1 8 / 8, KL mean 0.0006: PASS, 19 accepted flips, 0 rejected. Judged on the reference's
    trajectory two flips were above the bound (L31 / L33 at t7: 0.0200 / 0.0222); on the device's own input their
    fp32 router gap is 0.0026 / 0: upstream drift, not router error.
    B = 8 (t61, 5cee9fed96c, after the QSA batch-invariance fix 9d6124d22f7; every user): 22 accepted, 0 rejected,
    KL mean 0.00076, top-1 8 / 8: PASS. P3000 golden caches, B = 1 (t70, 7beeaeaf6ae): top-1 8 / 8, 46 accepted,
    0 rejected, KL mean 0.0027 (max 0.010), verdict FAIL on one step only: t5 logits pcc 0.9889 < 0.999, where the
    fp32 reference itself, forced onto the device's near-tie routes, is at pcc 0.83 vs the golden (a sensitive step,
    not a collapse; the gate is not loosened, the FAIL stands as recorded).
  - With the 200 KB window: 6.07 ms/step (ctx ~200), 6.38 ms (ctx 4096, util 0.31), 7.09 ms (ctx 32000, util 0.28).
  - Time per step, traced: 7.44 ms with the 96 KB kernel config window (~41 us between programs: a program's
    config ~70+ KB filled the window, so the next one's was written after it finished); 6.06 ms with 200 KB (gap
    0.2 us; sweep 160 / 176 / 184 / 192 KB still left 32-37 us at GDN <-> QSA boundaries). DRAM floor 1.963 ms
    (ctx 4096): util 0.25 -> ~0.32. Program durations: GDN 127-130 us, QSA 162-164 us (P200) / 185 (P3000), PLE ~65.
  - Launch counts per program (QMK_DISPATCH_STATS): GDN 30 kernels / 78 kernel ranges / 390 CB ranges / 125 sem
    ranges on 83 cores; QSA 30 / 63 / 369 / 129 on 74; head 14 / 50 / 216 / 65. Not the gap's cause.
  - L1: all programs' static CBs must sit below every program's L1 tensors: each program sees every pool (pass 2 of
    build_programs only showed the earlier programs'); scratch > 4 KB per shard is one pool for every program kind
    (keyed by signature + occurrence), small tensors (counters) stay per kind. B = 8 with QSA layers: QsaMk's CB
    region (~1.1 MB before the QSA L1 diet) collides with the other programs' tensors on the QSA cores; B = 32 out of
    L1 at build. Pending: the QSA diet / x split and keeping other programs' tensors off the QSA cores.
  - park_l1 / restore_l1 (generator prefill): park 6 ms, restore 134 ms (41 L1 tensors), bitwise identical to an
    uninterrupted run, also when parked before the first run (restore rebuilds the tensor-bound CB descriptors: they
    hold the buffer).
  - Weight cache v5: PLE key captured with the sfpu glue's column permutation (the stack's layer 1 had pcc 0.43
    before), GR variants per (NG, HV) incl. B = 32 (HV 2: own W_down); rebuild 2 min 55 s, 37 GB.
- Per-part roofline, B = 1, ctx 4096 | 32000 (2026-12-04 22:00Z; snapshot 0d2b493548d+, 200 KB kernel config window;
  durations: --gaps --time-pos, device probe marks, first kernel start to last mark of the program; ms/step: --trace
  --time-pos; bytes and floors: tools/roofline.py decode_bytes at 512 GB/s per chip):

  | program  | count | measured us (4K / 32K) | DRAM MB per chip | floor us  | x floor   | us/step over floor |
  |----------|------:|------------------------|------------------|-----------|-----------|--------------------|
  | GDN      |    30 | 129.2 / 129.2          | 21.48            | 42.0      | 3.1       | 2616 / 2616        |
  | QSA      |    10 | 204.8 / 271.9          | 21.77 / 22.22    | 42.5/43.4 | 4.8 / 6.3 | 1623 / 2285        |
  | PLE      |     1 | 59.9 / 59.5            | 5.57             | 10.9      | 5.5       | 49 / 49            |
  | head     |     1 | 309.8 / 309.0          | 137.18           | 267.9     | 1.16      | 42 / 41            |
  | PosSync  |     1 | no marks (1 core)      | ~0               | -         | -         | in the remainder   |
  | sum      |    43 | 6294 / 6964            | 1004.9 / 1009.5  | 1963/1972 | 3.2 / 3.5 | 4330 / 4991        |
  | measured |       | 6360 / 7041 ms/step    |                  |           |           | util 0.31 / 0.28   |

  - Gap: end of one program -> first kernel start of the next 0.1-0.2 us on the device timeline at every boundary
    except GDN -> QSA, 32.5 us (seen at layer 38 -> 39). Step - sum of durations = 66 / 77 us for 42 boundaries
    + PosSync (~1.6 us per boundary). The window still costs time inside the program durations: at 256 KB the
    step is 6262 us at 4K (-98 us vs 200 KB). Cost +56 KB L1 per core; not the default while B = 8 / 32 are L1-bound.
  - Where the time goes: GDN 30 x 87 us over its floor = 2.6 ms of the 4.3 ms over the floor; QSA 1.6 ms at 4K, 2.3
    ms at 32K (its duration grows 67 us from 4K to 32K at 0.9 MB more DRAM: the top-k / attention compute, not bytes).
    Head and PLE are within 50 us of their floors combined with the gaps.
  - Caveat (found 22:10Z): --time-pos only moves the decode rows; the QSA caches hold the P200 prefill, positions past
    it are empty (zeros): every compressed key scores the same -> the all-tie top-k worst case. In-stack QsaMk phases
    (QMK_QSA_TS, layer 39): score issued -> top-k done 24.0 us at 4K, 87.5 at 32K (+63.5: every histogram round
    grows), everything else unchanged. The QSA rows above are that worst case; --fill (random keys at the prefill's
    per-dim statistics) re-times them.
  - GDN input over 8 holder cores (gdn_input, f03e0853ce1): GDN layer 146.5 -> 123 us (B 1), 225 -> 205 (B 8); stack
    6360 -> 6182 us/step at 4K.
- L1 at B = 8 / 32 (22:30Z): tt-metal checks every program's static CB end against the device's LOWEST occupied L1
  address (the sharded allocations are lockstep over the banks), not against the tensors on the program's cores. The
  binding program is QSA (QsaMk CB end 1074240 B at B = 8, 200 KB window); the floor is 1548288 - every live
  lockstep tensor (pools + state). B = 8 was 158 KB short after the holder split (window 96 KB: 48 short, 136: 90).
  Cuts: GR x_local W_down from RB >= 8 (x_land 8192 -> 2048 wide, -96 KB; weight cache v6 keyed (NG, HV, XL)), PLE
  glue weights from DRAM (-48 KB), PLE gate debug off (-4 KB), head TRISC lists in a static CB (-24.6 KB).
  B = 32: the NG 32 glue leaves 7 free cores; QsaMk also takes the reader rectangles' idle cores (up to 23).
- DRAM floors at B = 8 / 32 (tools/roofline.py decode_bytes, 512 GB/s per chip). Expert union = distinct routed
  experts per layer over B tokens; real routes: B random positions of prefill_S4096's moe.topk_ids (one text, so
  correlated: a lower bound for B different users), mean over 40 layers x 200 draws; uniform random for comparison:

  | B  | union real (uniform) | MB per chip 4K / 32K (real union) | floor ms 4K / 32K | uniform-union floor 4K / 32K |
  |----|----------------------|-----------------------------------|-------------------|------------------------------|
  | 1  | 8 (8)                | 1004.9 / 1009.5                   | 1.963 / 1.972     | same                         |
  | 8  | 44.8 (57.4)          | 2496.6 / 2533.3                   | 4.876 / 4.948     | 5.700 / 5.772                |
  | 32 | 102.0 (163.3)        | 5305.6 / 5452.4                   | 10.363 / 10.649   | 14.365 / 14.652              |

  At B = 32 experts are 3.4 GB of the 5.3, GDN state 0.5, KV reads 0.67. The stack's B = 8 timing (8.99 ms/step, 40
  layers without the head, t49) runs every row on the SAME token (union 8): compare it with B = 1's experts + B = 8's
  state, not with this table.
- B=1 restructure, results (expected -> measured, phase deltas at 4K | 32K from the --phases marks; 2026-12-04):
  - D1 histogram reducers (8 cores, owner pulls coarse + threshold block): round 1 expected -3 | -12, measured
    -2.4 | -9.5; but the owner's two dependent pulls added +6.5 | +6.5 to round 2 (not expected), net +5 | -1:
    switched OFF (Plan::red, QSA_RED_ON). Next form: one pull per reducer (coarse + all fine bins contiguous,
    4.2 KB) or reducers forwarding block sums, then rounds 2/3 unchanged.
  - D2a the filler row's block-table read only for partial groups (expected ~-1.5 of D2): measured -0.3 | -0.3.
    Kept. D2b (Q / selection pushed with the barrier-2 release) not built.
  - D3 TRISC partial init hoisting: not built.
  - D4a combine weights 3 stacks per DST acquire (expected ~-3.5 of D4): partials -> 1/l 5.9 -> 5.5, -0.4. Kept.
    The combine's time is not the per-stack inits.
  - D5 q_idx multicast with barrier 1 (expected -1.5): barrier 1 -> score issued -1.7, but the 16 multicast
    writes (8 row blocks x 2 rectangles) cost +5.4 on the owner's prologue: net +3.7, reverted.
  - DM kernels at Os (text): -3.6 KB, but +6 µs in the prologue and ~+15 µs in the top-k rounds; dropped once the
    kernel config window became 96 KB.
  - Net: B=1 69.8 | 89.9 µs (from 69.9 | 90.8), B=32 356 | 652 (no worse). Expected ~55 | ~60: the ideas were
    sized from phase gaps, and two of them moved the cost instead of removing it (a dependent NoC round trip
    costs ~3 µs on this path, more than I assumed). Lesson: every new hop on the owner's critical path must be
    priced at ~3 µs.
  - Hours: estimate 5 h for D1-D5; actual ~1.6 h (16:45Z - 18:20Z, a deep device queue: ~20 min per run) for
    D1, D2a, D4a, D5, the Os experiment, and the text work for the layer program; D2b, D3 and the D1 rework
    remain.
- Next B=1 ideas, bounded before building (2026-12-04 18:30Z; from the p15 / d8 marks, 4K | 32K):
  - W1 warm-start top-k from the previous step's threshold T (per user and layer, fp32 key kept on device; no T
    after prefill -> the full path). The query changes every step, so the scores move everywhere: the low digits
    of T do not carry over, only the round-1 digit (bits 30..21: sign, exponent, 2 mantissa bits) is likely to.
    Exact form: round 1' = guess b1 = digit(T): each core sends count(digit > b1) (one atomic) and the round-2
    histogram of its keys with digit == b1; valid iff count_above < krem <= count_above + count_band, else
    the full round 1 (one extra round on a miss). Saves one sync round, not its traffic: the band holds most keys
    (the round-1 atomics pile on few bins because the scores share exponents), so round 1' costs about what round
    1 costs now. Expected -3 | -3 µs (hit), +3 on a miss; widening the guess to bits 30..11 (skip rounds 1 and 2)
    needs the threshold to stay within 2^-10 relative, unlikely with a new q. Cost: a per-(user, layer) state
    tensor, a new round type on both DM RISCs and the owner, ~3 h. Low payoff: not first.
  - W2 (D3) TRISC partial and combine (TRISC path 4K: tilize + S + max 4.2, exp + sum 3.2, P V 1.5; combine
    partials -> 1/l 5.5, -> output 4.1, -> done 2.7). Init hoisting is worth little here (1-2 chunks per partial;
    D4a measured -0.4). The lever is fewer, larger partials at B=1: 64 partials -> 8 stacks drive the combine
    (8 exp/mul tiles, 8 l matmuls, 64 O matmuls); 32 attention cores -> 4 stacks halve that (-4) for +1 chunk on
    half the cores (+2): expected -2 | -2. Cheaper exp (approx mode, 1-2 tiles) -1. Expected W2 total -3 | -3.
  - W3 (larger, from the cost map) one-pull reducers for round 1 (D1 rework): -2 | -9 expected (round 1 gain
    kept, the second pull removed); W4 selection pushed with the barrier-2 release (D2b): -3 | -3.
  Order by payoff: W3 (32K), W4, W2, W1.
- Layer bug (2026-12-04, new QSA owner): QsaMk inside the QSA layer program gave |err| ~1e37 (layer test: obuf pcc
  0.2, y NaN) while the prologue's cache writes were exact. Cause: tt/mk/builder.py set UnpackToDestFp32 on a
  TRISC for every CB index that ANY role of the program declared fp32_dest; indices are per core, so the QSA TRISC
  inherited the matvec / GR / experts fp32_dest indices on other cores. Fixed in the builder (a828641c217: each
  role's own CBs only); regression test `test_mk_qsa --layer-cfg [--builder-tiny]` (build_qsa_layer's wiring: qkv
  Matvec -> XL1 x with semaphore, the layer's 23-core set, out XL1 on (4, 4) -> o feed -> out_proj, 1x4 mesh). The
  QSA-only builder tests (any core count, 1x1 or 1x4 mesh) could not see it. Also: golden `qsa.attn_out` is the
  attention output BEFORE the gate; QsaMk's out = attn_out * sigmoid(qsa.gate).
- Measured (B=1 µs, 4K | 32K, standalone, --phases build unless noted; baseline plain build 66.1 | 86.6, B=32
  360 | 655):
  - W3 one-pull reducers (QSA_RED=2; QSA_RED=1 = D1's two pulls; default 0): expected -2 | -9. Round 1 (h1 in)
    -3.1 | -8.2 as expected, but the owner's single 33 KB pull (8 x 4.2 KB, one barrier) costs +5.4 | +5.9 in
    round 2, the same as D1's two 128-B pulls: the cost is the pull's round trip on the owner's critical path,
    not its size. Net +1.4 | -1.4 (phases 66.5 -> 67.9 | 90.5 -> 89.1). Not kept (default off; exact selection
    incl. --tie in mode 2). A reducer->owner PUSH (reducer waits its contributors, writes its block + semaphore)
    would remove the round trip; bounded at -1 | -6, not built.
  - W4 (QSA_W4, default ON): one active user with one partial per attention core (Bh = 1, q <= CHMAX): the top-k
    contributors also write their final page ids straight into the attention cores' SCR_SELL, and every attention
    core reads its Q before barrier 2 (after its own TRISC is done with CB_QA's alias TMP). Expected -3 | -3.
    Measured: barrier 2 -> gathers 8.8 -> 6.2 | 8.4 -> 6.1; phases 69.7 -> 66.1 | 91.4 -> 88.5 (-3.6 | -2.9);
    plain build 65.5 -> 62.2 | 88.8 -> 89.0 (run-to-run noise ~2 µs on the plain numbers). B=32 4K 356 (W4 is off
    there). Exact selection incl. --tie, B=1/8 at 100 / 3000 / 33000.
  - W4 race (found by the layer test, fixed 57b5fc732ca): the Q prefetch read the q core's CB_Q32 before the q
    core had produced it (prologue part 2a overlaps the score). It is hidden when every attention core also scores
    (>= ~48 QSA cores). With the layer's 23 cores, attention cores 12..21 score nothing and reach the prefetch
    right after barrier 1, so B=1 sparse output pcc was 0.6 (layer-cfg tiny B=1 ctx 3000 / 33000; the
    standalone 23-core builder too). Fix: the q core sets a Q-ready word (SCR_QRDY) on the attention cores after
    its own SEM_NC (nc_pro2 has seen CB_Q32 pushed), and the prefetch waits for it. Regression: `--builder
    --builder-cores 23|16 --B 1`, `--layer-cfg --builder-tiny --B 1 8` (all pass, incl. --tie). After the fix,
    plain build W4 on / off: 4K 65.0, 66.1 / 66.6, 68.1; 32K 89.1, 88.7 / 84.2, 92.5 (noise ~3 µs at 32K). Kept ON.
  - W2a (QSA_W2, default 0): exp of <= 3 chunks in one DST acquire. Expected -1 (the exp part of W2's -3).
    Exact (B=1/8 at 100 / 3000 / 33000). Measured plain W2 on / off, two runs each: 4K 66.8, 63.5 / 60.3, 64.9;
    32K 89.9, 88.3 / 87.7, 90.2. No gain above the noise, and +1.8 KB TRISC text (needs the 96 KB kernel config
    window). Kept OFF. The rest of W2 (fewer, larger partials: 4 stacks instead of 8, expected -2 | -2) is not
    built: on the TRISC marks the combine is ~9.4 µs, but the partial count also sets the attention spread, and the
    bound was within run-to-run noise.
  - W1 (warm-start top-k): not built. The bound is -3 | -3 on a hit and +3 on a miss, ~3 h, and it needs
    per-(user, layer) state. W3 showed that the top-k sync rounds are bounded by the owner's round trips, not
    by traffic. The noise on the plain numbers (~2-3 µs) is as large as the expected gain.
- L1 fit inside the QSA layer program (the layer's lockstep L1 tensors sit below the CB region; ~1.02 MB of QSA
  CBs per core):
  - QsaMk(kc_pages=None): the CB_KC ring is 32 pages at B=1 and 16 at B>1 (-32 KB per QSA core;
    d1345900c56). The tiny B=8 layer was 4 KB short; it now fits and passes P200 / P3000.
  - x split (XL1(..., ncores=K), 100 % K == 0; 6d77b607dea): the fp32 x [TR, 3200] lands width-split on QSA
    cores 0..K-1 (OutL1 dests [(k tpc, (k+1) tpc)]), so it costs 200/K KB at TR16 instead of 200 KB. The kernel
    maps x tile j to core j / tpc. TR16 needed ~208 KB: K=10 frees 180 KB, plus KC16's 32 KB.
    Test: `--layer-cfg --x-split K`.
  - Static CB diet (afa260cbd95 / f5ceaaf1486): more phase aliasing in CB_GROUPS (MST / LST / WS / OST / XIX / XCM
    / WIX / EW next to score- or prologue-only CBs): 996 -> 808 KB per QSA core.
  - B=32 needs ~155 KB more (integration t62/t63, arena on: B=32 layer 3's static CBs end at 975936 vs the lockstep
    floor 820608; B=16 / 8 fit with the arena alone). Cuts, per QSA core:
    - 2918fd2e146 (default): CB_KVRM ring 2 chunks instead of 4 (QSA_KVR; chunk j + 2 is gathered once the TRISC
      has tilized chunk j) -64 KB; MAXPART 24 (3 stacks; the plan keeps nparts <= 24) -32 KB (OST). 808 -> 712 KB.
      Expected cost: 0 at B=32 (DRAM-bound gathers), <= 2 µs at B=1. Measured, together with the new attention plan
      (one run each; 808 KB build at f5ceaaf1486 -> 712 KB at 56b80dadef3), B=1 4K / 32K: 64.8 / 84.9 -> 61.8 / 89.4;
      B=32 4K / 32K: 370.3 / 652.2 -> 325.0 / 590.9 (the balanced partial plan; B=1 within the ~3 µs noise).
    - QSA_DIET2=1 (167f0d07e27): CHMAX 3 (CB_KV 96 KB; the KV scratch assert counts the reducer bins only with
      QSA_RED; the plan's cp was 3 at B=1 / 32 already) and the PREST v / gate inputs read into the XQK / WQK
      regions once the TRISC popped those (in2_vg; the BRISC's sparse path reads them after the top-k coordination).
      712 -> 616 KB. Expected cost: dense steps + the q/k TRISC time (~2 µs) on the prologue chain; sparse ~0.
    - QSA_DIET2=2 (ce09581cc88): CBs at byte offsets inside their alias region (qsa_stage.py CB_OFF; every RISC
      moves its local CB interface once at kernel start: cb_shift / tc_shift, TRISC addresses in 16-B units): the
      prologue-only XQK / XV (at 16 KB) and ROPE (48 KB) inside the attention-only CB_KVRM region (QK16 / XIX at 0);
      S / E next to TMP2 / M4. 616 -> 580 KB (-132 KB vs 712). Expected cost 0. Measured (same job as the 712 KB numbers above): B=1 4K /
      32K 60.8 / 85.7, B=32 4K / 32K 332.3 / 609.1 (+7 / +18 at B=32, one run: within ~3 %). Default since validation
      (QSA_DIET2=2 in qsa_stage.py; 0 = the 712 KB layout).
    - Left (not built): KVRM single-chunk ring -32 KB (serialized gathers); bf16 Q32 / G -32 KB (precision).
      Attention-phase live set (KV, OST, KVRM, Q32, G, QA, O, S/P/E, stacks, SCR) is ~540 KB: the floor of this
      structure.
  - CB rings in alias groups (56b80dadef3): ttnn gives every index of a CB descriptor the whole region as its fifo,
    so a member wraps at region / page, not at its request. MAXSTACK 3 made the KC / OST region 96 KB: CB_KC wrapped
    at 48 pages while the kernels' ring arithmetic assumed QSA_KC_PAGES = 32 (fine before only because 128 KB = 64
    pages is a multiple of 32); 4-row KC batches straddled the real wrap and wrote past the region: wrong scores and
    selections at B = 16 / 24 / 32, ctx 33000 (|s - thr| ~4; B=24 page ids outside the block table; B=32 kv rows
    err 8.6). Found by bisect with hybrid snapshots (old plan + MAXSTACK 3 fails, new plan + MAXSTACK 4 passes).
    The same class: MST / LST (3 pages in 4-page SR / QIS regions) started the 2nd timing loop at page 3 (the
    --time hang), and DIET2=2's shifted XQK / XV / ROPE rings ran to region end + offset. Fixes: QSA_KC_PAGES = the
    real capacity (kc_ring_pages), MST / LST / OST rewound every step (NCRISC and op_combine), cb_shift / tc_shift
    bound a shifted ring to its own bytes (QSA_CBSZ_*). Guard: qsa_stage.check_rings runs where the CBs are created
    (QsaStage.program, QsaMk.setup) and fails the build unless every non-rewound CB's real capacity is a multiple of
    its kernel push (PUSH; pushes over a cycle sum to the capacity) and KC / KVRM equal the kernel ring sizes.
    Validated (qsa_fix2): B 32 / 16 / 24 at 33000, B 1 / 8 / 32 at 100 / 3000 / 33000, --same --tie B 8 / 32,
    builder 23 --same, layer-cfg tiny x-split 20 --same, timing loops 21 (no hang); the same with QSA_DIET2=2.
- Batch invariance (2026-12-04; found by the layer test's identical-rows check f746c1364e1: identical rows left
  layer 3 differing ~3e-4, by row mod 3). Two slot-dependent orders, both fixed:
  - attention split: the chunk list was flattened over users and cut q per core, so a user's partials (chunk split,
    hence the owner's combine terms) depended on where its span started (B=8 P200 on 23 cores: q=3, nch=7 -> splits
    3,3,1 / 2,3,2 / 1,3,3). First fix 9d6124d22f7 padded each user's span to a multiple of q (invariant, but at B=8
    sparse on 23 cores q grew 23 -> 33 chunks per core). Now (2918fd2e146): each user's chunks are cut into partials
    of cp chunks from the user's own start (cp in [3, 4], chosen per step to minimize chunks per core, MAXPART 24
    respected), and the flattened PARTIAL list is split qp per core: invariant and balanced (B=8 / 23 cores 24
    chunks per core, B=32 / 64 cores 33, B=1 / 64 cores 3 as before).
  - selection order: each top-k contributor wrote its final page ids as its strict picks round by round, then its
    tie quota, at its offset in the owner's list; the list order (hence which groups share a chunk) depended on the
    score split (qt tile rows per core, users at different offsets). Contributors now emit their picks in key order
    (a bitmap over the segment's keys in SCR_TL), so the list is in group order whatever the split.
  - Test: `test_mk_qsa --same` (identical users: inputs, caches, positions; output rows must be bitwise equal),
    standalone 64 cores and the 23-core builder / layer-cfg (the 64-core standalone hid the selection-order case:
    24 tile rows per user divide qt = 3).
- Top-k "fewer rounds" bounds (not built; the top-k is a chain of sync rounds, ~3.3 µs each at B=1: h1 25.8,
  h2 29.1, tie 32.0, selection 35.2 in the p15 phases):
  - More bits per round (2 rounds of 16 / 15 bits instead of 10 / 10 / 11): the owner's histogram becomes 64 Ki
    bins (256 KB: no L1 for it; the KV scratch is 96 KB) and round 1's touched-bin atomics grow from <= 1024 to
    ~ one per key. Variant that fits: round 1 at 10 bits, then the contributors send their threshold-bin
    candidates (real P3000 scores: ~12% of the keys, ~1000 per user at 32K, 4 KB) and the owner selects locally
    (~1000 keys x 2 digit passes on one RISC, ~3 µs). Saves one sync round (-3.3) for the owner's local select
    (+3) and a 4 KB gather: bound ~0 at B=1. Not worth building.
  - Local pre-filter: a contributor's keys outside its own top-512 can never be selected (exact, no sync). At B=1
    32K a core holds ~132 keys (< 512): no effect. At B=32 32K a core holds ~4096 keys, but with real score
    statistics round 2 already runs over ~12% of them (~500), so the gain is ~0 there too; the local top-512 costs
    one more pass over all keys (~4096 x ~8 cycles = ~25 µs). It only bounds the clustered-key case
    (--time-kc-common c: 32K B=32 808 µs at c=2, 1410 at c=8, where round 2 sees most keys): there it would cap
    round 2/3 at 512 keys per core. Kept as the fix if real batches show clustered indexer scores; not built.
  - Built and measured: reducer push (QSA_RED_MODE=3: the 8 reducers push partial histograms to the owner, which
    waits on 8 instead of nc arrivals). Correct, but no gain: 8x8 B=1 4K / 32K 60.5 / 87.1 off vs 65.3 / 82.6 on
    (second run 63.0 / 85.9 vs 69.9 / 89.5); 8x3 +3.5 / +6 µs. Round 1 got ~4 µs shorter, round 2 did not. Off.
  - Closed: the top-k round chain at B=1 is at its bound for this design (32K: h1 37.6, h2 45.6, selection 54.3
    µs from kernel start on 8x8; each round is one sync hop plus one pass over the round's keys).
- B=32 32K phase map (8x8, µs from kernel start): barrier 1 at 28; score reads issued by 244 (215 µs vs 132 DRAM
  floor, ~314 GB/s); top-k done 375 (132); barrier 2 390; gathers done 583 (194 vs 132, ~348 GB/s); combine 606.
  - Dual-NoC reads (next): both KC score reads and KV gathers go out on BRISC NoC0 only. Best DRAM rate is
    ~475 GB/s with a NoC1:NoC0 split (hardware.md). In dedicated NoC mode, BRISC and NCRISC use the same read cmd
    buf on different NoCs, so the NoC1 half is issued by the NCRISC itself. Bound -60 µs per layer at B=32 (about
    -0.6 ms per step), est. 3 h. Off by default until validated at B=8/16/32.
  - Built (QSA_DUAL, a90433e1d17, ~1.5 h). It works differently from the plan above: the BRISC itself reads on the
    NCRISC's NoC, using read cmd buf 1 with transaction-id barriers. The NCRISC issues no reads in the score/gather
    windows; it drains its reads before barriers 1/2 and re-syncs its read counter afterwards. Correct: --tie
    B=1/8/32 at 3K/33K, builder 23 --same, layer-cfg B=32 --same. Measured (devlog 20261205T050438_qsa_dual, two
    runs each, µs):
    - 8x8, DUAL=4 (half the gather pages and 2 of 4 KC tiles on NoC1), off -> on:
      - B=8 32K: 204/216 -> 201/200
      - B=16 32K: 361/362 -> 353
      - B=32 4K: 330/334 -> 315
      - B=32 32K: 614/610 -> 589
    - 8x8, DUAL=6: worse at every B (B=32 32K 703; score issued at 290 vs 244).
    - 8x3 (the layer's core count): no gain (B=16 32K: 598/594 off, 610 DUAL=4).
    - So the B=32 reads are not NoC-bound. 64 readers sit past the ~24-33-reader DRAM optimum (hardware.md: 110 cores
      ~350-380 GB/s; here ~314-348).
    - Expected -60, measured -21 at B=32 32K on 8x8 only. Stays off.
    - The remaining B=32 lever is the wave-ordered restructure below, or fewer score/gather readers per bank.
  - Not done: wave-ordered score and per-user attention start. Users' score/top-k/attention run as waves, so one
    user's gathers overlap the next user's score reads, instead of the three global phases with two barriers. Bound
    ~-100 µs at B=32 32K beyond dual-NoC (the top-k's 132 µs and barrier 2 hidden under reads). Est. 6-10 h
    (restructure of the barrier/owner protocol and the KC/KVRM ring sharing). Not started.
- Where a B=1 QSA layer's time goes (test_mk_layer L3, median stage ends, layer program 162.7 µs at P200 /
  183.4 at P3000): before QSA 41.9 µs (gr_norm_attn, attn_down, gr_mid, attn_up, gr_x, qkv_proj: serial hops of
  3-13 µs); QSA 50.3 / 70.8 µs; after QSA 70.5 µs (out_proj, ar_attn, gr_norm_mlp, mlp_down, gr_mid_mlp, mlp_up,
  gr_x_mlp, router, sel, topk, moe_xp 22 µs, moe_ar 7.5). About 110 µs of the layer is outside QSA and is mostly
  chained small hops, not DRAM. That is the larger B=1 lever; it belongs to the GR/MoE stages.
- QSA core count in the layer (devlog 20261205T062247_qsa_ncore). build_qsa_layer gives QSA 23 cores at B <= 16 and
  32 at B = 32 (free cores less the 8 router cores, then rect-idle cores up to max(B, QMK_QSA_MIN_CORES = 23)). The
  QSA wants more.
  - Layer core list (test_mk_qsa --layer-cfg --lcfg-layer --lcfg-n N, debug-ts single launch, µs; the most cores
    available is 43 at B = 16/32 and 59 at B = 8):

    | B, ctx | 23 cores | 32 | 40 | 43-48 | 59 |
    |---|---|---|---|---|---|
    | B=8 4K | 279 | 230 | 212 | 197 (48) | 181 |
    | B=8 32K | 413 | 370 | 321 | 281 (48) | 251 |
    | B=16 4K | 398 | 325 | 297 | 293 (43) | - |
    | B=16 32K | 677 | 533 | 460 | 447 (43) | - |
    | B=32 4K | - | 508 | 452 | 438 (43) | - |
    | B=32 32K | - | (909, invalid) | 781 | 741 (43) | - |

    The 32-core B=32 32K run overflowed MAXTR (tile rows per score core 257 > 256; see the overflow guard below)
    and failed its own selection check. Its time is not valid.

  - Standalone rectangles agree (B=16 32K: 8x3 604, 8x4 465, 8x5 402, 8x6 367, 8x8 365 µs).
  - B=1 does not gain (8x8 61 vs 8x3 54-57 µs at 4K).
  - Proposal: QMK_QSA_MIN_CORES = 64 (every available core) for B >= 8, 23 for B = 1. B = 2/4 are not measured.
    Expected per step (10 QSA layers): B=16 32K about -2.3 ms, B=16 4K -1.0, B=8 32K -1.6, B=32 32K -1.7.
  - The flag is build_qsa_layer's (integration). It goes default only after the traced tie gate at B = 8/16.
- Built (6642691d607, ~2 h), both behind flags (devlog 20261205T114524_qsa_ef; gates PASS for each flag and for
  both: --tie B=1/8/32 3K/33K, --stale 4 B=1/16, builder 23 --same B=8/16, layer-cfg --same B=8/16 33K and B=32 3K).
  Layer core list (23 cores; B=32: 32), debug-ts, µs per layer, off -> flag:

  | B, ctx | off | QSA_HLIST=64 | QSA_VGEARLY=1 | both |
  |---|---|---|---|---|
  | B=1 4K | 95 | 97 | 94 | 97 |
  | B=1 32K | 124 | 126 | 124 | 126 |
  | B=8 4K | 265 | 280 | 266 | 259 |
  | B=8 32K | 413 | 421 | 390 | 406 |
  | B=16 4K | 397 | 398 | 381 | 384 |
  | B=16 32K | 676 | 678 | 658 | 659 |
  | B=32 32K | (913) | (912) | (892) | (891) |

  (B=32 32K on 32 cores: invalid, MAXTR overflow, the check failed in every column; see the overflow guard.)

  - QSA_VGEARLY (f): measured -22 (B=8 32K), -16/-18 (B=16 4K/32K), 0 at B=1 (B=32 32K: invalid run). Estimated
    -20/-22.
    Not flipped. The traced 40-layer timing (same token in every row: run without --distinct, so not comparable to
    REPORT outcome 1) at HEAD on the layer's real core list (QMK_QSA_MIN_CORES
    64: B=8 on 59 cores, B=16 on 43) was run back to back, twice per case (qsa_vg, snapshot 69ab8274e74). B=8 4K/32K:
    9809/10811 -> 9810/10816 µs/step (0; helpers, the flag never acts). B=16 4K: 13002 -> 13097 (+95); B=16 32K:
    14892 -> 15043 (+150, +3.8 µs/layer). The 23-core gain does not carry to 43 cores, so it stays off. Tie gate with
    the flag: PASS at B=8 and B=16 (0 of 320 rows unlike row 0; KL mean 6.3e-4 / 4.7e-4).
    That is about -0.2 ms/step at B>=8.
  - QSA_HLIST (e): measured ~0, estimated -30 to -75. The round-2 time is not the per-bin atomics. With lists
    everywhere (HLIST=1), the B=16 32K h1->h2 drops 374 -> 361, but the top-k end does not move. B=1 is +10/+25 µs:
    the owner sums ~1000 list entries serially. Round 2 at B>=8 is the contributors' NCRISC key passes
    (~5700 keys per core at B=16 on 23 cores, one pass per round, the segments in turn) and the final selection
    lists (tie reports -> sel 37 µs at B=16). Those scale down with more QSA cores (QMK_QSA_MIN_CORES 64). Stays
    off.
- Tile-row overflow guard (038451b113e). A score core holds at most MAXTR = 256 compressed-key tile rows
  (MAXK = 8192 keys; the key / candidate / selection scratch and SCR_BTS). Plan::make splits the batch's rows evenly
  over NS = NC - hlp Bh score cores, so a step fits if the sum over users of ceil(floor(n/4)/32) is at most 256 NS.
  - The check was missing. B=32 at 32K on 32 cores (qt 257) read page ids outside the user's block table
    (pcc 0.9925 on u1).
  - Now Plan::make flags the step, caps every user's rows at MAXTR NS / Bh (no overrun), and the combine writes NaN
    output rows.
  - Host side (qsa_stage.py): qsa_max_tile_rows(B, NC) = 256 x min NS over the active spans. It is 5376 at B1/23,
    11520 at B8/59, 8448 at B16/43 and 8192 at B32/32. qsa_step_fits checks one step exactly. The generator refuses
    to start over it (f1dd2632f17).
  - The release KV pools bound the batch sum below the limit at B=8/16/32. B=1 needs max_model_len <= ~688K (pool
    ~736K).
  - Not done: lifting the limit (score the overflow rows in a second pass per core, or larger key scratch outside
    the 96 KB CB_KV). Estimate 2-3 h. Needed only if the pools grow.
- Bucketed round 1 (QSA_BUCKET, 4c647ab83de, off; estimate -20..-30 µs per layer at B=16 32K). While the owner
  gathers round 1, a contributor's first two segments counting-sort their key indices by round-1 digit (descending).
  The round-1 pass then reads only the threshold digit's bucket; the keys above it are the bucket prefix. Exact.
  - Gates pass with the flag, alone and with QSA_VGEARLY=1 (qsa_bk, snapshot 5fb37f80aff): --tie at B=1/8/32 3K/33K,
    --stale 4 at B=1/16, builder 23 --same at B=8/16, and layer list --same at B=8/16 33K (64 cores) and B=32 3K.
    The B=32 33K layer-list case overflows on 32 cores (the guard's NaN rows, as expected).
  - Measured on the layer core list, debug-ts, µs per layer, off -> on, two runs each:

    | B, ctx | off | QSA_BUCKET=1 |
    |---|---|---|
    | B=1 4K | 95 | 98 |
    | B=1 32K | 124 | 127 |
    | B=8 4K (59 cores) | 182 | 189 |
    | B=8 32K | 251 | 272 |
    | B=16 4K (43 cores) | 293 | 303 |
    | B=16 32K | 449 | 490 |

  - Estimated -20..-30 at B=16 32K; measured +41 (the top-k ends at 329 vs 285). It is slower at every B. The
    scatter starts when the last segment's round-1 bins leave, and the owner's pick and digit message are shorter
    than the scatter. The scatter (one pass over every key, plus the 1024-bin prefix per segment) therefore sits on
    the critical path in place of the plain pass and costs more than it. Stays off. Not explained: why B=16 32K pays
    +41 when B=16 4K pays +10.
- QSA stage floor breakdown at 32K (probe-build estimate: debug-ts phases of the standalone layer-cfg build; the
  keep / flip decisions use the traced 40-layer us/step; paper; measured = qsa_bk flag-off phases, layer core list, latest core, µs from
  kernel start; per chip, 512 GB/s DRAM, AICLK 1.35 GHz):

  | part | B=8 (59 cores, NS 51) measured / floor | B=16 (43 cores, NS 43) measured / floor |
  |---|---|---|
  | prologue to barrier 1 (includes the wait for the qkv matvec's x) | 74 / - | 70 / - |
  | compressed-key reads + score (barrier 1 -> score issued) | 35 / 32.8 | 99 / 65.5 |
  | score FPU (4 tile matmuls per KC tile row at HiFi4, ~64 cycles each) | hidden / ~9 | hidden / ~18 |
  | top-k (score issued -> selection in) | 62 / ~15 | 107 / ~30 |
  | owner prologue part 2 (v / gates, hlp 0 at B=16) + barrier 2 | 5 / 0 | 24 / 0 |
  | sparse attention gathers (2051 rows x 1 KB per user) | 48 / 32.8 | 122 / 65.6 |
  | combine + output | 25 / ~3 | 26 / ~3 |
  | stage | 251 / 66 | 448 / 131 |

  - The qkv x wait in this table is the standalone test's (test_mk_qsa --layer-cfg: the qkv matvec starts cold at
    kernel start, weights and x from DRAM), not the layer's. br:prologue cmd (ts_mark 1, latest core) is set after
    core 0's wait on the matvec's "qsa_x" semaphore (raised after all OutL1 writes) and the SEM_X fan-out to the
    owners, so it is x in L1 plus one hop; at 18 / 28 / 31-35 µs (B 1 / 8 / 16) it measures the cold matvec. In the
    layer program (test_mk_layer L3, stage ends) x -> qkv_proj end is 13.4 / 13.8 / 13.8 / 15.2 µs at B 1 / 8 / 16 /
    32 (gr_x_attn 28.6 / 46.1 / 55.0 / 95.2 -> qkv_proj 42.1 / 59.9 / 68.8 / 110.4) against the 13.6 µs DRAM floor
    and ~64 cycles per bf8 tile of unpack on 24 readers (267 tiles each, ~13 µs): no ~20 µs to take there. What is
    left is more readers (rpb 4: ~-3 µs per QSA layer, the parked rpb4 item; paper, 0.3 h).
  - Compressed keys: cg = 8192 groups x 128 x bf16 = 2 MiB per user. At B=16 that is 33.5 MB, 780 KB per core, read
    at an aggregate ~340 GB/s; at B=8 it is 16.8 MB at ~480 GB/s.
  - Top-k: the owner's h1 -> h2 (the contributors' round-1 key pass and its histogram) is 25 µs at B=8 and 53 at
    B=16. That is in proportion to keys per score core (1285 vs 3048): ~17.5 ns, ~24 cycles per key on the NCRISC.
    The common path of that loop is ~6 instructions (load, mask, compare, branch), so the pass is load-latency
    bound. Rounds 2 / 3 and the tie report are 4 + 4 µs; the selection lists 20.
  - CPU proxy for the round-1 threshold bin (real 32K compressed keys of layers 3-39, qsa_cache_ref_32768.pt;
    queries drawn as keys or random): 280-2100 keys of 8192 (median ~550, 7 %); after round 2, 1-6 keys. Round 3
    and an approximate pre-filter have little left to save. The cost is the one full pass.
  - Fix 1 (bound -20..-28 µs per layer at B=16 32K, -10..-12 at B=8 32K, i.e. -0.2..-0.28 ms/step at B=16; 1-2 h):
    unroll the round-1 pass (and the extraction loop) 4-8 keys with the loads issued first, so the L1 load latency
    overlaps. Target ~8-10 cycles per key. Exact, no protocol change. Then, if still pass-bound, split each
    segment's keys between the NCRISC and the non-owner BRISC (two histograms merged by their touched lists;
    another -10..-15 at B=16, 4-6 h).
  - Fix 2 (bound -20..-40 µs per layer at B=16 32K; 6-8 h): start each user's gathers when its selection lands
    (W4's selection-to-attention-core path, today B=1 only, for B>1). This takes the owner part 2 (22 µs) and
    barrier 2 off the gather start. The gathers themselves run at ~275 GB/s against 512 (122 vs 66): with a
    deeper KVR ring, a further -20..-30 at most.
  - Measured (qsa_ur, devlog 20261205T192402_qsa_ur, flags off / on in one job). Fix 1 is QSA_UNROLL
    (1cd6a8fb0b3) and fix 2 is QSA_EARLYATT (83399fe5900). Both stay off.
    - Gates: all PASS for U, E and U+E: --tie B=1/8/32 3K/33K, --stale B=1/16, builder 23 --same B=8/16, layer list
      --same B=8/16 33K (64 cores) and B=32 3K/30K. The poisoned steps (QSA_POISON, 5f3dbfcd5e1: ready words,
      selection lists and owner stacks) also PASS with the flags off, with E, and with U+E, at B=8/16/32. The
      traced tie gate with U+E passes at B=8/16/32 (0 of 320 rows unlike row 0; B=32 flags off the same).
    - Traced 40 layers + head, distinct tokens, µs/step (run 1 / run 2):

      | B, ctx | off | U | E | U+E |
      |---|---|---|---|---|
      | B=8 4K | 12423 / 12424 | 12425 / 12425 | 12391 / 12392 | 12392 / 12663 |
      | B=8 32K | 13765 / 13765 | 13834 / 13832 | 13705 / 13707 | 13776 / 13774 |
      | B=16 4K | 17163 / 17159 | 17188 / 17488 | 17439 / 17441 | 17466 / 17462 |
      | B=16 32K | 19688 / 19973 | 19849 / 19852 | 19929 / 19929 | 20104 / 20097 |

    - U: estimated -0.2..-0.28 ms/step at B=16 32K. Measured 0 to +0.07 at B=8 and ~0 to +0.3 at B=16. The
      probe-build top-k end does not move (B=16 32K 285.1 -> 285.4 µs), so the round-1 pass was not load-latency
      bound as assumed, or the compiler already overlapped the loads. The ~24 cycles per key are elsewhere: the
      per-segment message waits and the histogram increments. Not explained further.
    - E: estimated -0.2..-0.4 ms/step at B=16 32K. Measured -0.03 / -0.06 at B=8 and +0.28 / +0.1..+0.24 at B=16.
      The probe-build gathers do not end earlier (418 -> 422 at B=16 32K): the attention cores still wait on the
      last users' readiness. The ready-word polling and the per-user signalling cost more than barrier 2 at B=16.
  - Not chosen: more score cores at B=16 (43 is every core the layer has free; 64 would cut the pass and the
    reads by 1/3 but needs the GR / router placement to give up cores); a fused score + threshold pass (the
    threshold needs every user's histogram first: it is the round trip it would remove, ~5 µs).
- Context growth, compressed-key reads (qsa_ctx, snapshot dc0dc33bfea, devlog 20261205T225102_qsa_ctx; traced
  40 layers + head, distinct tokens, release defaults, one run each, µs/step; QMK_ABL_QSA=1 = QSA_DBG_NOKC: every
  compressed-key DRAM read skipped, sync kept, output invalid):

  | B, ctx | off | NOKC | change |
  |---|---|---|---|
  | B=16 4K | 16998 | 16927 | -71 |
  | B=16 32K | 19528 | 19422 | -106 |
  | B=32 4K | 29768 | 29725 | -43 |
  | B=32 32K | 35689 | 35836 | +147 |

  - The reads bound at <= ~0.1 ms/step at B=16 and B=32 32K, under the 0.3 ms bar: the two-batch KC read pipeline
    (two batches of <= 4 tile rows in flight per read barrier in br_score) is not built.
  - Context growth 4K -> 32K costs 2.53 ms/step at B=16 and 5.92 at B=32 (traced), and the reads are not it. Probe
    build (B=16, layer core list, latest core; probe-build estimate): score issued 85 -> 167 µs and top-k done 131 ->
    283; with NOKC score issued is still 158 at 32K. So the score phase is bound by the issue loop and the TRISC
    consuming the tiles, and the top-k by the key passes (h1 at 191, h2 at 244 at 32K), both in proportion to keys per
    core. The gathers (~120 µs) do not grow with context. NOKC's own 32K probe totals (528-543 µs vs 446) are larger
    because its garbage scores change the candidate counts; not used.
  - The key-proportional work scales with keys per score core. The indexer is replicated on every chip (each chip
    scores all ctx/4 keys of every user), so a sequence split over the 4 chips (each chip a quarter of the keys, a
    cross-chip top-k merge per radix round) would cut it by ~3/4. Not built (REPORT, What was not done).
- Reading a hang dump (tt-triage callstacks) on the QSA cores. Core index = row of the QSA core list; owner of user
  u = core u (u < B); a core's frames say its phase. QSA has no cross-chip wait: each chip runs it alone.

  | RISC: frame (qsa_dm.hpp / qsa_compute.hpp) | phase | waits on |
  |---|---|---|
  | NC qsa_ncrisc: sem_wait_ge(xw_sem) (core 0) / sem_wait_ge(SEM_X) | input | the qkv matvec's x (upstream stage), then core 0's fan-out |
  | NC nc_pro1: ocb_wait_front(CB_KC16 / CB_QI) | prologue 1 (owner) | TRISC op_pix |
  | BR qsa_brisc: sem_wait_ge(SEM_NC) (1st) | before barrier 1 | own NCRISC's prologue (nc_pro1 / zero fills) |
  | BR global_barrier: sem_wait_ge(SEM_BAR) (core 0) / sem_wait_ge(SEM_REL) | barrier 1 or 2 | a core that has not arrived: find the one not in global_barrier |
  | NC qsa_ncrisc: sem_wait_ge(SEM_BR) | barrier 1 / 2 / loop end | own BRISC passing the barrier |
  | BR br_score: ocb_reserve_back(CB_KC / CB_QIS) | score reads | TRISC op_score consuming |
  | TR op_score: cb_wait_front(CB_KC / CB_QIS); reserve CB_SR / CB_SC | score | BRISC reads / NCRISC extraction popping CB_SC |
  | NC nc_score: ocb_wait_front(CB_SC) | extraction (round-1 histogram) | TRISC op_score |
  | NC nc_score: wait_msg(u, r) (mailbox word 3 == r + 1) | top-k round r + 1 / tie quota (r = 3) | owner u's br_coordinate broadcast |
  | BR br_coordinate: sem_wait_ge(SEM_OWN, cnt) | owner top-k (h1 / h2 / h3 / tie / sel) | contributors' reports (nc_score sem_inc SEM_OWN; reducers red_push) |
  | BR qsa_brisc: sem_wait_ge(SEM_NC) (2nd) | before barrier 2 | own NCRISC: nc_score end / nc_pro2 / init_stacks |
  | BR qsa_brisc: while (rdy[0] == 0) | W4 (B=1) Q ready | the q core's SCR_QRDY write |
  | BR br_attend: ocb_reserve_back(CB_KVRM / CB_MASK); br_read_q CB_QA | gathers | TRISC op_attend consuming |
  | TR op_attend: cb_wait_front(CB_QA / CB_KVRM / CB_MASK); reserve CB_MX / CB_L / CB_O | attention | BRISC gathers / NCRISC nc_attend popping |
  | NC nc_attend: ocb_wait_front(CB_MX / CB_L / CB_O) | partials out | TRISC op_attend |
  | NC nc_combine: sem_wait_ge(SEM_PART, P) | owner combine | attention cores' partials (nc_attend sem_inc SEM_PART on the owner) |
  | TR op_combine: cb_wait_front(CB_MB / CB_W01 / CB_MST / CB_LST / CB_OST / CB_G); NC nc_combine ocb_wait_front(CB_OUT) | combine | NCRISC / TRISC of the owner |
  | TR qsa_trisc_loop: cb_wait_front(CB_CMD) | idle | BRISC push_cmd (OP_PIX / PREST / SCORE / ATT / COMB / END) |

  All QSA RISCs past the stage (BRISC after push_cmd(OP_END), NCRISC after the owner signal osrc / o_sem) with the
  program not finished: the hang is downstream of QSA.
