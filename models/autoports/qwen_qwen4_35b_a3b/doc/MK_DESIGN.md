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
