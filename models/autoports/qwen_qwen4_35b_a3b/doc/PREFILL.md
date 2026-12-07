# Prefill (owner: prefill agent; QSA attention: QSA prefill agent, tt/qsa_prefill.py)

Code: tt/prefill.py (pipeline, chunking, state export / device writes), tt/prefill_weights.py (v0 weight cache),
tt/prefill_ref.py (reference access without transformers qwen4_moe, stats). Tests: tests/test_prefill_layer.py (per
layer vs prefill_S4096), tests/test_prefill_state.py (whole model vs decode_*/cache_after_prefill + last logits).

## Design (v0: ttnn ops)
- Chunks run chunk-outer, layer-inner. A chunk of S tokens is padded to Sp = 128 k (4 chips x 32 rows); each chunk
  continues from the device state left by the previous one (GDN recurrent state + 3-row conv history, QSA kv / kc /
  tail in the paged decode caches, PLE n-gram ctx + 9-row conv history). A prefix-reuse suffix is the same call with
  the carry imported from the decode layouts (Prefill.import_gdn_state).
- Residual stream TOKEN-SPLIT over the 4 chips (chip c: rows [c Sl, (c + 1) Sl), Sl = Sp / 4), fp32, kept as 4
  branch tensors [1, 1, Sl, 2048]. Each GR read runs on the local rows only (no 4x redundant GR compute; GR is ~12% of
  the FPU floor), x is all-gathered (bf16, [Sp, 2048]) for the TP blocks, the TP block partials (fp32 [Sp, 2048]) are
  reduce-scattered back to rows (same bytes as an all-reduce). The decode state does not contain the stream.
- GR: per-branch rms_norm (fp32) x (1 + w) fp32 -> bf16 -> [W_down | W_inj] matmul (bf16 W, HiFi4, fp32 out) ->
  silu(/4) -> W_up -> sigmoid -> x = 1/4 sum_b m_b n_b (fp32); c = 2 sigmoid(inj / 4).
- GDN (heads 8c..8c+7): in_proj [2048, 3104] bf8 (q|k|v|z|a|b) -> ttnn.experimental.kda.qkv_causal_conv1d_silu
  (history = previous chunk's last 3 pre-conv rows) -> g, beta (fp32 eltwise; padded rows masked to identity
  updates) -> ttnn.transformer.chunk_gated_delta_rule (flat q/k/v, in-kernel l2norm + scale, chunk 32: the op's
  only flat-path chunk; same math as the brief's 64, and the op's authors measured 64 ill-conditioned in the
  fp32 WY inverse; fp32 state in/out) -> head-major o -> rms_norm(w) -> concat heads -> * sigmoid(z) -> out_proj.
- MoE: router on local rows (bf16 W, fp32 logits) -> host softmax / top-8 / renormalise (fp32, exact as the
  reference) -> rows sorted by expert (host plan, each expert padded to 32 rows), x rows gathered on device
  (ttnn.embedding) -> routed-experts kernel (kernels/prefill/pf_xp*) reading the decode Experts bank layout (ks 2;
  served: the decode tensor itself, Prefill(xp_banks=)): per item (expert, <= 12 row tiles) GU over 64 K tiles,
  silu * up into L1, D, x routing weight, written as bf16 ROW_MAJOR 256-B row segments to token-major slabs
  (row k Sp + t) -> combine kernel (kernels/prefill/pf_combr*: tilize, sum of the 8 slabs + the shared expert,
  fp32). Token sub-passes of <= 8192 tokens bound the 8x expanded rows. Shared expert TP-split (ttnn), gate
  replicated. The loop path (per-expert ttnn matmuls + hi/lo bf16 combine) stays as Opts(xp="loop").
- PLE (layer 1): n-gram ids on the host (reference ngram_ids, ~1 ms at 32K); table rows looked up on device from
  the decode stage's table (sharded by head: chip c heads 4c..4c+3; Prefill(ple_dev=PleTableView(...))): 4
  embedding lookups of all Sp tokens -> [Sp, 512], all-gather -> [4 Sp, 512], a per-chip row select (embedding with
  chip-dependent indices) -> [Sl, 2048] in head order. Projections / norms / gate on device on local rows; the
  dilated conv over [9 history rows | local rows], the 9 predecessors of each chip's block read back as 9-row
  windows (host lookup + whole-chunk readback before: 1.78 s of 11.2 s at 32K; a cold host memmap lookup 3-8 s per
  4K).
- Last token: final mixer GR + LM head (vocab split, bf8) on the tile row holding it.

## Floors (tools/roofline.py, busiest chip, 110 cores, 1350 MHz, HiFi2)
| L | FPU floor | GR | GDN proj | QSA proj | router+shared | experts | GDN core | QSA attn | indexer |
|---|---|---|---|---|---|---|---|---|---|
| 4096 | 20.4 ms | 2.4 | 6.8 | 1.9 | 1.0 | 6.8 | 0.6 | 0.8 | 0.0 |
| 32768 | 166 ms | 19.2 | 54.4 | 15.4 | 7.9 | 54.2 | 5.1 | 8.8 | 1.1 |
| 1048576 | 6.45 s | 615 | 1742 | 493 | 253 | 1735 | 163 | 289 | 1157 |
At 4K the weight bytes are a floor too: every expert is touched (8 x 4096 / 256 = 128 rows each), ~11 GB/chip of
weights at 512 GB/s = ~21 ms (> the FPU floor).

## DRAM (decision from the coordinator)
The served config holds ONE copy of every weight (1M-context budget 32.4 of 34.2 GB/chip). v0 uses its own cache
(tt/prefill_weights.py, standard TILE layouts) to be correct first; the target is prefill reading the decode
layouts (experts: tt/mk/experts.py bank layout; dense: tt/mk/matvec.py reader layout).

## Precision
As decode: dense bf8, experts bf8, GR bf16, router bf16 (fp32 logits); every matmul HiFi4 with fp32 accumulation.
HiFi2 on the bf8 matmuls biases the gain low (layer 0, S 1024: moe.y gain 0.993 HiFi2 vs 1.0002 HiFi4, gdn.y 0.994 vs
0.997), so HiFi4 (as decode). Router on fp32 x instead of bf16 x: no change (topk set match 0.929 vs 0.930 at layer 0;
the ~7% route-set flips come from the upstream bf8 noise in x, PRECISION.md). The weight format is a parameter of the
experts kernel (bf8 / bf16).

## Measured
Correctness (tests/test_prefill_layer.py, golden stream_in per layer, S 1024; HiFi4): stream_out pcc 0.99998 (L0),
0.999994 (L1, PLE), 0.999997 (L3, QSA torch); router logits pcc 0.99998.
Whole model on decode_P200_T8 (tests/test_prefill_state.py, one chunk) vs cache_after_prefill: GDN rec state pcc
0.99994 (L0) falling to ~0.99 by L20 (worst 0.971, L34); QSA k / v 0.98 at L39; PLE ctx exact, PLE conv 0.99997;
last-token logits KL 0.305, top-1 miss. The CPU fp32 reference with bf8-emulated weights (precision_study
dense8_exp8_gr16) on the same prompt gives the same per-layer profile (L21 0.989 vs 0.987 device, L34 0.975 vs 0.971)
and last-token KL 0.496: the device prefill is at the precision bound of the weight formats.

Speed v0 (all ttnn, MoE as a per-expert matmul loop), 4096 tokens, 40 layers: 29.2 s (FPU util 0.0007); profile:
MoE 26.9 s, PLE 0.28 (host n-gram path), QSA 0.18, GR 0.17, GDN 0.10, CCL 0.09, inject 0.07.

Routed-experts kernel (kernels/prefill/pf_xp*, reads the decode Experts bank layout): random weights / routes, S 1024,
pcc 0.999999, gain 1.0001 on every chip; fp32 scatter + combine and bf16 RM scatter + combine the same. Kernel times
(ms per layer, random routes; tests/test_prefill_xp.py --time-S): S 4096: sorted 2.24, fp32 scatter 3.74 + combine
1.28; S 32768: sorted 11.4, fp32 scatter 22.3 + combine 8.3 (FPU floor HiFi4 2.75, kernel DRAM bytes 3.9 GB =
7.6 ms).
Device PLE lookup == host lookup bitwise (layer 1, S 1024); stream_after_ple pcc 0.999999.
Dense gather (decode Matvec -> standard TILE): byte-equal on all chips for gdn_in / gdn_out / sh_gu / qsa_qkv; ~175
us per call, fixed-cost dominated (6.9 MB at 79 GB/s, 0.56 MB at 6 GB/s).

Speed (40 layers, device QSA, device PLE lookup; tests/test_prefill_speed.py; one chunk unless noted):
| case | s | tok/s | FPU util | note |
|---|---|---|---|---|
| v0 4096 | 29.2 | 140 | 0.0007 | MoE per-expert matmul loop (26.9 s) |
| 4096, experts kernel (fp32 scatter), host PLE | 1.135 | 3610 | 0.018 | |
| 4096, RM slabs, device PLE | 0.771 | 5313 | 0.027 | |
| 4096, + in-kernel x rows, GR tail kernel, DRAM item tables | 0.702 | 5836 | 0.029 | |
| 4096, + inject kernel (current) | 0.702 | 5831 | 0.029 | |
| 32768, host PLE | 11.19 | 2929 | 0.015 | ple 1.78 s |
| 32768, device PLE | 6.69 | 4902 | 0.025 | |
| 32768, current | 5.72 | 5732 | 0.029 | |
| 2048 at 4096 context, host PLE | 1.27 | 1613 | 0.008 | cold host n-gram lookup |
| 2048 at 4096 context, before the inject kernel | 0.549 | 3730 | 0.018 | |
| 2048 at 4096 context, + inject kernel (current) | 0.513 | 3993 | 0.020 | |
Correctness of each step: tests/test_prefill_layer.py layers 0 / 1 / 3 pass the bars (stream_out >= 0.9999); the
experts-kernel variants are bitwise equal to each other (x rows in-kernel vs gathered, item tables in DRAM vs
runtime args). Resumed prefill (decode_P3000_T8, chunks of 1024, device QSA, slot 1): last-token KL 0.14, top-1
hit; GDN state worst pcc 0.975 (rec) / 0.959 (conv) at L34 (bf8 profile); DeviceState write -> import bitwise.
Dense weights from the decode tensors (tt/prefill_dense.py, gdn_in un-permuted exactly): layers 0 / 1 pass with the
same accuracy as the prefill cache.

Trace probe (tests/test_prefill_trace.py, GDN-layer pre-route segment, ~90 ops): eager 2.01 / 4.04 ms vs replay
1.72 / 3.98 ms at 512 / 2048 rows (host enqueue 1.95 / 2.14 ms), replay bitwise equal: dispatch overlaps device
time, so tracing pays <= 15% of this segment; not pursued.

Experts-kernel probes (tests/test_prefill_xp.py, PFXP_PROBE: no_w skips the weight reads, no_y the slab writes;
ms/layer, full kernel -> no_w / no_y / both): 2K 1.95 -> 1.90 / 1.96 / 1.87; 4K 2.26 -> 1.88 / 2.14 / 1.77;
32K 10.2 -> 7.7 / 7.9 / 5.7. At 2-4K the kernel is neither DRAM- nor write-bound: ~1.8 ms is the per-item
compute + x-row + sync chain (3 items per core, max), 9x the FPU floor; at 32K half is DRAM traffic.

L1 after prefill (serving: the decode stack re-parks its L1 at fixed addresses after a prefill call):
reduce_scatter takes use_l1_small_for_semaphores=True; all_gather puts its semaphores in L1_SMALL; the prefill
kernels use CBs only. tests/test_prefill_l1.py checks the L1 allocator view before == after compile / warm /
chunked calls (layers 0-3 incl. the device QSA stage).

## Options round 2 (Opts flags, off by default; QWEN4_PF_OPTS="a=1,b=1"; served chunk 8192, MoE sub-pass 8192)
| option | what | expected gain | measured |
|---|---|---|---|
| xp_split | experts kernel: reader = weights only, writer reads the x rows (PFXP_SPLIT) | 0.2-0.4 ms/layer at 4K | kernel 2.648 -> 2.324 ms (4K), 3.552 -> 3.505 (8K); bitwise equal |
| xp_wact | + routing weight applied to the activations before D, 8-tile untilized output groups (PFXP_WACT) | ~0.2 ms/layer | 2.324 -> 2.173 (4K), 3.505 -> 3.290 (8K); rel 2.9e-3 vs 2.1e-3 default, pcc 0.999996 |
| xp_shared | shared expert as bank slot 256 inside the experts kernel; gate sigmoid(x sh_gate) folded into the combine (PFC_SHG) | moe.shared 0.24 s -> ~0.08 at 32K | moe.shared 0.241 -> 0.081 s at 32K; pcc 0.999998 |
| gr_head | fused GR head kernel (pf_grh: 4 RMSNorms x (1+w), fp32 SFPU, n fp32 + n16 bf16) | GR 0.785 -> ~0.6 s at 32K | unit: Sl 2048 1.18 -> 0.68 ms, Sl 8192 4.39 -> 2.23 ms; Sl 1024 equal (0.62); n rel 6e-8 (ttnn 5.6e-4) |
| gr_mid | GR middle kernel (pf_grm: silu(d/4) -> h16, c = 2 sigmoid(d/4)) | small | equal to the ttnn path |
All five together (job pf_val2, HEAD 332d7242264): layer goldens 0/1/3 PASS (L0 stream_out rel 6.77e-3 -> 8.66e-3,
every sub-stage equal or better; per-option attribution pending), xp-src decode (257-slot bank) PASS,
test_prefill_l1 PASS. Speed: 32768 as 4 x 8192 5.047 -> 4.748 s (-5.9%); 4096 0.613 -> 0.578 s (-5.7%).
Profiled 32K default -> all five (s): gr 0.785 -> 0.764, moe.experts 0.675 -> 0.633, moe.combine 0.267 -> 0.257,
moe.shared 0.241 -> 0.081, rest equal (qsa 1.90, ccl 0.48, gdn 0.45, inject 0.34, moe.tables host 0.20, route 0.19,
moe.items host 0.15). At 4K gr got worse (0.113 -> 0.139): per-tile SFPU init churn in pf_grh; batched 4 tiles per DST
group (ac157208e22), remeasure pending.
Padding (S 200, Sp 256 vs 512, default opts): no stage differs by more than 5% rel (L0 stream_out 6.35e-3 vs
6.29e-3); real rows do not depend on the pad count beyond rounding (M-dependent matmul configs).

Experts kernel at 8K without traffic (no weight reads, no slab writes): ~2.0 ms, the same at 4K (1.97) and 8K
(1.99). Balance is not the cause: the item schedule on the L20 routes gives the busiest core 13 row tiles at 4K and
22 at 8K (HiFi4 FPU 0.47 / 0.80 ms; mean 0.38 / 0.72). A constant ~1.2-1.5 ms per call is left: host dispatch
(python plan, item table upload, descriptors) or a fixed device cost; the traced-replay probe splits the two.

## GDN long-context state defect (ttnn.transformer.chunk_gated_delta_rule, the prefill GDN op)
Symptom (generator agent): GDN state S after the 32768-token long prompt vs fp32, prefill-built L0 / L1 / L2 0.032 /
0.117 / 0.195 vs decode-built 0.0073 / 0.023 / 0.021; worst L0 head 2 (the slowest decay).
Cause: the scan's state decay S_new = (dl I) @ S + kdec^T @ v_new ran on the matrix engine, whose fp32 sources are
TF32 (the unpacker cuts the mantissa to 10 bits, truncating): every 32-token chunk cut S and dl (~1 on slow heads)
-> a systematic extra decay over ~1024 chunks. Not the bf16 carry between calls (S is fp32 there), not the WY
inverse, not the program (fused == phased), not the call length (1024 / 8192 / 32768 per call identical).
Evidence: tests/gdn_long_ref.py (CPU: layer-0 inputs + fp32 / bf16-qkv reference states), tests/gdn_tf32_emul.py
(CPU emulation of the scan's operand precision: exact 0, TF32 model 0.019 (head 2 0.025), S exact only 0.008, dl
exact only 0.012, decay term exact 0.0007), tests/test_gdn_long.py (device, op fed the reference inputs).
Fix (validated first as a patched op in a private tree; the op-test job was denied, so the live ttnn tree is unchanged):
prep packs dl - 1 (formed in fp32 DST); the scan computes ((dl - 1) I) @ S + kdec^T @ v_new in DST and packs it with
L1 accumulation onto the fp32 state in place (cb_S, never popped between chunks; a 1-tile push / wait on cb_s2 orders
the packs before the next chunk's reads); the writer reads the final state from cb_S after a 1-tile cb_final signal.
Shipped in the model folder (20795524c86, Opts.gdn_fp32_state, off by default until gated): tt/gdn_chunk.py runs the
op's prep prim (its dl is dropped), forms (dl - 1) I from g (sum per chunk, expm1, times an identity tile; ttnn ops in
fp32), then our copy of the phased scan (kernels/gdn_chunk, plain reader, no multicast) via generic_op with inline
kernel sources. Gate (job7): test_gdn_long stock vs ours, layer goldens 0/1/3, gengold P200/P3000, speed; then a1 long
and the prefill-built 32K state check; then flip the default. Upstream op fix: REPORT "What was not done".
| layer-0 S rel vs fp32 at 32K (device, op fed reference inputs) | stock | fix |
|---|---|---|
| all 8 heads (chip 0) | 0.0300 | 0.0040 |
| head 2 | 0.038 | 0.0022 |
| at 1K / 8K / 16K | 0.0085 / 0.0285 / 0.0206 | 0.0027 / 0.0033 / 0.0029 |
With the fix: layer goldens 0/1/3 pass unchanged; speed 32K 4.081 vs 4.083 s (gdn profiled 0.443 vs 0.445), 4K
0.569 vs 0.596 (all stages slower in that run; repeat pending). Numbers above are the patched op; the model-folder
copy is to be checked against them in job7 (bounds for the prefill-built 32K state: 0.007 / 0.023 / 0.021).
Model-folder copy, measured (job7, job8, job11):
- tests/test_gdn_long: 32K layer-0 S rel 0.0300 stock vs 0.00396 ours, the patched op's numbers exactly. Padded calls
  (S < Sp, garbage tile padding) and carried state: ours vs stock o rel 1.4e-3, (dl - 1) vs torch 1.4e-8.
- Layer goldens 0/1/3 pass. Layer 0 core_out rel is 2.1e-2 stock vs 5.5e-3 ours (S=2048 in 1024-token chunks,
  also padded); stream_out is unchanged.
- End to end, tests/test_gdn_state_long: the long_B1 32K prompt through Prefill layers 0..2, chip-0 S vs fp32.
  Stock L0 / L1 / L2 0.032 / 0.119 / 0.196 (the generator's prefill-built numbers). Ours 0.010 / 0.011 / 0.010.
  L1 and L2 are within their bounds; L0 is above 0.007, but stock is already 0.0158 at 2K (bf16 projections).
- Gengold --prefill-only, default vs ours: P200 mean KL 0.017 vs 0.039 (top-1 9/9 vs 6/9); P3000 0.37 vs 1.54.
  Single-position KL is dominated by amplified rounding: the same P3000 prompt gives 0.055 vs 0.304 by call chunking
  alone (see below). The arbiter is the multi-position a1 long score.
- a1 rescore (head agent, served prefill-built path, ref/accuracy_tt/p16_gdnfp32), long 32768-33066: KL mean 0.0576
  -> 0.0177 (p95 0.0564), top-1 87.63 -> 89.30 %. Bound 0.0162 / 96.42 %; decode-built context 0.0146 / 94.31 %. Code
  is unchanged (0.0130 / 98.42 %, every row passes). Default flipped on. The long bucket remains a defect: top-1 is
  5 pt below the decode-built context, from something past the GDN state of layers 0..2.
- Per-layer state at 32K: every GDN layer, chip-0 S vs fp32. CPU reference model, 40 layers, 2048-token chunks:
  scratchpad ref_gdn_32768_all.pt. Dumps: test_generator_accuracy --dump-state into ref/accuracy_tt/p16_decbuild,
  p16_pfbuild and p16_pfbuild_fp32.
  | layer | decode-built | prefill stock | prefill fp32 state |
  |---|---|---|---|
  | L0 | 0.0073 | 0.032 | 0.0101 |
  | L1 | 0.023 | 0.117 | 0.011 |
  | L2 | 0.021 | 0.195 | 0.021 |
  | L5 | 0.024 | 0.351 | 0.018 |
  | L10 | 0.014 | 0.366 | 0.016 |
  | L18 | 0.090 | 0.241 | 0.104 |
  | L25 | 0.132 | 0.344 | 0.159 |
  | L32 | 0.123 | 0.492 | 0.156 |
  | L38 | 0.073 | 0.348 | 0.078 |
  With the fp32 state, prefill-built / decode-built error is 0.48-1.38 over all 30 GDN layers (mostly 1.0-1.2;
  stock 3-25x); conv state vs decode-built goes from 0.08-0.36 to 0.02-0.13. No GDN layer is clearly farther from
  fp32 than decode-built. The remaining long gap is in the QSA caches (the QSA prefill agent's diff, against its
  fp32 cache reference) or in state the dumps do not hold (PLE context / conv).
- QSA (QSA prefill agent, d56912c08ab): prefill-built caches are as close to fp32 as decode-built at every layer.
- What a1 long scores: 298 of its 299 positions are decode steps over the built cache (only 32767 is prefill
  logits). Paired, vs fp32: 1024-chunk prefill-built vs decode-built differ on 20 vs 5 positions (p 0.004), 18 of the
  20 near-ties. Noise control on the same code, prefill as 512-row chunks (scratchpad run_c512.py, prefill_chunk
  512): KL 0.0159, top-1 278 / 299 (93.0 %); 512 vs 1024 differ on 15 vs 4 (p 0.019); 512 vs decode-built on
  8 vs 4 (p 0.39). The gap is rounding sensitivity at n=299 (REPORT known limits). Closed.
  Hours: ~2 (dumps, references, paired analysis).

### Handoff (prefill agent, 2026-12-05 ~11:30Z): gdn_fp32_state speed recovery, the fused port
Measured (tests/test_gdn_chunk_time.py, one chip's 8 heads per call, at 8192 tokens; 1024 in brackets):
| path | ms |
|---|---|
| stock fused | 0.94 (0.30) |
| stock phased | 2.10 (0.40) |
| ours total | 2.85 (1.60) |
| ours: prep prim | 0.86 |
| ours: (dl - 1) I | 0.27 |
| ours: scan, plain reader | 1.90 |
The cost of gdn_fp32_state (+0.22 s at 32K) is the phased structure (prep's DRAM round trip, no multicast) plus
host descriptor building.
Plan, approved (est 3-4 h, bound -0.23 s at 32K / -0.04 s at 4K): port the stock FUSED program into tt/gdn_chunk.py
with our kernels.
- Factory to mirror: ttnn/.../chunk_gated_delta_rule/device/chunk_gdn_fused_program_factory.cpp
  (create_descriptor). It is a ProgramDescriptor, so it maps 1:1 onto generic_op.
- Python helpers already bound in ttnn._ttnn.operations.transformer: chunk_gdn_fused_geometry (nv / np /
  placement / nbuf / pool share for grid, BH, NC, Vt), chunk_gdn_fused_placement (receiver / producer cores),
  chunk_gdn_fused_item_map (items per producer).
- MeshDevice.worker_core_from_logical_core packs the virtual coords. KernelDescriptor takes opt_level (Os for the
  prep reader) and common_runtime_args. The writer is on NOC_1 on Blackhole: the multicast rectangle is
  (bottom-right, top-left).
- Defaults: nbuf 2, unicast 1, posted 0, handoff_checks 0, tinv HORNER. Prep compute defines GDN_HOIST_RECONFIG=1.
  Defines: prep reader GDN_FUSED_PRODUCER=1, receiver reader GDN_FUSED_RECEIVER=1. 7 hand-off CBs plus u on the
  union core set; semaphores 0 .. kFusedSemValid + nbuf - 1 on the union, initial 0.
- Kernels to copy into kernels/gdn_chunk: reader_chunk_gdn_prep.cpp, compute/chunk_gdn_prep.cpp,
  writer_chunk_gdn_fused.cpp, the full reader_chunk_gdn_scan.cpp (receiver variant), chunk_gdn_fused_map.hpp,
  chunk_gdn_handoff*.hpp.
- In prep, pack dl - 1 formed in fp32 DST (the private-tree change, scratchpad gdn_fix.diff) so the scan's
  ((dl - 1) I) @ S + kdec^T v_new works without the dlm1 ttnn ops.
- Gate: ours_fused == ours_phased (test_gdn_long; the factory documents fused == phased bit for bit), the padded
  check, layer goldens, test_gdn_chunk_time, prefill speed. Opt-in (Opts.gdn_fused) until gated, then a separate
  flip commit. Board after gpqa198 (~14:30Z).
- Speed: 32K 4.018 -> 4.263 s (gdn 0.441 -> 0.659 profiled); 4K 0.565 -> 0.582 s. The cost is the plain, non-mcast
  reader and the (dl - 1) I tensor in DRAM: about 1.8 ms per layer-call at 8192.
Fused port measured (pf_gdnfused16b, 894b79e6c6f; Opts.gdn_fused, still opt-in):
- Accuracy: 32K S vs fp32 (test_gdn_long, layer 0) fused 0.00397 = phased 0.00396 (stock 0.0300); one 2048-token call
  fused vs phased o rel 4.2e-4, S 5.1e-4 (not bitwise: different program; gate 1e-2); padded / garbage-pad PASS; layer
  goldens 0 / 1 / 3 and padded PASS; model 32K state (test_gdn_state_long, 3 layers) L0 / L1 / L2 0.0101 / 0.0115 /
  0.0105 = the phased path's recorded numbers.
- Per call (test_gdn_chunk_time, one chip's 8 heads): 8192 tokens 1.593 ms vs phased 2.602 (stock fused 0.781);
  1024 tokens 0.776 vs 0.642 (fused SLOWER at short calls). So: dispatch fused only at or above the measured crossover
  (prefix caching makes most served calls short suffixes).
- Crossover (pf_gdnspeed18, test_gdn_chunk_time, ms phased / fused): 512 0.459 / 0.570, 1024 0.525 / 0.716,
  2048 0.764 / 0.812, 3072 1.026 / 0.952, 4096 1.359 / 1.098, 8192 2.587 / 1.564. Fused wins from 3072:
  gdn_fused_min = 3072.
- Prefill speed (pf_gdnspeed18, test_prefill_speed, all calls fused vs phased): 32K (chunk 8192) 4.235 -> 4.107 s
  (7738 -> 7978 tok/s, FPU util 3.92% -> 4.05%; expected -0.23 s, got -0.13 s); 4K 0.604 -> 0.581 s (expected
  -0.04, got -0.023); 1K suffix at ctx 8192 0.449 -> 0.493 s (slower, as the crossover says; with min 3072 that call
  stays phased). Flipped (gdn_fused True + min 3072) in its own commit, 8cf91218aed (swe100 pinned to 69ab8274e74;
  QWEN4_PF_OPTS=gdn_fused=0 reverts); the first post-swe100 served_check runs on it (fail: revert first).
- Gate design lesson: test_gdn_state_long's L0 bound (0.007) fails for the shipped phased path too (0.0101, bf16
  projections, PRECISION.md), so a new GDN path is gated on equality with the shipped path's numbers (fused vs phased),
  not on that absolute bound; the bound itself stays unchanged.
- Further GDN-prefill precision levers: none worth building (L21 CPU emulation, 32K long prompt, S rel vs fp32: shipped
  0.0094, fp32 projection / conv outputs 0.0087, fp32 chunk core 0.0093; the error is the x bf16 / in_proj bf8 inputs,
  shared with decode; the deep-layer prefill vs decode state gap comes in with the layer's input stream). Details:
  PRECISION.md (f3512bb3b1f).
- The first attempt (pf_gdnfused16) failed at its first step on ttnn.CoreType.Worker (no such member): the reason for
  tools/ttnn_names.py (static name check before any device job).
Chunk invariance (tests/test_chunk_inv.py, long_B1[:2048], 512 vs 1024): rounding, not a defect.
- L0 is bitwise equal through blk.y. The first difference is stream_mid after the reduce-scatter (rel 2.6e-4) on
  rows whose chip changes with the chunk size (token-split rows).
- MoE top-k near-ties then flip (49 rows in L0, 139 in L1) and amplify the difference through the layers (40-layer
  logits pcc 0.957 at 3000 tokens).
- PLE n-grams are bitwise equal at chunk starts.
- S vs fp32 is the same for chunks 512 / 1024 / 2048 (L0 0.0158, L1 0.044, L2 0.0276).
Hours: est 3-4, actual so far ~6.5 (model-folder copy ~1, gate and diagnosis ~1.5).

### Served prefill: GDN state hand-off (generator agent; d3ae565c872 opt-in, eb017777ead default)
Served profile (QWEN4_PREFILL_PROFILE, B=16): the prefill program is 0.40-0.57 s per call with no compile; a fixed
~1 s per call was Prefill.write_gdn_state (1.05 s) and ~1 s per continuation chunk import_gdn_state (1.07 s), almost all
the Python loops in conv_to_records / records_to_conv. The generator now does one device concat, one read,
precomputed index gathers and one upload; S stays a device fp32 copy. Bitwise equal to write / import_gdn_state on
every call at B=8 (continuation chunks, prefix hit); served checks pass at B=8 / 16. Write 1050 -> 7 ms, import 1070 ->
12-15 ms; served prefill call 1.75 -> 0.70 s (169 tokens), 1.85 -> 0.79 s (2048), continuation chunk 2.95 -> ~0.85 s.
Left per call: restore_l1 ~0.285 s and the prefill program. prefill.py's functions stay as the reference.

### Experts kernel: weight reads overlapped with the math (Opts.xp_gus, PFXP_GU_STREAM; opt-in until gated)
The host is not the gap (pf_val3, traced replay vs eager): 4K traced 2.30 ms vs eager 2.61, 8K 3.21 vs 3.52. The device
time is the no-traffic time plus the DRAM time: 8K 1.59 + 1.68 = 3.27 ~ 3.21 (4K 1.06 + 1.05 = 2.11 ~ 2.30). Cause:
per item, compute waits for the expert's whole GU (512 tiles) before its first matmul, and the reader issues GU in bank
order with one barrier. Change: GU read in K order and pushed per 16-K-tile chunk, D pushed per bank; the item's first
row tile waits for each chunk / bank as it reaches it. The math order is unchanged, so it is bitwise equal
(test_prefill_xp: gu_stream_equal).
Expected (est 1 h): 8K pass 3.21 -> ~2.2 ms (-1.0 ms x 160 calls = -0.16 s at 32K), 4K 2.30 -> ~1.6 (-0.03 s). Bound:
the DRAM floor (1.68 / 1.05 ms); the next item's GU still waits for the CB (no double buffer: L1).
Measured (pf_gdnfused16b, test_prefill_xp, golden routes): bitwise equal (gu_stream_equal True) but NOT faster:
4K 2.085 -> 2.131 ms, 8K 3.063 -> 3.156 ms (no-y probe 1.591 -> 1.754 / 2.286 -> 2.551). The default split + wact
path already overlaps most of the weight reads (no-traffic 1.59 ms of 2.085), and the per-chunk barriers cost more than
the residual overlap gains. Rejected: Opts.xp_gus stays off (code kept as an option). Est 1 h, actual ~1 h.

## Roofline per run_spec prefill length (pf_roof, HEAD 345dc451d08, one chunk, device PLE, all defaults)
FPU floor: tools/roofline.py (busiest chip, 110 cores, 1350 MHz, HiFi2; the Floors table above). Time by part: a
profiled run (device sync per stage, so the parts sum above the unprofiled total).
| length | s | tok/s | FPU floor s | FPU util | profiled s |
|---|---|---|---|---|---|
| 4096 | 0.635 | 6447 | 0.0204 | 0.032 | 0.807 |
| 32768 | 4.745 | 6906 | 0.166 | 0.035 | 5.605 |
| 1048576 | not supported | | 6.45 | | |

Gap by part at 32768 (s, profiled | floor s | x floor):
| part | s | floor | x |
|---|---|---|---|
| QSA (10 layers; qsa_prefill.py, QSA partner) | 1.759 | 0.025 (proj 15.4 + attn 8.8 + indexer 1.1 ms) | 70 |
| MoE routed experts: kernel 0.827 + x/tables 0.372 + combine 0.261 | 1.460 | 0.054 | 27 |
| GR (2 per layer) + inject | 0.922 | 0.019 | 48 |
| GDN (30 layers: projections + core) | 0.489 | 0.060 | 8 |
| CCL (all-gather x, reduce-scatter y) | 0.438 | - | |
| MoE router + top-8 (device) + shared expert | 0.394 | 0.008 | 50 |
| PLE (layer 1) | 0.068 | - | |
At 4096: experts path 0.255, GR + inject 0.177, QSA 0.129, GDN 0.080, CCL 0.067, router + shared 0.064, PLE 0.013.
1048576 is not supported (prefill chunks up to 8192 + QSA paged cache; the 1M context is a decode-only run_spec item).

## 32K FPU-util breakdown (2026-12-05, CPU-only: from the newest profile at today's defaults)
Source: pf_gdn7 (ec42d2f5a00, test_prefill_speed --len 32768 --chunk 8192 --ple dev --prof, gdn_fp32_state=1 = today's
default): unprofiled 4.263 s (today's base: 4.235 s, pf_gdnspeed18), profiled 4.995 s (device sync per stage, so parts
sum above the plain run; scale x0.85 for unprofiled shares). FPU floor 166 ms (Floors table): util 3.9%.
GDN core split from test_gdn_chunk_time (8192-token call, one chip): phased 2.587 ms x 4 chunks x 30 layers = 0.31 s.
| stage | profiled s | FPU floor ms | x floor | what is in it |
|---|---|---|---|---|
| QSA (10 layers) | 1.411 | 25.3 (proj 15.4, attn 8.8, indexer 1.1) | 56 | SDPA dense masked ~47%, select + mask ~23%, cache writes + K/V gather ~12%, proj + o_proj ~9%, scores ~6% (per-op shares from the 32K one-shot QSA op table) |
| MoE experts path | 1.142 | 54.2 | 21 | kernel 0.557 (half DRAM: every item reloads its expert's weights), combine 0.220, host tables 0.188, host items 0.141, xrm 0.036 |
| GR (2 per layer) + inject | 0.942 | 19.2 | 49 | GR 0.676 (head / mid / tail kernels + ttnn norms, glue, 2 matmuls), inject 0.266 |
| GDN (30 layers) | 0.659 | 59.5 | 11 | core 0.31 (floor 5.1: 61x; fused at 8192 -> 0.19) + projections / conv / norm / gate 0.35 (floor 54.4: 6.4x) |
| CCL (all-gather x, reduce-scatter y) | 0.478 | - (no FPU) | | ~200 MB/chip/layer at 32K (2 ops x 3/4 x 32768 x 2048 x 2 B) -> ~17 GB/s effective; stock ttnn ops |
| router + top-8 + shared expert | 0.254 | 7.9 | 32 | route 0.176, shared 0.078 |
| PLE (layer 1) | 0.079 | - | | |
Dense projections are inside the rows above: GDN projections ~6x, QSA proj + o_proj ~6x (12 vs 1.9 ms/layer one-shot),
the shared expert inside the experts kernel; they are the closest stages to their floors. The gap is everything else.
Top fixes (bound = the stage at ~2-3x its floor, unprofiled seconds at 32K; hours by the speed-skill table):
| # | fix | bound | est h |
|---|---|---|---|
| 0 | gdn_fused + min 3072 (built, gated; flip after swe100) | -0.13 (measured) | 0.2 |
| 1 | MoE: device routing plan (tables / items built on device from the device top-8, no host round trip) + experts kernel items grouped per expert so each expert's weights stream once per chunk (32K: ~7.6 ms of bytes) + combine folded into the kernel's write-back | -0.6 (tables + items 0.33, kernel 0.557 -> ~0.2, combine 0.22 -> ~0.05) | 5-7 |
| 2 | GR + inject as one program per GR (norms, both matmuls, tail, inject; x stays in L1 per row block) | -0.6 (0.94 -> ~0.15-0.3; floor 19 ms) | 5-6 (new fused kernel ~2.5-3 + gates) |
| 3 | QSA: flash-style SDPA reading the selection bits directly (no dense mask, no mask build) + a pooling / paged K-V read in place of the gathers | ~-0.25 (mask build + gathers + kc pooling ~30 ms / layer one-shot; SDPA itself stays at its softmax / DEST limit, REPORT not-done) | 8-12 (designed earlier, est 8-12) |
Also: CCL overlapped with the GR / GDN projections (own fabric kernels; bound -0.4, ~4-8 h); the opt-in SDPA
fp32acc / exp-approx switches (32K SDPA 57.5 -> 36 ms/layer, ~-0.15 s) are accuracy-for-speed and need KL first.
With 0-3: ~4.2 -> ~2.6 s at 32K, FPU util ~6%. Past ~10% needs every stage within ~3x of its floor, i.e. the
prefill layer as one fused program per layer type (the decode MK design), not per-stage kernels.
To refine after swe100 (one ~10 min job): op-level split inside GR and the GDN projections (--prof stages are coarse).
Fix 1 re-scoped (2026-12-05 ~16:30Z, after reading the code): at the served 8192-token chunks an expert averages 8 row
tiles (items hold <= 12), so its weights are already read once per chunk (215 MB / chip / call, ~0.42 ms): no grouping
gain. The combine is a cross-core reduction of each token's 9 rows (not foldable into the experts kernel), at ~2x its
DRAM bytes: <= -0.1 s. The experts kernel is bytes-bound, not FPU-bound: per 8192-token call ~820 MB / chip (x rows read
once per expert 302 MB, weighted slab writes 302 MB, weights 215 MB) = 1.6 ms at 512 GB/s, 2.2 ms at the ~380 GB/s of
110 readers, vs FPU 0.8 ms at HiFi4; measured 3.5 ms profiled: bound without precision trades ~-0.08 s at 32K. Built
instead: (a) moe_overlap, bound ~-0.2 s at 32K, and (b) moe_dev_plan (no host tables / items / uploads; helps the short
served suffix most: the host plan is ~13% of a 2K suffix at 4K context), bound beyond (a) ~0.15-0.25 s at 32K.
- (a) moe_overlap REJECTED (pf_moeovl21, 52c203997b9, 2026-12-06 02:18Z): logits bitwise equal in every case, gain
  within noise: 32K 3.901 -> 3.882 s, 4K 0.567 -> 0.562, 2K suffix at ctx 8192 0.519 -> 0.517, 1K suffix 0.438 ->
  0.451 (reps spread ~0.01-0.02 s). The host top-8 wait is not on the critical path at these sizes (pf_prof23: moe.route
  0.181 s at 32K is mostly the device topk + read, not the host). Stays off; the code stays opt-in.
- (b) moe_dev_plan NOT flipped (pf_moeplan21b, 2026-12-06 05:48Z, same-snapshot baselines): plan == host tables /
  items bitwise (12 upload cases uint32 / uint16, 2 topk + all_gather cases); logits bitwise equal everywhere. Speed:
  2K suffix at ctx 8192 0.509 -> 0.471 s (-0.035, > 2x spread), but 32K 3.857 -> 5.32 / 5.68 s (+1.5-1.8 s) and the
  1K suffix 0.433 -> 0.526 / 0.674 / 0.678 s, slower each rep. The plan kernel alone is no faster than the host plan
  (Sp 8192: 2.44 vs 1.22 ms; Sp 1024: 1.12 vs 1.03 ms). Lead (not debugged): the dev path allocates per call
  (ttnn.empty table, weight upload, all_gather output); the growth over reps points at DRAM fragmentation or queue
  serialization. Stays opt-in.
- GR fix 2 step A gr_inj NOT flipped (pf_grinj22, 2026-12-06 ~06:45Z, same-snapshot baselines): folded head r / n /
  n16 == inject + head bitwise; logits bitwise equal (1K, 32K, 4K, 2K suffix). Kernel: folded head vs inject + head
  3.634 vs 4.005 ms (Sl 8192), 1.004 vs 1.153 ms (Sl 2048). Model: 32K base 3.886 / 3.907 s vs 3.823 / 3.957 s (no
  gain beyond noise); 2K suffix at ctx 8192 base 0.531 / 0.539 / 0.526 vs 0.509 / 0.505 / 0.513 s (-0.023 s, 1.8x the
  0.013 s base spread: under the 2x flip bar). Stays opt-in. A reps-6 re-measure (job pf_grinj25) did not get board
  time before the release check.
- Not run (no board time before the release check): pf_abscuts24 (tests/test_prefill_abs_cuts.py, abs_cuts stays
  off: CPU cut-rule check only) and pf_qsalong17 (256K / 393K long-path checks and the 393K prefill time; existing:
  128K long == in-L1 bitwise, pf_qsalong20).
- Op-level profile (pf_prof23, d3cb7c9d01c; 32K plain 3.882 s, profiled 5.035 s): qsa 1.213, moe.experts 0.554, ccl
  0.476, gr.head 0.302, inject 0.262, gr (tail) 0.250, gdn.core 0.227, moe.combine 0.217, moe.tables 0.185, moe.route
  0.181, gdn.conv_gates 0.144, gdn.in_proj 0.143, moe.items 0.135, gr.w_down 0.132, gr.w_up 0.130, gr.mid 0.099,
  gdn.norm_gate 0.082, ple 0.080, moe.shared 0.079, gdn.out_proj 0.073. 2K suffix at ctx 8192 (plain 0.521 s, profiled
  0.620): moe.experts 0.080, qsa 0.075, gr.head 0.044, moe.tables 0.041, ccl 0.038, inject 0.036, moe.items 0.034.
  GR step B bound from it (gr.w_up + tail 0.38 s at 32K, of which the u round trip and n rewrite): ~-0.1 s, as
  estimated; not built (board window).

## Op table (ms per layer, profiled with a device sync per stage: 32768 tokens one chunk | 2048 at 4096 context)
| op | 32K | 2K | floor 32K | why not fused / next |
|---|---|---|---|---|
| QSA (10 layers; partner's tt/qsa_prefill.py) | 176 | 6.0 | 2.4 | QSA partner |
| MoE route: router matmul + logits readback + host top-8 | 24.6 | 1.2 | 0.2 | host routing needs the logits (host top-8 on the logits: 8.5 ms at 32K); next: device top-k candidates |
| MoE experts kernel (x rows in-kernel, weighted bf16 RM scatter) | 21.4 | 3.5 | 2.75 FPU / 7.6 bytes | each item reloads its expert's 835 KB (no double buffer: L1); small S is weight-latency bound |
| MoE tables + RM activations (host scatter tables, uploads, to_layout) | 8.6 | 1.7 | ~0.3 | host plan per sub-pass of 8192 tokens |
| GR (2 per layer: 4 rms_norm + glue + 2 matmuls + tail kernel) | 17.9 | 2.1 | 0.48 | head (norms, n16) still ttnn ops; a fused head kernel is next |
| GDN (30 layers) | 16.2 | 1.3 | 1.8 | in_proj, conv, chunk rule, norm, gate, out_proj as ttnn ops |
| CCL (all-gather x, reduce-scatter y) | 10.9 | 1.0 | | ttnn all_gather / reduce_scatter, Linear |
| inject (2 per layer) | 7.1 | 0.8 | ~1 | now one in-place kernel (pf_inj, default); 2K profile 0.051 s total (was 0.08) |
| MoE shared expert | 6.5 | 0.5 | 0.2 | 4 ttnn ops |
| MoE combine kernel | 6.4 | 0.8 | ~2 | |
| PLE (layer 1 only, per chunk) | 66 | 10 | | |

## Short-prompt TTFT on the release config (speed agent, 2026-12-07)
Served, p06t04, 8 seats, decode buckets, async read, prefix caching, max_model_len 262144, pool 563200, KV_LATE +
PRESCALE; lone request after a 4-user wave (bucket switch included), TTFT median per prompt length (tools/ttft_short.sh):
| job | levers | 128 | 150 | 699 |
|---|---|---|---|---|
| rel_base | none | 0.466 | 0.484 | 0.494 |
| rel_lazy | lazy CB rebind (QWEN4_RESTORE_LAZY_CB) | 0.406 | 0.422 | 0.443 |
| rel_dplan | + moe_dev_plan | 0.362 | 0.375 | 0.382 |
| rel_stack | + gr_inj + descriptor cache (QWEN4_PF_DESC_CACHE, tt/pf_desc.py) | 0.243 | 0.256 | 0.282 |
All four served_check ALL PASS (batched_equals_solo the known limit). Lazy: restore_l1 82 -> 11.7 ms, bucket switch 88
-> 16 ms. Descriptor cache: last-token logits bitwise equal on vs off. dplan on longer prompts (dlong_off -> dlong_on,
lazy + desc): 4K 0.875 -> 0.817 s, 32K 4.411 -> 4.302 s, 32K cached prefix + 1K suffix x12 0.433 -> 0.394 s, flat per
rep. Same levers on p05t02 (512K, CI stack): base 0.489 / 0.521 / 0.538 s, gr_inj alone 0.485 / 0.506 / 0.524 s.
What is left at 150 tokens (pf_opcount2, offline 0.264 s): host-bound, 8107 ttnn calls; generic_op 609 calls 96 ms,
to_torch + from_device 329 each 48 ms, from_torch 12 ms, matmul 9 ms, slice 8 ms. QWEN4_DRAM_PEAK=1 (fit scripts) makes
this ~2.5x slower: do not read TTFT from fit runs.

## Hours (estimated vs actual per attempt)
| attempt | est h | actual h |
|---|---|---|
| reading + design + interface | 1.5 | 1.5 |
| v0 weight cache + pipeline + tests, first correct layer, full 40 layers vs goldens | 4 | 5.5 |
| routed-experts kernel on the decode bank layout (v1 tiles, v2 L1-resident expert) + relayout gather | 2.5 | 2.5 |
| MoE scatter writer + fp32 combine kernel, pipeline wiring, sub-passes | 1.5 | 2 |
| RM bf16 weighted slabs + tilizing combine (srcA reconfig bug found by the layer test at Sp 1024) | 1 | 1.5 |
| PLE on device (decode table, all-gather + row select), 9-row conv windows | 1 | 1 |
| decode-weight reuse: experts bank (xp_banks), dense gather + exact column un-permute | 1.5 | 1.5 |
| trace probe + DRAM item tables for the experts kernel | 1.5 | 1.5 |
| in-kernel x rows (PFXP_XRM) + GR tail kernel + dense-from-decode wiring and tests | 2.5 | 3 |
| inject kernel, experts-kernel probes, L1-after-prefill fix + test | 1.5 | 1.5 |
| experts split + wact (reader/writer split, weights on activations) | 1.5 | 2 |
| xp_tables (one sort, int16 stable) + shared expert as slot 256 + gated combine | 1.5 | 1.5 |
| GR head kernel (pf_grh) + GR middle kernel (pf_grm) + tests | 2 | 2.5 |
| validation jobs, pad-count question, test fixes (bucket head=True, layer --bucket) | 0.5 | 1 |
| GR head batching (G=4), per-option attribution, defaults flip, warm continuation probe | 1 | 1.5 |
| GDN 32K state defect: references, emulation, op kernel fix, device validation, model-folder copy, chunk invariance | 3-4 | ~6.5 (open) |
| GDN fused port (gdn_fused: stock fused structure with our kernels, dl - 1 in prep) | 3-4 | ~3 (2 CPU + 2 device jobs, one lost to a bad enum name) |
| experts GU / D stream (xp_gus) | 1 | ~1 (rejected: bitwise equal, not faster) |
| MoE fix 1a: moe_overlap (non-blocking top-8 read, device work queued before the host wait) | 1-1.5 | ~0.9 (rejected: bitwise equal, gain within noise) |
| MoE fix 1b: moe_dev_plan (PfPlan kernel, host mock == host tables / items bitwise) | 4-5 | ~2 (not flipped: 32K +1.5 s, 1K suffix degrades per rep; 2K suffix -0.035 s) |
| MoE fix 1c (experts kernel efficiency): bounded on paper, not built (DRAM-bound: ~820 MB / chip / 8192-token call) | 0.3 | 0.3 |
| warm bucket cap (test_generator_accuracy max_seq_len 4096) | 0.3 | 0.3 |
| GR fix 2 step A: gr_inj (inject folded into the GR head, PFGH_INJ) | 2 | ~1.2 (not flipped: bitwise, 2K suffix -0.023 s under the 2x-spread bar, 32K in noise) |
| op-level profile marks (gr.* / gdn.*) + profile job | 0.3 | 0.3 |

## QSA prefill attention (owner: QSA prefill agent; tt/qsa_prefill.py, tt/qsa_prefill_weights.py, kernels/prefill/qsa_pf_*, tests/test_qsa_prefill.py)
- Call: `QsaPrefill(mesh, state)(L, x, slot=, pos0=, S=)` (or `qsa_prefill(L, x, slot=, pos0=, S=, state=, weights=)`),
  x [1, 1, Sp, 2048] bf16 TILE replicated -> this chip's o_proj partial [1, 1, Sp, 2048] bf16 (q heads 4c..4c+3, gate
  applied; the caller sums the 4 partials). Writes user `slot`'s kv / kc / tail of layer L in the decode layouts
  (qsa_stage.py; qsa_ref.prefill_user contract) through state.bt and reads tokens < pos0 from the same caches, so
  chunked prefill and prefix reuse are the same call (the previous chunk's open group completes inside the call).
- Weights: per-chip [2048, 3200] (q | gate | k | v of KV head c // 2 | indexer q | indexer k) + o [1024, 2048], bf16 or
  bf8 (`wdtype`), own cache (qsa_prefill_weights.py), or (dense_src = {L: {"qsa_in", "qsa_out"}}: the decode Matvecs)
  gathered per call from the decode copies through tt/prefill_gather.py into a one-layer scratch ([2048, 3200] +
  [1024, 2048] in the decode dtype). The decode column order (per head q_h | gate_h, then k, v, iq | ik) maps to the
  one above by whole tiles in the gather table. DRAM per chip: own bf16 copies of the 10 QSA layers ~173 MB (bf8
  ~92 MB) vs the scratch ~9.2 MB + tables.
- Shapes (no program compiles after warm-up): every shape of a call is a function of (Sp, Tc). Sp is the row bucket
  of x, Tc = ctx_bucket(pos0 + S, Sp) is the context bucket: powers of two 128 .. 8192, then multiples of 8192, and
  >= Sp. K / V rows >= T are zero and always masked. The mask has Tc columns, the score row stride is Tc / 4, and
  the selection / score CB sizes follow from Tc. The indexer raw rows are fixed at Sp + 128. The kc tile rows are
  built by row copies into a fixed [Sp / 4 + 64, 128] buffer, with no ng / e0 shaped slice / concat / pad. Scores are
  computed whenever the bucket can hold sparse rows (the kernel skips the tile-rows that have <= 512 groups).
  Copies launch even on empty tables. `QsaPrefill.warm(L, slot, buckets, max_ctx)` makes one zero-activation call
  per (Sp, Tc) pair: 40 calls for the buckets 128 .. 8192 at 32K, 112 at 128K. `release()` frees the chunk plan.
- Program per call:
  1. x @ W (ttnn.linear, fp32 out).
  2. qsa_pf_pro (one program, tile-row per core): per-head RMSNorm(1 + w) + partial RoPE in fp32 SFPU; q -> bf16
     [1, 4, Sp, 256], k | v -> bf16 cache rows, indexer q -> fp32 [1, 4, Sp, 128].
  3. qsa_pf_copy (list-driven DRAM page copies): kv rows into the paged cache; old tail rows in, new tail out; the
     compressed keys of the completed groups (ttnn mean / RMSNorm / RoPE over the raw indexer keys, fp32 -> bf16) as
     whole kc tile rows, the partly filled first tile row read back first.
  4. qsa_pf_copy gather of the user's K / V rows 0 .. T-1 into a dense [Tp, 512] bf16 tensor.
  5. Per query chunk (rows with an additive mask <= 512 MB: 4096 at 4K, 8192 at 32K):
     qsa_pf_score: indexer scores of the sparse tile-rows straight from the paged kc cache (4 heads x 4 K-tiles HiFi4
     matmuls, relu, head sum, 1/sqrt(128) in fp32 DST), rows written ROW_MAJOR [n, Gp] fp32;
     qsa_pf_selt: per row the exact top-512 (16-bit digit histogram, then 8 + 8 bits among the threshold bin's
     candidates, then the tie scan: ties -> lower group index), then the additive mask written directly as bfp8_b tiles
     (0 / -2^99; tiles past every row's position are one constant tile);
     ttnn SDPA (q bf16, K / V bf16, scale 1/16, mask, block map, q 128 / k 128 chunks, HiFi2, fp32 acc);
     * sigmoid(gate) -> o_proj.
- SDPA trap: `attn_mask_block_map` is IGNORED (every block streamed) when SDPA's K/V chains win (< ~40 % of the blocks
  masked, e.g. a later query chunk against the whole context). Mask tiles outside the map are then read: the mask must
  be complete. (Cost us wrong chunked output until found.)
- Why dense masked attention (not gathered sparse): the union of the selected groups over B consecutive queries is
  (golden 4K, layers 3 / 19 / 39) 513 at B = 1, ~690 at 4, ~775 at 8, ~850 at 16, ~905 at 32 of ~1000 groups. A
  gather per query block reads most of K / V anyway and a per-query gather is bandwidth-bound far above the floor.
  The dense causal FLOPs at 32K (~7 ms ideal per layer) are ~8x the sparse floor (0.88 ms); that is the price of v1.
- 32K block occupancy (fp32 reference selections on the real 32K long_chat prompt, all 10 QSA layers;
  tests/qsa_block_occupancy.py -> ref/qsa_block_occupancy_32768.json): non-empty fraction of the causal (q x k)
  blocks 32x32 0.73-0.84 (mean 0.79), 64x64 0.94, 128x128 0.993 (why SDPA's block map gains nothing); union of
  selected tokens per 128-query block 10.9K (vs 16K causal on average, 2.8M tokens / layer), per 32-query block 7.8K.
  Bounds per chip (1 kv head, K+V 1 KB / token, 512 GB/s): block-sparse 32x32 SDPA ~0.79 x 65.8 = ~52 ms; per-query
  gather 69 GB = 134 ms DRAM floor (rejected); per-128-query-block union gather 2.9 GB = 5.6 ms + 4.7 ms FPU ideal.
  The stock SDPA already reads K/V once per KV head (non-causal calls always use the K/V forwarding chains, keyed by
  KV head), so folding the 4 q heads into the sequence gains nothing; its no-mask full run (79.5 ms, ~55 TFLOP/s) is
  compute / chain lock-step limited, and the lock-step chains are why the block map is ignored.
- Stock SDPA knobs at 32K (qsa_pf_sdpa, SDPA ms, base 65.6): q / k chunks (256,256), (128,512), (256,512), (512,256),
  (64,512), (512,512) do not fit (the op's static CBs need 1.7-4.2 MB of 1.57 MB L1 with d = 256 and a provided mask);
  query rows per call 4096: 79.1, 2048: 73.9; opt-in QSA_PF_KSLICE (K / V / mask cut to the chunk's last key): 57.4
  (layer 143.8 -> 136.3 ms; not default: the cut width depends on pos0, warm does not cover it).
- SDPA compute limit (qsa_pf_sdpa2 / qsa_pf_sdacc, 32K, K/V cut, SDPA ms 57.4): LoFi 51.9, bf16 DEST 36.4, exp approx
  36.7, both 36.4; bf16 DEST without the cut 45.2. With fp32 DEST the op runs its legacy compute-bound kernel; the
  softmax / DEST path is the limit, not the FLOPs. Accuracy vs fp32 (random 32K in 8K chunks vs the oracle: rel err;
  golden 4K layer 3: attn_out / y pcc): default 1.41e-2, 0.999982 / 0.999972; bf16 DEST 2.49e-2 (1.77x), 0.999819 /
  0.999756 (3.2x); exp approx 2.18e-2 (1.55x), 0.999959 / 0.999943 (1.5x). Opt-in switches QSA_PF_SDPA_FP32ACC=0 /
  QSA_PF_SDPA_EXPAPPROX=1; exp approx (within 2x of the stock error) sent to the a1 whole-model rescore, default only
  if a1 holds. a1 (gen_acc_qsaexp, p16_qsaexp, with gdn_fp32_state): short texts all within bounds (16-token
  prefills: barely exercise it); long 32K-64K prefill-built KL mean 0.0177 -> 0.0158, p95 0.0563 -> 0.0594, top-1
  89.3 -> 94.0 % (bucket noise ~6-10 positions: chunking alone moved it 89.3 -> 93.0). No regression, but long is
  still flagged (the gate's bound tightened with the assistant-only scored set), so it stays opt-in until the pooled
  long + long2 rescore settles the bucket. Settled: default "1" since 2f7ba3aa5cf (coordinator-approved; strict A/B
  reasoning / agentic pass; long2 prefill-built 0.0066 / 96.77 % vs bound 0.0273 / 95.57 %; long + long2 pooled
  0.0083 / 96.25 % vs 0.0137 / 96.04 % ok; long alone 93.98 % stays flagged, n 299); =0 restores. Open: the random 32K case fails the strict kc check on one value near 0 (kc[6152, 13] 4.768e-7 vs
  4.694e-7, 7e-9 abs, all chips and settings alike): RoPE cancellation in the ttnn kc path whose 1/rms is not
  exported (the k path's two-step check is not yet done for kc); the 8K suite passes.
- Plan (c) HELD (REPORT not done): the custom kernel would meet the same softmax / DEST limit at fp32 accumulation.
  As designed, chosen by bound (est 8-12 h): a fused causal flash kernel, the selection bits (the split's gathered bit
  rows, 1 KB / row) applied in-kernel instead of mask tiles, one K/V read serving the chip's 4 q heads, L1 sized for
  d = 256 without a mask CB. Expected SDPA + mask 57-66 + 16 ms -> ~15-20 ms per layer at 32K (7 ms FPU ideal at
  35-45 % of peak: an assumption). (b2) on top of it: skip unselected 4-token groups of each 128-query block's union
  (2.8M tokens / layer, 0.68 of causal): expected another ~30 % of (c)'s FPU time.
- Range: tested to 32K. The scores / mask are per query chunk, selt's L1 scratch holds 2 x gmax x 4 B keys / candidates
  (gmax = groups < 64K), so ~200K context fits the selection; the dense SDPA is O(T^2). 1M is NOT supported by this path:
  it needs per-query-block gathers of the selected groups into L1 slabs + a sparse flash kernel, and an SFPU-prefiltered
  selection (RISC radix alone ~4.7 s / layer at 1M). Estimate with those unbuilt kernels: 2-3 s per QSA layer at 1M vs a
  0.145 s QSA floor.

- 32K QSA caches, prefill-built vs decode-built vs fp32 (long_B1 prompt, all 10 QSA layers; fp32 reference caches
  ref/qsa_cache_ref_32768.pt from tests/qsa_block_occupancy.py --save-caches; tests/qsa_cache_diff.py; logs
  qdiff_stock / qdiff_fp32 in the QSA agent's scratchpad). Mean per-token rel error of k vs fp32 (KV head 0):
  decode-built L3 0.012 (flat over 0-32K), L19 0.096, L39 0.187; stock prefill-built (GDN stock) L3 0.017 in the first
  4K -> 0.183 in the last, L39 0.316; prefill-built with gdn_fp32_state L3 0.012, L19 0.096, L39 0.186, flat over
  position, v and kc alike, both KV heads; the first 32 tokens of each 2K / 8K chunk no worse than the mean. So with
  the GDN fix the prefill-built QSA caches are as close to fp32 as the decode-built ones at every layer and position:
  the remaining long-bucket gap is not in the QSA cache state.

### Long contexts (> 172032): QSA_PF_LONG (opt-in until gated; owner since 2026-12-05: prefill agent)
The served context was capped at 172032 by the selection / mask programs' L1 scratch (2 x scr < 1200 KB, scr ~ 12 Gp
+ 88 KB) and, past Gp 65535, by uint16 digit-histogram counters (a crowded bin, e.g. relu zeros, would wrap) and the
gmax < 65536 asserts. QSA_PF_LONG=1 (qsa_pf_selt2.cpp -DQSA_PF_LONG, split path: mode 1 + mode 2): each score row is
streamed from DRAM in chunks of 8192 groups (double-buffered) through the same passes (uint32 hi-digit histogram;
candidates kept while <= 8192, else prefix-filtered passes over the stream; tie scan; bit words written per chunk);
mode 2 loads the 32 rows' bit words per 256-word window. Scratch 318464 B per RISC at any context; the same keys,
digits and tie rule, so the same selection and mask.
- CPU check of the kernel source itself (host mock of the dataflow API, scratchpad selemu): long == in-L1 bitwise
  (selection words, bit rows, every mask tile) at Gp 20480 over 5 score patterns (normal, relu-sparse = candidate
  overflow, heavy ties, one hi-digit bin, negative zeros) x 4 row lengths; a tie-rule mutation is caught. Score-row
  DRAM reads 3x the in-L1 path (6x on the overflow path).
- Not covered (asserted): mode 0 (unsplit; the served path always splits: Sp buckets are multiples of 128) and the
  row-major _select (mask_tiles=False; no caller).
- DRAM: QSA's per-chunk transient per chip is scores [n, Gp] fp32 + mask [n, Tp] bfp8_b = n x bucket x 2.06 B
  (8192 x 172032: 2.9 GB). Prefill.run halves the chunk while it exceeds that (prefill.chunk_at): 8192 rows up to a
  172032 bucket (unchanged), 4096 up to ~344K (1.45-2.63 GB), 2048 above (1.5-1.7 GB at 393K-401K).
- Plan: gate 1 test_qsa_prefill --long-cmp (long vs in-L1 bitwise per chunk at 32K and 128K: selection words,
  attention, sampled mask rows), then --rand at 256K / 393K with QSA_PF_LONG=1 (tiny S first), then the generator's
  served 400K; auto-enable only for Gp > 43008 after gates 1-3 (own commit). Est 3-3.5 h.

### Tests (tests/test_qsa_prefill.py, one board job)
- Golden prefill_S4096 layer 3, one-shot (slot 0): y (sum of the 4 partials) and attn_out (pre-gate) vs the goldens;
  q16 vs the oracle norm / RoPE on the device's own projections (<= 1 bf16 ulp); the mask vs the device's selection
  (exact, whole rows); selection EXACT vs the stable top-512 of the device's own scores, vs the golden selection
  within tol = 2 x the row's largest score error; score accuracy; caches vs qsa_ref.prefill_user on the device's raw
  projections (kv / kc within 1 bf16 ulp + bit-exact fraction, tail exact).
- Chunked: the same 4096 tokens in 1022 / 1026 / 1024 / 1024 into slot 1: y, selection, caches == one-shot.
- Random weights 8192 tokens in chunks 3000 / 2190 / 3002 vs the fp32 oracle (sampled rows), and an exact-tie case
  (indexer key RoPE dims zeroed by its norm weight, x periodic in 37 groups: equal scores, ties -> lower index).
- Timing per section (synchronized), 4K and 32K, kernel-path variants.

### Results
- Golden prefill_S4096 layer 3 (bf16 weights): y pcc 0.999969, least-squares gain 0.99695; attn_out (pre-gate) pcc
  0.999980; q16 within 1 bf16 ulp of the oracle; mask exact on all 4096 rows; selection exact vs the stable top-512
  of the device's scores on 2045 / 2045 sparse rows, == golden on 1465 / 2045, every flip within tolerance (worst
  0.53 x tol); kv within 1 ulp (bit-exact 0.99998), kc bit-exact, tail exact; k vs golden k_new pcc 0.999998.
- bf8 weights (proj + o): y pcc 0.999893, gain 0.99679, attn_out pcc 0.999957; selection == golden 579 / 2045 (the bf8
  indexer projection moves scores; all flips within tolerance, worst 0.43 x tol). KL needs the whole-model run.
- Chunked 1022 / 1026 / 1024 / 1024 vs one-shot: y pcc 1.0000000 (max |d| 0.002, bf16 rounding of a differently
  chunked o_proj), selection rows differing 0, kv / kc caches identical.
- Random 8K in 3 chunks (indexer replicated across chips as in the checkpoint): attention vs the fp32 oracle over the
  device's selection pcc 0.99994 (worst chip / chunk; 0.9988 vs the oracle's own selection, the difference being the
  in-tolerance flips), selection exact vs own scores, 30 / 37 == oracle, flips within tol; exact-tie case: selection
  exact (ties -> lower index), 36 / 37 == oracle, the other within tol, attention pcc 0.99996.
- kv within 1 bf16 ulp, all cases (qsa_pf2, 2026-12-05): earlier, the random cases failed this check on one value
  per run (2 ulp, RoPE output near 0). Cause: the RMSNorm sum of squares in another fp32 order than torch's CPU
  reduction (8-tile column accumulation + 32-wide row reduce) plus the SFPU rsqrt. A CPU emulation of only that order
  reproduces the rate. The check is now two strict steps, both passing on every chip (golden, chunked, random, tie):
  (1) kv / kc within 1 bf16 ulp of the oracle given the device's own k 1/rms (exported by the prologue kernel in debug
  runs); (2) that 1/rms within RK_BOUND = 8.0006 fp32 ulp of float64, measured 1.0-1.4e-7 rel (0.8-1.1 ulp). The bound
  is derived, not fitted: positive terms with at most 1 + 7 + 5 + 1 roundings per term path (square, 8-tile
  accumulate, REDUCE_ROW tree, + eps) give a mean-square relative error <= 14 eps_op. 1/sqrt halves that to 7 eps_op
  (eps_op = 2^-23, covering RNE or truncating SFPU ops). Add the SFPU rsqrt's own error, 1.0006 ulp worst case,
  emulated exhaustively over [1, 4) by tests/qsa_sfpu_rsqrt_err.py. Shown as information: k rows end to end vs
  torch-order RMSNorm, max 1-2 bf16 ulp.
- Decode-copy weights (dense_src, bf8 Matvecs) vs own: golden y pcc 0.999896 (== own bf8), per-layer gather 0.47 ms
  (4K 17.9 vs 17.7 ms). DRAM: ~164 MB / chip saved vs own bf16 copies of the 10 QSA layers (~83 MB vs own bf8).
- Padding (qsa_pf2): real rows are bit-identical across pad counts. 1000 in 1024, 3000 in 4096 vs 3072 rows,
  1024 / 1024 / 952 (last padded) vs one-shot 3000: max |d| 0; selection and kv / kc / tail identical.
- Buckets (qsa_pf_bk3): after QsaPrefill.warm (19 calls, 0.5 s with a warm JIT cache) 18 chunks across bucket edges
  compile 0 programs.
- Chunked vs one-shot with bf8 decode-copy weights: the raw projections differ by 1 ulp (ttnn.linear's program config
  depends on M), so the kv caches are not bitwise equal (y pcc 0.9999943). QSA_PF_FIXED_MM (default on since
  298a2269202, validated qsa_pf_split2) uses one row-count-independent matmul config (MultiCast, in0_block_w 2):
  chunked caches bitwise equal to one-shot, and the 32K projection 8.3 -> 6.9 ms.
- Chip split (QSA_PF_SPLIT, default on since 298a2269202; fine row units QSA_PF_FINE default since 1a16acd41bf):
  chip c scores and selects the tile-rows k = c mod 4 (one row per work unit), the u32 bit rows are all-gathered
  (ttnn.all_gather, cluster axis 1), every chip builds the full mask from the bits. Validated in qsa_pf_split2 /
  qsa_pf_fine: every check above passes with the split (selection exact, mask exact, chunked / padded bitwise).
  Off: QSA_PF_SPLIT=0 / QSA_PF_FIXED_MM=0 / QSA_PF_FINE=0. QSA_PF_FASTMASK (default on, validated qsa_pf_fm:
  every check passes with it): the mask from bits with bf8 fast paths (whole 32-key segments written from the bits,
  the per-token path only for a row's partial groups); 32K 32.1 -> 16.4 ms (expected ~12), layer 154.4 -> 139.3 ms.
- Time per QSA layer (busiest chip, synchronized sections, 2nd run; qsa_pf_fm): 4K 14.1-15.9 ms, 32K 139.3 ms with
  the split and the fast mask (154.4 ms before the fast mask, 193.8 ms without the split; before: 4K 16.7-17.6, 32K 193-196; bf16 mask 201-203 ms; ttnn-only path 23.4 ms at
  4K, the RM-mask path 1.26 s at 32K). Floor ~0.32 ms / ~3.2 ms: ~45x / ~44x off.

### Op table (per QSA layer, busiest chip)
| op | 4K ms | 32K ms | floor 4K / 32K ms | why not fused / next |
|---|---|---|---|---|
| x @ W [2048, 3200] + qsa_pf_pro (norms, RoPE, casts) | 1.1 | 6.9 | 0.18 / 1.42 | ttnn.linear then one prologue program; fusing the prologue into the matmul epilogue saves the fp32 [Sp, 3200] round trip (~2 ms at 32K) |
| cache writes (kv, tail, kc pooling via ttnn) | 3.0 | 6.5 | ~0.01 / 0.1 (bytes) | ~15 small ttnn ops for the kc pooling: launch-bound; a pooling kernel would make it ~0.2 ms |
| K / V gather to dense | 1.3 | 9.7 | 0.01 / 0.06 (bytes) | list copy + to_layout tilize: SDPA reading the paged cache directly (paged SDPA + mask) removes it |
| indexer scores (qsa_pf_score) | 1.5 | 8.8 | 0.007 / 0.45 | split by chip: 11.7 -> 8.8 ms (expected ~3: the per-chip share is 1/4, but the RISC writer of 64-B row segments and one barrier per K tile stay the limit); fp32 HiFi4; ~20x off |
| top-512 select + mask (qsa_pf_selt, qsa_pf_selt2) | 3.3 | 32.5 | (RISC work, no FPU floor) | bounds (qsa_pf_bnd2, 32K, unsplit 83 ms): selection 56 ms (expected 7-20: RISC L1 access slower than assumed), mask tiles 22 (expected 14-19), launch + score reads 2.7. Split across chips (default): own rows 15.4 (expected ~14; tile-row units first gave 41.6, row units fix the balance) + bit all-gather 0.63 (expected ~5) + mask from bits 32.1 (expected ~22: every chip builds the full mask and reads the bits per row). QSA_PF_FASTMASK (default): mask from bits 32.1 -> 16.4 ms (expected ~12) |
| SDPA dense masked (ttnn) | 2.3 | 65.8 | 0.084 / 0.88 (sparse) | bound: the same SDPA without a mask over the full context takes 79.5 ms, so the block map already skips masked blocks. Causal without a mask is not possible for Sq != Sk (ttnn). Dense causal FLOPs ~7 ms at 32K; sparse gather loses (union study above) |
| sigmoid gate + o_proj | 0.6 | 5.1 | 0.06 / 0.44 | ttnn eltwise + linear |

### Hours (estimated vs actual per attempt)
| attempt | est h | actual h |
|---|---|---|
| reading, design, golden union study, interface | 1.5 | 2 |
| v1 ttnn path + copy / select kernels + golden / chunked tests | 3 | 3 |
| score kernel, tile-mask selection, prologue kernel | 2.5 | 2.5 |
| debug: VectorMode::R rows 0-15, head concat, lost edits (stash races), SDPA block-map trap | 1 | 2.5 |
| perf: zero-fill removal, query chunk, bf8 mask, constant tiles | 1 | 1 |
| 1M design (sparse slab attention + SFPU selection) | 3 | NOT DONE (out of scope; estimate 2-3 s / QSA layer with it) |
| kv 1-ulp cause analysis (rope tables, norm order emulation) | 0.5 | 0.75 |
| kv check split (device 1/rms export, derived bound, rsqrt emulation) | 1 | 1.5 |
| decode-copy weights (prefill_gather, column remap) | 1.5 | 1.5 |
| context bucketing + warm + no-new-program test | 3.5 | 3 |
| P3000 bisect support (switches, generator-shape padded case) | - | 1 |
| speed: timing bounds, chip split of scores / selection | 3 | 2.5 |
| speed: fixed matmul config, fine selection units, split / fine validation and defaults | 1.5 | 2 |
| speed: mask fast path (QSA_PF_FASTMASK) | 1 | 0.75 |
| speed: 32K block occupancy on the reference, sparse-attention bounds, stock SDPA knob sweep | 1.5 | 1.5 (sweep queued) |
