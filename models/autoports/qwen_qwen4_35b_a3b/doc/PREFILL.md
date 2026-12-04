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

Speed (40 layers, device QSA; tests/test_prefill_speed.py):
| case | s | tok/s | FPU util | note |
|---|---|---|---|---|
| v0 4096 | 29.2 | 140 | 0.0007 | MoE per-expert matmul loop (26.9 s) |
| 4096, experts kernel (fp32 scatter) | 1.135 | 3610 | 0.018 | moe 0.57, ple 0.25 (host), gr 0.16, qsa 0.11 |
| 32768, host PLE | 11.19 | 2929 | 0.015 | moe 3.99, ple 1.78, qsa 1.77, gr 1.07 |
| 32768, device PLE | 6.69 | 4902 | 0.025 | profile below |
| 2048 at 4096 context | 1.27 | 1613 | 0.008 | per-op dispatch / host bound |

## Op table (32768 tokens, one chunk, profiled with a device sync per stage; ms per layer)
| op | ms/layer | floor ms/layer | why not fused / next |
|---|---|---|---|
| QSA (10 layers, partner's tt/qsa_prefill.py) | 176 | 2.4 (attn 0.9 + proj 1.5) | QSA partner |
| MoE route: router matmul + logits readback (32 MB) + host softmax / top-8 / plan | 30.5 | 0.2 | host routing needs the logits; next: top-k candidates on device, readback of 16 per token |
| MoE experts kernel (RM bf16 weighted scatter) | 22.4 | 2.75 FPU / 7.6 bytes | x rows via ttnn.embedding (below); weight blocks re-read per item |
| MoE x gather (ttnn.embedding of 8 x Sp rows) + host tables | 19.3 | 0 (avoidable) | next: experts kernel reads x rows from the RM activations itself (saves 1 GB write + 1 GB read per layer) |
| GR (2 per layer, ~19 ttnn ops each) | 26.9 | 0.48 | eltwise ops each stream the fp32 [Sl, 8192] branches; a fused GR kernel (one read of r, one write of x) is ~3.5 ms |
| GDN (30 layers) | 16.3 | 1.6 (proj) + 0.17 (core) | in_proj, conv, chunk rule, norm, gate, out_proj as ttnn ops |
| CCL (all-gather x, reduce-scatter y; 3-4 per layer) | 11.0 | | ttnn all_gather / reduce_scatter, Linear |
| inject (2 per layer) | 7.1 | ~1 (bytes) | 4 branch adds + slices; fuse into the GR kernel |
| MoE shared expert | 6.5 | 0.2 | 4 ttnn ops |
| MoE combine kernel | 6.5 | ~2 (bytes) | |
| PLE (layer 1 only) | 66 (once) | | |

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
| trace probe + DRAM item tables for the experts kernel | 1.5 | (running) |
