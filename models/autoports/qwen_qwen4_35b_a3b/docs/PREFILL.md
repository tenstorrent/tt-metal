# Prefill: programs, separate ttnn ops and why (tt/prefill.py, default path)

Default switches: MOEK, COMBK, DEVROUTE, HCX, ROPEX on; HC (fused hyper-connection), CONVK / CONVX off unless
noted below. Per-layer op counts are at T=128 (snapshot 40 profile, `prof128_b.json`). Device time per small op is
~22 us, so at short lengths the op count sets the time; at long lengths the matmuls and the HC streams do.

## Own programs (kernels/prefill_*.cpp)
| Program | Replaces | Numerics |
|---|---|---|
| prefill_route (DEVROUTE) | host readback of the top-8 ids + host grouping | exact (same layout) |
| prefill_moe (MOEK) | sparse_matmul gate-up / act / down per expert block | gated (pf_job23) |
| prefill_combine (COMBK) | per-token gather + weighted sum of the 8 experts | gated |
| prefill_hcx (HCX) | HC stream mean (prod) and HC combine chains | bit-identical |
| prefill_ropex (ROPEX) | rotate-half RoPE chain (slices, multiplies, concat) | bit-identical |
| prefill_pagecopy / prefill_dyncopy | slices at token / slot / page offsets (one program per offset) | exact copies |
| prefill_convx (CONVX, off) | causal conv chain | bit-identical; no gain at T=128 |
| prefill_conv (CONVK, off) | causal conv + silu + q/k/v split | gated (pf_job41) |
| prefill_hc (HC, off) | HC norm + combine, mean over streams with the Wu matmul in DEST | gated, see below |

## Separate ttnn ops that stay, one line each
- Dense projections (Wqkvzab, Wqkvi, Wo, Wout, Wr, Wsgu, Wsd, PLE Wk/Wv, LM head) are `ttnn.matmul`. They run at
  the FPU rate with 2D multicast. Fusing one into its neighbour's program means rewriting a 2D-multicast matmul inside
  that program. That pays only where the neighbour is DRAM-bound on the same tensor; it is not the case at T >= 512.
- `ttnn.all_reduce` (2 per layer) is a CCL over the fabric with its own worker and semaphore setup. A fused version
  needs a fabric-aware program; the decode layers have one (allreduce.hpp). It is not ported to prefill row counts.
- `chunk_gated_delta_rule` is the GDN chunked scan: its own multi-stage program.
- `chunked_scaled_dot_product_attention_ext` is paged flash attention with a device chunk start: its own program.
- `indexer_score_dsa`, `topk`, `min` make the QSA sparse mask (top-k over the context bucket). topk is a sort
  program, and the mask chain (ge, repeat_interleave, logical_or, typecast, multiply: ~8 ops per QSA layer) could
  fold into one mask program. It is not yet done: QSA layers are 10 of 40, and the chain is ~2 ms at T=4096.
- `paged_fill_cache` (K, V, raw indexer key, compressed key) writes to the paged caches by a device page list.
- `rms_norm` (q/k/indexer norms, GDN output norm, PLE norms): one ttnn program per call. Folding them into the
  neighbouring custom program is possible but not bit-exact (reduction order).
- `softmax`, `topk`, `sum`, `divide` on the router logits: ~5 ops per layer, tiny. They are a candidate for one
  router program with DEVROUTE (the routing layout program already reads the ids).
- `embedding` (DEVROUTE inverse gather, state_tail row pick): gathers by device index lists.
- Layout glue (`to_layout`, `reshape`, `slice`, `typecast`, `permute`, `nlp_concat_heads`) around the matmuls: the
  head split of q/k/v/indexer queries, the b/a/z split of the GDN projection, the bf16 casts before matmuls. These
  ops are most of the op count at T=128. They go away where the consumer reads the producer's layout directly
  (the GDN prologue and QSA prologue programs, planned).
- GDN state rows (`write_slot_rows`: eq, repeat, reshape, to_layout, typecast, where, copy; `state_tail`: copy,
  concat, embedding): ~10 ops per GDN/PLE layer. They could become one state program (planned with the GDN prologue).
- PLE gate chain (per stream: slice, 3 norms, multiply, sum, sqrt, clamp, abs, sign, sigmoid): ~50 ops, once per
  model (layer 1).

## Fused HC mix (QWEN4_PF_HC, tt/prefill_hc.py): floor and expected gain (written before the gate runs)
Per mix at Tp rows, one chip (replicated HC): the norm program reads h (Tp x 8192 fp32) and, fused with the previous
combine, y (Tp x 2048 fp32) and writes h' and xn; the Wd' matmul and the prod program each read xn. Then prod writes
`mixed` (Tp x 2048 bf16). Bytes per mix ~ Tp x (32 + 8 + 32 + 2*s + 2*2*s + 4) KiB/32, with s = 2 (bf16 xn) or
4 (XN32):
- Tp = 4096: ~500 MiB (bf16 xn) / ~690 MiB (fp32 xn) -> 1.0 / 1.4 ms per mix at 512 GB/s; x 81 mixes = 83 / 113 ms.
  The FPU part (Wd', Wu: tools/roofline.py) is 14.5 ms in all, so the HC mix is DRAM-bound and its floor is the
  DRAM time.
- Tp = 128: ~16 / 22 MiB per mix (0.03 / 0.04 ms); the time is op count: 4 programs per mix instead of ~24 ttnn ops.
Measured: the default ttnn chain is 573 ms at 4096 (synchronized). The fused path measured 280 ms on snapshot 18
(pf_time_hc.json).
Expected gain: ~290 ms at 4096 (1.50 -> ~1.2 s); at 128, ~81 x 20 ops x 22 us = ~35 ms (166 -> ~130 ms).
