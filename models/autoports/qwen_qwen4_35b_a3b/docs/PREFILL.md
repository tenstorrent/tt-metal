# Prefill: programs, separate ttnn ops and why (tt/prefill.py, default path)

Default switches: MOEK, COMBK, DEVROUTE, HCX, ROPEX, GDNPRO on; HC (fused hyper-connection), CONVK / CONVX off
(reasons below). Per-layer op counts are at T=128 (snapshot 40 profile, `prof128_b.json`). Device time per small op is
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
| prefill_conv (CONVK, off) | causal conv + silu + q/k/v split | not exact; superseded by GDNPRO |
| prefill_gdnpro (GDNPRO, on) | conv + silu + q/k/v bf16 split + beta / g gates (~20 ops per GDN layer) | bit-identical (pf_job78) |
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
- GDN prologue: now one program (GDNPRO). Two fixes made it bit-identical. softplus_tile needs `INP_FLOAT32`, as
  ttnn compiles it for fp32 input; without it the bf16 polynomial gave g a 1.1e-4 relative error. q/k/v are rounded
  by the SFPU typecast (RNE) before the pack, because the packer's fp32 -> bf16 rounds differently.
- Sparse-mask chain at long contexts: built in row slices (fp32 temporaries <= 256 MiB) and page-copied into the
  bf16 mask. The values are bit-identical (debug_mask_mem). Peak DRAM growth at Sq 4096, Lv 131072 is 2.1 GB; the
  whole-height build OOMed the 122880 warm-up.
- GDN state rows (`write_slot_rows`: eq, repeat, reshape, to_layout, typecast, where, copy; `state_tail`: copy,
  concat, embedding): ~10 ops per GDN/PLE layer. They could become one state program (planned with the GDN prologue).
- PLE gate chain (per stream: slice, 3 norms, multiply, sum, sqrt, clamp, abs, sign, sigmoid): ~50 ops, once per
  model (layer 1).

## Default-path times after GDNPRO (pf_job79, snapshot d835d1b71ec, wall per prefill, best of 2)
| T | before (pf_job52) | now | change |
|---|---|---|---|
| 128 | 0.175 s | 0.159 s (traced 0.150 s) | -16 ms |
| 4096 | 1.501 s | 1.269 s | -232 ms |
| 32768 | 14.549 s | 12.773 s | -1.78 s |

The change also includes the moe_route_dev local counters (130 -> 97 ms at 4096) and the sparse-mask row slices.
Numerics are unchanged:
- test_prefill full: KL 0.0510, top-1 0.942, identical to before.
- Logits are bit-identical to the chain in test_prefill_route --switch gdnpro (T 128 / 300 / 2304 / 512+300).
- test_prefill_trace: bit-identical in all 7 cases.

Synchronized breakdown at 4096 (1.408 s), largest parts:

| part | ms |
|---|---|
| hc_norm | 179 |
| moe_e_kernel | 151 |
| hc_Wu | 143 |
| hc_prod | 101 |
| moe_route_dev | 97 |
| hc_combine | 90 |
| hc_Wd | 78 |
| qsa_indexer | 66 |
| moe_e_weight_gather | 63 |
| gdn_proj | 61 |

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

### Fused HC mix: result (stays off)
Speed: T=4096 1.502 -> 1.235 s; T=128 172 -> 166 ms.
Op level vs an fp64 mix on the same inputs (bench_hc, pf_job68):

| | fused, 512 rows | fused, 4096 rows | ttnn chain, both |
|---|---|---|---|
| mix rel err | 2.25e-3 | 2.24e-3 | 1.43e-3 |
| inj rel err | 1.0e-3 | 0.95e-3 | 1.0e-3 |

The fused mix is less precise than the chain.

End to end it is outside the null spread on both texts (table below): top-1 on both, and KL on acc_text. It stays
off by the rule. To bring it back, xn must be at least as precise as the chain's. Note that the chain's own xn has
bf16-level error: debug_null_norm measures ttnn.rms_norm on fp32 input at 1.5e-3 relative vs fp64.

## Accuracy noise floor and the keep rule (coordinator ruling, fixed before the results)
Keep a precision-changing switch if both hold:
- at op level it is no worse than the ttnn chain vs fp64;
- on both texts its KL mean and top-1 lie inside the null spread of the default.

Setup:
- Texts: acc_text (1562 headline positions) and swe4096 (the first 4096 tokens of the swe_long agentic trajectory;
  1693 headline positions, tool output excluded). fp32 references come from reference/ref_logits.py short.
- KL is taken over the reference's top-256 (`_k256`) so both texts use one measure.
- Null perturbations of the default: a one-token prefix (positions shift); a chunk split (resumed at 800 and 1200 /
  2500); NULLNORM=2 (the HC norm by another fp32 summation order, rounded through bf16: rms_norm's precision, other
  values).
- NULLNORM=1 is the same norm at fp32 precision (5e-8 vs 1.5e-3). It is more precise, yet acc KL rose to 0.0654.

KL k256 / top-1, one-shot and resumed (pf_job69, 73, 75, 77; json in logs/acc_prefill/nf_*.json):

| run | acc_text | swe4096 |
|---|---|---|
| default | 0.0576 / 0.9385, res 0.0558 / 0.9366 | 0.1630 / 0.8789, res 0.1664 / 0.8860 |
| split 1200 / 2500 | res 0.0577 / 0.9411 | res 0.1617 / 0.8777 |
| prefix | 0.0583 / 0.9341, res 0.0556 / 0.9341 | 0.1221 / 0.8890, res 0.1485 / 0.8719 |
| NULLNORM=2 | 0.0589 / 0.9347, res 0.0577 / 0.9341 | 0.1501 / 0.8878, res 0.1621 / 0.8848 |
| null spread | KL 0.0556-0.0589, top-1 0.9341-0.9411 | KL 0.122-0.166, top-1 0.8719-0.8890 |
| (NULLNORM=1, more precise) | 0.0654 / 0.9366, res 0.0625 / 0.9360 | 0.1665 / 0.8848, res 0.1397 / 0.8854 |
| HC=1 | 0.0626 / 0.9328, res 0.0618 / 0.9328: out | 0.1579 / 0.8724, res 0.1728 / 0.8706: out |
| CONVK=1 | 0.0607 / 0.9405, res 0.0576 / 0.9379: KL out | 0.1601 / 0.8842, res 0.1614 / 0.8748 |

Notes:
- The test_prefill full gate (154 positions; one token is 0.65 pt of top-1) is too small to rank these.
- CONVK stays off: it is outside the acc_text KL spread, and GDNPRO does the same work bit-identically and faster.

### Fused HC mix, second round: where it rounds, and XN32 (pf_job83, 86, 87)
Op level, rel err vs fp64, 512 / 4096 rows:

| path | rel err |
|---|---|
| chain, fp32 out | 1.43e-3 |
| chain as consumed (typecast to bf16 before the matmul) | 2.19e-3 |
| fused, bf16 xn | 2.26e-3 / 2.25e-3 |
| fused XN32 (fp32 xn) | 1.77e-3 |
| fused XN32 + SQ32 | 1.78e-3 |

What this shows:
- The gap was xn held in bf16. The bf16 output itself is the same rounding the chain applies.
- RNE before the packs (QWEN4_PF_HC_RNE) changed nothing, so the packer already rounds RNE.
- With XN32 the fused mix is more precise than the chain as consumed, so it passes the op-level part of the rule.

Speed with XN32: mix(+combine) at 4096 is 3.07 -> 3.70 ms, against 6.6 ms for the chain. End to end, T=4096 is
1.043 s vs 1.269 s default; T=128 is 0.188 s (single run, not compared).

End to end with HC=1 XN32=1 (KL k256 / top-1). Inside the null spread unless marked:

| text | one-shot | resumed |
|---|---|---|
| acc_text | 0.0626 (KL above 0.0589) / 0.9353 | 0.0583 / 0.9353 |
| swe4096 | 0.1680 (KL above 0.166) / 0.8830 | 0.1687 (KL above 0.166) / 0.8795 |

Other gates:
- test_prefill full: 0.104 / 0.929, with a position-59 spike (kl_max 7.5).
- Causal check 2300/2304: bit-exact.

Verdict by the rule: KL is just above the null spread on both texts, so HC stays off. The acc KL is inside the spread
of NULLNORM=1, which is more precise than default, but that run is not one of the null set.
