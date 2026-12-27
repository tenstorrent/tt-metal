# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The validated 8x4 Galaxy configuration of the persistent-stack port: TP32 x EP32 over the 32 chips, the
sequence-sharded DSA pool (1 M x 4 and 128 K x 16 users resident), the TP prefill with the DSA indexer, the hybrid
expert layout, the pooled layer intermediates. `apply(mesh_shape, seq, isl)` sets every knob below with
os.environ.setdefault when the mesh is the 8x4 (an explicit environment value always wins) and the per-context terms
-- the trace region, the prefill buckets, the TP prefill's sparse window ladder -- from the cache length `seq`. The
validated rows: models/demos/glm53_flash/doc/perf/shard_8x4_design.md section 6."""
from __future__ import annotations

import os

GALAXY = (8, 4)
KNOBS = {
    "GLM53_FABRIC": "1d",  # the 1D fabric: the EP all-to-all and the shard's streams (tt/mesh.py)
    "GLM53_MK_EP": "1",  # the routed experts EP-sharded over the chips (tt/ep_experts.py)
    "GLM53_STACK_DSA": "1",  # the DSA indexer in the decode stack (sparse attention past 2,051 rows)
    "GLM53_STACK_PREFILL": "tp",  # the TP prefill (tt/prefill_tp.py) ...
    "GLM53_PF_DSA": "1",  # ... with the DSA indexer (the sharded pool's writer)
    "GLM53_PF_SPARSE_RESHARD": "a2a",  # heads all-to-all in the sparse prefill (no 16x head pad): -13..-27 % per chunk, exact
    "GLM53_DSA_SHARD": "1",  # the sequence-sharded DSA pool: unit u of a slot on chip u % 32 (tt/tp_dsa_shard.py)
    "GLM53_DSA_SHARD_LANES_T4": "1",  # token lanes for the t <= 4 streams too
    "GLM53_DSA_SHARD_SHARE_SYNC": "1",  # one stream sync set per row count, shared by the layers
    "GLM53_DSA_SHARD_KPH": "auto",  # a merge helper holds 32 / helpers chips' lists: 4 token lanes at t 4, 8 at t 8-16
    # the shard's AG / RS1 tail (doc/perf/shard_8x4_design.md section 10; each knob is its own define, any subset
    # composes). GLM53_DSA_SHARD_AGK: the key-packed all-gather -- AG1 ships each token's candidate keys in one page (2
    # pages per token instead of 6: a third of both AG rounds' bytes); 4 K x 16 42.6 -> 41.0 ms, 32 K x 4 ids identical
    "GLM53_DSA_SHARD_AGK": "1",
    # GLM53_DSA_SHARD_AGB (on AGK): one y_ag chunk per block -- 16 + 32 staging batches per launch instead of 144 at t 16;
    # GLM53_DSA_SHARD_RS1_EARLY: pass 0's RS1 slices stream while pass 1 computes (two-field gates, MLA_REV 67). 4 K x 16
    # distinct, 3 in-process runs each, outputs bit-identical to both off (ids + top-4 values): 36.8 -> 35.7 ms (AGB),
    # 35.5 ms (RS1_EARLY), 34.3 ms (both); 32 K x 4 ids identical with both
    "GLM53_DSA_SHARD_AGB": "1",
    "GLM53_DSA_SHARD_RS1_EARLY": "1",
    # GLM53_DSA_SHARD_RSB: RS1 / RS2 in one 32-row chunk per destination (one completion signal per destination instead of
    # one per token: 112 -> 7 and 48 -> 3 per source at t 16; same bytes, page ids, order): 4 K x 16 33.3 -> 32.7 ms,
    # bit-identical over 3 runs; 32 K x 4 ids identical
    "GLM53_DSA_SHARD_RSB": "1",
    # GLM53_DSA_SHARD_R8: the local select and the merge in 8-bit radix digits (4 rounds + tie instead of 8 + tie; the
    # same T / T_g, quotas and tie order): 1 M x 16 40.5 -> 38.2 ms (user 0 ids identical), 4 K x 16 bit-identical over
    # 3 runs (merge -31 us per DSA layer), 32 K x 4 ids identical
    "GLM53_DSA_SHARD_R8": "1",
    # GLM53_DSA_SHARD_RSNP (on RSB): the scatter lanes send only the slices' data pages (9 of 10 / 3 of 4: the pad page
    # only made the page pairs even), paired across slices to their RSB pages: 4 K x 16 32.7 -> 32.2 ms, bit-identical
    # over 3 runs (digest e2f3c86090b7); probe B 16 layers 0-3 2925.7 -> 2876.2 us (RS1 wait 287.5 -> 246.9 us, RS2
    # landed 45.2 -> 35.2 us, the root-local marks flat)
    "GLM53_DSA_SHARD_RSNP": "1",
    # GLM53_DSA_SHARD_LOCAL_ALL (rev 72): a sparse token whose chip holds <= 512 closed local pools (every context < ~64 K
    # on 32 chips) keeps every local pool without the radix rounds -- the same records, offsets and header (host proof
    # test_local_all_matches_the_rounds): local select 174 -> 0.7 us per DSA layer at B 1; e2e 4 K x 1 18.6 -> 17.3 ms
    # (53.7 -> 57.7 tok/s/u), 32 K x 4 21.0 -> 20.6 ms, every user's ids identical (4 K x 1, 32 K x 4, 4 K x 16)
    "GLM53_DSA_SHARD_LOCAL_ALL": "1",
    # GLM53_DSA_SHARD_SEL2 (rev 73; needs R8): past 512 local pools the local select's rounds keep the same integers at less
    # coordinator work (the cores report their above counts in the tie round, packed report / pull sums, per-owner
    # quota chunks; host proof test_sel2_matches_the_rounds): coordinator round 27.0 -> 9.1 us at B 1; e2e 128 K x 1
    # 18.6 -> 18.1 ms, 1 M x 1 18.7 -> 18.2 ms; every user's ids identical (128 K x 1, 128 K x 4, 1 M x 1)
    "GLM53_DSA_SHARD_SEL2": "1",
    # GLM53_DSA_SHARD_REXIT (rev 86; on SEL2 + R8): the local select's radix rounds end after a round whose picked
    # bucket holds exactly the keys still needed (the same records, record offsets and header count; host proof
    # test_sel2_matches_the_rounds): lone 1 x 3 verify (1 user, 4 rows), 131,071 prompt tokens / OSL 384, in-loop spec
    # step A / B / A 23.932 / 23.874 / 23.922 ms (-0.053 ms), ids identical. An explicit SEL2 or R8 that is not 1
    # drops it
    "GLM53_DSA_SHARD_REXIT": "1",
    # GLM53_DSA_SHARD_PREFILTER (rev 75): the merge helpers drop candidate keys that cannot reach the global top-512
    # before the radix rounds (the same records, quotas and tie order): full 45-layer step at 1 M -0.55 ms (8 rows) /
    # -1.05 ms (16 rows); ids identical at 32 K x 16, 1 M x 1 and 32 K x 4 spec
    "GLM53_DSA_SHARD_PREFILTER": "1",
    # GLM53_DSA_SHARD_RS1_SPLIT (rev 76): RS1 over both fabric links (block p -> q on link 0 when p + q is odd: the
    # middle segment carries 8 of 16 blocks per link and direction; the rs1a lane opens after AG1 closes link 0): full
    # 45-layer step at 1 M 31.73 -> 29.83 ms (8 rows) / 36.07 -> 34.16 ms (16 rows); ids identical at 32 K x 4 spec and
    # the 1 M warm turn (B attached == B_cold); served 1 M x 2 / 4 / 8 decode +4.3 / +6.4 / +7.1 %, 1-user text unchanged
    "GLM53_DSA_SHARD_RS1_SPLIT": "1",
    # GLM53_DSA_SHARD_RS1_TSPLIT (on RS1_SPLIT + RSNP): the split RS1's two lanes send the two halves of every
    # destination block (3.5 of a source's 7 blocks per link instead of 4 / 3 by parity: the link-0 lane landed 28 us
    # late and gated the roots' round 1): plain step B 16 x 16 live 32 K 27,192.8 -> 27,102.0 us, 1 M 30,132.3 -> 30,055.8 us; same pages
    # and bytes (CI pins ids identical, 16 identical rows 1 class); an explicit RS1_SPLIT / RSB / RSNP = 0 drops it
    "GLM53_DSA_SHARD_RS1_TSPLIT": "1",
    # GLM53_DSA_SHARD_MFAST (rev 77, on R8 + AGK + PREFILTER): the merge helpers' compute in fewer instructions with the
    # same integers (no pack copy of the key pages, the PF_RANK-th largest key in registers, the round histograms without
    # the per-round zero): plain step B 16 x 16 live 32 K 27,625.6 -> 27,179.1 us, 1 M 30,940.7 -> 30,120.9 us; CI pins
    # 32 K x 4 / 1 M x 1 ids identical, 16 identical rows 1 class; served AgentX c8 (glm53_flash_1m): device spec step median 29.65 -> 28.63 ms, total tok/s unchanged
    # (26,913 / 26,963, one run each); an explicit R8 / AGK / PREFILTER = 0 drops the default
    "GLM53_DSA_SHARD_MFAST": "1",
    # GLM53_DSA_SHARD_MSPLIT (rev 81, on MFAST; KPH 2 / 4 builds): the merge helpers' pre-filter pass on both data-movement
    # RISCs of the helper core (its BRISC, idle from its pre-sweep to the first CB_ASEL page, takes half of the lists; the
    # same integers and survivor array): plain step B 16 x 16 live 32 K 27,105 -> 26,740 us (A / B / A), 1 M 30,048 ->
    # 29,565 us; CI pins 32 K x 4 / 1 M x 1 ids identical, 16 identical rows 1 class, 1 M x 1 spec ids identical with the
    # split engaged (B 4 build, KPH 2), served gate hash unchanged; an explicit MFAST = 0 (or R8 / AGK / PREFILTER = 0)
    # drops it
    "GLM53_DSA_SHARD_MSPLIT": "1",
    # GLM53_DSA_SHARD_RS1_PIPE (rev 82, on RS1_EARLY + RS1_SPLIT + RS1_TSPLIT; engaged on the t 16 builds at 8 lanes):
    # each split RS1 lane counts only its own token half's root signals, so a root lands and combines round 1 of its
    # lane's first token while the second half is in flight -- the same pages, order and compute messages. Served build
    # (B 16 + the narrow-width knobs), stamped 8 x 1 verify (8 live, ISL 32 K, OSL 96; the four decode-step knobs below
    # on in every arm), A / B / A: the 11 DSA MLA programs 9,386.7 / 9,082.9 / 9,383.6 us, full replay 27.866 / 27.529 /
    # 27.875 ms, in-loop 26.896 / 26.495 / 26.839 ms. Ids identical to the knob-off pins at 8 x 1 (t 16, engaged) and
    # 4 x 3 (t 16, engaged; spec 64cbb5a1c37ad50c, plain c771d577ecc97865); the lone 1 x 3 (t 4) does not take the
    # define. An explicit RS1_EARLY / RS1_SPLIT / RS1_TSPLIT = 0 drops it, and an explicit RSB / RSNP = 0 too (through
    # TSPLIT)
    "GLM53_DSA_SHARD_RS1_PIPE": "1",
    # GLM53_DSA_SHARD_AG2_SPLIT (rev 83, on AGK + AGB and the row barrier GLM53_FS_ROW_BARRIER; engaged on the t 8 / 16
    # builds at 8 lanes, shard_plan.AG2S_SHAPES): the candidate all-gather's row round AG2 on two lane cores, one per
    # row link, each sending half of the bundle's block chunks to the same y_ag pages; rs2 opens row link 1 on AG2's
    # consumers' signal. An explicit AGK / AGB = 0, GLM53_FS_ROW_BARRIER != 1 or GLM53_DSA_DENSE_WINDOW=1 drops it, also
    # as a GLM53_STACK_KNOB_SET entry of any kind (_shard_values)
    "GLM53_DSA_SHARD_AG2_SPLIT": "1",
    # GLM53_DSA_SHARD_AG1_OWNERPACK (rev 84, on AGK + AGB): every group-0 owner core writes its kept keys into the
    # token's key page of this chip's y_ag block before its increment of AG1's gate, and AG1's lane stages the q page +
    # that key page instead of packing the keys (the same page bytes, sends and gate count). Neighbouring owner cores
    # write different words of one 16-B DRAM unit concurrently; a one-chip stress test found the DRAM controller
    # keeps both (its scope: kernels/mla/att_dsa_shard_dm1.cpp). It rides on the AG2 split: a layer takes it only
    # on the builds where it
    # engages the split (shard_plan.ag1_ownerpack_engaged; elsewhere the knob-off build), and an explicit AGK / AGB = 0
    # or a GLM53_DSA_SHARD_AG2_SPLIT that is not 1 (the environment's, the dropped AG2_SPLIT default, or a
    # GLM53_STACK_KNOB_SET entry of any kind: _shard_values) drops the default
    "GLM53_DSA_SHARD_AG1_OWNERPACK": "1",
    # GLM53_DSA_SHARD_COMB (rev 65): the fold combine on the lane roots -- each RS round's slices combined in one pass
    # (FOLD1 / FOLD2 matmuls, kernels/mla/att_c.cpp fold1 / fold2). Correct but not bitwise: the FPU rounds the matmul
    # operands to tf32 -- the O partials once instead of once per pairwise chain step, but also the softmax
    # denominator's terms c l (L = FOLD X, X = c l, where the chain summed a l_a + b l_b in exact fp32 SFPU) and, in
    # round 2, the normalized weights G' = diag(1 / L) G again before o = G' P -- and the fp32 order moves near-ties
    # (host bound: test_fold_tiles_tf32_close, both rounds on real-cache stats). Full 45-layer plain step at 32 K x 16
    # rows 29.25 -> 27.95 ms (-4.5 %, reproduced twice); metal 32 K x 8 (8 x 1) in-loop step 33.5 -> 32.1 ms, tau
    # 1.904 -> 1.909, 5 / 8 users' ids identical, the others leave at near-ties onto existing sequences (chain_knob_1 /
    # chain_knob_2, 2026-11-18). Needs fp32 O partials: GLM53_MLA_ATT_OBF16 resolves on by default at t = 32 (NKMAX >
    # 3), where the MLA build raises -- the 8x4 builds run t <= 16; an explicit GLM53_MLA_ATT_OBF16=1 drops this default
    "GLM53_DSA_SHARD_COMB": "1",
    # the speculative verify (8 x 1 / 4 x 3 on 16 rows, AgentX at 8 users): ix_dm1 MLA_DSA_BATON_GROUPS keeps the ring /
    # pooled-key write order only inside each user row group (rows of different users are different slots), the
    # mesh-wide NOC-0-aware DRAM reader placement (reader_place.py), and the pipelined kda_pre verify reader
    # (KDA_VERIFY_PIPE: the units of a group are pushed as soon as they are built). Metal 32 K x 8 (8 x 1) in-loop step
    # 39.3 -> 36.3 -> 34.7 -> 33.7 ms, 32 K x 4 (4 x 3) 42.4 -> 39.7 -> 38.9 ms, ids identical; served AgentX c8 device
    # step 37.9 -> 33.5 ms, decode 34.2 -> 38.1 tok/s/u
    "GLM53_MLA_DSA_BATON_GROUPS": "1",
    "GLM53_MK_READER_PLACE": "row",
    "GLM53_KDA_VERIFY_PIPE": "1",
    # GLM53_MLA_DSA_NOBATON (rev 85, kernels/mla/ix_dm1.cpp MLA_DSA_ONE_SLOT_NOBATON): the verify's index lanes write
    # their ring rows and pooled keys without the lane baton (each row's ring view rebuilt from the launch's own
    # LayerNorm rows; the owners signalled without waiting for every row of the slot) -- the same bytes. Lone 1 x 3
    # verify at 128 K, in-loop step 24.40 -> 23.92 ms (A / B / A), ids identical; the 1 x 3 / 4 x 3 / 8 x 1 pins
    # hold; it replaces GLM53_MLA_DSA_BATON_GROUPS (above: applies with this knob 0). An explicit 0 keeps the baton
    "GLM53_MLA_DSA_NOBATON": "1",
    # the verify programs' kda_rec value-column split (tt/spec_mtp.py rec_split: each head's 128 value columns on 2
    # cores, the o planes exchanged for the gated norm; 8 user groups x 2 heads x 2 = 32 owners on TP32): bitwise vs
    # spread 1 on the 8x4 S2 byte checks (test_mk_layer_verify_groups); metal 32 K x 8 (8 x 1) verify step 32.1 -> 31.5
    # ms, ids identical (chain_split_3, 2026-11-18). Not a GLM53_SPEC_* name: apply() runs before apply_spec, which
    # treats any GLM53_SPEC_* variable as an explicit speculation config and sets none of its defaults
    "GLM53_REC_SPLIT_VERIFY": "2",
    # the routed-expert phase reads x one tile face at a time instead of one 32-B row (kernels/mkx/xa.cpp; the same bytes
    # at the same addresses): 4 K x 16 40.8 -> 38.0 ms, 32 K x 4 22.8 -> 22.0 ms with ids and text identical
    "GLM53_MKX_XROWS_COAL": "1",
    # GLM53_MKX_EARLY (kernels/mkx/xa.cpp / xc.cpp MKX_EARLY, the sparse_kda stacks' folded shared expert): the routed
    # compute waits for y2 at its last group, xa reads y2 after the first routing-weight tiles and issues x's rows before
    # shared down's hand-off wait -- the same tiles and sums: plain step B 16 x 16 live 32 K 26,743 -> 26,434 us (A / B /
    # A), 1 M 29,570 -> 29,260 us; CI pins 32 K x 4 / 1 M x 1 ids identical, 16 identical rows 1 class, served gate hash
    # unchanged; an explicit 0 keeps every kernel the knob-off one
    "GLM53_MKX_EARLY": "1",
    # the TP prefill mixes the mHC streams with one program per sublayer on the flat residual (prefill_tp._layer_fused_mhc;
    # exact fp32 like the composite chain, only the summation order differs): TTFT 1 M x 1 344.7 -> 332.1 s, 32 K x 4
    # 35.7 -> 34.1 s, ISL 128 x 16 7.56 -> 7.01 s, decode unchanged, 16 identical prompts still agree; the ids move at a
    # near-tie after 7 (32 K x 4) / 35 (1 M x 1) tokens. The packed and batched prefill (GLM53_PF_PACKED / _BATCH) need it
    "GLM53_PF_MHC_POST": "fused",
    # the TP prefill's routed-MoE kernel options at full precision (prefill_tp: 808 KB expert CBs, the fused SwiGLU reads
    # the dispatch rows itself, the dispatch bounded by the plan's rows, no DRAM read for skipped rm-combine rows, the
    # bucket's padding rows out of the routed MoE, only valid rows into the shared-expert FFN, its units dealt by cost):
    # TTFT 1 M x 1 332.1 -> 281.4 s (ids identical), 32 K x 4 34.1 -> 27.4 s, ISL 128 x 16 7.01 -> 5.06 s, decode
    # unchanged; the ids move at near-ties (32 K x 4 after 7 tokens: back on the ops-post sequence; 128 x 16 user 0 at
    # token 6, "the text" -> "a text"). LoFi (GLM53_PF_MOE_FID) stays off: -0.8 % for a precision cut
    "GLM53_PF_MOE_KB": "808",
    "GLM53_PF_MOE_XGATHER": "1",
    "GLM53_PF_MOE_V2": "1",
    "GLM53_PF_MOE_RM_SKIP": "1",
    "GLM53_PF_MOE_PADMASK": "1",
    "GLM53_PF_MOE_XFFN_VALID": "1",
    "GLM53_PF_MOE_XFFN_SNAKE": "1",
    # the sparse_dsa pool + its s1 child borrow the KDA stacks' pool tensors of the same key (the programs never run at
    # once; persistent state lives in the pools' children, never lent): ~44 KB per bank at the full width, what lets the
    # B 16 x 1 M build take narrow widths; det3 4 K x 16 digest a18df85fa319 knob off = on, 32.2 ms per step both
    "GLM53_DSA_POOL_BORROW": "1",
    # the mHC deferral (stack_model.set_knobs GLM53_STACK_DEFER: sparse_kda deferred 1/rms(h) in DRAM + hn first, sparse_dsa
    # hn first; GLM53_MK_MOE_DEFER_INV the sparse_dsa MoE's deferral) and the one-tile round 1 at every t <= 16
    # (GLM53_MHC_MS1; GLM53_MHC_MS1_TMAX caps it, default 16). Deferral + MS1 at t <= 2, chain_mhc_1 2026-11-13:
    # e2e 32 K x 4 47.5 -> 48.9, 4 K x 1 53.6 -> 55.9 tok/s/u; sparse_kda attn site 33.1 -> 21.1 us at B 1; the ids move
    # only along existing near-tie sequences. MS1 at t <= 16 (the tile assembled in DST), chain_ms1t 2026-11-25: plain
    # traced probe B 16 (t 16) -0.23 ms per step at 32 K and 1 M
    "GLM53_STACK_DEFER": "1",
    "GLM53_MK_MOE_DEFER_INV": "1",
    "GLM53_MHC_MS1": "1",
    # GLM53_MHC_PRE_SPLIT (stack_model.set_knobs, on the dense_kda / sparse_kda / sparse_dsa kinds): the mhc_pre root sends
    # the pre message from a page holding only the 4 pre planes, before it relays out the other 20 for the Sinkhorn -- the
    # same SFPU code on the same z, the 20-plane relayout off the hn path; an explicit 0 keeps every kind off
    "GLM53_MHC_PRE_SPLIT": "1",
    # GLM53_MHC_RMS_EARLY (mhc_pre.rms_early_on, read by the sparse_dsa programs MkMla / MkMoE): their mhc_pre roots write
    # the compact coefficient tile, then send 1/rms(h) (round 2), then the post / comb tiles -- the readers' first pack
    # waits only for the coefficient tile; mhc_post reads coef ungated, so coef still lands before the 1/rms(h)
    # signal; an explicit 0 keeps the knob-off kernels
    "GLM53_MHC_RMS_EARLY": "1",
    # GLM53_MHC_MSG_TRIM (every mhc_pre site): the round-1 pre message as 4 x T words, no mailbox zero fill -- the same
    # values (every reader reads t < T): traced plain step probe (B 16, 16 live, width 16) 25,690.5 / 25,665.2 / 25,688.0
    # us at 32 K (A / B / A), 28,521.2 -> 28,499.7 us at 1 M; the CI pins and 16 identical rows unchanged
    "GLM53_MHC_MSG_TRIM": "1",
    # GLM53_ACCEPT_BATCH (spec_ctl.cpp ACCEPT / RING): a user's reads behind one barrier and its DSA ring move in one round
    # trip -- the same bytes: in the stamped 8 x 1 verify step (B 16, 8 live, ISL 32 K, the step profiler's per-program
    # stamps) ACCEPT 309 -> 54 us and the step span 28.40 -> 28.12 ms; spec ids identical at 8 x 1, 4 x 3, the lone 1 x 3
    # and on the single-user kernel. Not a GLM53_SPEC_* name (apply_spec)
    "GLM53_ACCEPT_BATCH": "1",
    # GLM53_HEAD_SELECT_FAST (topk_select.cpp TOPK_SEL_FAST, every head): one write barrier for all rows, the heap merge
    # of the chips' candidates -- the same rows: traced plain step probe (B 16, 16 live, 32 K) 25,635 / 25,603 / 25,634
    # us at top-K 1 (A / B / A: a head call 294.6 -> 262.5 us), 25,808 -> 25,744 us at the served K 10 (467 -> 402 us);
    # the CI pins, 16 identical rows (top-k 10 sampled) and the 8 x 1 / lone 1 x 3 spec ids identical
    "GLM53_HEAD_SELECT_FAST": "1",
    # GLM53_KDA_VERIFY_FLAT (kda_pre reader.cpp KDA_VERIFY_FLAT, on PIPE): every verify group's reads behind one barrier --
    # the same windows. With ACCEPT_BATCH, on the served build (B 16 + the narrow-width knobs), 8 x 1 verify (8 live, ISL
    # 32 K, OSL 96): host-timed replay 28.14 / 27.71 / 28.12 ms, in-loop 27.31 / 26.73 / 27.32 ms (A / B / A); FLAT's own
    # share (ACCEPT_BATCH on in both arms, without the narrow knobs) 28.01 -> 27.70 ms; 8 x 1 / 4 x 3 spec ids identical.
    # The served gate with all four of these knobs on: 1-user hash, 8-user errors and coherence unchanged
    "GLM53_KDA_VERIFY_FLAT": "1",
    # GLM53_KDA_VERIFY_RSPLIT (kda_pre reader.cpp KDA_VERIFY_RSPLIT, on PIPE + FLAT; the verify-groups widths): the G
    # verify groups on G row groups of the column cores (8 x 8 = 64 owners at 8 x 1), one group per core, the history
    # write-backs after P6 (kernels/mk/owner_dm0.cpp) -- the same windows and bytes. Served build (B 16 + the
    # narrow-width knobs), stamped 8 x 1 verify (8 live, ISL 32 K, OSL 96; MSG_TRIM, ACCEPT_BATCH, HEAD_SELECT_FAST,
    # KDA_VERIFY_FLAT and DSA_SHARD_RS1_PIPE on in every arm), A / B / A: the 12 KDA programs 13,775 / 12,992 / 13,779 us,
    # full replay 27.50 / 26.77 / 27.53 ms, in-loop 26.48 / 25.93 / 26.71 ms. Spec ids identical where it engages (8 x 1,
    # 4 x 3); the lone 1 x 3 and 16 identical rows (not engaged) unchanged; device byte identity with cross-group
    # selectors (test_mk_layer_check::test_mk_layer_verify_groups). An explicit PIPE / FLAT = 0, GLM53_KDA_RSPLIT > 1
    # or GLM53_KDA_PREFETCH=1 drops it, also as a GLM53_STACK_KNOB_SET entry: a KDA kind's for RSPLIT / PREFETCH,
    # any kind's for PIPE / FLAT (_kda_kind_values)
    "GLM53_KDA_VERIFY_RSPLIT": "1",
    "GLM53_EP_KEEP_PERMUTED": "1",  # the permuted gate_up copies stay under GLM53_FUSED_EXPERTS_CACHE
    "GLM53_DSA_POOL": "1",  # the sparse_dsa layers' intermediates from one AllocPool (stack_model._dsa_pools)
    "GLM53_MOE_SHARE_M": "1",  # one shared-expert intermediate per stack (mk_moe.MkMoE)
}
# the TP prefill's sparse window ladder (GLM53_PF_SPARSE_T) per cache length, as validated 4 K .. 1 M
SPARSE_T = {
    8192: "4096,8192",
    65536: "16384,32768,49152,65536",
    262144: "32768,65536,98304,131072,163840,262144",  # through the cache length: a prompt past 163840 rows needs it
    524288: "131072,262144,393216,524288",
    # 1 M (2026-11-18): rungs at 32 K / 64 K / 96 K / 128 K / 192 K -- the DSA prefill's pool gather, score, top-k and latent
    # gather are sized by the captured window, so a warm chunk at 33-260 K no longer runs on the 262,144 window: warm
    # 2 K chunk at 32 K 490 -> 400 ms (its DSA x11 + KDA x4 subset 268 -> 175 ms), served AgentX c8 decode 40.5 -> 42.2
    # tok/s/u, prefill share 33.6 -> 29.9 %, TTFT p90 14.4 -> 9.4 s; not bitwise (top-k ties over a different plane
    # width; the 1 M text stays coherent, errors [] at 1 / 2 / 4 / 8 users); the 96 K / 192 K rungs: AgentX c8 42.2 ->
    # 42.7 tok/s/u, 24,564 -> 25,145 tok/s, TTFT p90 9.4 -> 8.8 s; 32 prefill trace keys instead of 17 (the served
    # AgentX server ready 796 -> 1,126 s)
    1048576: "32768,65536,98304,131072,196608,262144,524288,786432,1048576",
}


def trace_mb(seq: int) -> int:
    """the trace region (MiB) the decode + prefill traces of a cache length need (validated 2048 .. 8192)"""
    return 2048 if seq <= 65536 else 3072 if seq <= 262144 else 6144 if seq <= 524288 else 8192


def sparse_t(seq: int) -> str:
    """the ladder for a cache length: the validated table, else quarter-cache steps of at least 4 K that stay inside
    the cache ("" when none fits -- a 2 K cache has no sparse region: the DSA path starts past 2,051 rows; the TP
    prefill then compiles no sparse bucket, as before)"""
    seq = int(seq)
    if seq in SPARSE_T:
        return SPARSE_T[seq]
    step = max(4096, (seq // 4) // 128 * 128)  # the pooled-key page grid (prefill_tp: t % 128 == 0)
    return ",".join(str(step * k) for k in range(1, 5) if step * k <= seq)


def knob_set_items(spec: str | None = None):
    """GLM53_STACK_KNOB_SET's items in order, one (kind, K, V) at a time -- the one parser of the variable
    (stack_model.set_knobs applies a kind's items, _kda_kind_values reads the KDA kinds' values). Items "kind:K=V"
    (kind d = dense_kda, s = sparse_kda, a = sparse_dsa; V "-" drops K) separated by ";", or by "," when the value has
    no ";" (no value then holds a comma); empty items are skipped; an item without ":" or "=" raises ValueError when it
    is reached. The kind letter is the caller's to check. spec None: the environment's value"""
    spec = os.environ.get("GLM53_STACK_KNOB_SET", "") if spec is None else spec
    for item in filter(None, spec.split(";") if ";" in spec else spec.split(",")):
        kind, kv = item.split(":", 1)
        k, v = kv.split("=", 1)
        yield kind, k, v


# the knobs of apply's drop rules that stack_model.set_knobs pops before it applies a kind's GLM53_STACK_KNOB_SET items
# (stack_model.KNOB_KEYS): only a dense_kda / sparse_kda entry reaches a KDA build
_PER_KIND_KEYS = ("GLM53_KDA_RSPLIT", "GLM53_KDA_PREFETCH")


def _kda_kind_values(k: str, dropped: str | None = None) -> list:
    """the values a KDA layer's build can read for the knob k: the environment's and GLM53_STACK_KNOB_SET's entries for
    k (knob_set_items). A per-kind knob (_PER_KIND_KEYS) counts the dense_kda / sparse_kda entries: set_knobs pops it
    and sets the kind's own. Any other knob counts the entries of every kind, sparse_dsa's included: set_knobs leaves it
    in the environment, so a value one kind's call sets reaches the KDA builds after it. A "K=-" entry drops k (for
    that kind's build; outside _PER_KIND_KEYS for the builds after it too), which then read k's default: `dropped`
    stands for it (None: the entry adds nothing). Conservative: the top-level environment value counts although
    set_knobs may pop it before a KDA build, and an earlier entry counts even when a later one replaces it"""
    kinds = ("d", "s") if k in _PER_KIND_KEYS else ("d", "s", "a")
    vals = [os.environ[k]] if k in os.environ else []
    for kind, name, v in knob_set_items():
        if kind in kinds and name == k:
            if v != "-":
                vals.append(v)
            elif dropped is not None:
                vals.append(dropped)
    return vals


def _kda_kind_on(k: str, want: dict) -> bool:
    """whether every KDA layer's build reads the 0 / 1 knob k (default 0 in its readers) as 1: the environment's value,
    or this call's default when the environment has none, and every GLM53_STACK_KNOB_SET entry for k that reaches a
    KDA build (_kda_kind_values; "K=-" leaves the builds it reaches on the readers' default 0)"""
    vals = _kda_kind_values(k, dropped="0")
    if k not in os.environ:
        vals.insert(0, want.get(k, "0"))
    return all(v == "1" for v in vals)


def _shard_values(k: str, want: dict, default: str) -> list:
    """the values the DSA shard builds (tt/tp_dsa_shard.py, the sparse_dsa layers) can read for the knob k: the
    environment's value -- else this call's default, else the readers' `default` -- and every GLM53_STACK_KNOB_SET
    entry for k of any kind ("K=-": the readers' default). No shard knob is a per-kind one (stack_model.KNOB_KEYS), so
    the value any kind's entry sets stays for the builds after it (_kda_kind_values)"""
    assert k not in _PER_KIND_KEYS, k
    vals = _kda_kind_values(k, dropped=default)
    if k not in os.environ:
        vals.insert(0, want.get(k, default))
    return vals


def apply(mesh_shape, seq: int, isl: int | None = None) -> dict:
    """-> {knob: value} of what this call set (nothing on other meshes, nothing already in the environment)"""
    if tuple(int(v) for v in mesh_shape) != GALAXY:
        return {}
    want = dict(KNOBS)
    if os.environ.get("GLM53_DSA_SHARD_AGK", want["GLM53_DSA_SHARD_AGK"]) != "1":
        want.pop("GLM53_DSA_SHARD_AGB")  # AGB rides on AGK: an explicit AGK=0 drops the AGB default with it
    if os.environ.get("GLM53_DSA_SHARD_RSB", want["GLM53_DSA_SHARD_RSB"]) != "1":
        want.pop("GLM53_DSA_SHARD_RSNP")  # RSNP rides on RSB: an explicit RSB=0 drops the RSNP default with it
    if any(
        os.environ.get(k, want[k]) != "1"
        for k in ("GLM53_DSA_SHARD_R8", "GLM53_DSA_SHARD_AGK", "GLM53_DSA_SHARD_PREFILTER")
    ):
        want.pop("GLM53_DSA_SHARD_MFAST")  # MFAST rides on R8 + AGK + PREFILTER: an explicit 0 on any drops it
    if any(
        v.strip() != "1" for k in ("GLM53_DSA_SHARD_R8", "GLM53_DSA_SHARD_SEL2") for v in _shard_values(k, want, "0")
    ):
        # REXIT rides on SEL2 + R8 (shard_plan.shard_rexit refuses it without SEL2): a value that is not 1 (the
        # environment's, or a GLM53_STACK_KNOB_SET entry of any kind: _shard_values) drops the REXIT default
        want.pop("GLM53_DSA_SHARD_REXIT")
    if "GLM53_DSA_SHARD_MFAST" not in want or os.environ.get("GLM53_DSA_SHARD_MFAST", "1") != "1":
        want.pop("GLM53_DSA_SHARD_MSPLIT")  # MSPLIT rides on MFAST: an explicit 0 on MFAST (or under it) drops it
    if any(
        os.environ.get(k, want.get(k, "0")) != "1"
        for k in ("GLM53_DSA_SHARD_RS1_SPLIT", "GLM53_DSA_SHARD_RSB", "GLM53_DSA_SHARD_RSNP")
    ):
        want.pop("GLM53_DSA_SHARD_RS1_TSPLIT")  # TSPLIT rides on RS1_SPLIT + RSNP (RSNP on RSB): an explicit 0 drops it
    if any(
        os.environ.get(k, want.get(k, "0")) != "1"
        for k in ("GLM53_DSA_SHARD_RS1_EARLY", "GLM53_DSA_SHARD_RS1_SPLIT", "GLM53_DSA_SHARD_RS1_TSPLIT")
    ):
        # RS1_PIPE rides on RS1_EARLY + RS1_SPLIT + RS1_TSPLIT: an explicit 0 on any drops the RS1_PIPE default
        want.pop("GLM53_DSA_SHARD_RS1_PIPE")
    agkb = all(
        v.strip() == "1" for k in ("GLM53_DSA_SHARD_AGK", "GLM53_DSA_SHARD_AGB") for v in _shard_values(k, want, "0")
    )
    if (
        not agkb
        or any(v != "1" for v in _shard_values("GLM53_FS_ROW_BARRIER", want, "1"))
        or "1" in _shard_values("GLM53_DSA_DENSE_WINDOW", want, "0")
    ):
        # AG2_SPLIT rides on AGK + AGB and the row barrier and is refused with the dense window
        # (shard_plan.shard_ag2_split): a value that refuses the build (the environment's, or a GLM53_STACK_KNOB_SET
        # entry of any kind: _shard_values) drops the AG2_SPLIT default
        want.pop("GLM53_DSA_SHARD_AG2_SPLIT")
    if not agkb or any(v.strip() != "1" for v in _shard_values("GLM53_DSA_SHARD_AG2_SPLIT", want, "0")):
        # AG1_OWNERPACK rides on AGK + AGB (shard_plan.shard_ag1_ownerpack refuses the build otherwise) and is validated
        # with the AG2 split on: a refusing AGK / AGB value, or an AG2_SPLIT that is not 1 (the environment's, the
        # dropped default above, or a GLM53_STACK_KNOB_SET entry of any kind: _shard_values; "K=-" reads the reader's
        # 0), drops the AG1_OWNERPACK default
        want.pop("GLM53_DSA_SHARD_AG1_OWNERPACK")
    if os.environ.get("GLM53_MLA_ATT_OBF16") == "1":
        want.pop("GLM53_DSA_SHARD_COMB")  # COMB needs fp32 O partials: an explicit OBF16=1 drops the COMB default
    if not _kda_kind_on("GLM53_KDA_VERIFY_PIPE", want):
        # FLAT rides on PIPE: an explicit PIPE=0 (the environment's, or any kind's GLM53_STACK_KNOB_SET entry) drops the
        # FLAT default with it
        want.pop("GLM53_KDA_VERIFY_FLAT")
    if (
        not all(_kda_kind_on(k, want) for k in ("GLM53_KDA_VERIFY_PIPE", "GLM53_KDA_VERIFY_FLAT"))
        or any(v.strip() != "1" for v in _kda_kind_values("GLM53_KDA_RSPLIT"))
        or "1" in _kda_kind_values("GLM53_KDA_PREFETCH")
    ):
        # RSPLIT rides on PIPE + FLAT and is refused with GLM53_KDA_RSPLIT > 1 or GLM53_KDA_PREFETCH=1
        # (shard_plan.kda_verify_rsplit_rows): an explicit value that refuses the build (the environment's, or a
        # GLM53_STACK_KNOB_SET entry that reaches a KDA build: _kda_kind_values) drops the RSPLIT default
        want.pop("GLM53_KDA_VERIFY_RSPLIT")
    want["GLM53_MODEL_TRACE_MB"] = str(trace_mb(int(seq)))
    ladder = sparse_t(int(seq))
    if ladder:
        want["GLM53_PF_SPARSE_T"] = ladder
    # the 2 K / 8 K prefill buckets that fit the cache (a 127-token prompt keeps the 256 / 512 / 2048 defaults; a
    # 4 K cache gets 2048 alone)
    if (isl is None or int(isl) >= 2048) and int(seq) >= 2048:
        want["GLM53_PREFILL_BUCKETS"] = ",".join(str(b) for b in (2048, 8192) if b <= int(seq))
    out = {}
    for k, v in want.items():
        if os.environ.get(k) is None:
            os.environ[k] = v
            out[k] = v
    return out


# Speculative decoding (the MTP drafter) is the DEFAULT decode of the 8x4 port -- the served glm53_flash_1m profile's
# step (tt-inference-server workflows/model_specs/dev/llm.yaml) on the builds it was validated on at 1 M:
#   B 16 (the served build): K 3 drafts; the multi-user steps 4 users x 3 (primary) and 8 users x 1
#        (GLM53_SPEC_MULTI_ALT 8:1) and the lone-user 1 x 3 step (GLM53_SPEC_MULTI_LONE: its 4-row verify is the narrow
#        width 4 with its L1 knobs, built from the weight cache); any subset of the group bases (GLM53_SPEC_PARTIAL); the
#        sparse MTP layer (GLM53_SPEC_MTP_SPARSE). 1 / 2 / 4 / 8 live users at ISL 1,048,447: 95.5 / 75.5 / 61.6 / 41.1
#        tok/s/u in-loop (chain_mu7_1, 2026-11-14) vs plain 47.6 / 46.7 / 32.5 / 30.9
#   B 4: the single-user step (K 3, sparse MTP): 93.3 tok/s/u at 1 M (chain_m5_1 m5_k3_1m) vs plain 47.9
# The served profile's GLM53_SPEC_SNAPSHOT_MTP (the MTP state in the prefix snapshots) is a serving knob and stays off
# here. Rows a step cannot serve decode plainly and say so (spec_plan): more than 8 live users on the 16-row build (the
# verify needs a candidate row per draft: 8 users x (1 + 1) rows fill it), more than one on B 4. A run that sets ANY
# GLM53_SPEC_* variable configures speculation itself and gets none of these defaults; GLM53_SPEC_K=0 = plain.
SPEC_KNOBS = {"GLM53_SPEC_K": "3", "GLM53_SPEC_ON_SHARD": "1", "GLM53_SPEC_MTP_SPARSE": "1"}
SPEC_KNOBS_B16 = {
    **SPEC_KNOBS,
    "GLM53_SPEC_MULTI": "1",
    "GLM53_SPEC_MULTI_USERS": "4",
    "GLM53_SPEC_MULTI_ALT": "8:1",
    "GLM53_SPEC_MULTI_LONE": "1",
    "GLM53_SPEC_PARTIAL": "1",
    "GLM53_SPEC_SAMPLED": "1",  # (only with a sampling head: GLM53_MK_SAMPLE=1 GLM53_MK_TOPK > 1; greedy rows unchanged)
    "GLM53_STACK_NARROW_WIDTHS": "4",
    "GLM53_DSA_NARROW_S1_DRAM": "1",
    "GLM53_STACK_NARROW_PC_DRAM": "1",
    "GLM53_KDA_POOL_BORROW": "1",
    "GLM53_MK_WEIGHT_CACHE": "1",
}
SPEC_MAX_LIVE_B16 = 8  # spec_multi_plan(K, live, full=16): g = min(K + 1, 16 // live) < 2 past 8 users -> no draft


def spec_plan(B: int, live: int) -> tuple:
    """-> (the knobs a run of a B-row build with `live` users gets by default, "spec" / "plain", why) (pure)"""
    B, live = int(B), int(live)
    if B >= 16 and 1 <= live <= SPEC_MAX_LIVE_B16:
        step = "the lone 1 x 3 step" if live == 1 else "4 users x 3" if live <= 4 else "8 users x 1"
        return dict(SPEC_KNOBS_B16), "spec", f"the served B 16 steps ({step} for {live} live)"
    if B >= 16:
        return {}, "plain", f"{live} live users > {SPEC_MAX_LIVE_B16}: no candidate rows left on the 16-row build"
    if B >= 4 and live == 1:
        return dict(SPEC_KNOBS), "spec", "the single-user step (K 3, sparse MTP)"
    return {}, "plain", f"no validated speculative step for B {B} with {live} live users"


def apply_spec(mesh_shape, B: int, live: int, why_not: str = "") -> tuple:
    """the speculative default (os.environ.setdefault, Galaxy only) -> ({knob: value} set, "spec" / "plain", why).
    why_not: the caller's reason this run must decode plainly (a prefix / prefill-bench / image run)"""
    if tuple(int(v) for v in mesh_shape) != GALAXY:
        return {}, "plain", "not the 8x4 Galaxy"
    explicit = sorted(k for k in os.environ if k.startswith("GLM53_SPEC_"))
    if explicit:
        k = int(os.environ.get("GLM53_SPEC_K", "0") or 0)
        return {}, ("spec" if k > 0 else "plain"), f"explicit {', '.join(explicit)}"
    if why_not:
        return {}, "plain", why_not
    knobs, mode, why = spec_plan(B, live)
    out = {}
    for k, v in knobs.items():
        if os.environ.get(k) is None:
            os.environ[k] = v
            out[k] = v
    return out, mode, why
