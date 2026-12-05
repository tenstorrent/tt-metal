# MTP_PLAN (b6-mtp-plan, CPU only, no device touched): multi-token prediction for Qwen4-35B-A3B decode on the QB2
Branch `ssinghal/qwen4-mtp` (base 0c564edb2c2); scripts in `models/demos/blackhole/qwen4_35b_a3b/tests/perf/mtp/` (`mtp_acceptance`, `mtp_acc_stats`, `mtp_routing`, `mtp_cost_model`, `test_mtp_plan_no_device`: 2 pass); data in `b6/` (`acc/`, `mtp_acceptance.json`, `mtp_routing.json`, `mtp_cost_model.{json,txt}`). [M] measured on this box, [E] estimate.

## VERDICT
**GO, staged and kill-gated, at B=16 users x (1+1) rows (32-row tile); NO-GO at B=32 x 2 (64 rows).** Plain B=32 is 17.5 ms = 57 tok/s/u [M]. Measured greedy first-draft acceptance 0.726 (CI 0.717-0.734; 0.794 on the decode-loop case) gives **90-94 tok/s/u at B=16x2 with one new GDN kernel, 99 (103 at 0.794) only with WY GDN + custom AR + 2-stage head**; total box throughput falls from 1.83K to 1.45-1.59K tok/s. MTP alone does not guarantee 100; it is the only route above ~70. B=32x2 is 69-76 (QSA lanes, MoE A, GDN rows all double). First experiment: 2-row GDN probe, one chip, 3 h (s5).

## 1. The exact MTP computation (HF `modeling_layers.MtpLayerHC`, SGLang `qwen4_exp_mtp.py`, repo oracle `tt/mtp.py`; checkpoint `mtp.*`, 1 layer, 0.859 B params)
Inputs for the draft at slot t: the main model's 4H residual `R_t` after layer 39, BEFORE the final HC mixer (SGLang captures `hc_hidden_states`; b5 `R`) and the token `x_{t+1}` (the main model's own pick).
```
e  = ZRMSNorm_H(embed[x_{t+1}]; pre_fc_norm_embedding) @ fc_embedding^T          # [H]   (shared embedding table, no new bytes)
hh = ZRMSNorm_4H(R_t; pre_fc_norm_hidden, group_size=H)                          # PER-STREAM RMS (HF) -- see D-7 below
x  = flatten_k( hh_k @ fc_hidden^T + e )                                         # fc_hidden shared by the 4 streams, e broadcast
x  = DecoderLayer(x)   # mtp.layers.0: attn_HC -> QSA attention (indexer, 16q/2kv x256, OWN kv+index cache, rope theta 1e7) -> mlp_HC -> MoE(256e top-8 + shared); NO PLE, not GDN
draft = argmax( lm_head( HC_read_noinject(x; mtp.hyper_connection_mixer) ) )    # SHARED lm_head, no extra post-norm; x (4H, pre-mixer) chains a 2nd draft
```
RoPE position of slot t is t+1 in HF, t in SGLang: the MTP cache is attended with RoPE only (relative), so the offset is irrelevant. Greedy verify, k=1: the round feeds rows [x_n, d] (positions n, n+1) to the main model; `y_n = argmax(row0)`, `y_{n+1} = argmax(row1)`. **Accept iff y_n == d**; emit y_n always, plus y_{n+1} when accepted (1 or 2 tokens, expected 1+alpha). After the round the draft needs MTP slots (h_n, y_n) and, if accepted, (h_{n+1}, y_{n+1}): run both rows uniformly, select the draft row by the accept flag (the row-1 write is overwritten next round when rejected). Sampling mode uses the speculative-sampling rule instead (s2).
**D-7 settled by measurement (s2): per-stream (HF) beats the global 4H RMS by +1.53 points (paired CI +1.12..+1.94); keep `MTP_HIDDEN_NORM = "stream"`.** Converter units `mtp0` (fc/HC/layer) and `global` (embedding, lm_head) already hold everything; fc_embedding/fc_hidden are bfp8 (`mtp_fuse`).

## 2. Acceptance on real text (CPU, teacher forced, device-format weights; `mtp_acceptance.py`)
Method: the b5 device chains `sw_base_{main,docs0..7}_28_40.pt` (R = device residual after layer 39, device final hidden, 32 users x 64 real-text positions, 9 batches = 288 users) feed the MTP layer on CPU with device-format MTP weights (bfp8 dense incl. fc, bfp4 experts, bf16 HC; `QuantSource`) and the deployed bfp8 LM head. Slot i uses `R_i` and the true token `x_{i+1}`; draft = top-1 of slot i; the verifier is the device main top-1 at i+1. Positions 8..62 (55/user), 15,840 scored positions, mixer(R) reproduces the device hidden (PCC 1.0000). MTP attends its own cache over <= 63 slots (dense, <2051). CIs: bootstrap over users (4000).
| quantity | value | 95 % CI |
|---|---:|---|
| **A1** first-draft acceptance, teacher forced (planning value, conservative) | **0.7258** | 0.717-0.734 |
| **A2** acceptance when the fed token IS the main model's own pick (the decode-loop case; 46.1 % of positions) | 0.7940 | 0.784-0.804 |
| A on positions where fed != main pick | 0.667 | |
| global-4H norm (SGLang / qwen38) A1 | 0.7105 | stream - global +0.0153 [0.0112, 0.0194] |
| original bf16 MTP weights A1 (quantization cost of bfp4/bfp8) | 0.7301 | device - orig -0.0044 [-0.0075, -0.0011] |
| by position 8-15 / 16-31 / 32-62 | 0.688 / 0.716 / 0.740 | acceptance grows with context |
| per batch (hand-written main / 8 doc batches) | 0.786 / 0.709-0.730 | main batch top-1 vs truth 63.5 % (b5: 63.9 %) |
| draft head restricted to token ids < 16K / 32K / 64K (draft-vocab lever) | 0.676 / 0.704 / 0.722 | 32K saves ~0.25 ms but costs 2.2 pts: net ~0 |
| exact speculative SAMPLING at T=1, no top-k/p (lower bound from top-5 sets) | >= 0.549 | 0.539-0.560 |
Limits: teacher forcing (free-running greedy text is lower-entropy and typically accepts more; A2 selects easy positions, so A1 is the central planning value); text = 32 hand-written passages + 8 x 32 doc passages, <= 64 positions; no long context; sampled decode accepts less (>= 0.55, expect ~0.6-0.65). Greedy verify is exact (output = plain greedy decode).

## 3. What each op needs for 2 rows per user (B x rows = 32 at B=16; 64 at B=32)
Invariant: **B=16x2 = 32 rows keeps every row-proportional op at its plain-B=32 cost** (HC GEMVs, matmuls, router, MoE tokens, QSA live lanes: 16 per pair either way, LM head, candidate all-gather [32,32], all-reduce [32,2048] 128 KB, the 32-row kernels `TOKENS=32` in moe_front/experts_stock). Only the rows below change.
| op | 2-row requirement | B=16x2 | B=32x2 |
|---|---|---|---|
| streaming matmuls (HC down/up, GDN/QSA proj, shared, router, fc_*, LM head) | bytes unchanged; M tiles 1 -> 2 at 64 rows (compute still < DRAM: LM head 76 us vs 288) | 0 | HC +20 %, mm +15 % [E] ~ +0.5 ms |
| **GDN** (30 layers; per user per chip per layer S = 8x128x128 fp32 = 512 KB, +12 KB conv ring) | delta rule chained over 2 tokens per user (state in L1 between them) + rollback: see table below | +0.85 ms (serial kernel) | +1.6 ms |
| QSA (10 + MTP layer) | lane = (user,row): per-lane position, selection (sentinel idx), neg-mask and KV write already exist per lane; both rows' KV rows written before sdpa, causal mask = row 0 idx excludes position n+1; indexer ring/pool must see row 0's key before row 1's (ring of 8 or staged order at a block edge, 1 case in 4); rollback = do not advance the position (rows are overwritten) | ~0 (16 live lanes/pair as now) | live lanes 2x: +2.4 ms [E] |
| MoE (EP4, `moe_compute` 29.2 + 3.97 us x A) | real-text busiest-chip A (`mtp_routing.json`, 192 layers x 54 positions): 32 tokens/1 row **26.6**, 32 tokens as 16x2 **25.0**, 64 tokens **32.6**, 16 tokens 19.5 (uniform model: 44.8 / 44.8 / 59.0): the uniform model overstates A by 1.7x | -0.25 ms | +0.95 ms; moe_front/R1/experts_stock are 32-token kernels (`TOKENS=32`): a 64-row form is new work |
| CCL | 82 all-reduces (80 + 2 MTP) of [32,2048]; stock AR is flat in rows up to 32 [M], 64-row AR unmeasured | +0.03 ms | 256 KB payload, +25 % assumed |
| head / argmax | verify: 32 rows, top-32 candidates per chip, all-gather [32,32], greedy tail unchanged; draft: one more full head chain (mixer 52.7 + head 287.9 + tail 44.1 us [M], b2-embhead) | +0.38 ms | same |
| stateful rollback list | GDN S + conv ring (30 layers), PLE conv ring (layer 1; host n-gram context), QSA/MTP KV + index ring/pool (free: overwrite), HC/MoE: none. D-11's "all 32 lanes phase-aligned per conv-ring trace" breaks (users advance 1 or 2): per-lane ring phase or a masked shift (12 KB/user/layer) | | |
GDN rollback options (the hard part; critical-core cost from b2-gdn: item chain 13.1 us = k.S 3 + delta 1.5 + update 5.6 + q.S 3; compute-bound; in situ 114.3 us/layer = b4 150.1 - 35.8 measured P3 delta (b2-gdn chain: 128.1), 3 items on the busiest core at 32 lanes, 2 at 16; only deltas are used):
| option | state bytes / layer (16 users) | us / layer (vs 114.3 plain B=32) | effort |
|---|---|---|---|
| N naive: existing kernel twice (row 0, row 1), `ttnn.copy` of S1 as snapshot, accept picks | R 8.4 + W 8.4 + W 8.4 + copy 16.8 MB | **239** (+125 -> +3.75 ms/step) [E from M parts] | Python only, 0 kernel |
| **A serial 2-row kernel**: state read once, rows chained in L1, S1 and S2 both written to double slots, next-step reader selects the slot by a per-lane accept flag (no new cross-core sync) | R 8.4 + W 16.8 = 25.2 MB (hidden under compute), DRAM x2 (+0.25 GB) | **142** (+28 -> +0.85 ms) [E: 101.2 + 26.2 + 15 front end] | 30-40 h, reader indirection, lone-smoke rules |
| B lazy commit: write S1 only + pending row-1 rank-1 factors (~1 KB/head/user), next step applies them x accept flag (extra 5.6 us/item) | plain: R 8.4 + W 8.4 | ~153 | similar to A; wins only if DRAM-bound (bf16 state, B=32) |
| C WY/chunk 2-row kernel (one K=2 outer-product pass, S1 recomputed) | as A | **~115** (+1) [E] | 40-60 h new compute + numerics |
Rejected: invert the rank-1 update (needs 1-beta k.k > 0 precision in fp32, breaks with a bf16 state); replay-on-reject (3-row trace every step).

## 4. Cost model (`mtp_cost_model.py`; every delta = a measured unit x a count; anchor = slowest slice 15.80 ms [M: 16.85 with front+R1, -0.43 QSA fast, -0.62 HC bf8] + 80 AR x 15.38 us + host 0.5 ms = 17.53 ms)
MTP layer per round (B=16x2): QSA-type layer chain 442 us (505.7 at A=41 [M-derived], A=25) + input fuse 50 + final mixer/head/tail 385 + 2 AR 31 + verify bookkeeping 60 = **0.97 ms**. tok/s/u = (1+alpha)/step.
| config (real-text routing) | step ms | alpha=0.5 | 0.7 | **0.726 (A1)** | 0.794 (A2) | total tok/s (0.726) |
|---|---:|---:|---:|---:|---:|---:|
| plain B=32 (anchor, [M]) | 17.53 | 57.0 | 57.0 | 57.0 | 57.0 | 1825 |
| plain B=16, no MTP (reference [E]) | 14.81 | 67.5 | 67.5 | 67.5 | 67.5 | 1080 |
| B16x2, N naive | 22.00 | 68.2 | 77.3 | 78.5 | 81.5 | 1255 |
| B16x2, A serial GDN kernel | 19.09 | 78.6 | 89.0 | **90.4** | 94.0 | 1446 |
| B16x2, C WY GDN kernel | 18.28 | 82.1 | 93.0 | 94.4 | 98.2 | 1511 |
| B16x2, A + custom AR (-0.62) + 2-stage head (-0.24) | 18.23 | 82.3 | 93.3 | 94.7 | 98.4 | 1515 |
| B16x2, C + custom AR + 2-stage head | 17.41 | 86.1 | 97.6 | **99.1** | **103.0** | 1586 |
| B32x2, A serial | 24.88 | 60.3 | 68.3 | 69.4 | 72.1 | 2220 |
| B32x2, C + custom AR + 2-stage head | 22.58 | 66.4 | 75.3 | 76.4 | 79.5 | 2446 |
Uniform-routing variants: 1-2 tok/s/u lower. Sensitivities: GDN 2nd-row front end +-10 us = +-1.6 tok/s/u; sampled decode (alpha ~0.6) -5 tok/s/u on every line. **Why TARGETS says ~154 at alpha 0.7:** it multiplies the bound-based S6 step (10.75 ms, 93 tok/s/u) by the same 1.7 tokens/round; the measured base is 17.5 ms, so the same factor gives 94-99, not 154.

## 5. Recommendation, work packages, first experiment
Product point: **B=16 x (1+1), greedy verify first** (D-4 stands), plain B=32 stays the throughput point (1.83K tok/s). Expect 90-95 tok/s/u after WP1-WP4, 97-103 with WP5-WP6; if E1 shows A serial > 145 us/layer, stop (no-go: <= 88).
| # | work package (owner) | device | hours | gate |
|---|---|---|---:|---|
| E1 | **FIRST EXPERIMENT: GDN 2-row probe (b2-gdn).** 1 chip (not 1), 1 GDN layer, 16 lanes: t(16 lanes,1 row) vs 2 in-place gdn_step calls + S1 `ttnn.copy` in one trace (20 calls x 5 replays), PCC of both states vs `reference.gated_delta_recurrent` | 1 chip, `chips.sh run`, no new kernel | 3 | model: 101 us and 239 us. Kill if t(16,1) > 110 or projected A > 145 us |
| E2 | QSA 2-lane probe (b2-qsa): layer-3 chain at 8 users x 2 lanes (16 live lanes/pair) vs 16 users x 1 lane; confirms QSA ~ live lanes and MTP-layer 0.44 ms | same chip | 3 | within 10 % of the plain chain |
| WP1 | serial 2-row `gdn_step` + double slot + accept-flag slot select + per-lane conv ring (b2-gdn); independent sync audit of the flag/slot protocol, lone smoke | 1 chip | 30-40 | PCC >= 0.99998 per layer, 142 us +-15 |
| WP2 | QSA lanes=(user,row), 2-row KV/ring/pool ordering, MTP-layer cache (b2-qsa) | 1 chip | 16-24 | PCC vs oracle, bit-equal to plain at row 0 |
| WP3 | MTP draft path (b2-embhead + b5-model): fuse (hnorm per stream, fc x4 shared), MTP layer from `mtp0`, mixer/head/tail, device accept/select, per-user advance, PLE conv/n-gram rollback with host (b5-hostgap) | 1 chip | 20-24 | device acceptance on the CPU harness texts within 2 pts of 0.726 |
| WP4 | integration + 40-layer slice replay-only, then 1x4 ring (b5-model) | 1 chip then 4 (not chip 1) | 12-16 | step <= 19.5 ms replay+AR; tok/s/u >= 88 |
| WP5 | WY 2-row GDN kernel (b2-gdn) | 1 chip | 40-60 | 115 us |
| WP6 | custom one-phase AR (fam7), 2-stage LM head (b2-embhead) | 4 chips / 1 chip | 30 / 12 | -0.62 / -0.24 ms |
Critical path WP1-WP4 ~ 85-105 h; E1+E2 6 h decide it. Risks: (1) GDN kernel hang/correctness (new reader indirection; no new cross-core sync in A; WY changes numerics); (2) free-running and sampled acceptance below the teacher-forced 0.73 (>= 0.55 at T=1): each -0.1 alpha = -5 tok/s/u; (3) divergent per-user conv/PLE phases break the 4-trace scheme (D-11); (4) 100 tok/s/u needs WP5+WP6 AND alpha >= 0.73; (5) B=16 loses 13-21 % total tok/s versus plain B=32; (6) block-edge ordering of the QSA index ring for 2 rows.
