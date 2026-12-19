# automatmul support matrix

What `ttnn.experimental.automatmul.matmul` / `linear` accept for the activation (in0), the weight (in1) and the
output, and how each configuration is served. Every cell is one of:

* **native**: the kernels read / write the tensor as given;
* **converted**: one ttnn op before or after the call (listed in `w.last_info["io"]`; `route:` entries are the
  planner's own L1S conversion route, which it prices against GATHER);
* **refused**: `ValueError` before anything runs (the message names the fix where there is one). With the opt-in
  fallback (`fallback=True` or `AMM_FALLBACK=1`; USE, DESIGN.md §2.40) a refused call runs `ttnn.linear` /
  `ttnn.matmul` with the same arguments instead, and `last_info` records the refusal. The fallback is off by default.

The adapter is `matmul_io.cpp` (the public entry); the kernels, planner and call cache see only native
configurations (DESIGN.md §2.22 IO). "Model rows" counts the static-weight call sites in the surveyed models
(tt_transformers incl. Galaxy, Llama 70B / Qwen3-32B Galaxy, DeepSeek V3, gpt-oss, the Qwen3.8-27B automatmul port and
QB2 demo on main; 2026-12-01, about 124 rows, +-2). Tests are in `tests/ttnn/unit_tests/operations/matmul/`.

## tt-metal (main 21a3626) native support, cell by cell, and automatmul's status (NAT, 2026-12-04)

Source: `ttnn/cpp/ttnn/operations/matmul/` at 21a3626 (validation `matmul_device_operation.cpp` = DO, `matmul.cpp` = MM,
`config/matmul_program_config.cpp` = PC, factories F2D / F1D / FRO (reuse) / FDS (DRAM-sharded) / FBH (batched
height-sharded DRAM) / FMC (multicore)); file:line citations in `qwen38-mm-bw/fp_model/NAT_HANDOVER.md` §2. "tt native":
some program factory reads / writes the tensor as given (the configs that do are named); "tt refused": every path fails
(validation TT_FATAL, or a program-build failure); "tt converts": ttnn.matmul / linear itself runs another ttnn op.
automatmul: **native** (its kernels read / write it as given), **converted** (one ttnn op around the call:
`w.last_info["io"]`), **refused** (ValueError). The DRAM-sharded rows were run on hardware (QB2 p04t01,
`fp_model/nat/dram_shard_probe.py`, results `fp_model/nat/results/dram_probe*`).

### Activation (in0)

| cell | tt-metal | automatmul |
|---|---|---|
| DRAM / L1 interleaved | native (every config) | **native** |
| L1 width-sharded, ROW_MAJOR | native (1D in0-mcast, 1D gather, DRAMSharded) | **native**: GATHER (M <= 256) or the 2D program reading the shards (any M; NAT) |
| L1 height-sharded, ROW_MAJOR | native (1D in1-mcast, 2D one column, reuse, batched-HS) | **native** (GATHER / 2D) |
| L1 block-sharded, ROW_MAJOR | native (2D, reuse) | **native** (GATHER / 2D) |
| L1 block-sharded, COL_MAJOR | native (2D with transpose_mcast; the default config picks it) | **native** (NAT: shard rows along x) |
| L1 width / height-sharded, COL_MAJOR | refused by 1D / DS (ROW_MAJOR only); reuse: orientation must match the weight's | **native** (GATHER / 2D; beyond tt) |
| L1 sharded, a shard spec ttnn's matmul does not take (ND spec, more shards than cores) | refused with a program_config; program_config None: ttnn moves it to DRAM itself (MM:288-305) | converted (to_memory_config; as tt's own default path) |
| DRAM width / height-sharded | refused: every factory binds a sharded in0 as an L1 buffer (2D / 1D / reuse: "not L1-resident", dfb.cpp:63; DRAMSharded: LocalTensorAccessor static assert at kernel build) [M] | converted (to DRAM interleaved; beyond tt) |
| DRAM block-sharded | creatable only on the 1 x 8 bank row (2-D DRAM grids fail at allocation, buffer.cpp:266 [M]); matmul refused as DRAM width-sharded [M] | converted (as DRAM width-sharded) |
| bf16 | native | **native** |
| bf8_b, bf4_b | native (bf4: tile height >= 4) | **native** in 32x32 tiles (NAT) and in 16x32 tiles up to 256 rows (NAT-4); 8x32: refused (as tt-metal) |
| fp32 | native (unpacked as tf32) | **native** (NAT, unpacked as tf32) |
| fp8_e4m3, mxfp8 / 6 / 4, mxint8 / 4 / 2 | not on BH: fp8_e4m3 has no TILE tensor (ROW_MAJOR only, tensor_spec.cpp:172), mxfp4 / mxint8 / 4 / 2 no tensor (unsupported data format), mxfp8 / 6 no ttnn dtype [M round 3] | refused |
| int / uint | refused | refused |
| ROW_MAJOR layout | refused ("Inputs to matmul must be tilized") | converted (to_layout; beyond tt) |
| tiles 32x32 | native | **native** |
| tiles 16x32 / 8x32 | native in reuse; 2D / 1D only when the weight is not block-float below 16 rows; DS refuses < 16 rows; on BH [M round 3]: bf8 in 16x32 accepted, bf4 16x32 runs (PCC 0.985), bf8 / bf4 8x32 refused | 16x32 (bf16 / bf8 / bf4) up to 256 rows, batches folded: **native**; fp32 tiny tiles: refused (NAT5, open) (one BANDS band; block-float pages in 64 B-aligned CB slots, NAT-4); 8x32 bf16 up to 128 rows, batches folded: native (incl. spilling / K-split plans, TINY DESIGN 2.71); bf16 16x32 above 256 rows: refused (NAT11: the retile to 32x32 returned wrong data, T-3); block-float 16x32 above 256 rows: refused (its retile typecast returns wrong data; NAT-5); block-float 8x32: refused as by tt-metal |
| tile width != 32 | refused | refused |
| leading dims (batch) against one weight | native (fuse_batch) | **native** (folded into M as a view) |
| transpose_a | native in 1D / 2D / reuse (tile-transpose flag); MC / DS / BHS: ttnn transposes first [M round 3 / NAT-4: accepted on BH; tt's default config 38.8 us vs its best 1D 16.0 at M 32, K = N = 2048] | **native** for an interleaved 32x32-tile input of one batch, interleaved output: 1D / 2D read it with swapped tile strides and transpose the tiles in compute (NAT-4; Galaxy 0.93 / 0.90 / 0.84 of tt's best at M 32 / 1024 / 128); sharded, tiny-tile or batched: converted (ttnn.transpose, as tt's MC / DS / BHS) |

### Weight (in1)

| cell | tt-metal | automatmul |
|---|---|---|
| DRAM interleaved, any N | native | **native**: ceil(N / 32) % 8 == 0 through strips (BANDS / GATHER / 2D / 1D); any other N tile by tile through the TensorAccessor (1D / 2D; NAT round 2) |
| DRAM width-sharded (8 banks) | native (DS, 2D with IN1_DRAM_WIDTH_SHARDED, 1D gather) | **native** (incl. the uneven last shard) |
| DRAM height-sharded (batched) / ND DRAM | native (2D batched, BHS / 2D); an ND spec: native through the 2D program's TensorAccessor where it does not reduce to width / height sharding over 8 banks (there: TT_FATAL dfb.cpp:63) [M NAT6, exabox 291640] | **native** read in place by the batched mode (round 3), its banks priced (NAT-14); ND DRAM (single or batched): **native**, tile by tile through the TensorAccessor (NAT6; priced as interleaved, DESIGN §4 NAT6-1) |
| other DRAM-sharded weights: HEIGHT_SHARDED, WIDTH_SHARDED on other banks / counts or with three strip widths, [N, K] sharded (transpose_b), batched WIDTH / partial-batch HEIGHT_SHARDED | refused on BH (TT_FATAL dfb.cpp:63 "DFB 'in1' ... not L1-resident") [M NAT6, exabox 291640] | **native**, tile by tile through the TensorAccessor (NAT6; beyond tt) |
| weight tiles 16x32 / 32x16 | 16x32: refused (matmul_device_operation.cpp:60); 32x16: native (PCC 0.99997; output in [32, 16] tiles) [M NAT6] | 16x32: refused (as tt-metal); 32x16: **native** (NAT8, DESIGN §2.73): read in place tile by tile by 1D / 2D (Nt = N / 16 pages, 32x16 in1 / output / partials CBs, matmul_block on the LLK's in1 32x16 MOP), output in [32, 16] tiles; bf16 / bf8 / bf4 / fp32, DRAM interleaved / sharded, L1 interleaved / WIDTH / BLOCK_SHARDED; every output dtype (bf8 / bf4 outputs and transpose_a since NAT15, DESIGN §2.75); a [1, N] bf16 / fp32 bias in 32x16 tiles fused; fused activations (tt-metal refuses them: its trailing unary_chain takes 32x32 tiles only, exabox 292041); sparse_matmul's experts in 32x16 tiles **native** (SPM7-T16, DESIGN §2.87); refused with it: any other bias, transpose_b / transposed tiles, batched (non-sparse) / collective weights, tiny-tile or L1-sharded I/O, untilize_out (DESIGN §2.73) |
| L1 interleaved / L1 width / height / block-sharded | L1 interleaved: native (1D / 2D / default); L1 WIDTH_SHARDED: 1D / default (per_core_N = shard width); L1 BLOCK_SHARDED: only minimal_matmul; L1 HEIGHT_SHARDED: refused by every config (matmul_device_operation.cpp:2556) [M NAT-4, BH Galaxy] | interleaved / WIDTH / BLOCK_SHARDED: **native**, read in place tile by tile (1D / 2D, L1 bank serving priced; NAT-4); HEIGHT_SHARDED: refused (as tt-metal; automatmul's read of one gave PCC 0.017) |
| bf16 / bf8_b / bf4_b | native | **native** |
| fp32 weight | native [M round 3: accepted on BH] | **native**: in DRAM read as strips where its layout is one (interleaved with ceil(N/32) % 8 == 0, tt-metal's DS layout: BANDS / 1D / 2D, 0.75-0.97 of tt-metal's best on the same tensor), any other layout tile by tile (1D / 2D); Float32 CBs, tf32 unpack as tt-metal (NAT-4) |
| transpose_b | native in 1D / 2D / reuse | **native** on a DRAM-interleaved [N, K] weight: read in place tile by tile, tile indices swapped, each tile transposed in the unpacker (1D / 2D; NAT round 2); a prepare_weight(transpose_b=True) copy reads as strips |
| batched weight [B, K, N], B > 1 | native (reuse, MC, 2D non-fused-batch, BHS) | **native** (round 3): the batched mode, every core its own in0 / in1 sender over a slice of batches and columns, both one block ahead (NAT-15); DRAM interleaved or height-sharded by batch; an L1-sharded activation read in place (NAT-13) |
| batched weight in L1 | interleaved: MultiCore / reuse / 2D / 1D; L1 HEIGHT / BLOCK-sharded by whole batches: reuse only | L1 interleaved: **native** (NWT-3); L1 HEIGHT-sharded by batch, or BLOCK-sharded with one shard column (attention P·V's V): **native** (PV: the shard is the in1 CB, the NoCs as tt-metal's reuse program; P·V 0.97 of tt, exabox 289046; DESIGN §2.43 PV) |
| 32x32 tiles stored transposed (`transpose_tile=True`) | 2D / 1D / reuse / DRAM-sharded (IN1_TRANSPOSE_TILE) | **native** in every family (NWT R2: the unpacker transposes each tile; gpt-oss-20b gate_up 0.857 of tt's best, exabox 285806) |
| K not a multiple of 32 | compared in whole tiles of the padded shapes | **native** for a ttnn weight (whole tiles, as tt; NWT); `prepare_weight` from torch: refused |

### Output

| cell | tt-metal | automatmul |
|---|---|---|
| DRAM / L1 interleaved | native | **native** |
| L1 width-sharded | native (1D in0, DS, reuse) | **native** (GATHER / 2D) |
| L1 height-sharded | native (1D in1, reuse) | **native** |
| L1 block-sharded ROW_MAJOR / COL_MAJOR | native (2D; COL_MAJOR iff transpose_mcast) | **native** (NAT) |
| DRAM-sharded (any) | refused (the output buffer is bound as L1 [M]) | converted (written DRAM interleaved, then to_memory_config; beyond tt) |
| bf16 / fp32 | native | **native** |
| bf8_b / bf4_b | native | **native** in 32x32 tiles (NAT) and 16x32 tiles (64 B-aligned CB slots, NAT-4); 8x32 tiles: refused (NAT11: the bf16 + typecast route overran typecast's buffer, defect T-1) |
| dtype=None | the input's dtype | the input's dtype |
| ROW_MAJOR (untilize_out; a ROW_MAJOR output_tensor) | untilize_out accepted in 1D (ttnn.matmul only; ttnn.linear ignores it) but **wrong on BH** (defect T-10; PCC NAT12B_TT_PCC) [M round 3]; a ROW_MAJOR output_tensor without it: refused (spec mismatch) | **native** (NAT12b / NAT13 / NAT17, DESIGN.md 2.82): the BANDS, ROWS, 1D and 2D programs untilize in compute (pack_untilize into CB 11) and write row pages (posted + fenced); planned on both routes, native row-major or the best tiled plan + to_layout, the cheaper runs (last_info io names the second); interleaved 32x32-tile I/O, one weight matrix, bf16 / fp32 out; else converted (to_layout) |
| output_tensor of the call's own spec | native (with a bias: fused, written in place) | **native**, also with a row bias (fused, written in place; NAT6: was a copy) |
| output_tensor of another spec | refused (must match dtype / memory config) | converted (copy into it; beyond tt) |

### Epilogue and arguments

| cell | tt-metal | automatmul |
|---|---|---|
| bias in the input's 16x32 / 8x32 tiles (tiny-tile input) | fused (PCC 0.99999); a 32x32-tile bias with tiny input: TT_FATAL (binary_ng takes 32x32 tiles) [M NAT6] | **native** (fused by the tiny-tile plans, bf16 / fp32 bias; NAT6); a 32x32-tile bias with 16x32 input: the call on 32x32 tiles (beyond tt); with 8x32 input: refused |
| bias row-major / in other tiles / integer | row-major: added after (ttnn::add); 16x32-tile bias with 32x32 input: TT_FATAL; int32 / uint32: runs, wrong (PCC nan / 0.40) [M NAT6] | row-major: added after (parity); the others refused before anything runs (NAT6) |
| bias [N] / [1, N] / [M, N] | fused (FUSE_BIAS) in 2D / 1D / reuse / DS / BHS; ttnn adds it separately (ttnn::add) for MC, a batched or narrower bias, and with program_config None and a non-DRAM output (MM:164-248) | row bias: **native** (fused) in BANDS / GATHER / 2D / 1D, any float dtype (bf16 / bf8 / bf4 / fp32), interleaved or sharded, any output placement, weights prepared, in place or tile by tile (NAT); ROWS too (NAT5); the L1S conversion route too (its interleaved call fuses it, NAT6); into an output_tensor in place (NAT6); a full [M, N] bias, a batched weight: ttnn::add after the call with the activation as its post-op (parity: tt-metal's get_post_process_bias post-processes a batched B's bias and a full bias in its default config, MM:164-248); SwiGLU + bias: refused (tt-metal has no SwiGLU-pair matmul) |
| fused activation: relu, gelu, gelu_tanh, tanh, silu, relu6, sigmoid, hardsigmoid, hardtanh | fused (program_config.fused_activation, 2D / 1D / DS / BHS); `activation=` runs ttnn::unary_chain after, unless core_grid (MM:399-406) | **native** (fused in the pack) |
| fused activation: selu, softplus | fused (program_config.fused_activation) [M round 3: accepted on BH]; after an unfused bias: ttnn::add, then unary_chain (MM:399-406) | **native** (round 3: tt-metal's forms in the pack; priced from measured cycles 1399 / 876 per tile, NAT-6); after a bias added after the call: the add's post-activation (one op; NAT6: was refused after the matmul had run) |
| SwiGLU pair | not a matmul option | native (automatmul only) |
| compute_kernel_config | honoured | fidelity and fp32_dest_acc_en honoured (False: a bf16 Dst, ISR-7); math_approx_mode honoured (False: tt-metal's fp32-accurate activation code; True / no config: form H; CLK, DESIGN §2.47); packer_l1_acc, dst_full_sync_en accepted and ignored |
| program_config | honoured | fused_activation / untilize_out taken, tuning fields ignored (planned); a compute_with_storage_grid_size smaller than the device's worker grid refused (USE) |
| core_grid | honoured | refused (ValueError naming a rectangular sub_device_id or ttnn.matmul; USE) |
| in0_column_offset (a wider interleaved in0) | read in place (2D reuse config only) | **native** (NAT5): read in place by every interleaved family (the in0 readers' row stride) |
| prefetcher_pipes | the DRAM prefetcher's PrefetcherPipe transport (worker / DRAM senders), MatmulMultiCoreReuseMultiCast1DProgramConfig gather_in0 or mcast_in0 only | **native** (GCB3, DESIGN.md 2.74): automatmul's Metal 2.0 program consumes the pipes (each entry handed back once compute has drained it); the config's transport fields are taken; every ttnn unary activation and untilize_out run inside the program (GCB4: no op before or after it; tt-metal runs a non-fused activation as a separate unary_chain), except LGAMMA (NAT17 P2, DESIGN.md 2.81: one in-place ttnn.unary_chain after the program; with untilize_out the program runs tiled, then ttnn.to_layout), which is beyond tt (GCB6, DESIGN.md 2.88): over pipes the weight is DRAM-sharded, so tt-metal refuses any activation= string (matmul.cpp: "Sharded matmul run with {} activation"), and its program config's fused_activation takes only its ten KernelActivation types (GELU, GELU_TANH, TANH, SILU, RELU6, SIGMOID, HARDSIGMOID, HARDTANH, SELU, SOFTPLUS; anything else TT_THROWs in matmul_utilities.hpp get_activation_params); untilize_out with a routed activation is beyond tt too, since tt-metal's untilize_out over pipes returns wrong data (below); a mcast_in0 activation whose M x K does not fit L1 streams (GCB4); a DRAM-sender pipe's consumer is on NoC0 (as tt-metal's); transpose_a over mcast_in0 native (GCB4: the interleaved [K, M] activation read in place, each block transposed by compute); refused as by tt-metal (QB2 292977 ttacc): no 1D config, transpose_b, in0_column_offset, a bias or transpose_a with gather_in0; beyond tt (tt-metal refuses them too, QB2 292977 / 292978): mcast_in0 fuse_batch=False batched (PIPE-2), a DRAM width-sharded activation and a height / block-sharded one (PIPE-4: tt-metal needs a WIDTH_SHARDED in0), M x K past L1 (tt-metal: M 4096 refused); beyond tt (tt-metal wrong): ttnn.matmul untilize_out with an interleaved output or gather_in0 (PCC 0.033 / 0.503, QB2 292978; automatmul 0.999996), so automatmul's untilize_out over pipes, natively in the program or tiled + to_layout after a routed activation, has no correct tt-metal counterpart |
| activation outside the fusable list (exp, sqrt, mish, ...) | ttnn::unary_chain after the matmul (activation=); program_config.fused_activation: TT_THROW (get_activation_type fuses only the list above); with a bf4 output: the same, on the bf4 result (PCC 0.02-0.97: bf4's rounding before the activation) [M NAT6] | **native** (NAT12, DESIGN.md 2.81): fused, tt-metal's own SFPU op on the final Dst tiles after the bias (any UnaryOpType its get_defines takes), activation= and program_config.fused_activation alike (beyond tt: its matmul throws on these in fused_activation, its linear runs a second op); with a bf4 output the op runs on the fp32 value before the pack |
| global_cb / sub_device_id (prefetcher) | sub_device_id: accepted on BH (1D / 2D anchored at the sub-device's start; the default config TT_FATALs on a sub-device) [M NAT-4]; global_cb: taken by the 1D gather_in0 config (ttnn.dram_prefetcher's worker-sender GCB; mcast_in0 + global_cb needs a DRAM sender: refused) | sub_device_id: **native** (1D / 2D planned on and translated to the sub-device's rectangle; NAT-4); global_cb: **native** (GCB, DESIGN.md 2.64: automatmul's program on the ring reads the GCB in place) |

## Validation

* USE2 (DESIGN §2.51), one pytest process per file, reset first: QB2 (exabox 289377, qb2-120-p01t01, tree 1dd31aedead): use2 6 passed; use 12 passed; io 610 passed, 2 skipped; guard 5 passed; l1room 11 passed; mlp 17 passed. Galaxy chip 0 (exabox 289378, bh-glx-110-a09u20, 75 W, tree 1dd31aedead): use2 6 passed; io 610 passed, 2 skipped
* **Full suite on ed7043f203c (2026-12-17, KRN8)**, every test_automatmul*.py file in its own process, reset first:
  QB2 exabox 288885 (qb2-120-p03t06) and Galaxy exabox 288884 (bh-glx-110-a09u02). Every group passed on both: io 610
  passed / 2 skipped, test_automatmul 177 / 2, act_fast 242, act 127, raw 132 / 1, epi 118, 1d 82, l1s 81 / 2, mlp 17,
  int_combos 18, io -k batched 13 / 1 (the skip: the refused batch-sharded L1 weight), use 11, l1room 11, guard 5;
  ccl 49 on QB2, glxmesh 154 on Galaxy.
* USE QB2 single-die suite, one pytest process per file, reset first; test_automatmul_ccl in one process on the 1 x 4
  mesh (exabox 285769, qb2-120-p03t06, tree bb9782cb450 = tcheda/automatmul 0a122751070 + USE): use 11 passed; io 594
  passed, 1 skipped; raw 130 passed, 1 skipped; act 127 passed; act_fast 242 passed; epi 118 passed; guard 5 passed;
  1d 82 passed; l1room 11 passed; l1s 81 passed, 2 skipped; mlp 17 passed; int_combos 18 passed; test_automatmul 177
  passed, 2 skipped; ccl 49 passed. No Galaxy run of this tree.

* Round 4 QB2 single-die suite, one pytest process per file, reset first; test_automatmul_ccl one process per case (qb2-120-p06t01, tree 771ebed044b): test_automatmul 170 passed, 2 skipped; 1d 82 passed; act 127 passed; act_fast 242 passed; epi 118 passed; guard 22 passed; io 589 passed, 1 skipped; l1room 11 passed; l1s 81 passed, 2 skipped; mlp 17 passed; raw 114 passed, 1 skipped; ccl 49 / 49 cases passed, one process each
* Round 4 Galaxy: the sub-device tests on the NAT-17 price (bh-glx-110-a08u02, tree 1b081c938ad): io_sub_device 22 passed, 564 deselected
* Round 4 Galaxy: float32 DRAM weights as strips: the fp32 weight tests, test_automatmul_io (full file), test_automatmul_raw (bh-glx-110-a08u02, tree 771ebed044b): io_fp32_weights 25 passed, 565 deselected; io 589 passed, 1 skipped; raw 114 passed, 1 skipped
* Round 4 Galaxy single-chip suite (75 W, chip 0), one pytest process per file, reset first; test_automatmul_ccl and test_automatmul_glxmesh one process per case [io 3 / raw 1 failures: test expectations and the block-float 16x32 output at M 16, fixed and re-run below] (bh-glx-110-a09u08, tree 08f9b1c4185): test_automatmul 169 passed, 2 skipped, 1 deselected; 1d 82 passed; act 127 passed; act_fast 242 passed; epi 118 passed; guard 22 passed; io 3 failed, 582 passed, 1 skipped; l1room 11 passed; l1s 81 passed, 2 skipped; mlp 17 passed; raw 1 failed, 113 passed, 1 skipped; ccl 49 / 49 cases passed, one process each; glxmesh 142 / 142 cases passed, one process each
* Round 4 Galaxy re-run of io (full file) and raw on the fix, plus the TOUT=raw diagnosis (bh-glx-110-a08u02, tree 9fe0a5f2a3d): io 585 passed, 1 skipped; raw 114 passed, 1 skipped; io_bfp_tiny_out_with_TOUT=raw 4 passed, 582 deselected
* Round 4 device-free (TTOP sandbox; parity on f55b0753aa9 and again on 1b081c938ad): parity: programs 1340 identical / 0 failing, call path same on the QB2 and Galaxy grids, cost replay 25662 calls / 0 failing (all GREEN); test_automatmul_kargs 7 / 7 passed
* QB2 single-die suite on the ISR round-3 merge (1345214d13b + 2cb2b85916f's cost fix), one pytest process per file, reset first [op sources of 1345214d13b synced over the sandbox checkout; 'tree' is the checkout's HEAD] (qb2-120-p04t03, tree afd3aaab95b): io 516 passed; l1s 81 passed, 2 skipped; raw 114 passed, 1 skipped; epi 118 passed; act 127 passed; act_fast 242 passed; 1d 82 passed; l1room 11 passed; mlp 17 passed; test_automatmul 170 passed, 2 skipped; guard 22 passed
* QB2 test_automatmul_ccl in one process, on the merge [op sources of 1345214d13b synced over the sandbox checkout; 'tree' is the checkout's HEAD] (qb2-120-p04t03, tree afd3aaab95b): ccl 49 passed
* QB2 single-die suite incl. test_automatmul_guard (round 3; one pytest process per file, reset first) (qb2-120-p04t03, tree b90d9692f5a): io 4 failed, 510 passed; l1s 81 passed, 2 skipped; raw 110 passed, 1 skipped; epi 118 passed; act 127 passed; act_fast 242 passed; 1d 82 passed; l1room 11 passed; mlp 17 passed; test_automatmul 170 passed, 2 skipped; guard 22 passed
* QB2 the round-3 test subset after the tiny-tile test fix (bfp refusal, selu / softplus, batched, tile-by-tile, transpose_b) (qb2-120-p04t03, tree afd3aaab95b): io 34 passed, 480 deselected
* QB2 after NAT-13/14/15 (batched readers one block ahead, batched DRAM-sharded I/O): io, test_automatmul, guard (qb2-120-p04t03, tree afd3aaab95b): io 516 passed; test_automatmul 170 passed, 2 skipped; guard 22 passed
* QB2 batched / tile-by-tile / transpose_b subset and guard on the NAT-15 kernel (qb2-120-p03t08, tree afd3aaab95b): io 26 passed, 488 deselected; guard 22 passed
* QB2 test_automatmul_ccl in one process (qb2-120-p04t03, tree b90d9692f5a): ccl 49 passed
* QB2 test_automatmul_ccl one process per case (round 1) (qb2-120-p03t08, tree 22e6a087e08): ccl 49 / 49 cases passed, one process each
* BH Galaxy chip 0 single-chip suite incl. guard (round 3) (bh-glx-120-d09u02, tree b90d9692f5a): io 4 failed, 510 passed; l1s 81 passed, 2 skipped; raw 110 passed, 1 skipped; epi 118 passed; act 127 passed; act_fast 242 passed; 1d 82 passed; l1room 11 passed; mlp 17 passed; test_automatmul 169 passed, 2 skipped, 1 deselected; guard 22 passed
* BH Galaxy test_automatmul_glxmesh in one process (round 3) (bh-glx-120-d09u02, tree afd3aaab95b): glxmesh 142 passed
* BH Galaxy single-chip test subset (bfp refusal, selu / softplus, batched, tile-by-tile, transpose_b; round 3, before NAT-15) (bh-glx-120-d09u02, tree afd3aaab95b): io 34 passed, 480 deselected

## NAT: automatmul vs tt-metal on the same I/O (2026-12-05)

CMP protocol (ABBA processes, sustained 10-call and P, stamped AICLK; harness `qwen38-mm-bw/fp_model/nat/cmp/`): tt-metal main 21a3626's best program config over every family on the same input / weight / output placement and dtypes, against automatmul on the model's weight in place and on prepare_weight strips. Ratio = amm / tt (sustained us); generated from the CMP data by `fp_model/nat/make_support_matrix.py` (per-cell numbers: `qwen38-mm-bw/fp_model/NAT_HANDOVER.md` §4). QB2 qb2-120-p04t03 die 0, BH Galaxy bh-glx-120-d06u02 / d09u02 chip 0; trees 7384e842ffa (I/O cells), 8a333705693 (bias), ed7b0c420f2 / 75bf58e1c54 / 2733e66d1db / 45b9eb39408 (tile-by-tile weights, decode re-check). Round 4: BH Galaxy bh-glx-110-a08u02 chip 0 (75 W), tree 9fe0a5f2a3d, every native cell again (`r4/results/glx_cmp`), the sub-device cells on the NAT-17 price (1b081c938ad, `r4/results/glx6`), the float32 / transpose_b cells on 771ebed044b (`r4/results/glx8`); QB2 qb2-120-p06t01 die 0, tree 771ebed044b, every native cell again (`r4/results/qb2`), the same-tensor cells on qb2-120-p01t07 (`r4/results/qb2c/cmpS`). The 24 TDP-limited QB2 cells (AICLK < 1.33 GHz) were re-timed in 6 fresh processes per side with each process's lock band to the firmware's 1.0008 ms TDP loop (`r4/results/qb2c/lock_an.jsonl`): every one stays below 1.0 (0.77-0.96).

| family (cells per machine) | QB2 in place: geomean (range) | QB2 best amm | GLX in place | GLX best amm |
|---|---|---|---|---|
| dtype pairs bf16 / bf8 / bf4 / fp32 in x out, decode M 32, DRAM io (14) | 0.770 (0.74-0.80) | 0.770 | 0.750 (0.73-0.77) | 0.750 |
| the same, prefill M 1024 (14) | 0.910 (0.86-0.96) | 0.898 | 0.856 (0.80-0.96) | 0.834 |
| L1 block-sharded in and out, ROW_MAJOR / COL_MAJOR, M 256 / 1024 (4) | 0.477 (0.31-0.65) | 0.468 | 0.612 (0.45-0.80) | 0.597 |
| L1 width-sharded in and out (1) | 0.414 (0.41-0.41) | 0.348 | 0.518 (0.52-0.52) | 0.460 |
| Llama 70B Galaxy shapes, decode bf8 and prefill (6) | 0.758 (0.67-0.90) | 0.756 | 0.745 (0.66-0.89) | 0.745 |
| plain interleaved weights read tile by tile (ceil(N/32) % 8 != 0) (4) | 0.951 (0.86-1.00) | 0.809 | 0.938 (0.83-0.98) | 0.802 |
| [N, K] weights with transpose_b, read in place (5) | 0.923 (0.82-1.03) | 0.831 | 0.920 (0.82-1.06) | 0.830 |
| fused bias (ttnn.linear bias=[N]) (3) | 0.771 (0.72-0.82) | 0.765 | 0.751 (0.71-0.78) | 0.751 |
| round 4: transpose_a (tra_) and its transpose_b-free twins (notra_) (6) | 0.808 (0.66-0.94) | 0.790 | 0.804 (0.71-0.93) | 0.794 |
| round 4: weights in L1 (interleaved, WIDTH / BLOCK_SHARDED) (4) | 0.778 (0.69-0.89) | 0.777 | 0.814 (0.75-0.85) | 0.798 |
| round 4: float32 weights (DRAM interleaved; w32ds_: tt-metal's DS layout) (4) | 0.900 (0.81-0.99) | 0.900 | 0.864 (0.74-0.97) | 0.864 |
| round 4: activations in 16x32 tiles (bf16 / bf8 / bf4; th16_bf8o_: bf8 16x32 output) (4) | 0.725 (0.71-0.73) | 0.723 | 0.696 (0.69-0.70) | 0.694 |
| round 4: sub_device_id (8 x 4 at the origin, 8 x 6 at (2, 2)) (4) | 0.928 (0.88-0.99) | 0.886 | 0.938 (0.91-0.97) | 0.898 |
| all (73) | 0.801 | 0.780 | 0.797 | 0.775 |

Cells where tt-metal's best beats automatmul (in place or strips): GLX trb_m32 (M 32, K 7168, N 1536): in place 34.01 / strips 26.50 us vs tt 31.98 (ds r3 ci56 ibw16 acc1); QB2 trb_m32 (M 32, K 7168, N 1536): in place 32.55 / strips 26.40 us vs tt 31.69 (ds r3 ci56 ibw16 acc1); QB2 trb_n2k_m32 (M 32, K 2048, N 7168): in place 43.27 / strips 34.12 us vs tt 42.15 (ds r2 ci64 ibw4 acc1). l70_qkv in place: the in-place read of 5 tile columns per bank runs 64 % slower than priced (DESIGN §4 NAT-9; ISR's reader fixes it). trb_m32 / trb_n2k_m32 in place: tt-metal's best there is DRAMSharded on its own re-laid-out [K, N] copy of the weight; against tt-metal on the same [N, K] weight automatmul is 0.85-0.89 (trb_m32) and 0.97 (QB2) / 1.04 (GLX) (trb_n2k_m32: the [N, K] matmul_block path, NAT-11), and its own re-layout (strips) 0.76-0.84. Round 4 (Galaxy): trb_m32 / trb_n2k_m32 in place are 1.06 / 1.01 only against tt-metal's DS program on its own re-laid-out [K, N] copy; on that same copy automatmul is 0.83 / 0.82 (trbds_*), on the same [N, K] weight 0.92 / 0.89.

### Batched weights (round 3): automatmul's batched mode against tt-metal

`fp_model/nat/bmm_probe.py` (traced 10-call loop): on the interleaved I/O, tt-metal's best of its default and a MatmulMultiCoreReuseProgramConfig sweep; on tt-metal's batched DRAM-sharded I/O (weights height-sharded by batch, L1 height-sharded activation / output; batches padded to the 8 banks), its MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig. automatmul runs its planner's pick on each I/O.

| shape (B, M, K, N) | where | amm us | tt same I/O us (config) | ratio | amm, batched-DS I/O | tt batched-DS | ratio |
|---|---|---|---|---|---|---|---|
| wkv_b1_tp8 (16, 32, 128, 512) | QB2 (merged tree) | 9.449 | 10.44 (reuse pcn16 ibw4) | 0.91 | 7.939 | 8.756 | 0.91 |
| wkv_b2_tp8 (16, 32, 512, 128) | QB2 (merged tree) | 7.601 | 8.49 (reuse pcn4 ibw4) | 0.90 | 7.998 | 8.126 | 0.98 |
| wkv_b2_all (128, 32, 512, 128) | QB2 (merged tree) | 38.082 | 41.761 (reuse pcn4 ibw4) | 0.91 | 33.953 | 55.724 | 0.61 |
| experts4_gu (4, 32, 2880, 5760) | QB2 (merged tree) | 195.118 | 246.797 (default) | 0.79 | 665.924 | refused | - |
| experts4_dn_p128 (4, 128, 2880, 2880) | QB2 (merged tree) | 161.281 | 291.414 (default) | 0.55 | - | refused | - |
| wkv_b1_tp8 (16, 32, 128, 512) | GLX (pre-pipelining kernel, re-run owed) | 9.739 | 10.448 (reuse pcn16 ibw4) | 0.93 | 10.768 | 8.806 | 1.22 |
| wkv_b2_tp8 (16, 32, 512, 128) | GLX (pre-pipelining kernel, re-run owed) | 8.818 | 8.462 (reuse pcn4 ibw4) | 1.04 | 10.561 | 8.176 | 1.29 |
| wkv_b2_all (128, 32, 512, 128) | GLX (pre-pipelining kernel, re-run owed) | 43.197 | 42.031 (reuse pcn4 ibw4) | 1.03 | 50.199 | 55.833 | 0.90 |
| experts4_gu (4, 32, 2880, 5760) | GLX (pre-pipelining kernel, re-run owed) | 194.664 | 247.499 (default) | 0.79 | 740.452 | refused | - |
| experts4_dn_p128 (4, 128, 2880, 2880) | GLX (pre-pipelining kernel, re-run owed) | 157.253 | 291.363 (default) | 0.54 | - | refused | - |

## What the models use, and what changed (ranked by model rows)

| configuration | model rows | before IO | now |
|---|---|---|---|
| compute_kernel_config argument | ~110 | refused (no argument) | native (fidelity of a plain weight; fp32_dest_acc_en honoured, ISR-7) |
| program_config argument (1D / 2D / DRAMSharded), incl. fused_activation | ~84 (~13 with SILU) | refused (no argument) | accepted; fused_activation fused, the rest ignored |
| output dtype bfloat8_b | ~31 | refused | NAT: native (packed from Dst, 32x32 tiles) |
| leading dims > 1 against one weight ([1, S/c, c, K], fuse_batch) | ~18 (+2 sharded) | refused | native (view) |
| input dtype bfloat8_b | ~17 | refused | NAT: native (unpacked as given, 32x32 tiles) |
| dtype=None with a bf8 / fp32 input (ttnn: output = input dtype) | ~2 | bf16 out | input's dtype |
| transpose_b ([N, K] DRAM interleaved weights) | 9 | refused | NAT: read in place (1D / 2D, tile transpose in the unpacker); prepare_weight(transpose_b=True) still serves strips |
| bias (fused in ttnn.linear) | 7 | refused | NAT: fused in BANDS / GATHER / 2D / 1D (any float dtype, sharded bias or output); ROWS: converted (add after) |
| core_grid argument | ~6 | refused | refused with a ValueError naming a rectangular sub_device_id or ttnn.matmul (USE, user decision 2026-12-16; it had been accepted and silently ignored); `fallback=True` runs ttnn on that grid |
| DRAM width-sharded weight with a partial last shard (Llama-70B BH W1W3: 3584 as 8 x 480) | 2 | TT_FATAL | native (in place; ValueError naming prepare_weight where the cut leaves 3 strip widths) |
| DRAM interleaved weight with ceil(N/32) % 8 != 0 | 6 | refused in matmul | NAT: read in place tile by tile (1D / 2D) |
| input dtype float32 | 4 | refused | NAT: native (unpacked as tf32, as tt-metal) |
| untilize_out (row-major output) | 2 | ignored | native (BANDS / ROWS / 1D / 2D row-major) or the priced-cheaper tiled plan + to_layout (NAT13, NAT17); tt-metal's untilize_out returns wrong data on BH (T-10) |
| batched weight (per head / per expert) | ~14 | refused | NAT round 3: native (batched mode); QB2 vs tt on the same I/O: experts 0.55-0.79, DeepSeek wkv_b 0.90-0.91 interleaved, 0.61-0.99 on tt's batched DRAM-sharded I/O (Galaxy re-run owed) |
| runtime second operand (attention, GDN state, MoE combine) | ~31 | refused (L1), re-planned per address (DRAM) | NWT: wrapped and planned once per tensor spec, not per address; L1 interleaved native (NWT-3); L1-sharded by batch native (PV) |
| global_cb / sub_device_id (prefetcher) | ~12 | refused | sub_device_id: native (NAT-4); global_cb: native (GCB, DESIGN.md 2.64) |
| fused collective matmuls (all_gather_matmul, matmul_reduce_scatter, llama_rs_matmul) | ~10 | other entry points | GCL agent (cells below) |

Every static-weight configuration the surveyed models pass to ttnn.linear / ttnn.matmul is accepted with no tuning,
batched DRAM weights (interleaved, or height-sharded by batch), batched L1-interleaved operands and sub_device_id
included, global_cb (the DRAM prefetcher, GCB) and prefetcher_pipes (GCB3) too, except: core_grid (refused, see Arguments), and the
call sites listed under "Not yet a drop-in" (a second operand L1-sharded by batch and sparse_matmul are native since
PV / SPM: see items below). The fused
collectives have their own entry points.
`test_io_model_calls` replays 12 of them through `amm.linear` with ttnn.linear's arguments (the core_grid case through
the fallback).

## The matrix

### Activation (in0)

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| DRAM interleaved | **native** | read in place | BANDS / 1D / 2D / ROWS (priced) | - | native | 71 | `test_automatmul_io.py::test_io_placement[*-dram_i-*]` |
| L1 interleaved | **native** | read in place | BANDS / 1D / 2D / ROWS (priced) | - | native | 13 | `test_automatmul_io.py::test_io_placement[*-l1_i-*]` |
| L1 width-sharded (row-major grid) | **native** | GATHER reads the shards (M <= 256) or the 2D program reads them through the tt in0 sender's TensorAccessor (any M, NAT), priced against each other; no conversion route | L1S_GATHER / 2D | - | native | 27 | `test_automatmul_io.py::test_io_placement[*-l1_ws-*]` |
| L1 width-sharded, odd core count, uneven last shard | **native** | as L1 width-sharded | L1S_GATHER / 2D | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_ws_odd-*]` |
| L1 width-sharded, COL_MAJOR orientation | **native** | as L1 width-sharded (cores taken column-major) | L1S_GATHER / 2D | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_ws_cm-*]` |
| L1 width-sharded, non-rectangular core set | **native** | as L1 width-sharded (ranges in order) | L1S_GATHER / 2D | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_ws_nonrect-*]` |
| L1 height-sharded | **native** | as L1 width-sharded | L1S_GATHER / 2D | - | native | 2 | `test_automatmul_io.py::test_io_placement[*-l1_hs-*]` |
| L1 block-sharded, ROW_MAJOR | **native** | as L1 width-sharded (bounding box of the grid) | L1S_GATHER / 2D | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_bs-*]` |
| L1 block-sharded, COL_MAJOR | **native** | as L1 block-sharded; the shard rows run along x (tt-metal's transpose_mcast layout; NAT) | L1S_GATHER / 2D | - (IO: converted, QB2 M=32 2560x4096 +1.83 .. M=512 +7.83) | refused (TT_FATAL) | - | `test_automatmul_io.py::test_io_placement[*-l1_bs_cm-*]`, `::test_io_sharded_native_prefill` |
| L1 sharded with a spec neither GATHER nor the 2D accessors take (ND shard spec, more shards than cores) | **converted** | to_memory_config -> L1 interleaved | BANDS / 1D / 2D / ROWS | (as IO) | refused (TT_FATAL) | - | `test_automatmul_io.py` (ND spec: no test) |
| DRAM width-sharded | **converted** | to_memory_config -> DRAM interleaved | BANDS / 1D / 2D / ROWS | QB2 M=32 2560x4096: +4.6; QB2 M=32 4096x2048: +5.62; QB2 M=512 2560x4096: +12.1; QB2 M=128 2048x3072: +6.41; GLX M=32 2560x4096: +4.37; GLX M=32 4096x2048: +5.91; GLX M=512 2560x4096: +15.0; GLX M=128 2048x3072: +7.28 | refused (ValueError) | - | `test_automatmul_io.py::test_io_placement[*-dram_ws-*]` |
| DRAM height-sharded | **converted** | to_memory_config -> DRAM interleaved | BANDS / 1D / 2D / ROWS | QB2 M=32 2560x4096: +4.6; QB2 M=32 4096x2048: +5.62; QB2 M=512 2560x4096: +12.1; QB2 M=128 2048x3072: +6.41; GLX M=32 2560x4096: +4.37; GLX M=32 4096x2048: +5.91; GLX M=512 2560x4096: +15.0; GLX M=128 2048x3072: +7.28 | refused (ValueError) | - | `test_automatmul_io.py::test_io_placement[*-dram_hs-*]` |
| DRAM block-sharded | **refused** | ttnn cannot create it ("We don't support DRAM block sharding") | - | - | refused | - | `-` |
| bfloat16 | **native** | read in place | any | - | native | 103 | `test_automatmul_io.py::test_io_dtypes[*-bf16-*]` |
| bfloat8_b | **native** | unpacked as given (in0 CB Bfp8_b, 32x32 tiles; NAT); tiny tiles: typecast to bf16 | any | - (IO: typecast, QB2 M=32 +4.7 .. +10.7, M=512 +13.3) | refused (ValueError) | 17 | `test_automatmul_io.py::test_io_dtypes[*-bf8-*]` |
| bfloat4_b | **native** | unpacked as given (Bfp4_b, 32x32 tiles; NAT); tiny tiles: typecast | any | - (IO: typecast, as bf8) | refused (ValueError) | - | `test_automatmul_io.py::test_io_dtypes[*-bf4-*]` |
| float32 | **native** | unpacked as given (Float32 CB; SrcB holds tf32, as tt-metal's fp32 in0; NAT); tiny tiles: **refused** (NAT5, open): the typecast to bf16 before NAT5 is wrong on BH from the second tile row on (8x32: every row; PCC 0.50 at M 32, 0.03 at M 256, QB2 290011 / Galaxy 290751), ttnn's untilize of them too, and the native tiny-tile read was wrong on some plans; tt-metal's matmul reads them correctly (Galaxy 290751), fallback=True routes there | any | - (IO: typecast, QB2 M=32 +4.9 .. M=512 +22.6) | refused (ValueError) | 4 | `test_automatmul_io.py::test_io_dtypes[*-fp32-*]` |
| int / uint dtypes | **refused** | ValueError: input dtype must be bfloat16, bfloat8_b, bfloat4_b or float32 | - | - | refused | - | `test_automatmul_io.py::test_io_refusals` |
| TILE | **native** | read in place | any | - | native | 124 | `test_automatmul_io.py::test_io_placement` |
| ROW_MAJOR | **converted** | to_layout -> TILE (sharded: to interleaved first) | any | QB2 M=32 2560x4096: +15.87; QB2 M=32 4096x2048: +16.49; QB2 M=512 2560x4096: +47.9; QB2 M=128 2048x3072: +27.72; GLX M=32 2560x4096: +15.72; GLX M=32 4096x2048: +16.28; GLX M=512 2560x4096: +48.94; GLX M=128 2048x3072: +28.2 | refused (ValueError) | - | `test_automatmul_io.py::test_io_row_major_input` |
| 32x32 tiles | **native** | read in place | any | - | native | 124 | `test_automatmul_io.py::test_io_tiles[tile0-32-True]` |
| 16x32 tiles up to 256 rows, 8x32 tiles up to 128 rows (batches folded) | **native** | BANDS tiny-tile plans, one band, on the input's own tile height (spill and K split included, TINY DESIGN 2.71); block-float 16x32 pages read into 64 B-aligned slots at the buffer's aligned page stride (NAT-4) | BANDS P=1 | - | native | - | `test_automatmul_io.py::test_io_tiles`, `::test_io_bfp_tiny_tiles` |
| 16x32 tiles above 256 rows | **refused** | ValueError (NAT11 hotfix 2, 2026-12-18): bf16 was retiled with to_layout -> ROW_MAJOR -> TILE 32x32, which returned wrong data (defect T-3; Galaxy 292916 M 1024 K 2048 PCC 0.015); block-float: the retile's typecast is wrong too; fallback=True runs ttnn.matmul (correct); native through the tiny 1D / 2D programs comes with NAT7 / TINY2 | any | - | refused (tiny tiles above M = 32) | - | `test_automatmul_io.py::test_io_tiles[tile1-512-refused]` |
| 8x32 tiles above 128 rows (batches folded) | **refused** | ValueError: ttnn's device untilize returns wrong data for 8x32 tiles (measured), so no retile; pass 16x32 or 32x32 | - | - | refused | - | `test_automatmul_io.py::test_io_tiles[*-8, 32-256-refused]` |
| tile width != 32 (32x16, ...) | **refused** | ValueError: tile width must be 32 (ttnn's device untilize is wrong for 32x16 tiles, measured) | - | - | refused | - | `test_automatmul_io.py::test_io_tiles[*-32, 16-32-refused]` |
| rank 2 [M, K] | **native** | read in place | any | - | native | 1 | `test_automatmul_io.py::test_io_rank_batch[64x1024-*]` |
| rank 3 [1, M, K] | **native** | read in place | any | - | native | 12 | `test_automatmul_io.py::test_io_rank_batch[1x64x1024-*]` |
| leading dims > 1 against one weight ([1, B, M, K], [B, 1, M, K], rank 5; ttnn's fuse_batch) | **native** | folded into M as a view of the same buffer (each batch's padded tile rows ride along) | any (M = B x padded M) | QB2 M=32 2560x4096: +1.44; QB2 M=32 4096x2048: +1.13; QB2 M=512 2560x4096: -0.34; QB2 M=128 2048x3072: -0.27; GLX M=32 2560x4096: +1.4; GLX M=32 4096x2048: +1.13; GLX M=512 2560x4096: +0.63; GLX M=128 2048x3072: +0.44 | refused (leading dims must be 1) | 18 | `test_automatmul_io.py::test_io_rank_batch` |
| batched and L1 sharded | **native** | the view keeps the shard spec of the folded [B Mp, K] rows | L1S_GATHER / conversion route | 0 (view) | refused (leading dims must be 1) | 2 | `test_automatmul_io.py::test_io_batch_sharded` |
| rank 1 | **refused** | ValueError: input must be [..., M, K] | - | - | refused | - | `-` |
| M not a multiple of 32 (1, 7, 33, 100, 1000) | **native** | padded tile rows computed and dropped | any | - | native | 40 | `test_automatmul_io.py::test_io_unaligned_mn` |
| transpose_a=True | **native** (interleaved 32x32 input of one batch, interleaved output) / converted (sharded, tiny tiles, batched) | 1D / 2D: the tt in0 sender with swapped tile strides, each K block's tiles transposed in mm2d_compute (AMM_IN0_TR); otherwise ttnn.transpose(-2, -1) first | 1D / 2D | native: none (Galaxy pass a vs tt's best: 14.9 / 16.0 us M 32, 97.0 / 107.8 M 1024) | refused (no argument) | - | `test_automatmul_io.py::test_io_transpose_a` |

### Weight (in1)

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| K not a multiple of 32, a ttnn weight | **native** | K compared in whole tiles, computed on the zero-padded tile, as tt-metal (NWT) | any | - | refused | - | `test_automatmul_io.py::test_io_k_padded` |
| K not a multiple of 32, prepare_weight from torch | **refused** | ValueError at prepare_weight: per-device K must be a multiple of 32 | - | - | refused | - | `test_automatmul_io.py::test_io_k_not_multiple_of_32` |
| 32x32 tiles stored transposed (`ttnn.Tile((32, 32), transpose_tile=True)`) | **native** | read as stored; the unpacker transposes each tile (matmul_block's transpose; NWT R2); with transpose_b the two cancel, as tt-metal | any | - | - | - | `test_automatmul_io.py::test_io_transpose_tile` |
| prepare_weight(torch [K, N]): strip layout | **native** | read in place (8 DRAM channels x 4 strips) | any | - | native | - | `test_automatmul.py` |
| ttnn DRAM WIDTH_SHARDED (8 banks, equal shards; the DRAMSharded weight) | **native** | read in place (one request per K row of a strip) | any | - | native | 37 | `test_automatmul_io.py::test_io_weight_kinds[dram_ws]` |
| ttnn DRAM WIDTH_SHARDED with a partial last shard (Llama-70B BH: 3584 as 8 x 480) | **native** | read in place: rows Wb tiles apart in every bank, the last bank's strips cut at the last column; a shape whose cut leaves strips of three widths is refused (ValueError naming prepare_weight, which converts it) | any | - | refused (TT_FATAL) | 2 | `test_automatmul.py::test_automatmul_uneven_dram_sharded_weight` |
| ttnn DRAM interleaved, ceil(N/32) % 8 == 0 | **native** | read in place (bank-major column permutation undone by the writers) | any | - | native | 83 | `test_automatmul_io.py::test_io_weight_kinds[dram_i_n256]` |
| ttnn DRAM interleaved, ceil(N/32) % 8 != 0 | **native** | read in place tile by tile through its TensorAccessor (NAT round 2: tt-metal's own read; natural column order) | 1D (M <= 512, also one row tile) / 2D (priced) | - | refused (same) | 6 | `test_automatmul_io.py::test_io_weight_tiles`, `::test_io_weight_kinds[dram_i_n1100]` |
| ttnn weight in L1 (interleaved, WIDTH / BLOCK_SHARDED), float32 | **native** | read in place tile by tile through its TensorAccessor (1D / 2D); L1 bank serving priced (NAT-4) | 1D / 2D | - | refused (prepare_weight refused too) | - | `test_automatmul_io.py::test_io_weight_kinds`, `::test_io_weight_l1_fp32` |
| ttnn weight in 32x16 tiles (`ttnn.Tile((32, 16))`) | **native** | read in place tile by tile through its TensorAccessor; 32x16 in1 / output / partials CBs, matmul_block (the LLK's in1 32x16 MOP); output in [32, 16] tiles, as tt-metal (NAT8, DESIGN §2.73) | 1D / 2D (priced) | - | refused | - | `test_automatmul_nat8.py` |
| ttnn weight L1 HEIGHT_SHARDED, ROW_MAJOR, other tiles | **refused** | ValueError (L1 HEIGHT_SHARDED: tt-metal refuses it in every config; automatmul's read gave PCC 0.017); ROW_MAJOR / other tiles: prepare_weight converts once via the host | - | - | refused | - | `test_automatmul_io.py::test_io_weight_l1_fp32[l1_hs-*]`, `::test_io_weight_kinds` |
| transpose_b=True ([N, K] weight) | **native** | a plain DRAM-interleaved [N, K] ttnn weight is read in place (NAT round 2: tile indices swapped, each tile transposed in the unpacker); prepare_weight(device, w, transpose_b=True) makes a strip copy (BANDS) | 1D / 2D (in place); any (prepared) | see 'Costs' | refused (no argument) | 9 | `test_automatmul_io.py::test_io_transpose_b`, `::test_io_weight_tiles` |
| batched weight [1, B, K, N], B > 1 (per head / per expert), DRAM interleaved or height-sharded by batch | **native** | read in place by the batched mode (round 3): core (x, g) computes columns [x pcn, (x + 1) pcn) of batches [g bq, (g + 1) bq), its own in0 sender (SKIP_MCAST) and in1 sender-writer (tile by tile, tt-metal's batch loop) | batched (a 2D chunk with bq / bg) | - | refused | 14 | `test_automatmul_io.py::test_io_batched_weight; test_io_batched_dram_sharded_io` |
| batched second operand in L1, interleaved (a GDN recurrence's state, attention's K) | **native** | the batched mode with its L1 variants (TT2 / WFLUSH / SPLIT; NWT-3); QB2 0.70-1.00 of tt's reuse program (exabox 286156) | batched | - | refused | part of ~31 | `test_automatmul_io.py::test_io_batched_weight_l1` |
| batched second operand in L1, sharded by batch (attention P·V's V; HEIGHT, or BLOCK with one shard column) | **native** | INPLACE: the shard is the in1 CB on its cores; BL1_N0: in0 read on NoC0, output on NoC1 (as tt-metal's reuse program); P·V 0.97 of tt on QB2 and Galaxy (exabox 289046 / 289049) | batched | - | refused | part of ~31 | `test_automatmul_io.py::test_io_batched_weight_l1` |
| a runtime second operand re-allocated every call | **native** | the raw-weight cache is keyed on the tensor spec, not the address: one wrap and one plan per signature (NWT R3) | any | - | re-planned per address | ~31 | `test_automatmul_raw.py::test_raw_cache_runtime_operand` |
| bfloat16 / bfloat8_b / bfloat4_b | **native** | stored as given | any | - | native | 124 | `test_automatmul.py::test_automatmul_precisions` |
| N not a multiple of 32 (1000, 2880) | **native** | columns padded to whole tiles at prepare | any | - | native | 6 | `test_automatmul_io.py::test_io_unaligned_mn` |

### Output

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| DRAM interleaved (default) | **native** | written in place | any | - | native | 71 | `test_automatmul_io.py::test_io_placement[*-dram_i-*]` |
| L1 interleaved | **native** | written in place | any | - | native | 16 | `test_automatmul_io.py::test_io_placement[*-l1_i-*]` |
| L1 width-sharded, explicit spec | **native** | each core writes its tiles into the shards (GATHER); conversion route: to_memory_config | L1S_GATHER / 2D (the writers' TensorAccessor) | - | native | 23 | `test_automatmul_io.py::test_io_placement[*-l1_ws-*]` |
| ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG (no spec) | **native** | tt-metal's DRAM-sharded matmul output layout (ceil(Nt / C) tiles per core) | L1S_GATHER / 2D (the writers' TensorAccessor) | - | native | 5 | `test_automatmul_io.py::test_io_placement[*-l1_ws_nospec-*]` |
| L1 width-sharded, odd grid, uneven last shard | **native** | as width-sharded | L1S_GATHER / 2D (the writers' TensorAccessor) | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_ws_odd-*]` |
| L1 height-sharded, explicit spec | **native** | as width-sharded | L1S_GATHER / 2D (the writers' TensorAccessor) | - | native | 2 | `test_automatmul_io.py::test_io_placement[*-l1_hs-*]` |
| L1 block-sharded ROW_MAJOR, explicit spec | **native** | as width-sharded | L1S_GATHER / 2D (the writers' TensorAccessor) | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_bs-*]` |
| L1 block-sharded COL_MAJOR | **native** | written in place (GATHER's shard tables / the 2D writers' TensorAccessor; NAT) | L1S_GATHER / 2D | - (IO: converted, QB2 M=32 +3.3, M=512 +16.3) | refused (TT_FATAL) | - | `test_automatmul_io.py::test_io_placement[*-l1_bs_cm-*]` |
| L1 height / block-sharded without a shard spec | **refused** | ValueError: needs a shard spec (only width-sharded is derived) | - | - | refused (TT_FATAL) | - | `test_automatmul_io.py::test_io_refusals` |
| DRAM width / height-sharded | **converted** | written DRAM interleaved, then to_memory_config | any | QB2 M=32 2560x4096: +3.87; QB2 M=32 4096x2048: +2.64; QB2 M=512 2560x4096: +42.52; QB2 M=128 2048x3072: +8.6; GLX M=32 2560x4096: +3.85; GLX M=32 4096x2048: +2.83; GLX M=512 2560x4096: +43.17; GLX M=128 2048x3072: +9.56 | refused (ValueError) | - | `test_automatmul_io.py::test_io_placement[*-dram_ws-*]` |
| DRAM block-sharded | **refused** | ValueError (ttnn does not support DRAM block sharding) | - | - | refused | - | `-` |
| bfloat16 | **native** | packed by the kernels | any | - | native | 90 | `test_automatmul_io.py::test_io_dtypes[*-bf16-*]` |
| float32 | **native** | the fp32 accumulator packed as is | any | QB2 M=32 2560x4096: +1.18; QB2 M=32 4096x2048: +0.28; QB2 M=512 2560x4096: +13.42; QB2 M=128 2048x3072: -0.2; GLX M=32 2560x4096: +1.08; GLX M=32 4096x2048: +0.31; GLX M=512 2560x4096: +12.48; GLX M=128 2048x3072: +0.51 | native | 3 | `test_automatmul_io.py::test_io_dtypes[*-fp32-*]` |
| bfloat8_b | **native** | packed from the fp32 Dst by the kernels (cb_out Bfp8_b; 32x32 tiles and, NAT-4, 16x32 tiles in 64 B-aligned slots); with a bias added after the call (32x32 tiles): packed bf16, then typecast; 8-row tiles: refused (NAT11, tt-metal defect T-1: typecast writes past its buffer on tiny tiles) | any | - (IO: typecast, QB2 M=32 +1.7 .. +2.5, M=512 +15.3) | refused (ValueError) | 31 | `test_automatmul_io.py::test_io_dtypes[*-bf8-*]`, `::test_io_bfp_tiny_out` |
| bfloat4_b | **native** | as bfloat8_b (Bfp4_b) | any | - (IO: typecast, as bf8) | refused (ValueError) | - | `test_automatmul_io.py::test_io_dtypes[*-bf4-*]` |
| dtype=None | **native** | the input's dtype, as ttnn.matmul (bf16 in -> bf16; bf8 in -> bf8 packed by the kernels) | any | - | bf16 always | 40 | `test_automatmul_io.py::test_io_dtypes[*-None-*]` |
| ROW_MAJOR (program_config.untilize_out on ttnn.matmul, or a ROW_MAJOR output_tensor) | **native** | 1D / 2D: compute's untilize pass and row-page writers (NAT12b); both routes priced per signature (plan_call: the tiled walk, then the row-major walk bounded by tiled + to_layout), the cheaper runs: never slower than the tiled + to_layout route (NAT13); converted (to_layout) for sharded I/O, tiny tiles, batched weights, SwiGLU, transpose_a, a block-float output, an unfused bias | any | NAT12B_RM_COST | ignored (no argument) | 2 | `test_automatmul_nat12.py::test_rm_*` |
| output_tile | **native** | the input's tile height x 32; any other output_tile refused (ValueError) | any | - | no argument | 7 | `test_automatmul_io.py::test_io_refusals` |
| output_tensor = the default output's spec | **native** | written in place | any | - | native | - | `test_automatmul_io.py::test_io_output_tensor[native]` |
| output_tensor of another dtype / placement / layout (bf8 / bf4 of the default placement: native, written in place) | **converted** | computed, then copy into it | any | QB2 M=32 2560x4096: +2.47; QB2 M=32 4096x2048: +1.9; QB2 M=512 2560x4096: +15.75; QB2 M=128 2048x3072: +4.28; GLX M=32 2560x4096: +2.44; GLX M=32 4096x2048: +1.96; GLX M=512 2560x4096: +16.15; GLX M=128 2048x3072: +4.08 | refused (ValueError) | - | `test_automatmul_io.py::test_io_output_tensor` |

### Arguments

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| activation= / program_config.fused_activation: relu, silu, gelu, gelu_tanh, tanh, sigmoid, relu6, hardsigmoid, hardtanh, selu, softplus (round 3) | **native** | fused in the pack (SFPU form H / packer ReLU) | any | - | native (activation=; program_config not accepted) | 13 | `test_automatmul_act.py; test_automatmul_io.py::test_io_program_config` |
| SwiGLU on a paired weight | **native** | fused pair fold | any | - | native | 2 | `test_automatmul_epi.py` |
| bias ([N], [1, N], [1, 1, 1, N], full [.., M, N]) | **native** (row bias) / converted (full bias) | a row bias (any float dtype, 32x32 tiles, interleaved or sharded; any output placement) is added to the fp32 result in the kernels before the activation (BANDS / GATHER / 2D / 1D, NAT; ROWS, NAT5: wdist reads the bias after the weight and multicasts it as one more block, compute.cpp's bias pass); a full [M, N] bias: ttnn.add after the matmul with the activation as its post-op (tt-metal's default program adds it after too; open: tt fuses it in an explicit reuse config) | BANDS / GATHER / 2D / 1D fused; ROWS: + add | fused: no conversion (CMP vs tt-metal's fused bias, NAT section above: 0.74-0.83). The add after (ROWS, full bias; IO's traced numbers): QB2 M=32 2560x4096 +3.52, M=512 +21.8; GLX M=32 +3.57, M=512 +22.85 | refused (no argument) | 7 | `test_automatmul_io.py::test_io_bias`, `::test_io_bias_fused_paths`, `::test_io_bias_inplace`, `::test_io_bias_kinds` |
| bias with activation='swiglu' (a prepared paired weight: no user-visible pair order for the bias) | **refused** | ValueError | - | - | refused | - | `test_automatmul_io.py::test_io_refusals` |
| collectives: bias with SwiGLU on tt-metal's fuse_swiglu weight read in place (GCL4 F22; tt's fused AG adds the bias before the fold) | **native** | the 2D program, bias before the pair fold, on the split path and (F22b) the fused AG's program, the path priced | any | - | native | - | `test_automatmul_ccl_bias.py::test_ag_swiglu_bias` |
| collectives: all-gather fused_activation / activation, any ttnn UnaryOpType / UnaryWithParam (GCL4 on NAT17's P2) | **native** | fused into the 2D epilogue after the bias (KEY:UNARY) on the fused AG and the split path; LGAMMA: one ttnn.unary_chain after (as ttnn.linear) | FusedAG / split | - | native | - | `test_automatmul_ccl_bias.py::test_ag_fused_activation_unary` |
| compute_kernel_config (math_fidelity, fp32_dest_acc_en, packer_l1_acc, math_approx_mode) | **native** | fidelity: a plain weight's (a prepared weight's must match); fp32_dest_acc_en honoured (False: a bf16 Dst and bf16 partials, as tt-metal; a float32 output keeps the fp32 Dst; ISR-7); math_approx_mode honoured for a fused activation on a bf16 / bf8 / bf4 output (False: tt-metal's fp32-accurate code, as ttnn.linear; True or no config: form H, at least as accurate; CLK, DESIGN §2.47); packer_l1_acc, dst_full_sync_en accepted and ignored | any | - | refused (TypeError: no argument) | 110 | `test_automatmul_io.py::test_io_compute_kernel_config`, `test_automatmul_act_fast.py::test_math_approx_mode` |
| program_config (1D / 2D / DRAMSharded / ...) on the whole grid | **native** | fused_activation and untilize_out taken; the tuning fields (blocking, subblocks, per_core_*, num_workers_per_dram_bank, hop_cores, ...) ignored silently: automatmul plans them | any | - | refused (TypeError: no argument) | 84 | `test_automatmul_io.py::test_io_program_config` |
| program_config with compute_with_storage_grid_size smaller than the device's worker grid (e.g. tt_transformers' 8 x 8 on BH 11 x 10) | **refused** | ValueError: automatmul plans over the whole device, so the cores the config leaves free would be used; not checked with a sub_device_id (USE, user decision 2026-12-16) | - | - | accepted, ignored | part of 84 | `test_automatmul_use.py::test_use_program_config_grid` |
| core_grid | **refused** | ValueError: automatmul plans its own grid; a rectangular sub_device_id keeps it on a rectangle, ttnn.matmul runs on a given grid (USE) | - | - | accepted, ignored | 6 | `test_automatmul_io.py::test_io_program_config`, `test_automatmul_use.py::test_use_fallback` |
| activation= / program_config.fused_activation outside the fusable list (ttnn.linear's other strings: exp, sqrt, rsqrt, recip, log*, sin / cos / sinh / cosh, abs, sign, square, xielu, hardmish, mish; any UnaryOpType / UnaryWithParam) | **native** | NAT12 (DESIGN.md 2.81): tt-metal's SFPU op (unary_op_utils get_defines) on the math thread over each final subblock's Dst tiles, after the fused bias, in every plan family (BANDS, GATHER, ROWS, 1D, 2D, batched, GCB); priced per op (measured cycles per tile and per application); math_approx_mode false as tt-metal's unary program; an op tt-metal has no SFPU form of is refused (ttnn.unary_chain refuses it too); NAT13: the ops tt-metal runs with a dedicated unary kernel (HARDSWISH, LOGSIGMOID, LOGIT, WHERE_TSS, MAC_TSS, IDENTITY) as one-tile chains of its generic SFPU ops (HARDSWISH: one SFPU pass); LGAMMA (a five-Dst-tile kernel) runs after the call by ttnn.unary_chain, as ttnn.linear runs it (open: a native multi-tile epilogue) | any | - | refused | - | `test_automatmul_nat12.py`, `test_automatmul_use.py::test_use_trailing_activation` |
| in0_column_offset | **native** | read in place: the in0 readers' row stride = a's padded width in tiles, start tile + offset / 32 (1D / 2D: both in0 senders' compile arg 1; BANDS / ROWS: astream_out's Kt_in and AMM_IN_KOFF, natural-K-order weights) (tile-aligned offset, interleaved TILE a, no transpose_a, one weight matrix, as tt-metal's validate_matmul_in0_column_window; NAT5; was one ttnn.slice) | any interleaved | - | TypeError | 2 | `test_automatmul_nat5.py::test_nat5_in0_column_offset`, `test_automatmul_use.py::test_use_linear_arguments` |
| prefetcher_pipes | **native** (gather_in0: the activation's ring, K or ring order, padded K; mcast_in0: interleaved or width-sharded activation, interleaved or sharded output, fused bias, streamed activation at large M; both: any ttnn unary activation fused, untilize_out written row-major by the program) | - | - | - | ValueError (no 1D config, transpose, gather_in0 bias) | 2 | `test_automatmul_pipe.py`, `test_automatmul_use.py::test_use_linear_arguments` |
| fallback=True / AMM_FALLBACK=1 | opt-in | a refused call (ValueError / TypeError / NotImplementedError, unknown kwargs included) runs ttnn.linear (bias, in0_column_offset, amm.linear) or ttnn.matmul with the caller's arguments; last_info = {mode: "ttnn.linear" / "ttnn.matmul", fallback: the refusal}; logged once per refusal and shapes; needs a weight ttnn can read; never on a trace-capture refusal (USE) | ttnn | - | - | - | `test_automatmul_use.py::test_use_fallback` |
| global_cb (prefetcher) | **native** (gather_in0's contract: activation and output L1 width-sharded on the GCB's receivers) | - | - | - | refused (TypeError) | 10 | `test_automatmul_gcb.py` |
| sub_device_id | **native** | planned and run on the sub-device's worker rectangle (1D / 2D; the program translated to it; NAT-4); a non-rectangular sub-device: ValueError | 1D / 2D | - | refused (TypeError) | 12 | `test_automatmul_io.py::test_io_sub_device` |
| trace capture and replay, program cache | **native** for warmed signatures | plans cached per call signature on whole input tiles (USE: M 33..64 share one plan; LRU of 256 signatures per weight), programs per exact shape; conversions are ttnn ops (traceable). A signature first seen inside a capture raises ValueError naming the warm-up (tt-metal loads no new program during a capture, for ttnn.linear neither); `amm.warmup(w, Ms, ...)` builds signatures ahead (USE) | any | - | native | 124 | `test_automatmul_io.py::test_io_trace_and_cache`, `test_automatmul_use.py::test_use_trace_unwarmed` |
| mesh device (any shape; SPMD) | **native** | one program per die; weights replicated / split by prepare_weight | any | - | native | 124 | `test_automatmul_io.py::test_io_mesh; test_automatmul.py::test_automatmul_mesh` |

### mlp()

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| mlp(): x bf16 TILE, interleaved; fused path only M <= 32 and interleaved I/O | **native** | else the split pair (two matmuls) | MLP_FUSED (plan='fused') / MLP_SPLIT | - | native | - | `test_automatmul_mlp.py` |
| mlp(): any x / output matmul takes (bf8 / bf4 / fp32, row-major, tiny tiles, sharded, batch dims; sharded output) | as matmul (native or converted) | USE2 (DESIGN §2.51): the split pair, each half a matmul call through matmul_io (its checks and conversions; last_info io, the down call's prefixed "down: ") | MLP_SPLIT | as matmul's | refused | - | `test_automatmul_use2.py::test_use2_mlp_conversions`, `test_automatmul_mlp.py::test_mlp_input_checked` |

### Fused collectives (GCL's entry points)

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| all_gather_matmul / matmul_reduce_scatter: x [1, 1, S, K'] bf16 TILE 32x32, S % 32 == 0 | **native** | x not DRAM interleaved is copied to DRAM (FIX-1) | FusedAG / FusedRS / split | - | native | 10 | `test_automatmul_ccl.py` |
| collectives on a Galaxy (any group of either axis of the 8 x 4 mesh, ring or line; GCL, DESIGN §2.23) | **native** | own signatures and torch-prepared weights | FusedAG / FusedRS / split | - | refused | 10 | `test_automatmul_glxmesh.py` |
| collectives (GCL2, DESIGN §2.52): tt-metal's signatures (all_gather_minimal_matmul_async, all_gather_matmul_async, minimal_matmul_strided_reduce_scatter_async, matmul_reduce_scatter_async); ttnn weights read in place (bf16 / bf8_b / bf4_b / fp32, DRAM interleaved or width-sharded, fuse_swiglu tile pairs); bf8 / bf4 x gathered natively; batch-folded x; output dtype; DRAM / L1 interleaved output; bias; persistent output; the gather buffer | **native** | AG: natural G + the in1 K map (fused), natural G + matmul (split); RS: split for any non-X8 call | FusedAG / split | - | refused | 10 | `test_automatmul_ccl_io.py` |
| collectives (GCL3, DESIGN §2.55): fp32 x gathered natively in 1-tile packets, either weight kind; bf8_b / bf4_b x in 4-tile packets | **native** | automatmul's gather (fused or split, priced) | FusedAG / split | - | converted | - | `test_automatmul_ccl_io.py::test_ag_x_dtype` |
| collectives (GCL7, DESIGN §2.83): a Galaxy line (FABRIC_1D, Topology.Linear) all-gather + matmul | **native** | the fused path gathers by fabric multicast where priced cheaper (every audited line call: each worker sends its own slice once, the routers forward), store-and-forward otherwise; rings and QB2 unchanged | FusedAG | - | converted | - | `test_automatmul_ccl_io.py` (line cases) |
| collectives (GCL7, DESIGN §2.83): tt-metal's topology argument (Linear on a ring fabric) | **native (parity)** | accepted; the group runs the fabric's topology (a ring on FABRIC_1D_RING), as tt-metal's Linear on a ring fabric measures at its Ring speed (Galaxy 296161); a real line there measured correct but 1.04-1.44 of tt, so it is not run | FusedAG / split | - | - | - | `test_automatmul_ccl_io.py` |
| collectives (GCL5, DESIGN §2.76): all_gather_minimal_matmul_async / all_gather_matmul's addcmul ternary (y = a + s (x W + bias) b; a [.., S, N'], b one row or [.., S, N']; bf16 / bf8_b / bf4_b / fp32 operands, any placement; interleaved or L1-sharded output) | **native** | the 2D programs read a / b on the in0 RISC (amm_tern.h) and apply it after the bias in the last K block (mm2d_compute AMM_TERN); with it the split path's planners offer 2D plans only (another plan forced: refused) | FusedAG / split (2D, L1S native 2D) | - | converted | - | `test_automatmul_ccl_addcmul.py` |
| collectives (GCL5, DESIGN §2.76): minimal_matmul_strided_reduce_scatter_async's addcmul on the RS output (a [.., S, N / n], b one row or full, in the RS dtype; a closed ring; DRAM / L1 interleaved output) | **native** | the RS's last step: tt-metal's ring strided RS program with its fused addcmul (rs_tern) | split | - | converted | - | `test_automatmul_ccl_addcmul.py::test_mmrs_addcmul` |
| collectives (GCL4, DESIGN §2.69): the split paths' matmul through matmul_io: a bias and the activation after it applied whatever plan the matmul picks (fused where the plan fuses it, else one ttnn.add, as amm.matmul); a persistent output with a fusable bias written in place | **native** | matmul_io (the same routes as amm.matmul); `matmul()` refuses (TT_FATAL) a bias it cannot fuse outside matmul_io | split | - | dropped the bias / activation on a non-fusing plan (ROWS: K 2048, N' 256, S >= 4096) | - | `test_automatmul_ccl_bias.py` |
| collectives (GCL4): the RS split path's output: bf8_b / bf4_b (C5: partials in the output dtype, reduced by tt-metal's RS, as tt-metal's fused RS ops), a sharded placement (C6: written by tt-metal's reduce_scatter_minimal_async), a persistent output (C7: the RS's own output buffer); a priced RS with x not in DRAM takes the split path (x read in place) | **native** | no op after the RS; a placement tt-metal's RS refuses: DRAM + to_memory_config, recorded in last_info io | split | - | converted (typecast / to_memory_config / copy) | - | `test_automatmul_ccl_bias.py::test_rs_split_native_output` |
| collectives (GCL4 C1): all-gather x in L1 interleaved or L1 / DRAM width-sharded with a weight read in place | **native** | tt-metal's all_gather reads x in place, then automatmul's matmul (split; no copy of x) | split | - | native | - | `test_automatmul_ccl_io.py::test_ag_x_in_place` |
| collectives (C4): matmul_reduce_scatter's split path is two ops (automatmul's matmul, then tt-metal's reduce_scatter_minimal_async) where tt-metal's fused op is one | **native (parity)**: not counted against the bar, since tt-metal's fused op is slower on every benched shape. GCL3 ABBA (exabox 290786 Galaxy 8 x 4 ring, 290788 QB2 (1, 4), S 128-4096; split vs tt's best of tt_mmrs / tt_split / tt_split_mm): Galaxy q_down 0.70-0.91, q_wo 0.68-0.78, l70_ff1 0.50-0.73 of tt; QB2 q4_down 0.57-0.85, q4_wo 0.62-0.85 | matmul + tt RS | split | - | - | - | `scratchpad/gcl3/exa` (gcl3_an.py) |
| collectives: a 2D fabric config's reduce-scatter (GCL-6; GCL9: the all-gather is native, below); an all-gather sharded output memory_config (fused path); chunks / chunk_sizes; the RS's addcmul off a closed ring (beyond tt: its MMRS is Ring only) or with operands not in the RS dtype (beyond tt: tt-metal's MMRS accepts them and returns wrong data, defect T-9); the RS's addcmul with a sharded memory_config (beyond tt: its RS writer does not build with a width-sharded output, GCL4's T-8) | **converted** | 2D fabric RS: automatmul's matmul then tt-metal's reduce_scatter_minimal_async (tt-metal's own fused MMRS hangs under 2D, T-7); sharded output: one to_memory_config; chunks: one ttnn.slice each; the RS's addcmul off a ring / in other dtypes: one ttnn.addcmul after the RS; with a sharded memory_config: native addcmul into an interleaved output, then one to_memory_config (both in the RS weight's io) | split | one ttnn op | refused | - | `test_automatmul_ccl_io.py`, `test_automatmul_ccl_addcmul.py` |
| collectives: an all-gather + matmul under a 2D fabric config (FABRIC_2D; any group whose dies are fabric neighbours: every Galaxy axis), any x dtype, a ttnn weight in place or a prepared one, fused or split | **native** (GCL9, DESIGN 2.89) | automatmul's gather on the 2D packet header (unicast / line multicast routes), fused or split as priced | fused / split | - | - | - | Galaxy 296583: test_fabric_2d 30 / 30, the AG suites under FABRIC_2D 64 / 64, 100 k race 32 records clean; 296582 ABBA: 38 / 40 <= tt's best (geomean 0.836), tt's fused 2D op (2 x 5, 1 x 9 untransposed; transposed refused) slower everywhere; over: q_gdn_out S 4096 bf16 1.012 / bf8 1.041 behind tt's split (GCL9-1). A 2D group that is not a neighbour chain keeps ttnn.all_gather + automatmul's matmul |
| collectives: all-gather weight in L1 interleaved (GCL4) | **native** | read in place by the fused AG's 2D in1 sender (or the split path's matmul), priced | FusedAG / split | - | native | - | `test_automatmul_ccl_bias.py::test_ag_weight_in_l1` |
| collectives: S % 32 != 0 (tt-metal refuses it too), FSDP, transpose_a / b, sub-devices, an L1-sharded all-gather weight | **refused** | ValueError | - | - | refused | - | `test_automatmul_ccl_io.py` |
| collectives, tt-metal acceptance (GCL4 probes, Galaxy 295920 / 296193: tt accepts, PCC 0.99999 per die): two-tensor RS input ([prefix, suffix] over K; minimal_matmul_strided_reduce_scatter_async and matmul_reduce_scatter_async): TILE 32x32 in one dtype (bf16 / bf8_b / fp32 measured by tt; bf4_b too), the same M; each part DRAM or L1, interleaved or sharded (WIDTH_SHARDED measured by tt; HEIGHT / BLOCK read through the same accessor), mixed placements (e.g. L1 interleaved + DRAM interleaved); each on its own padded tiles (a prefix K not a multiple of 32 against a weight padded per segment, as tt) | **native** | one 2D program: automatmul's in0 sender reads K tiles [0, ceil(Kp / 32)) from the prefix and the rest from the suffix in place (AMM_IN0_KSPL, every K block inside one tensor; no concat, no reshard): two interleaved parts in one buffer type by bank, any other pair each through its own TensorAccessor (AMM_IN0_ACC), then the RS (with its addcmul when given); refused (ValueError): two dtypes (tt refuses it too), 16x32 / 8x32 or row-major parts (tt accepts 16x32 and is wrong: T-13), a sharded part with leading dims to fold, transpose_a, in0_column_offset, batched / sparse weights, more than two tensors | split (2D) | - | refused | - | `test_automatmul_ccl_bias.py::test_rs_two_tensor*`, `p_tt_probe.py rs_two_tensor` |
| collectives, tt-metal acceptance: FSDP-fused all-gather (fsdp_cluster_axis) | tt's validation needs the FSDP ring size == the gather ring size (a square mesh: neither QB2 1 x 4 nor the Galaxy 8 x 4 whole mesh; the 8 x 4 probe: refused, K vs K_w); a 4 x 4 Galaxy submesh under FABRIC_1D_RING failed tt's fabric router sync (295920) before the op ran; under FABRIC_1D (Linear, 2 links x 2 workers, grid 4 x 8) it hangs (Galaxy 296364, T-12: observed hang, not confirmed as a tt defect; tt's only FSDP test is Wormhole-only), and 2 x 2 on grid 8 x 4 and 2 x 4 are refused, so FSDP stays refused | automatmul refuses it | - | - | - | - | `p_tt_fsdp.py` |
| collectives, tt-metal acceptance: the AG's non-transposed grid (force_transpose=False), FABRIC_1D and FABRIC_2D | tt accepts, PCC 0.99999 (a tt tuning field: automatmul plans its own grid); the transposed grid under FABRIC_2D: tt refuses | served (planned) | - | - | - | - | `p_tt_probe.py ag_base_notr` |

#### Serving mode by placement, M = 32 (1024 x 1024 bf8 HiFi2; +conv: converted by matmul_io; NAT tree 8a333705693, QB2 qb2-120-p04t03, 2026-12-04)

| in0 \ out | dram_i | l1_i | l1_ws | l1_ws_nospec | l1_ws_odd | l1_hs | l1_bs | l1_bs_cm | dram_ws | dram_hs |
|---|---|---|---|---|---|---|---|---|---|---|
| dram_i | BANDS | BANDS | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | BANDS +conv | BANDS +conv |
| l1_i | BANDS | BANDS | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | BANDS +conv | BANDS +conv |
| l1_ws | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_ws_odd | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_ws_cm | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_ws_nonrect | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_hs | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_bs | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_bs_cm | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv |
| dram_ws | BANDS +conv | BANDS +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | BANDS +conv | BANDS +conv |
| dram_hs | BANDS +conv | BANDS +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | BANDS +conv | BANDS +conv |

#### Serving mode by placement, M = 256 (1024 x 1024 bf8 HiFi2; +conv: converted by matmul_io; NAT tree 8a333705693, QB2 qb2-120-p04t03, 2026-12-04)

| in0 \ out | dram_i | l1_i | l1_ws | l1_ws_nospec | l1_ws_odd | l1_hs | l1_bs | l1_bs_cm | dram_ws | dram_hs |
|---|---|---|---|---|---|---|---|---|---|---|
| dram_i | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D +conv | 2D +conv |
| l1_i | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D +conv | 2D +conv |
| l1_ws | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D +conv | 2D +conv |
| l1_ws_odd | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D +conv | 2D +conv |
| l1_ws_cm | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D +conv | 2D +conv |
| l1_ws_nonrect | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D +conv | 2D +conv |
| l1_hs | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D +conv | 2D +conv |
| l1_bs | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D +conv | 2D +conv |
| l1_bs_cm | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D | 2D +conv | 2D +conv |
| dram_ws | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv |
| dram_hs | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv | 2D +conv |

Above M = 256 an L1-sharded input / output runs the 2D program on the tensors as they are (32 cells of `test_io_sharded_native_prefill`, M = 512 / 1024: all 2D, no conversion).

## Costs

IO's conversion costs (2026-12-02, before NAT). The cells NAT made native (bf8 / bf4 / fp32 in, bf8 / bf4 out, L1 block
COL_MAJOR in / out, L1-sharded above M = 256) no longer pay them; their timings against tt-metal's best configuration
are in "NAT: automatmul vs tt-metal" below. Traced device time per call (one call captured, 50 replays, us), bf8 HiFi2 weight. QB2: TTOP qb2-120-p04t03 die 0 (job run-20261202T061242-525a4b); GLX: a BH Galaxy chip (TTOP bh-glx-120-d06u02 chip 0); 2026-12-02. ttnn.linear: the same input / output configuration, program_config None, the plain ttnn weight (DRAM interleaved), HiFi2 fp32 accumulation; an error there is a configuration ttnn.linear itself refuses.

| cell | M x K x N | QB2 automatmul | QB2 conversion | QB2 ttnn.linear | GLX automatmul | GLX conversion | GLX ttnn.linear |
|---|---|---|---|---|---|---|---|
| in_l1_reshard | 32 x 2560 x 4096 | 29.8 | +1.8 | 137.8 | 30.3 | +1.7 | 138.8 |
| out_reshard | 32 x 2560 x 4096 | 31.3 | +3.3 | refused | 31.9 | +3.3 | refused |
| out_copy | 32 x 2560 x 4096 | 30.5 | +2.5 | 59.2 | 31.0 | +2.4 | 59.0 |
| native | 32 x 2560 x 4096 | 28.0 | - | 59.8 | 28.6 | - | 60.0 |
| in_bf8 | 32 x 2560 x 4096 | 32.7 | +4.7 | 58.3 | 33.2 | +4.7 | 59.1 |
| in_fp32 | 32 x 2560 x 4096 | 32.9 | +4.9 | 63.4 | 33.4 | +4.9 | 63.9 |
| in_row_major | 32 x 2560 x 4096 | 43.9 | +15.9 | refused | 44.3 | +15.7 | refused |
| in_dram_ws | 32 x 2560 x 4096 | 32.6 | +4.6 | refused | 32.9 | +4.4 | refused |
| in_batch4 | 32 x 2560 x 4096 | 29.5 | +1.4 | 104.9 | 30.0 | +1.4 | 104.9 |
| in_transpose_a | 32 x 2560 x 4096 | 32.8 | +4.8 | 60.1 | 33.4 | +4.8 | 59.8 |
| out_bf8 | 32 x 2560 x 4096 | 30.5 | +2.5 | 59.1 | 30.7 | +2.1 | 59.1 |
| out_bf4 | 32 x 2560 x 4096 | 30.5 | +2.5 | 58.7 | 30.9 | +2.4 | 58.7 |
| out_fp32 | 32 x 2560 x 4096 | 29.2 | +1.2 | 61.5 | 29.6 | +1.1 | 61.5 |
| out_dram_ws | 32 x 2560 x 4096 | 31.9 | +3.9 | refused | 32.4 | +3.8 | refused |
| bias | 32 x 2560 x 4096 | 31.5 | +3.5 | 59.7 | 32.1 | +3.6 | 59.7 |
| bias_silu | 32 x 2560 x 4096 | 32.7 | +4.7 | 63.2 | 33.5 | +4.9 | 63.3 |
| bf8_in_bias_bf8_out | 32 x 2560 x 4096 | 38.3 | +10.3 | 57.5 | 38.9 | +10.4 | 57.6 |
| in_l1_reshard | 32 x 4096 x 2048 | 26.0 | +2.3 | 108.6 | 26.2 | +2.3 | 109.3 |
| out_reshard | 32 x 4096 x 2048 | 26.0 | +2.3 | refused | 26.4 | +2.5 | refused |
| out_copy | 32 x 4096 x 2048 | 25.6 | +1.9 | 84.4 | 25.9 | +2.0 | 84.4 |
| native | 32 x 4096 x 2048 | 23.7 | - | 84.8 | 23.9 | - | 84.8 |
| in_bf8 | 32 x 4096 x 2048 | 34.3 | +10.7 | 82.4 | 33.6 | +9.7 | 82.6 |
| in_fp32 | 32 x 4096 x 2048 | 35.3 | +11.7 | 91.0 | 34.8 | +10.9 | 92.0 |
| in_row_major | 32 x 4096 x 2048 | 40.1 | +16.5 | refused | 40.2 | +16.3 | refused |
| in_dram_ws | 32 x 4096 x 2048 | 29.3 | +5.6 | refused | 29.8 | +5.9 | refused |
| in_batch4 | 32 x 4096 x 2048 | 24.8 | +1.1 | 155.1 | 25.0 | +1.1 | 156.1 |
| in_transpose_a | 32 x 4096 x 2048 | 29.6 | +5.9 | 85.0 | 30.2 | +6.3 | 85.1 |
| out_bf8 | 32 x 4096 x 2048 | 25.3 | +1.7 | 84.3 | 25.5 | +1.6 | 84.3 |
| out_bf4 | 32 x 4096 x 2048 | 25.3 | +1.6 | 84.2 | 25.6 | +1.6 | 84.2 |
| out_fp32 | 32 x 4096 x 2048 | 23.9 | +0.3 | 85.6 | 24.2 | +0.3 | 86.4 |
| out_dram_ws | 32 x 4096 x 2048 | 26.3 | +2.6 | refused | 26.7 | +2.8 | refused |
| bias | 32 x 4096 x 2048 | 25.9 | +2.3 | 84.8 | 26.5 | +2.6 | 85.7 |
| bias_silu | 32 x 4096 x 2048 | 26.9 | +3.2 | 88.1 | 27.3 | +3.4 | 88.2 |
| bf8_in_bias_bf8_out | 32 x 4096 x 2048 | 38.2 | +14.5 | 82.1 | 38.0 | +14.1 | 82.2 |
| in_l1_reshard | 512 x 2560 x 4096 | 80.5 | +7.8 | 648.3 | 78.1 | +8.6 | 648.9 |
| out_reshard | 512 x 2560 x 4096 | 89.0 | +16.3 | refused | 87.7 | +18.2 | refused |
| out_copy | 512 x 2560 x 4096 | 88.5 | +15.8 | 127.0 | 85.6 | +16.2 | 127.3 |
| native | 512 x 2560 x 4096 | 72.7 | - | 134.6 | 69.5 | - | 135.5 |
| in_bf8 | 512 x 2560 x 4096 | 86.0 | +13.3 | 132.3 | 82.5 | +13.0 | 135.1 |
| in_fp32 | 512 x 2560 x 4096 | 95.3 | +22.6 | 140.5 | 89.7 | +20.3 | 138.7 |
| in_row_major | 512 x 2560 x 4096 | 120.6 | +47.9 | refused | 118.4 | +48.9 | refused |
| in_dram_ws | 512 x 2560 x 4096 | 84.8 | +12.1 | refused | 84.5 | +15.0 | refused |
| in_batch4 | 512 x 2560 x 4096 | 72.4 | -0.3 | 269.0 | 70.1 | +0.6 | 268.5 |
| in_transpose_a | 512 x 2560 x 4096 | 85.3 | +12.6 | 149.9 | 82.8 | +13.3 | 152.0 |
| out_bf8 | 512 x 2560 x 4096 | 88.0 | +15.3 | 127.4 | 85.6 | +16.1 | 128.0 |
| out_bf4 | 512 x 2560 x 4096 | 85.4 | +12.7 | 123.2 | 83.4 | +13.9 | 123.1 |
| out_fp32 | 512 x 2560 x 4096 | 86.1 | +13.4 | 152.5 | 82.0 | +12.5 | 153.0 |
| out_dram_ws | 512 x 2560 x 4096 | 115.2 | +42.5 | refused | 112.7 | +43.2 | refused |
| bias | 512 x 2560 x 4096 | 94.5 | +21.8 | 136.2 | 92.3 | +22.9 | 135.8 |
| bias_silu | 512 x 2560 x 4096 | 94.0 | +21.3 | 163.7 | 94.3 | +24.8 | 162.3 |
| bf8_in_bias_bf8_out | 512 x 2560 x 4096 | 123.3 | +50.6 | 125.1 | 120.0 | +50.5 | 126.0 |
| in_l1_reshard | 128 x 2048 x 3072 | 24.6 | -2.8 | 116.5 | 29.7 | +2.7 | 117.5 |
| out_reshard | 128 x 2048 x 3072 | 33.2 | +5.8 | refused | 30.4 | +3.3 | refused |
| out_copy | 128 x 2048 x 3072 | 31.6 | +4.3 | 70.6 | 31.1 | +4.1 | 66.9 |
| native | 128 x 2048 x 3072 | 27.4 | - | 72.6 | 27.0 | - | 69.3 |
| in_bf8 | 128 x 2048 x 3072 | 38.5 | +11.1 | 66.6 | 39.4 | +12.3 | 63.2 |
| in_fp32 | 128 x 2048 x 3072 | 40.9 | +13.5 | 85.8 | 42.2 | +15.2 | 82.4 |
| in_row_major | 128 x 2048 x 3072 | 55.1 | +27.7 | refused | 55.2 | +28.2 | refused |
| in_dram_ws | 128 x 2048 x 3072 | 33.8 | +6.4 | refused | 34.3 | +7.3 | refused |
| in_batch4 | 128 x 2048 x 3072 | 27.1 | -0.3 | 192.5 | 27.5 | +0.4 | 189.2 |
| in_transpose_a | 128 x 2048 x 3072 | 34.3 | +6.9 | 71.6 | 34.8 | +7.8 | 68.1 |
| out_bf8 | 128 x 2048 x 3072 | 31.6 | +4.3 | 70.6 | 31.9 | +4.8 | 66.9 |
| out_bf4 | 128 x 2048 x 3072 | 31.4 | +4.0 | 69.4 | 30.8 | +3.8 | 66.5 |
| out_fp32 | 128 x 2048 x 3072 | 27.2 | -0.2 | 76.9 | 27.6 | +0.5 | 73.4 |
| out_dram_ws | 128 x 2048 x 3072 | 36.0 | +8.6 | refused | 36.6 | +9.6 | refused |
| bias | 128 x 2048 x 3072 | 32.2 | +4.9 | 72.5 | 33.1 | +6.1 | 68.8 |
| bias_silu | 128 x 2048 x 3072 | 33.2 | +5.8 | 78.9 | 34.0 | +7.0 | 74.2 |
| bf8_in_bias_bf8_out | 128 x 2048 x 3072 | 48.8 | +21.4 | 64.7 | 48.7 | +21.7 | 61.1 |

The conversion ops alone (traced, us):

| where | op | M x K | us |
|---|---|---|---|
| QB2 | typecast bf8->bf16 | 32 x 4096 | 13.8 |
| QB2 | typecast bf16->bf8 | 32 x 4096 | 13.8 |
| QB2 | tilize | 32 x 4096 | 19.8 |
| QB2 | to DRAM width-sharded | 32 x 4096 | 14.5 |
| QB2 | add bias | 32 x 4096 | 10.1 |
| QB2 | transpose | 32 x 4096 | 9.4 |
| QB2 | typecast bf8->bf16 | 512 x 4096 | 30.8 |
| QB2 | typecast bf16->bf8 | 512 x 4096 | 27.5 |
| QB2 | tilize | 512 x 4096 | 93.9 |
| QB2 | to DRAM width-sharded | 512 x 4096 | 52.7 |
| QB2 | add bias | 512 x 4096 | 28.7 |
| QB2 | transpose | 512 x 4096 | 29.2 |
| GLX | typecast bf8->bf16 | 32 x 4096 | 13.3 |
| GLX | typecast bf16->bf8 | 32 x 4096 | 13.1 |
| GLX | tilize | 32 x 4096 | 20.2 |
| GLX | to DRAM width-sharded | 32 x 4096 | 14.7 |
| GLX | add bias | 32 x 4096 | 11.0 |
| GLX | transpose | 32 x 4096 | 10.2 |
| GLX | typecast bf8->bf16 | 512 x 4096 | 29.6 |
| GLX | typecast bf16->bf8 | 512 x 4096 | 26.6 |
| GLX | tilize | 512 x 4096 | 94.0 |
| GLX | to DRAM width-sharded | 512 x 4096 | 53.0 |
| GLX | add bias | 512 x 4096 | 29.7 |
| GLX | transpose | 512 x 4096 | 29.7 |

## Weights in 32x16 tiles: tt-metal vs automatmul, call by call (NAT8, DESIGN §2.73; exabox 292040 / 292611 QB2 probes)

PCC vs torch fp32 of the operands as stored; tt = ttnn.matmul / ttnn.linear without a program config (its own path).

| call with a 32x16-tile weight | tt-metal | automatmul | status |
|---|---|---|---|
| bf16 / bf8 / bf4 / fp32 weight, 32x32-tile bf16 / bf8 / fp32 input, DRAM or L1 interleaved output | native, 0.99997 | **native** (1D / 2D), 0.99999 | parity |
| bf8 / bf4 output | 0.99994 / 0.98437 | **native** (NAT15, §2.75: the fence read-back 64 B-aligned; QB2 293403 every die, 12 repeats, right and identical; Galaxy: see §2.75) | parity |
| a [1, N] bias in 32x16 tiles (bf16 / fp32) | refused (TT_FATAL) | **native** (fused) | beyond tt |
| a bias in 32x32 tiles, row-major, full [M, N], bf8 32x16 | refused (TT_FATAL: bias tile must be [in0 h, in1 w], or binary_ng's 32x32 check) | refused | parity |
| linear activation= (relu, silu, gelu, selu, softplus) | refused (trailing unary_chain takes 32x32 tiles) | **native** (fused) | beyond tt |
| program_config fused_activation (2D / 1D) | native | **native** (fused, activation=) | parity |
| DRAM WIDTH_SHARDED weight | refused (dfb.cpp:63, not L1-resident) | **native** | beyond tt |
| L1 interleaved / WIDTH_SHARDED weight | native | **native** | parity |
| transpose_b; Tile((32, 16), transpose_tile=True) | refused (in1 tile height must be 32; transposed tile) | refused | parity |
| row-major input | refused | refused | parity |
| output_tile [32, 32] | refused | refused | parity |
| L1 HEIGHT_SHARDED output | refused (shard grid fit) | refused | parity |
| program_config untilize_out | wrong (PCC 0.06) | refused | beyond tt (refused, not wrong) |
| transpose_a | not probed | **native** (NAT15, §2.75: the in0 transpose pass reprograms the pack MOP; QB2 293403 0.99999 1D / 2D) | native |
| 16x32 / 8x32-tile input (output [16, 16] / [8, 16]) | native, 0.99997 | refused | **gap** (follow-up) |
| L1 WIDTH / HEIGHT_SHARDED input | native, 0.99996 / 0.99984 | refused | **gap** (follow-up) |
| L1 WIDTH_SHARDED output | native, 0.99997 | refused | **gap** (follow-up) |
| batched weight [B, K, N] | native, 0.99997 | refused | **gap** (follow-up) |
| sparse_matmul experts in 32x16 tiles | native, 0.99989 | **native** (SPM7-T16, DESIGN §2.87: b / a / ab / indexed / compact, bf16 / bf8 / bf4 / fp32 experts, DRAM / L1 / sharded experts and outputs, the indexed bias in 32x16 tiles; bf16 / fp32 / bf8 / bf4 outputs in [32, 16] tiles; QB2 / Galaxy 0.69-0.88 x tt's best); refused: activations in tiles below 32 rows, transposed 32x16 tiles | **closed** (beyond tt on the measured cells) |
| fused collectives (4 tt signatures) | not established (the probe's tt calls failed for the 32x32 control too); tt's minimal_matmul / strided reduce-scatter count N / TILE_WIDTH | refused | open |

## Still refused, and why

| configuration | why |
|---|---|
| sparse_matmul with core_grid or prefetcher_pipes | ValueError (`fallback=True` runs ttnn.sparse_matmul). core_grid: tt-metal refuses it with the required program config; prefetcher: agent GCB; global_cb is accepted and ignored, as by ttnn.sparse_matmul (its program never reads it). Every other sparse_matmul call is native, incl. tiny input tiles (with the indexed bias too: SPM4), transposed-tile / L1-sharded experts and DRAM-sharded outputs (SPM2, DESIGN §2.43 R1) and experts in 32x16 tiles (SPM7-T16, DESIGN §2.87; with them refused: activation tiles below 32 rows, transposed 32x16 tiles) |
| core_grid | automatmul plans its own grid (USE); a rectangular sub_device_id or ttnn.matmul |
| with a weight in 32x16 tiles: a bias other than a [1, N] bf16 / fp32 row in 32x16 tiles, transpose_b / transposed tiles, a batched (non-sparse) / collective weight, tiny-tile or L1-sharded input / output, untilize_out | the 32x16 path is the 1D / 2D programs on interleaved 32x32-tile inputs; the LLK has no transposed in1 32x16 MOP; the bias CB / pass and ttnn's add are 32x32; no retile or reshard of 32x16 tiles (untilize wrong on BH) (NAT8, DESIGN §2.73) |
| a plain ttnn weight not readable in place (L1 HEIGHT_SHARDED, row-major, height-sharded / ND in DRAM, another tile) | no hidden weight copy (DESIGN §2.2 / §2.22): `prepare_weight(device, w)` converts it once, the message says so; an L1 HEIGHT_SHARDED weight is refused by tt-metal too (and its tile read gave wrong data) |
| K % 32 != 0 at prepare_weight from torch | the strip layout is whole K tiles (a ttnn weight with such a K is native: whole tiles, as tt-metal) |
| 8x32-tile inputs above 128 rows (batches folded); tile width != 32 | ttnn's device untilize returns wrong data for 8x32 / 32x16 tiles (measured, DESIGN §4 IO-4), so no retile |
| integer dtypes; rank-1 inputs | not a float matmul |
| L1 height / block-sharded output config without a shard spec | only width-sharded is derived (tt-metal's DRAM-sharded output layout) |
| DRAM block-sharded output | ttnn has no DRAM block sharding |
| output_tile other than the input's tile height x 32 | the kernels pack the input's tile height; tt-metal refuses every such output_tile too (get_output_tile; [16, 64]: no such ttnn Tile): beyond tt (NAT6, exabox 291640) |
| bias with activation="swiglu" on a prepared paired weight | its strip order gives the bias no user-visible pair order (the collectives serve it on tt-metal's fuse_swiglu weight read in place, F22) |
| a preallocated output whose shape is not `[..., M, N]` |  |
| bf8 / bf4 activations in 8x32 tiles; in 16x32 tiles above 256 rows | 8x32: tt-metal refuses them too; 16x32 above 256 rows: the 1D / 2D programs read 32-row tiles only and the retile's typecast returns wrong data on BH (NAT-5) |
| a bf8 / bf4 output from 8x32-tile input (any dtype conversion of a tiny-tile result) | NAT11 (2026-12-18): it was packed bf16 and converted by ttnn::typecast, which writes past its output buffer on tiny tiles (tt-metal defect T-1 below: silent DRAM corruption of the next buffer). Refused before the matmul runs; bf16 / fp32 outputs are native. TINY2 makes the kernels pack it directly (R10) |

## tt-metal defects found by automatmul (Blackhole; not filed upstream)

| id | op | defect | measured | automatmul |
|---|---|---|---|---|
| T-1 | ttnn.typecast on th x 32 tiles (th 16 / 8) | the output is allocated in 32x32 tiles (ceil(M / 32) x Kt pages) but one 32x32 page is written per input tile (M / th x Kt): 32 / th times the buffer. The extra pages overwrite whatever DRAM buffer follows (silent corruption of another tensor). Its own output is also wrong (PCC 0.06-0.50, every tile row but the first) | QB2 292896 (NAT11 diag8, 2026-12-18): fp32 16x32 M 48 / 256 and 8x32 M 32, K 2048: the next buffer (the activation of a later call) changed in exactly 32 / 448 / 192 fp32 pages; diag10 (QB2 292972): per in / out dtype | never runs typecast (or a dtype-changing to_memory_config / copy) on a tiny-tile tensor: refused (matmul_io, NAT11); fp32 tiny tiles are read natively |
| T-2 | ttnn untilize (to_layout ROW_MAJOR) of 8x32 / 32x16 tiles, and of fp32 16x32 | wrong data | DESIGN §4 IO-4, NAT5 diag4 | no retile of those tiles (refused, or read natively) |
| T-3 | ttnn untilize (to_layout ROW_MAJOR) of bf16 16x32 tiles at K >= 2048, so the 16x32 -> 32x32 retile | wrong data: every tile row but the first, at every M measured (32 .. 2048) for K 2048 / 4096; exact at K 512 / 1024 (where the earlier "16x32 retile is exact" was measured). 8x32: wrong at every K, from row 0 (T-2). The tilize back to 32x32 adds no error, and neither step writes past its buffer (sentinels unchanged). Downstream: automatmul's 2D on the retiled bf16 16x32 M 1024 K 2048 tensor gave PCC 0.015 | QB2 293211 (NAT11 diag11, 2026-12-18): th 16 / 8 / 32 x M 32 .. 2048 x K 512 .. 4096, bf16, each step against torch; 32x32 clean everywhere; Galaxy 292916, QB2 292896 (the matmul) | no 16x32 retile in matmul_io (refused, NAT11 hotfix 2); fallback=True (ttnn.matmul) is correct (PCC 0.99995). Also measured: to_memory_config DRAM -> L1 interleaved of a 16x32 / 8x32 tensor TT_FATALs in the copy op (tile shape check): an error, not corruption |
| T-6 | ttnn.experimental.all_gather_minimal_matmul_async with x in 16x32 tiles | accepted, wrong result: PCC 0.12 per die against torch | Galaxy 291832 (GCL4 tt probe ag_x_tile16, S 256, K' 256 x 8, N' 1024) | all_gather_matmul refuses x not in 32x32 tiles (F22) |
| T-7 | ttnn.experimental.minimal_matmul_strided_reduce_scatter_async under FABRIC_2D | hangs (killed by the job's hang guard, the device reset) | Galaxy 291832 (GCL4 probe rs_base, fabric2d; not re-run) | matmul_reduce_scatter on a 2D fabric runs automatmul's matmul + reduce_scatter_minimal_async (GCL-6) |
| T-8 | minimal_matmul_strided_reduce_scatter_async with an L1 / DRAM width-sharded rs_output_mem_config | its writer kernel fails to build (minimal_ring_strided_reduce_scatter_async_writer) | Galaxy 291832 (GCL4 probes rs_out_l1_width / rs_out_dram_width) | the RS split path writes the sharded output through reduce_scatter_minimal_async (C6, native) |
| T-9 | ttnn.experimental.minimal_matmul_strided_reduce_scatter_async's fused addcmul with addcmul_input_tensor1 / 2 in another dtype than the output's | accepted (its validation checks each operand's dtype on its own), but its RS step makes the a / b CBs in the RS input's format and reads their pages with its page size (strided_reduce_scatter_async_program.cpp c_in5 / c_in6, the reader's page_size): wrong data | QB2 291966 (GCL5 p_mix_tern.py, 2026-12-18, Ring (1, 4), S 512, K 1536 / die, N 5120, s 1, PCC per die vs torch): same dtype bf16 / bf16 0.999997 (b row and full); a bf8_b NaN; b fp32 row -0.008 / NaN; b fp32 full NaN; a, b bf8_b NaN | the RS, then one ttnn.addcmul (correct; beyond tt, recorded in io); native only with the operands in the RS dtype (DESIGN §2.76) |
| T-10 | ttnn.matmul program_config.untilize_out (MatmulMultiCoreReuseMultiCast1DProgramConfig) | wrong data: the row-major output of tt-metal's 1D program (pack_untilize per subblock) | NAT12B_TT_DEFECT | served natively by the 1D / 2D programs (an untilize pass after the K loop, then row-page writes; DESIGN.md 2.82) |
| T-12 | ttnn.experimental.all_gather_minimal_matmul_async FSDP-fused (fsdp_cluster_axis) on a 4 x 4 Galaxy submesh (Topology.Linear, 2 links x 2 workers per link, grid 4 x 8) | **observed hang, not confirmed as a tt defect**: the call hangs (killed by the job's hang guard, the device reset); our probe differs from tt-metal's only FSDP test, which is Wormhole-only. The other FSDP shapes probed (2 x 2 on grid 8 x 4, 2 x 4) are refused by its validation | Galaxy 296364 (GCL4 FSDP probe, p_tt_fsdp.py) | automatmul refuses FSDP (ValueError) |
| T-13 | ttnn.experimental.minimal_matmul_strided_reduce_scatter_async with a two-tensor x ([prefix, suffix] over K) in 16x32 tiles | accepted, wrong result: PCC 0.05 per die against torch | Galaxy 296193 (GCL4 tt probe rs2_tile16) | the two-tensor matmul refuses parts not in 32x32 tiles (beyond tt: ValueError, no wrong result) |

## ttnn.sparse_matmul defects on BH (automatmul is right in each; SPM2 / SPM4, DESIGN §2.43 R1)

Found by comparing both ops with torch on the device-quantized operands (exabox QB2 289366 / 289656, Galaxy 289675).
Not filed upstream.

| call | ttnn.sparse_matmul | amm.sparse_matmul |
|---|---|---|
| indexed (`indices`) with more than one outer batch of a, e.g. a [1, 2, 32, K], 3 ids | hangs: the in0 sender multicasts batchA x k batches, the compute consumes k | native: every outer batch takes the k slots |
| experts in transposed 32 x 32 tiles (`ttnn.Tile((32, 32), transpose_tile=True)`), bf8 / bf4, any mode | runs, wrong result (PCC 0.03-0.04) | PCC >= 0.998 |
| block-float output in 16 x 32 tiles (bf8 activation in 16 x 32 tiles, or a bf8 output) | some inactive slots not zero; a bf4 16 x 32 output fails in the zero fill's host copy ("Host tensor has different page config") | inactive slots exactly zero |
| `output_tile` | get_output_tile admits an override of a's tile height and a width that is a multiple of 32 (wider than 32 only with a sharded output and th <= 16), but ttnn cannot construct a wider tile: `ttnn.Tile([16, 64])` raises "Tile size is not valid for our hardware" (QB2 exabox 291827), so the only reachable override is [th, 32] | `[th, 32]` (the output's tiles), identical results (291827: PCC 1.0 both); any other override: ValueError (`fallback=True` runs ttnn.sparse_matmul) |
| `prefetcher_pipes` (mask mode, b-sparse, interleaved in0 / output, MultiCast1D mcast_in0) | runs and is right on BH: its own `test_tensor_prefetcher_sparse_matmul_pipes*` 27 / 27 (QB2 exabox 291827) | refused (ValueError; `fallback=True` runs ttnn.sparse_matmul) until GCB3's pipe consumer lands; then native on it (SPM4, open) |

## Collective entry points (owned by the GCL agent)

GCL2 (2026-12-17, DESIGN §2.52): tt-metal's fused ops' signatures and I/O (table above); the text below is GCL's
earlier state, kept for the open items. `all_gather_matmul` / `matmul_reduce_scatter`: x `[1, 1, S, K']` bf16 TILE 32x32 with S % 32 == 0 (x not DRAM
interleaved is copied to DRAM, FIX-1); output DRAM interleaved bf16; no memory_config / dtype / bias arguments. Any
group of either axis of a 2D mesh, the Galaxy 8 x 4 included, ring or line as the fabric connects it (GCL, DESIGN
§2.23); open: a line reduce-scatter runs the split path only (GCL-3), FusedRSD misses the Qwen TP8 widths (GCL-4), 1D
the reduce-scatter on the 1D fabric API only (GCL-6; the all-gather runs on the 2D header too, GCL9). Hang safety: the collectives' DRAM writes are posted with the fence, every NoC1 DRAM read is
<= 1 KiB, and every collective program passes the launch check with the fabric routers' acked writes counted (KRN,
DESIGN §2.41; audited offline, device check not on record). Cells GCL must cover for drop-in use in the surveyed models: bf8 x (Llama
Galaxy w2 all-gather input), batch-folded x `[1, S/c, c, K']`, an output memory_config (L1 / L1 width-sharded) and dtype
(bf8), fused SwiGLU on all-gather (Qwen3.8 fuse_swiglu: present), a persistent / preallocated output buffer, the
Galaxy's 8-wide rings, and minimal_matmul-style `[1, 1, S, K]` with S not a multiple of 32.

## Not yet a drop-in for ttnn.matmul / ttnn.linear (product gaps, most-hit first; USE 2026-12-16, updated 2026-12-17)

1. **A weight step for a few weight layouts.** DRAM WIDTH_SHARDED, every DRAM-interleaved weight (strips or tile by
   tile), [N, K] with transpose_b, 32x32 tiles stored transposed, L1 weights (interleaved, WIDTH / BLOCK_SHARDED), fp32
   weights, a K that is not a multiple of 32, batched DRAM weights (interleaved, or height-sharded by batch) and batched
   L1-interleaved operands are all read in place. Only row-major, DRAM height-sharded (single), ND-sharded and
   non-32x32-tile weights need `prepare_weight` once; an L1 HEIGHT_SHARDED weight is refused, as by tt-metal.
   `prepare_weight` from torch stays the fastest layout for bf4, small weights and mid M.
2. **Blackhole only, enforced.** USE: `new_device` refuses (ValueError naming ttnn.linear and the fallback) anything but
   a Blackhole die with 8 DRAM banks and an 11 x 10 (QB2 / p300c) or 12 x 10 (Galaxy) worker grid: Wormhole, p100-class
   parts and other grids are refused rather than run untested. `galaxy()` is true on a Blackhole Galaxy only.
3. **First-call cost per call signature.** Planning a new (Mt, tile, placement, activation, dtypes) signature takes ~6 ms
   median and up to ~79 ms offline (one Mac core, USE pick diff run; ~103 ms max reported on a Galaxy host); then a
   blocking argument-table write and the program build (plus JIT of new kernel variants, disk-cached). USE: plans are
   keyed on whole input tiles (M 33..64 share one plan), the per-weight cache is an LRU of 256, and `amm.warmup(w, Ms)`
   builds signatures ahead. Programs are still keyed on the exact shape, so a new M builds a program. A signature not
   warmed before a trace capture raises ValueError inside the capture (tt-metal cannot load a new program while
   capturing, for ttnn.linear neither).
4. **Converted cells cost one extra op.** Still converted, each with tt-metal's status (NAT5, 2026-12-17): DRAM-sharded
   activations and outputs, ROW_MAJOR inputs, an output_tensor of another spec (tt-metal refuses all of these); ND /
   unusual L1 shard specs (tt-metal moves them to DRAM itself); activations outside the fused list (a unary_chain after,
   as tt-metal: its matmul fuses no other op); untilize_out (tt-metal's is wrong on BH); open, where tt-metal reads the
   tensor in place: bf16 / fp32 16x32 tiles above 256 rows, a batched interleaved transpose_a, a full [M, N] bias (tt
   fuses it only in an explicit reuse config). Native since NAT5: a ROWS plan's row bias, in0_column_offset. fp32
   activations in tiny tiles: refused (open; the typecast route before was wrong on BH, see DESIGN 2.59). bf8 / fp32 inputs, bf8 outputs and row biases are native (NAT).
5. **Second operands automatmul does not serve yet.** (A batched second operand L1-sharded by batch, attention P·V's
   V, is native since PV, DESIGN §2.43 PV.) `sparse_matmul` is served natively by `amm.sparse_matmul` (ttnn.sparse_matmul's
   signature; SPM, DESIGN §2.43 R1: every mode, mask, nnz and output form the models use; the few refused arguments fall
   back with `fallback=True`). Batched L1-interleaved operands (GDN state, attention's K) are native, and runtime
   operands re-allocated every call are wrapped and planned once per tensor spec (NWT R3). The opt-in fallback
   (`fallback=True` / `AMM_FALLBACK=1`, off by default) routes a refused matmul / linear call site to ttnn without
   editing it; it is a bring-up aid (`amm.sparse_matmul(..., fallback=True)` routes to ttnn.sparse_matmul). `in0_column_offset` and `prefetcher_pipes` are
   accepted (USE; item 4; a non-empty prefetcher_pipes is native, GCB3).
6. **Results depend on the plan.** fp32_dest_acc_en=False is honoured (bf16 Dst and partials, ISR-7 / DESIGN §2.33
   round 16); math_approx_mode=False runs tt-metal's fp32-accurate activation code (CLK, DESIGN §2.47), otherwise bf16
   outputs use form-H activations (within 1 bf16 ulp of fp32-accurate); packer_l1_acc / dst_full_sync_en are accepted
   and ignored. K is accumulated in automatmul's own K blocks, so results are not
   bit-exact with ttnn but are as accurate or more against fp32. The same plan replays bit-identically, but the plan
   depends on the die, the contour (TDP) and the L1 state at first call, and a different plan (K split, K blocking
   under a bf16 Dst) rounds differently.
7. **Prefetcher.** sub_device_id is native on a rectangular sub-device (NAT-4); global_cb (~10 rows, the DRAM
   prefetcher's gather_in0 calls) is native (GCB, DESIGN.md 2.64); prefetcher_pipes (gather_in0 / mcast_in0, worker or DRAM
   senders) is native (GCB3, DESIGN.md 2.74).
8. **Fused collective matmuls.** Any group of either axis of a 2D mesh, the Galaxy 8 x 4 included, ring or line (GCL).
   GCL2 (DESIGN §2.52): tt-metal's signatures, ttnn weights in place, every x dtype, batch-folded x, output dtype /
   memory_config, bias, persistent output and gather buffer; under a 2D fabric config the all-gather natively (GCL9), the reduce-scatter by composition (GCL-6). Still open: a
   line reduce-scatter is split only (GCL-3); FusedRSD misses the Qwen TP8 widths (GCL-4).
9. **Mesh semantics.** Only conversions of row-major / height-sharded / ND / odd-tile device weights are single-device.
   A mesh runs one SPMD program planned and priced on die 0's harvested columns. CAL (DESIGN §2.57): each MeshDevice
   has its own clock model (no process-wide minimum, no plan-cache clear when another device or a submesh opens), and
   every die's translated worker map and DRAM bank table are checked against die 0's at first sight (ValueError).
10. **program_config's tuning ignored; a smaller grid and core_grid refused.** Apart from fused_activation and
    untilize_out, automatmul plans its own blocking and grid: whole-grid programs unless a rectangular sub_device_id is
    passed. USE (user decision 2026-12-16): a program_config grid smaller than the device's worker grid and core_grid
    now raise ValueError instead of being ignored, since the cores the caller meant to leave free would be used. Many
    tt_transformers configs carry an 8 x 8 grid, so those calls are refused on Blackhole until the config is dropped,
    widened or replaced by a sub_device_id (or `fallback=True`).
11. **Error types and messages.** Argument refusals are ValueError with the fix named, the trace-capture case (USE) and
    unsupported hardware (USE) included; USE2 (DESIGN §2.51): weight preparation's checks, a forced plan with no
    program, and operands on different devices too. RuntimeError remains for internal invariants and the launch check
    (hang safety). The collectives' checks: GCL2. The CB-clash retry no longer reads error messages: tt-metal's
    allocator decides whether the caller's L1 took the plan's room (README "Stats, price terms and plan files").
12. **Documentation and discoverability.** automatmul is ttnn.experimental.automatmul with its own README /
    SUPPORT_MATRIX, not in the ttnn docs site; ttnn.linear does not dispatch to it, so each call site is edited
    (amm.linear has ttnn.linear's signature). README "Migrating from ttnn.linear" is the bring-up guide (USE).
13. **Hang safety on fabric-enabled meshes.** Every automatmul DRAM write is posted with a read-back fence and every
    built program passes the launch check (doors, response-VC lock, fence; KRN, DESIGN §2.41), so a single die or a
    mesh with fabric off is safe by construction. With fabric enabled, tt-metal's routers write DRAM acked on NoC1, so
    every NoC1 DRAM read is <= 1 KiB per command: the collectives and, under the fabric bit (in the plan and program
    keys), plain matmul / linear / sparse_matmul programs (FAB, DESIGN §2.41 item 4). Not covered: tt-metal's own
    dispatcher writes with two command queues (DESIGN §4 REL-1).
14. **Clock model coverage.** The contour comes from AMM_DIE_CONTOUR, else the mesh's cache record (written by
    `amm.calibrate(device)`, CAL), else the measured record with the largest cap at or below the lowest chip TDP cap of
    the mesh's dies (75 W Galaxy, 125 W QB2). Galaxies at 130-190 W are priced on the 125 W record and a QB2 under a
    lowered cap on the 75 W one (margin, not a model of the cap: DESIGN §2.57) until calibrated. Pinned clocks
    (amm.set_clock / AMM_AICLK_MHZ) and the source / cap log line: done (CLK, CAL).
