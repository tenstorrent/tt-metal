# automatmul support matrix

What `ttnn.experimental.automatmul.matmul` / `linear` accept for the activation (in0), the weight (in1) and the
output, and how each configuration is served. Every cell is one of:

* **native**: the kernels read / write the tensor as given;
* **converted**: one ttnn op before or after the call (listed in `w.last_info["io"]`; `route:` entries are the
  planner's own L1S conversion route, which it prices against GATHER);
* **refused**: `ValueError` before anything runs (the message names the fix where there is one).

The adapter is `matmul_io.cpp` (the public entry); the kernels, planner and call cache see only native
configurations (DESIGN.md §2.22 IO). "Model rows" counts the static-weight call sites in the surveyed models
(tt_transformers incl. Galaxy, Llama 70B / Qwen3-32B Galaxy, DeepSeek V3, gpt-oss, the Qwen3.8-27B automatmul port and
QB2 demo on main; 2026-12-01, about 124 rows, +-2). Tests are in `tests/ttnn/unit_tests/operations/matmul/`.


## Validation

* BH Galaxy chip (TTOP bh-glx-120-d08u14 / d06u02, chip 0; branch tcheda/automatmul-io on main 21a3626, 2026-12-01/02): test_automatmul_io 421 passed; l1s 81 passed / 2 skipped; raw 110 / 1 skipped; epi 118; act 127; act_fast 241; 1d 82; l1room 11; mlp 17; test_automatmul 163 passed / 2 skipped / 1 deselected (GLX-11's 1D LoFi node, DESIGN §4). 1371 passed, 0 failed.
* QB2 (main 21a3626): queued on TTOP (all QB2s held); see IO_HANDOVER.md for the run's state.

## What the models use, and what changed (ranked by model rows)

| configuration | model rows | before IO | now |
|---|---|---|---|
| compute_kernel_config argument | ~110 | refused (no argument) | native (fidelity of a plain weight; fp32 accumulation always) |
| program_config argument (1D / 2D / DRAMSharded), incl. fused_activation | ~84 (~13 with SILU) | refused (no argument) | accepted; fused_activation fused, the rest ignored |
| output dtype bfloat8_b | ~31 | refused | converted (typecast) |
| leading dims > 1 against one weight ([1, S/c, c, K], fuse_batch) | ~18 (+2 sharded) | refused | native (view) |
| input dtype bfloat8_b | ~17 | refused | converted (typecast) |
| dtype=None with a bf8 / fp32 input (ttnn: output = input dtype) | ~2 | bf16 out | input's dtype |
| transpose_b ([N, K] DRAM interleaved weights) | 9 | refused | prepare_weight(transpose_b=True) once, then linear(transpose_b=True) |
| bias (fused in ttnn.linear) | 7 | refused | converted (add after, activation after the add) |
| core_grid argument | ~6 | refused | accepted, ignored |
| DRAM interleaved weight with ceil(N/32) % 8 != 0 | 6 | refused in matmul | refused in matmul; prepare_weight converts once |
| input dtype float32 | 4 | refused | converted (typecast to bf16) |
| untilize_out (row-major output) | 2 | ignored | converted (to_layout), but those rows also use global_cb (refused) |
| batched weight (per head / per expert) | ~14 | refused | refused (ttnn.matmul's) |
| global_cb / sub_device_id (prefetcher) | ~12 | refused | refused |
| fused collective matmuls (all_gather_matmul, matmul_reduce_scatter, llama_rs_matmul) | ~10 | other entry points | GCL agent (cells below) |

Every static-weight configuration the surveyed models pass to ttnn.linear / ttnn.matmul is now accepted with no
tuning, except batched second operands, the prefetcher (global_cb / sub_device_id) and the fused collectives.
`test_io_model_calls` replays 12 of them through `amm.linear` with ttnn.linear's arguments.


## The matrix


### Activation (in0)

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| DRAM interleaved | **native** | read in place | BANDS / 1D / 2D / ROWS (priced) | - | native | 71 | `test_automatmul_io.py::test_io_placement[*-dram_i-*]` |
| L1 interleaved | **native** | read in place | BANDS / 1D / 2D / ROWS (priced) | - | native | 13 | `test_automatmul_io.py::test_io_placement[*-l1_i-*]` |
| L1 width-sharded (row-major grid) | **native** | GATHER reads the shards (M <= 256, priced against the conversion route); above: the planner's conversion route (to L1 interleaved, then back) | L1S_GATHER, or 2D / 1D / ROWS via the conversion route | - | native | 27 | `test_automatmul_io.py::test_io_placement[*-l1_ws-*]` |
| L1 width-sharded, odd core count, uneven last shard | **native** | as L1 width-sharded | L1S_GATHER / conversion route | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_ws_odd-*]` |
| L1 width-sharded, COL_MAJOR orientation | **native** | as L1 width-sharded (cores taken column-major) | L1S_GATHER / conversion route | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_ws_cm-*]` |
| L1 width-sharded, non-rectangular core set | **native** | as L1 width-sharded (ranges in order) | L1S_GATHER / conversion route | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_ws_nonrect-*]` |
| L1 height-sharded | **native** | as L1 width-sharded | L1S_GATHER / conversion route | - | native | 2 | `test_automatmul_io.py::test_io_placement[*-l1_hs-*]` |
| L1 block-sharded, ROW_MAJOR | **native** | as L1 width-sharded (bounding box of the grid) | L1S_GATHER / conversion route | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_bs-*]` |
| L1 block-sharded, COL_MAJOR | **converted** | to_memory_config -> L1 interleaved (DRAM if L1 is full) | BANDS / 1D / 2D / ROWS | M=32 2560x4096: +1.72; M=32 4096x2048: +2.31; M=512 2560x4096: +8.59; M=128 2048x3072: +2.69 | refused (TT_FATAL) | - | `test_automatmul_io.py::test_io_placement[*-l1_bs_cm-*]` |
| L1 sharded with a spec the gather does not address (ND shard spec, more shards than cores) | **converted** | to_memory_config -> L1 interleaved | BANDS / 1D / 2D / ROWS | M=32 2560x4096: +1.72; M=32 4096x2048: +2.31; M=512 2560x4096: +8.59; M=128 2048x3072: +2.69 | refused (TT_FATAL) | - | `test_automatmul_io.py::test_io_placement[*-l1_bs_cm-*] (same path)` |
| DRAM width-sharded | **converted** | to_memory_config -> DRAM interleaved | BANDS / 1D / 2D / ROWS | M=32 2560x4096: +4.37; M=32 4096x2048: +5.91; M=512 2560x4096: +15.0; M=128 2048x3072: +7.28 | refused (ValueError) | - | `test_automatmul_io.py::test_io_placement[*-dram_ws-*]` |
| DRAM height-sharded | **converted** | to_memory_config -> DRAM interleaved | BANDS / 1D / 2D / ROWS | M=32 2560x4096: +4.37; M=32 4096x2048: +5.91; M=512 2560x4096: +15.0; M=128 2048x3072: +7.28 | refused (ValueError) | - | `test_automatmul_io.py::test_io_placement[*-dram_hs-*]` |
| DRAM block-sharded | **refused** | ttnn cannot create it ("We don't support DRAM block sharding") | - | - | refused | - | `-` |
| bfloat16 | **native** | read in place | any | - | native | 103 | `test_automatmul_io.py::test_io_dtypes[*-bf16-*]` |
| bfloat8_b | **converted** | typecast -> bfloat16 (same values: bf8 converts exactly) | any | M=32 2560x4096: +4.67; M=32 4096x2048: +9.66; M=512 2560x4096: +12.97; M=128 2048x3072: +12.31 | refused (ValueError) | 17 | `test_automatmul_io.py::test_io_dtypes[*-bf8-*]` |
| bfloat4_b | **converted** | typecast -> bfloat16 (exact) | any | M=32 2560x4096: +4.67; M=32 4096x2048: +9.66; M=512 2560x4096: +12.97; M=128 2048x3072: +12.31 | refused (ValueError) | - | `test_automatmul_io.py::test_io_dtypes[*-bf4-*]` |
| float32 | **converted** | typecast -> bfloat16 (rounds the mantissa to 8 bits; tt-metal's fp32 in0 unpacks as tf32) | any | M=32 2560x4096: +4.87; M=32 4096x2048: +10.9; M=512 2560x4096: +20.26; M=128 2048x3072: +15.15 | refused (ValueError) | 4 | `test_automatmul_io.py::test_io_dtypes[*-fp32-*]` |
| int / uint dtypes | **refused** | ValueError: input dtype must be bfloat16, bfloat8_b, bfloat4_b or float32 | - | - | refused | - | `test_automatmul_io.py::test_io_refusals` |
| TILE | **native** | read in place | any | - | native | 124 | `test_automatmul_io.py::test_io_placement` |
| ROW_MAJOR | **converted** | to_layout -> TILE (sharded: to interleaved first) | any | M=32 2560x4096: +15.72; M=32 4096x2048: +16.28; M=512 2560x4096: +48.94; M=128 2048x3072: +28.2 | refused (ValueError) | - | `test_automatmul_io.py::test_io_row_major_input` |
| 32x32 tiles | **native** | read in place | any | - | native | 124 | `test_automatmul_io.py::test_io_tiles[tile0-32-True]` |
| 16x32 / 8x32 tiles, M <= 32, no batch | **native** | BANDS tiny-tile plans (16x32 without a plan: converted to 32x32; 8x32 without a plan: refused) | BANDS P=1 | - | native (M <= 32) | - | `test_automatmul_io.py::test_io_tiles[tile1-16-True]` |
| 16x32 tiles, M > 32 or batched | **converted** | to_layout -> ROW_MAJOR -> TILE 32x32 | any | see 'Costs' | refused (tiny tiles above M = 32) | - | `test_automatmul_io.py::test_io_tiles[*-16, 32-64-converted]` |
| 8x32 tiles, M > 32, batched, or no 8-row plan for the weight | **refused** | ValueError: ttnn's device untilize returns wrong data for 8x32 tiles (measured), so no retile; pass 16x32 or 32x32 | - | - | refused | - | `test_automatmul_io.py::test_io_tiles[*-8, 32-128-refused]` |
| tile width != 32 (32x16, ...) | **refused** | ValueError: tile width must be 32 (ttnn's device untilize is wrong for 32x16 tiles, measured) | - | - | refused | - | `test_automatmul_io.py::test_io_tiles[*-32, 16-32-refused]` |
| rank 2 [M, K] | **native** | read in place | any | - | native | 1 | `test_automatmul_io.py::test_io_rank_batch[64x1024-*]` |
| rank 3 [1, M, K] | **native** | read in place | any | - | native | 12 | `test_automatmul_io.py::test_io_rank_batch[1x64x1024-*]` |
| leading dims > 1 against one weight ([1, B, M, K], [B, 1, M, K], rank 5; ttnn's fuse_batch) | **native** | folded into M as a view of the same buffer (each batch's padded tile rows ride along) | any (M = B x padded M) | M=32 2560x4096: +1.4; M=32 4096x2048: +1.13; M=512 2560x4096: +0.63; M=128 2048x3072: +0.44 | refused (leading dims must be 1) | 18 | `test_automatmul_io.py::test_io_rank_batch` |
| batched and L1 sharded | **native** | the view keeps the shard spec of the folded [B Mp, K] rows | L1S_GATHER / conversion route | 0 (view) | refused (leading dims must be 1) | 2 | `test_automatmul_io.py::test_io_batch_sharded` |
| rank 1 | **refused** | ValueError: input must be [..., M, K] | - | - | refused | - | `-` |
| M not a multiple of 32 (1, 7, 33, 100, 1000) | **native** | padded tile rows computed and dropped | any | - | native | 40 | `test_automatmul_io.py::test_io_unaligned_mn` |
| transpose_a=True | **converted** | ttnn.transpose(-2, -1) into interleaved | any | M=32 2560x4096: +4.83; M=32 4096x2048: +6.29; M=512 2560x4096: +13.28; M=128 2048x3072: +7.77 | refused (no argument) | - | `test_automatmul_io.py::test_io_transpose_a` |

### Weight (in1)

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| K not a multiple of 32 | **refused** | ValueError at prepare_weight: per-device K must be a multiple of 32 | - | - | refused | - | `test_automatmul_io.py::test_io_k_not_multiple_of_32` |
| prepare_weight(torch [K, N]): strip layout | **native** | read in place (8 DRAM channels x 4 strips) | any | - | native | - | `test_automatmul.py` |
| ttnn DRAM WIDTH_SHARDED (8 banks, equal shards; the DRAMSharded weight) | **native** | read in place (one request per K row of a strip) | any | - | native | 37 | `test_automatmul_io.py::test_io_weight_kinds[dram_ws]` |
| ttnn DRAM interleaved, ceil(N/32) % 8 == 0 | **native** | read in place (bank-major column permutation undone by the writers) | any | - | native | 83 | `test_automatmul_io.py::test_io_weight_kinds[dram_i_n256]` |
| ttnn DRAM interleaved, ceil(N/32) % 8 != 0 | **refused** | matmul: ValueError naming prepare_weight(device, w); prepare_weight converts once via the host (no hidden copy: DESIGN 2.22) | - | - | refused (same) | 6 | `test_automatmul_io.py::test_io_weight_kinds[dram_i_n1100]` |
| ttnn weight in L1, ROW_MAJOR, float32, DRAM height-sharded, other tiles | **refused** | matmul: ValueError naming prepare_weight; prepare_weight converts once via the host | - | - | refused (prepare_weight refused too) | - | `test_automatmul_io.py::test_io_weight_kinds` |
| transpose_b=True ([N, K] weight) | **converted** | prepare_weight(device, w, transpose_b=True) once (host), then linear(..., transpose_b=True); a plain [N, K] ttnn weight is refused with that call | any | see 'Costs' | refused (no argument) | 9 | `test_automatmul_io.py::test_io_transpose_b` |
| batched weight [1, B, K, N], B > 1 (per head / per expert) | **refused** | ValueError: a batched second operand is ttnn.matmul's | - | - | refused | 14 | `test_automatmul_io.py::test_io_batched_weight_refused` |
| bfloat16 / bfloat8_b / bfloat4_b | **native** | stored as given | any | - | native | 124 | `test_automatmul.py::test_automatmul_precisions` |
| N not a multiple of 32 (1000, 2880) | **native** | columns padded to whole tiles at prepare | any | - | native | 6 | `test_automatmul_io.py::test_io_unaligned_mn` |

### Output

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| DRAM interleaved (default) | **native** | written in place | any | - | native | 71 | `test_automatmul_io.py::test_io_placement[*-dram_i-*]` |
| L1 interleaved | **native** | written in place | any | - | native | 16 | `test_automatmul_io.py::test_io_placement[*-l1_i-*]` |
| L1 width-sharded, explicit spec | **native** | each core writes its tiles into the shards (GATHER); conversion route: to_memory_config | L1S_GATHER / conversion route | - | native | 23 | `test_automatmul_io.py::test_io_placement[*-l1_ws-*]` |
| ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG (no spec) | **native** | tt-metal's DRAM-sharded matmul output layout (ceil(Nt / C) tiles per core) | L1S_GATHER / conversion route | - | native | 5 | `test_automatmul_io.py::test_io_placement[*-l1_ws_nospec-*]` |
| L1 width-sharded, odd grid, uneven last shard | **native** | as width-sharded | L1S_GATHER / conversion route | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_ws_odd-*]` |
| L1 height-sharded, explicit spec | **native** | as width-sharded | L1S_GATHER / conversion route | - | native | 2 | `test_automatmul_io.py::test_io_placement[*-l1_hs-*]` |
| L1 block-sharded ROW_MAJOR, explicit spec | **native** | as width-sharded | L1S_GATHER / conversion route | - | native | - | `test_automatmul_io.py::test_io_placement[*-l1_bs-*]` |
| L1 block-sharded COL_MAJOR (or a spec the writers do not address) | **converted** | written L1 interleaved, then to_memory_config | any | M=32 2560x4096: +3.34; M=32 4096x2048: +2.49; M=512 2560x4096: +18.17; M=128 2048x3072: +3.31 | refused (TT_FATAL) | - | `test_automatmul_io.py::test_io_placement[*-l1_bs_cm-*]` |
| L1 height / block-sharded without a shard spec | **refused** | ValueError: needs a shard spec (only width-sharded is derived) | - | - | refused (TT_FATAL) | - | `test_automatmul_io.py::test_io_refusals` |
| DRAM width / height-sharded | **converted** | written DRAM interleaved, then to_memory_config | any | M=32 2560x4096: +3.85; M=32 4096x2048: +2.83; M=512 2560x4096: +43.17; M=128 2048x3072: +9.56 | refused (ValueError) | - | `test_automatmul_io.py::test_io_placement[*-dram_ws-*]` |
| DRAM block-sharded | **refused** | ValueError (ttnn does not support DRAM block sharding) | - | - | refused | - | `-` |
| bfloat16 | **native** | packed by the kernels | any | - | native | 90 | `test_automatmul_io.py::test_io_dtypes[*-bf16-*]` |
| float32 | **native** | the fp32 accumulator packed as is | any | M=32 2560x4096: +1.08; M=32 4096x2048: +0.31; M=512 2560x4096: +12.48; M=128 2048x3072: +0.51 | native | 3 | `test_automatmul_io.py::test_io_dtypes[*-fp32-*]` |
| bfloat8_b | **converted** | bf16 from the kernels, then typecast (sharded / DRAM-sharded: to_memory_config with the dtype) | any | M=32 2560x4096: +2.12; M=32 4096x2048: +1.64; M=512 2560x4096: +16.13; M=128 2048x3072: +4.84 | refused (ValueError) | 31 | `test_automatmul_io.py::test_io_dtypes[*-bf8-*]` |
| bfloat4_b | **converted** | as bfloat8_b | any | M=32 2560x4096: +2.36; M=32 4096x2048: +1.65; M=512 2560x4096: +13.87; M=128 2048x3072: +3.81 | refused (ValueError) | - | `test_automatmul_io.py::test_io_dtypes[*-bf4-*]` |
| dtype=None | **native** | the input's dtype, as ttnn.matmul (bf16 in -> bf16; bf8 in -> bf8, converted) | any | - | bf16 always | 40 | `test_automatmul_io.py::test_io_dtypes[*-None-*]` |
| ROW_MAJOR (program_config.untilize_out) | **converted** | to_layout after the call (Python) | any | see 'Costs' | ignored (no argument) | 2 | `-` |
| output_tile | **native** | the input's tile height x 32; any other output_tile refused (ValueError) | any | - | no argument | 7 | `test_automatmul_io.py::test_io_refusals` |
| output_tensor = the default output's spec | **native** | written in place | any | - | native | - | `test_automatmul_io.py::test_io_output_tensor[native]` |
| output_tensor of another dtype / placement / layout | **converted** | computed, then copy into it | any | M=32 2560x4096: +2.44; M=32 4096x2048: +1.96; M=512 2560x4096: +16.15; M=128 2048x3072: +4.08 | refused (ValueError) | - | `test_automatmul_io.py::test_io_output_tensor` |

### Arguments

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| activation= / program_config.fused_activation: relu, silu, gelu, gelu_tanh, tanh, sigmoid, relu6, hardsigmoid, hardtanh | **native** | fused in the pack (SFPU form H / packer ReLU) | any | - | native (activation=; program_config not accepted) | 13 | `test_automatmul_act.py; test_automatmul_io.py::test_io_program_config` |
| SwiGLU on a paired weight | **native** | fused pair fold | any | - | native | 2 | `test_automatmul_epi.py` |
| bias ([N], [1, N], [1, 1, 1, N], full [.., M, N]) | **converted** | ttnn.add after the matmul, with the activation as its post-activation (act(a W + b)) | any | M=32 2560x4096: +3.57; M=32 4096x2048: +2.59; M=512 2560x4096: +22.85; M=128 2048x3072: +6.07 | refused (no argument) | 7 | `test_automatmul_io.py::test_io_bias` |
| bias with activation='swiglu' | **refused** | ValueError | - | - | refused | - | `test_automatmul_io.py::test_io_refusals` |
| compute_kernel_config (math_fidelity, fp32_dest_acc_en, packer_l1_acc, math_approx_mode) | **native** | fidelity: a plain weight's (a prepared weight's must match); fp32 accumulation always; the rest are the planner's choice | any | - | refused (TypeError: no argument) | 110 | `test_automatmul_io.py::test_io_compute_kernel_config` |
| program_config (1D / 2D / DRAMSharded / ...), core_grid | **native** | accepted and ignored except fused_activation and untilize_out (automatmul plans the grid) | any | - | refused (TypeError: no argument) | 84 | `test_automatmul_io.py::test_io_program_config` |
| global_cb (prefetcher) | **refused** | ValueError | - | - | refused (TypeError) | 10 | `test_automatmul_io.py::test_io_refusals` |
| sub_device_id | **refused** | ValueError (the programs use the whole worker grid) | - | - | refused (TypeError) | 12 | `test_automatmul_io.py::test_io_refusals` |
| trace capture and replay, program cache | **native** | plans cached per call signature; conversions are ttnn ops (traceable) | any | - | native | 124 | `test_automatmul_io.py::test_io_trace_and_cache` |
| mesh device (any shape; SPMD) | **native** | one program per die; weights replicated / split by prepare_weight | any | - | native | 124 | `test_automatmul_io.py::test_io_mesh; test_automatmul.py::test_automatmul_mesh` |

### mlp()

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| mlp(): x bf16 TILE, interleaved; fused path only M <= 32 and interleaved I/O | **native** | else the split pair (two matmuls) | MLP_FUSED (plan='fused') / MLP_SPLIT | - | native | - | `test_automatmul_mlp.py` |
| mlp(): bf8 / fp32 / row-major / batched x | **refused** | ValueError (mlp does not run matmul_io's input conversions) | - | - | refused | - | `test_automatmul_mlp.py` |

### Fused collectives (GCL's entry points)

| config | status | how | serving mode | conversion cost (traced, us over native) | before IO | model rows | test |
|---|---|---|---|---|---|---|---|
| all_gather_matmul / matmul_reduce_scatter: x [1, 1, S, K'] bf16 TILE 32x32, S % 32 == 0 | **native** | x not DRAM interleaved is copied to DRAM (FIX-1) | FusedAG / FusedRS / split | - | native | 10 | `test_automatmul_ccl.py` |
| collectives: bf8 / fp32 x, batched x, S % 32 != 0, output memory_config / dtype / bias args, a mesh other than (1, 4), Galaxy | **refused** | ValueError / RuntimeError; GCL owns these entry points | - | - | refused | 10 | `test_automatmul_ccl.py` |

#### Serving mode by placement, M = 32 (1024 x 1024 bf8 HiFi2; +conv: converted by matmul_io, +route: the planner's L1S conversion route)

| in0 \ out | dram_i | l1_i | l1_ws | l1_ws_nospec | l1_ws_odd | l1_hs | l1_bs | l1_bs_cm | dram_ws | dram_hs |
|---|---|---|---|---|---|---|---|---|---|---|
| dram_i | BANDS | BANDS | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | BANDS +conv | BANDS +conv | BANDS +conv |
| l1_i | BANDS | BANDS | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | BANDS +conv | BANDS +conv | BANDS +conv |
| l1_ws | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_ws_odd | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_ws_cm | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_ws_nonrect | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_hs | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_bs | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_bs_cm | BANDS +conv | BANDS +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | BANDS +conv | BANDS +conv | BANDS +conv |
| dram_ws | BANDS +conv | BANDS +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | BANDS +conv | BANDS +conv | BANDS +conv |
| dram_hs | BANDS +conv | BANDS +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | BANDS +conv | BANDS +conv | BANDS +conv |

#### Serving mode by placement, M = 256 (1024 x 1024 bf8 HiFi2; +conv: converted by matmul_io, +route: the planner's L1S conversion route)

| in0 \ out | dram_i | l1_i | l1_ws | l1_ws_nospec | l1_ws_odd | l1_hs | l1_bs | l1_bs_cm | dram_ws | dram_hs |
|---|---|---|---|---|---|---|---|---|---|---|
| dram_i | 2D | 2D | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | 2D +conv | 2D +conv | 2D +conv |
| l1_i | 2D | 2D | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | 2D +conv | 2D +conv | 2D +conv |
| l1_ws | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_ws_odd | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_ws_cm | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_ws_nonrect | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_hs | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_bs | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv |
| l1_bs_cm | 2D +conv | 2D +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | 2D +conv | 2D +conv | 2D +conv |
| dram_ws | 2D +conv | 2D +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | 2D +conv | 2D +conv | 2D +conv |
| dram_hs | 2D +conv | 2D +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | L1S_GATHER +conv | 2D +conv | 2D +conv | 2D +conv |


## Costs

Traced device time per call (one call captured, 50 replays, us), bf8 HiFi2 weight, a BH Galaxy chip (TTOP bh-glx-120-d06u02 chip 0, 2026-12-02). ttnn.linear: the same input / output configuration, program_config None, the plain ttnn weight (DRAM interleaved), HiFi2 fp32 accumulation.

| cell | M x K x N | automatmul | automatmul native | conversion | ttnn.linear |
|---|---|---|---|---|---|
| in_l1_reshard | 32 x 2560 x 4096 | 30.3 | 28.6 | +1.7 | 138.8 |
| out_reshard | 32 x 2560 x 4096 | 31.9 | 28.6 | +3.3 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/tensor/spec/tens |
| out_copy | 32 x 2560 x 4096 | 31.0 | 28.6 | +2.4 | 59.0 |
| native | 32 x 2560 x 4096 | 28.6 | 28.6 | +0.0 | 60.0 |
| in_bf8 | 32 x 2560 x 4096 | 33.2 | 28.6 | +4.7 | 59.1 |
| in_fp32 | 32 x 2560 x 4096 | 33.4 | 28.6 | +4.9 | 63.9 |
| in_row_major | 32 x 2560 x 4096 | 44.3 | 28.6 | +15.7 | TT_FATAL @ /home/tcheda/io/tt/ttnn/cpp/ttnn/operations/matmu |
| in_dram_ws | 32 x 2560 x 4096 | 32.9 | 28.6 | +4.4 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/metal2_host_api/ |
| in_batch4 | 32 x 2560 x 4096 | 30.0 | 28.6 | +1.4 | 104.9 |
| in_transpose_a | 32 x 2560 x 4096 | 33.4 | 28.6 | +4.8 | 59.8 |
| out_bf8 | 32 x 2560 x 4096 | 30.7 | 28.6 | +2.1 | 59.1 |
| out_bf4 | 32 x 2560 x 4096 | 30.9 | 28.6 | +2.4 | 58.7 |
| out_fp32 | 32 x 2560 x 4096 | 29.6 | 28.6 | +1.1 | 61.5 |
| out_dram_ws | 32 x 2560 x 4096 | 32.4 | 28.6 | +3.8 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/buffers/buffer.c |
| bias | 32 x 2560 x 4096 | 32.1 | 28.6 | +3.6 | 59.7 |
| bias_silu | 32 x 2560 x 4096 | 33.5 | 28.6 | +4.9 | 63.3 |
| bf8_in_bias_bf8_out | 32 x 2560 x 4096 | 38.9 | 28.6 | +10.4 | 57.6 |
| in_l1_reshard | 32 x 4096 x 2048 | 26.2 | 23.9 | +2.3 | 109.3 |
| out_reshard | 32 x 4096 x 2048 | 26.4 | 23.9 | +2.5 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/tensor/spec/tens |
| out_copy | 32 x 4096 x 2048 | 25.9 | 23.9 | +2.0 | 84.4 |
| native | 32 x 4096 x 2048 | 23.9 | 23.9 | +0.0 | 84.8 |
| in_bf8 | 32 x 4096 x 2048 | 33.6 | 23.9 | +9.7 | 82.6 |
| in_fp32 | 32 x 4096 x 2048 | 34.8 | 23.9 | +10.9 | 92.0 |
| in_row_major | 32 x 4096 x 2048 | 40.2 | 23.9 | +16.3 | TT_FATAL @ /home/tcheda/io/tt/ttnn/cpp/ttnn/operations/matmu |
| in_dram_ws | 32 x 4096 x 2048 | 29.8 | 23.9 | +5.9 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/metal2_host_api/ |
| in_batch4 | 32 x 4096 x 2048 | 25.0 | 23.9 | +1.1 | 156.1 |
| in_transpose_a | 32 x 4096 x 2048 | 30.2 | 23.9 | +6.3 | 85.1 |
| out_bf8 | 32 x 4096 x 2048 | 25.5 | 23.9 | +1.6 | 84.3 |
| out_bf4 | 32 x 4096 x 2048 | 25.6 | 23.9 | +1.6 | 84.2 |
| out_fp32 | 32 x 4096 x 2048 | 24.2 | 23.9 | +0.3 | 86.4 |
| out_dram_ws | 32 x 4096 x 2048 | 26.7 | 23.9 | +2.8 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/buffers/buffer.c |
| bias | 32 x 4096 x 2048 | 26.5 | 23.9 | +2.6 | 85.7 |
| bias_silu | 32 x 4096 x 2048 | 27.3 | 23.9 | +3.4 | 88.2 |
| bf8_in_bias_bf8_out | 32 x 4096 x 2048 | 38.0 | 23.9 | +14.1 | 82.2 |
| in_l1_reshard | 512 x 2560 x 4096 | 78.1 | 69.5 | +8.6 | 648.9 |
| out_reshard | 512 x 2560 x 4096 | 87.7 | 69.5 | +18.2 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/buffers/buffer.c |
| out_copy | 512 x 2560 x 4096 | 85.6 | 69.5 | +16.2 | 127.3 |
| native | 512 x 2560 x 4096 | 69.5 | 69.5 | +0.0 | 135.5 |
| in_bf8 | 512 x 2560 x 4096 | 82.5 | 69.5 | +13.0 | 135.1 |
| in_fp32 | 512 x 2560 x 4096 | 89.7 | 69.5 | +20.3 | 138.7 |
| in_row_major | 512 x 2560 x 4096 | 118.4 | 69.5 | +48.9 | TT_FATAL @ /home/tcheda/io/tt/ttnn/cpp/ttnn/operations/matmu |
| in_dram_ws | 512 x 2560 x 4096 | 84.5 | 69.5 | +15.0 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/metal2_host_api/ |
| in_batch4 | 512 x 2560 x 4096 | 70.1 | 69.5 | +0.6 | 268.5 |
| in_transpose_a | 512 x 2560 x 4096 | 82.8 | 69.5 | +13.3 | 152.0 |
| out_bf8 | 512 x 2560 x 4096 | 85.6 | 69.5 | +16.1 | 128.0 |
| out_bf4 | 512 x 2560 x 4096 | 83.4 | 69.5 | +13.9 | 123.1 |
| out_fp32 | 512 x 2560 x 4096 | 82.0 | 69.5 | +12.5 | 153.0 |
| out_dram_ws | 512 x 2560 x 4096 | 112.7 | 69.5 | +43.2 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/buffers/buffer.c |
| bias | 512 x 2560 x 4096 | 92.3 | 69.5 | +22.9 | 135.8 |
| bias_silu | 512 x 2560 x 4096 | 94.3 | 69.5 | +24.8 | 162.3 |
| bf8_in_bias_bf8_out | 512 x 2560 x 4096 | 120.0 | 69.5 | +50.5 | 126.0 |
| in_l1_reshard | 128 x 2048 x 3072 | 29.7 | 27.0 | +2.7 | 117.5 |
| out_reshard | 128 x 2048 x 3072 | 30.4 | 27.0 | +3.3 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/tensor/spec/tens |
| out_copy | 128 x 2048 x 3072 | 31.1 | 27.0 | +4.1 | 66.9 |
| native | 128 x 2048 x 3072 | 27.0 | 27.0 | +0.0 | 69.3 |
| in_bf8 | 128 x 2048 x 3072 | 39.4 | 27.0 | +12.3 | 63.2 |
| in_fp32 | 128 x 2048 x 3072 | 42.2 | 27.0 | +15.2 | 82.4 |
| in_row_major | 128 x 2048 x 3072 | 55.2 | 27.0 | +28.2 | TT_FATAL @ /home/tcheda/io/tt/ttnn/cpp/ttnn/operations/matmu |
| in_dram_ws | 128 x 2048 x 3072 | 34.3 | 27.0 | +7.3 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/metal2_host_api/ |
| in_batch4 | 128 x 2048 x 3072 | 27.5 | 27.0 | +0.4 | 189.2 |
| in_transpose_a | 128 x 2048 x 3072 | 34.8 | 27.0 | +7.8 | 68.1 |
| out_bf8 | 128 x 2048 x 3072 | 31.9 | 27.0 | +4.8 | 66.9 |
| out_bf4 | 128 x 2048 x 3072 | 30.8 | 27.0 | +3.8 | 66.5 |
| out_fp32 | 128 x 2048 x 3072 | 27.6 | 27.0 | +0.5 | 73.4 |
| out_dram_ws | 128 x 2048 x 3072 | 36.6 | 27.0 | +9.6 | TT_FATAL @ /home/tcheda/io/tt/tt_metal/impl/buffers/buffer.c |
| bias | 128 x 2048 x 3072 | 33.1 | 27.0 | +6.1 | 68.8 |
| bias_silu | 128 x 2048 x 3072 | 34.0 | 27.0 | +7.0 | 74.2 |
| bf8_in_bias_bf8_out | 128 x 2048 x 3072 | 48.7 | 27.0 | +21.7 | 61.1 |

The conversion ops alone (traced, us):

| op | M x K | us |
|---|---|---|
| typecast bf8->bf16 | 32 x 4096 | 13.3 |
| typecast bf16->bf8 | 32 x 4096 | 13.1 |
| tilize | 32 x 4096 | 20.2 |
| to DRAM width-sharded | 32 x 4096 | 14.7 |
| add bias | 32 x 4096 | 11.0 |
| transpose | 32 x 4096 | 10.2 |
| typecast bf8->bf16 | 512 x 4096 | 29.6 |
| typecast bf16->bf8 | 512 x 4096 | 26.6 |
| tilize | 512 x 4096 | 94.0 |
| to DRAM width-sharded | 512 x 4096 | 53.0 |
| add bias | 512 x 4096 | 29.7 |
| transpose | 512 x 4096 | 29.7 |

## Still refused, and why

| configuration | why |
|---|---|
| batched second operand `[1, B, K, N]`, B > 1; a runtime activation as in1 (attention bmm) | automatmul runs one static `[K, N]` weight; per-head / per-expert batches are ttnn.matmul's |
| global_cb, sub_device_id | the programs use the whole worker grid; the prefetcher's ring is another program shape |
| a plain ttnn weight not readable in place (transpose_b, L1, row-major, fp32, height-sharded, interleaved with ceil(N/32) % 8 != 0) | no hidden weight copy (DESIGN §2.2 / §2.22): `prepare_weight(device, w)` converts it once, the message says so |
| K % 32 != 0 | the strip layout is whole K tiles |
| 8x32-tile inputs above M = 32 (or without an 8-row plan); tile width != 32 | ttnn's device untilize returns wrong data for 8x32 / 32x16 tiles (measured, DESIGN §4 IO-4), so no retile |
| integer dtypes; rank-1 inputs | not a float matmul |
| L1 height / block-sharded output config without a shard spec | only width-sharded is derived (tt-metal's DRAM-sharded output layout) |
| DRAM block-sharded output | ttnn has no DRAM block sharding |
| output_tile other than the input's tile height x 32 | the kernels pack the input's tile height |
| bias with activation="swiglu" | the bias would have to precede the pair fold |
| a preallocated output whose shape is not `[..., M, N]` | |

## Collective entry points (owned by the GCL agent)

`all_gather_matmul` / `matmul_reduce_scatter`: x `[1, 1, S, K']` bf16 TILE 32x32 with S % 32 == 0 (x not DRAM
interleaved is copied to DRAM, FIX-1); output DRAM interleaved bf16; no memory_config / dtype / bias arguments; the
(1, 4) QB2 ring only (a Galaxy raises). Cells GCL must cover for drop-in use in the surveyed models: bf8 x (Llama
Galaxy w2 all-gather input), batch-folded x `[1, S/c, c, K']`, an output memory_config (L1 / L1 width-sharded) and dtype
(bf8), fused SwiGLU on all-gather (Qwen3.8 fuse_swiglu: present), a persistent / preallocated output buffer, the
Galaxy's 8-wide rings, and minimal_matmul-style `[1, 1, S, K]` with S not a multiple of 32.


## Not yet a drop-in for ttnn.matmul / ttnn.linear (product gaps, most-hit first)

1. **A weight step ttnn.linear does not have** (every call site (~124 static-weight rows)). ttnn.linear takes the model's ttnn weight as it is. automatmul reads two layouts in place (DRAM WIDTH_SHARDED, DRAM interleaved with ceil(N/32) % 8 == 0); every other weight needs prepare_weight once (a host round trip: seconds for a large weight, single device only for a device tensor). 6 surveyed rows have N tiles % 8 != 0 (Qwen3.8 GDN in-proj N = 4120, the 62080 vocab head) and 9 store [N, K] for transpose_b (DeepSeek). Fix: read any interleaved weight in place through the 1D mode's tile-by-tile accessor read (it exists for N % 256 == 0 weights), and do the [N, K] reorder on device.
2. **Blackhole only** (every Wormhole row (Llama 70B Galaxy WH default, T3K paths)). The kernels, cost models and clock contour are Blackhole's. A model that runs on both architectures keeps ttnn.linear on Wormhole.
3. **First-call planning latency per call signature** (every prefill path with variable sequence length). The first call of each (M, tile height, input / output placement, activation, output dtype) plans and builds its programs: 0.1-0.4 s plus the kernels' JIT compile, against ttnn.linear's program-config lookup. A prefill with many chunk lengths pays it per new M; warm-up before trace capture covers it, as with any op. Conversion ops add their own first-call compile.
4. **Converted cells cost one extra op** (bf8 output 31 rows, bf8 input 17, bias 7, fp32 input 4). The most used converted cells run a typecast or add around the matmul. Measured on a BH Galaxy chip (traced, us over the native call): bf8 output +1.6 to +2.1 at M = 32 and +16 at M = 512 (2560 x 4096); bf8 input +4.6 / +9.7 at M = 32 (2560 x 4096 / 4096 x 2048) and +13 at M = 512; bias +2.6 to +3.5 at M = 32 and +23 at M = 512; fp32 input +4.8 to +20. Every converted call is still faster than ttnn.linear without a program config there (e.g. bf8 in + bias + bf8 out at M = 512: 120 vs 126 us; at M = 32: 39 vs 58), but against a tuned ttnn program the prefill conversions eat most of the margin. Native support removes them: packing bf8 from Dst in every writer path (DESIGN 4 IO-1), a bias tile added in the epilogue (IO-2), and unpacking bf8 activations directly (IO-3).
5. **No automatic fallback for operands automatmul does not serve** (~14 batched-weight rows, ~31 runtime-operand rows, 6 sparse_matmul). Batched second operands (per-head / per-expert weights, attention bmm, one-hot selectors) are refused with ValueError instead of falling through to ttnn.matmul, so a bring-up must route those call sites itself.
6. **Different numerics from compute_kernel_config** (~49 rows ask fp32_dest_acc_en=False). automatmul always accumulates in fp32 and chooses its own SFPU forms (math_approx_mode is not honoured). Results are more accurate than the request, but tests that compare against a ttnn.linear golden output bit for bit, or with tolerances tuned to its rounding, see differences.
7. **Prefetcher, global circular buffers and sub-devices** (~10 rows with global_cb + sub_device_id (WH Galaxy default), 2 with sub_device_id only). Refused: the programs use the whole worker grid, and the prefetcher's ring (gather_in0, receiver-core shards, PF-bank weights) is another program shape. A model on the prefetcher path keeps ttnn.matmul there.
8. **Fused collective matmuls** (~10 rows (all_gather_matmul / minimal_matmul variants, matmul_reduce_scatter, llama_rs_matmul)). They carry the largest prefill FLOPs in Llama Galaxy, Qwen3.8 and the 27B ports. automatmul's fused all-gather / reduce-scatter run on QB2's (1, 4) ring only, bf16 TILE 32x32 x [1, 1, S, K'], their own weight preparation, no output memory_config / dtype / bias arguments, and refuse a Galaxy (owned by the GCL agent).
9. **Mesh semantics of the host conversions** (Qwen3.8 TP4 (N = 4120 / 62080), DeepSeek TP8 transpose_b). In-place weights work on any mesh (one SPMD program; per-device shards as ttnn.ShardTensorToMesh). prepare_weight's conversion of a device tensor (other N, transpose_b, L1) is single-device: on a mesh the torch weight with mesh_shard_dim is needed.
10. **program_config and core_grid are ignored** (~84 rows pass a program config, ~6 a core_grid). Apart from fused_activation and untilize_out, automatmul plans its own grid: a model that restricted the grid (to leave cores to a concurrent op) or relied on num_workers_per_dram_bank / hop_cores gets the whole grid. The output still lands in the requested memory config.
11. **Error types and messages** (rare cells). Argument refusals are ValueError with the fix named; a few deep builder checks are still RuntimeError (TT_FATAL), for example a forced plan that cannot run. ttnn raises RuntimeError for most of the same cases.
12. **Documentation and discoverability** (every bring-up). automatmul is ttnn.experimental.automatmul with its own README / SUPPORT_MATRIX, not in the ttnn docs site; ttnn.linear does not dispatch to it, so each call site is edited (amm.linear has ttnn.linear's signature).
