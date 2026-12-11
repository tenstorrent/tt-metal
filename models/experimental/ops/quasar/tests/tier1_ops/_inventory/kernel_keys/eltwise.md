# eltwise kernel keys

`eltwise.py` covers binary, unary/SFPU, ternary, creation and reduction ops. Run `python3 -I eltwise.py` for the self-check (72 example records).

It exposes:
- `OPS`, the 96 fully qualified names it handles.
- `kernel_key(record)`, which builds a tuple that starts with the program factory (or the lowering, for composite ops). The rest of the tuple holds only the properties that pick a different factory, kernel source, or code-path define on **Quasar**.
- `shrink(record)`, which returns a new record with the smallest shapes that keep the key unchanged.

All paths below are relative to `ttnn/cpp/ttnn/operations/`. Everything here comes from reading the code; nothing was built or run.

## Global conventions

- **dtype in the key.** The key holds a *code-path class*: `BFLOAT8_B`, `BFLOAT4_B` and the MX formats all count as `BFLOAT16`, because all of them unpack to Float16_b. FLOAT32 and the int types stay distinct: they change `fp32_dest_acc`, the `INP_*` defines, and FPU vs SFPU.
  - Where a bfp or MX input *does* select a different path, the raw dtype decides that path, and the decision goes into the key. The rows marked "bfp" below are those cases.
- **bfp substitution in `shrink()`.** A shrunk case never keeps `BFLOAT8_B` / `BFLOAT4_B`; this covers tensors and dtype arguments such as the typecast output dtype. The replacement is chosen in this order:
  1. `MXFP8_E4M3`, only for ops whose Quasar path accepts MX: generic reductions and `ttnn.experimental.quasar.*` binaries.
  2. `BFLOAT16`.
  3. For multiply/tril only: `BFLOAT16` plus `fast_and_approximate_mode=True`. A bfp input already forces this FPU multiply in the model (`binary.cpp:1760`), so the flag reproduces what the model would run; the note says so.
  4. If every option changes the key, `BFLOAT16` is used anyway. The note then gets `bfp-only path unreachable on Quasar: key changes from <old> to <new>`, and the record gets `key_changed_by_dtype = True`.

  Ops that do not accept MX:
  - binary_ng: `binary/common/binary_op_dtype_policy.hpp:19-67` lists no MX dtype.
  - unary, ternary, typecast, creation, and the index ops: none of them have MX handling.
- **Shrink search.** `shrink()` tries candidate shape mappings and returns the first one whose key matches the original. In order:
  1. 1 tile per dim (`base 32`).
  2. 2 tiles per dim (`base 64`), then 3 (`base 96`).
  3. The `min(d,32)` monotone map, used for gather/scatter.
  4. The same as 1, but keeping the outer dims.
  5. Op-specific candidates (see the per-section notes).
  6. Keeping H, then keeping W.
  7. The original shapes, resharded only.

  Mapping rules:
  - Last-two dims: 1 stays 1; d ≤ 32 stays d; a tile-aligned d becomes 32; a non-aligned d becomes 32 + d%32. This keeps the broadcast pattern, tile alignment, and W%16.
  - Outer dims: 1 stays 1, anything else becomes 2. This keeps outer broadcasts and rank.
  - Sharded tensors are resharded onto ≤ 2 cores, `[[0,0,n-1,0]]`, keeping the layout type, orientation, buffer, and evenness.
  - The output `memory_config` follows the input that had the same original spec.
- **Core counts.** Interleaved ops split their work over the tile count, so a 1–2 tile case runs on 1–2 cores. Every self-check example lands on ≤ 2 cores except the cases listed under "Forced > 2 cores".
- **Grid-dependent splits** use the tt-sim 8x4 grid (32 cores).

## Binary → `BinaryNgDeviceOperation::ProgramFactory`

This is the only factory (`binary_ng/device/binary_ng_device_operation.hpp:177`). There is no legacy binary device op any more, and ttnn.add and friends on Quasar use this same factory.

| key component | decided by | cite |
|---|---|---|
| op type | wrapper: add/sub/mul/div/... (aliases sub/mul/div, in-place `_`) | `binary/binary.cpp:1460-1523` |
| operand kind TT / TS / ST | tensor-scalar → `WriterScalar`/`ComputeScalar`; scalar-lhs sets `scalar_is_lhs` | `binary_ng_program_factory.cpp:1560`, `binary.cpp:136` |
| subtile bcast NONE/ROW_A/ROW_B/COL_A/COL_B/SCALAR_A/SCALAR_B/ROW_A_COL_B/ROW_B_COL_A | logical H and W, (H==1, W==1) | `binary_ng_device_operation.cpp:221`; reader `binary_ng_program_factory.cpp:233-296`, compute `:303-330` |
| RM vs TILE path | both ROW_MAJOR and neither sharded → `reader_interleaved_rm_*`; mixed → `to_layout(TILE)` | `binary.cpp:928-940`, `binary_ng_program_factory.cpp:138` |
| FPU vs SFPU | `is_binary_sfpu_op(op, a, b, fast)` | `binary_ng_device_operation.cpp:48` |
| fast_and_approximate_mode default | add/sub/rsub unset → **True** (FPU for bf16) | `binary.cpp:1114` |
|  | multiply: bfp input → True (**bfp**), else unset → False (SFPU for bf16!) | `binary.cpp:1760,1785` |
|  | divide unset → False (SFPU) | `binary.cpp:996` |
|  | compares/logical: always False → compares are SFPU for bf16/fp32/int, **FPU for bfp** (**bfp**) | `binary.cpp:60-124` |
| native L1 sharding vs TensorAccessor | `is_native_L1_sharding` (equal shape and memory config, L1, even, or HEIGHT for COL/SCALAR) | `binary_ng_utils.cpp:936-1035` |
| per-tensor memory kind | `SRC_SHARDED*`/`DST_SHARDED` defines, accessor args | `binary_ng_program_factory.cpp:1568-1573` |
| lhs / rhs / post activations | `PROCESS_*_ACTIVATIONS` defines (runtime scalars excluded from the hash) | `binary_ng_device_operation.hpp:105-118` |
| int→float promotion (MUL/DIV) | extra typecast | `binary.cpp:800-830` |
| bfp padding widen (non-finite at 0, W%16) | extra typecast (**bfp**) | `binary.cpp:960-1040` |

Outer-dim broadcast is not in the key: the reader handles it with strides, so the kernels are the same.

Not modelled: the BH-only fused multiply routes (`binary.cpp:1635`), which never apply on Quasar.

**Composites and lowerings:**
- **maximum/minimum with a scalar** → unary `MAXIMUM`/`MINIMUM` (`binary_composite_op.cpp:182,232`).
- **pow(t, float):**
  - 0 → `full_like`;
  - 1 → `assign`;
  - int dtype → `PowIntDeviceOperation`;
  - 2 or 3 → unary `POWER_ITERATIVE`;
  - any other value → unary `POWER`;
  - tensor exponent → binary_ng `POWER`;
  - scalar base → `full_like` + binary `POWER`.

  Source: `binary_composite_op.cpp:1108-1200`.
- **remainder(t, scalar)**, non-int32 with no activations → unary `REMAINDER`; otherwise binary_ng (`:766-800`).
- **rsub** → binary_ng `RSUB` (`:1207`).
- **div(rounding_mode=…)** → composite (keyed, not expanded).
- **clamped_silu_glu** → `multiply(gate, up, lhs=[MINIMUM, SILU], rhs=[CLAMP_TSS])` (`binary_composite_op.cpp:1489`).

**ttnn.experimental.quasar.\*** (`experimental/quasar/binary_ng/device/binary_ng_device_operation.cpp`):
- **`ProgramFactoryQuasarNative`** when the native gate (`:729-955`) admits the case: bf16, fp32 or MX; same dtype, or bf16+MX; TILE; 32x32 tiles; base op, compare, or pow.
  - bf16 add/sub take the FPU; mul/div/max/min take the SFPU.
  - MX: only the six base ops, and no scalar beside an MX input.
- **MetalV2** only with `TTNN_QSR_NATIVE=0`; otherwise anything outside the gate throws (`:956-983`).
- In this copy, `is_binary_sfpu_op` has ADD SFPU only for fp32/int (`:26`).

## Unary → `UnaryDeviceOperation::ProgramFactory`

This is the only factory (`unary/device/unary_device_operation.hpp:59`).

Key components:
- **The op chain.** Op types, plus the parameters that are compile-time. Runtime-scalar params are dropped (`unary_op_utils.cpp:1416` `takes_runtime_scalars`).
- **The dedicated compute kernel**, if any (`unary_op_utils.cpp:1517`).
- **In and out dtype class**, which also decides `fp32_dest_acc_en` (`unary.cpp:66`).
- **Layout.**
- **Native-sharded vs not** (`unary_utils.cpp:525`).
- **`PACK_RELU_CONFIG`.** RELU/RELU6 with bf16 in and out on the native-sharded path (`unary_op_utils.cpp:1568`).
- **bfp padding widen** (`unary.cpp:73`).

Not modelled: the DRAM work-queue flow, which is off on Quasar (`unary_utils.cpp:511`), and the BH-only `eltwise_sfpu_metal2` bf16 kernels (`unary_op_utils.cpp:1353`).

Chain per python op:
- **Plain ops** (`unary.cpp:170-224`): silu/relu/neg/reciprocal(RECIP)/sin/cos/floor/gtz/gez/nez/isfinite.
- **Ops with a fast flag:** exp/log/sqrt/rsqrt carry `fast_and_approximate_mode` as a param (`:244-251`; default False, `unary_nanobind.cpp:318`).
- **gelu:**
  - default `GELU(0)`, ACCURATE;
  - FAST_LUT → `GELU(1)`;
  - TANH → `GELU_TANH`.

  Source: `unary.cpp:581`.
- **sigmoid:**
  - `SIGMOID(vector_mode, 0|1)`;
  - ACCURATE_FAST_EXP → `NEG, EXP, ADD_UNARY_SFPU, RECIP`.

  Source: `unary.cpp:616`.
- **tanh:** `TANH(approx)`.
- **abs:** `ABS`, or `ABS_INT32` for int32 input.
- **softplus:** `SOFTPLUS`, with runtime beta and threshold.
- **fill:** `FILL`.
- **clamp:**
  - Scalars → `CLAMP_TSS`, with an int32→fp32 typecast first if the scalars are floats.
  - Tensor bounds → binary `minimum`/`minimum`/`maximum`, or `ge`/`le` + `where` (`unary_composite_op.cpp:252-320`).

## Typecast

**ttnn.typecast** (`copy/typecast/device/typecast_device_op.cpp:70`) picks, in order:
1. `LayoutChange`, if `output_layout` differs from the input layout;
2. if the input is sharded: `Sharded` when equal tile sizes, L1 in and out, and the same shard layout (`:23`), else the default factory;
3. `Subgrid`, if `sub_core_grids` is given;
4. `RowMajorChunked`, for ROW_MAJOR input;
5. `Typecast` (the default) otherwise.

The key also holds the (in, out) dtype pair, normalized.

**ttnn.experimental.typecast** goes to `prim::copy` when the conversion is datacopy-safe (`experimental/copy/typecast/typecast.cpp`):
- datacopy-safe means float↔float, int32↔uint32, or uint8→int32/uint32 (`data_movement/common/common.hpp:49`);
- the Copy factory is `SameMemoryConfig`, `DefaultRowMajor` or `DefaultTilized` (`data_movement/copy/device/copy_device_operation.cpp:66`).

## Ternary → `TernaryDeviceOperation::TernaryProgramFactory`

Key: op, variant (TTT/TTS/TST), broadcast type, FPU vs SFPU, dtype class, memory kinds.
- **Broadcast type:** NONE, OUTER, ROW, COL, SCALAR, ROW_COL or SCALAR_A/B (`ternary_op_utils.cpp:663,776`).
- **FPU vs SFPU:** only addcmul/addcdiv can take the FPU, when all three dtypes are equal and not fp32/int (`ternary_program_factory.cpp:1455`).

**where:**
- TTT → ternary, with a predicate typecast if the predicate is int and the values are float (`ternary.cpp:198`).
- TTS/TST → binary_ng `WHERE_TTS`/`WHERE_TST`, SFPU (`ternary.cpp:240-290`).
- TSS → unary `WHERE_TSS` (`:306`).

**addcmul:** goes to the composite `_addcmul` fallback when the broadcast is invalid, or when there is a bfp input with ROW/COL/SCALAR broadcast (**bfp**) (`ternary.cpp:442-476`).

**lerp:**
- A scalar weight gives TTS with 2-tensor broadcast; a tensor weight gives TTT.
- Fallback (`ternary.cpp:555-620`) when the broadcast is invalid, there is a bfp input with subtile broadcast, or all inputs are int32.
- `fast_interpolate` only applies on BH and is ignored on Quasar (`ternary.cpp:541`).

## Creation

**zeros / ones / full** (`creation/creation.cpp:181`):
- They run on the device only when the layout is TILE, the dtype is fp32, bf16 (not NaN) or bfp8 zero, the memory is not sharded, and the tile-padded size is **≥ 128 KiB** (no size gate for bfp8 zero). The device run is `ttnn.fill`, i.e. unary `FILL`.
- Otherwise the tensor is built on the host and uploaded, with no device program; the key is `HOST_ONLY`.
- The default layout is ROW_MAJOR, so a call without `layout=TILE` is host-only.

**zeros_like / ones_like / full_like:** `ttnn.fill` when the tensor and output are TILE and the dtype is bf16, bfp8 or fp32 and unchanged. This path has no size gate (`creation.cpp:282-305`). Otherwise as `full`.

**moreh_full** → `FullDeviceOperation`, using `FullInterleaved`, `FullSharded` or `FullNDSharded` (`full/device/full_device_operation.cpp:13`).

**arange:** host-only (`creation.cpp:33,473`).

**tril:** host `index_tril` mask (bf16, or int32/uint32 for int input), then binary_ng `MUL` (`eltwise/unary/device/unary_composite_op.cpp:394-432`). For bfp input this is the FPU multiply.

## Generic reductions sum/mean/max/min → `ReduceDeviceOperation`

The factory depends on the reduce dim (`reduction/generic/device/reduce_op_device_operation.cpp:14`, `common.cpp:152`):
- W → `ReduceMultiCoreW`;
- H → `ReduceMultiCoreH`;
- HW → `ReduceSingleCoreHw` when the input is 1 tile. With more than 1 tile it is decomposed into W then H.

The key is a stage list. It includes:
- **Pre-steps:**
  - bfp8 max/min with non-aligned H/W → bf16 typecast wrap (`generic_reductions.cpp:705`) (**bfp**);
  - an MX input that cannot run natively → bf16 typecast wrap (`:657`);
  - size-1 dims are dropped (`:731`);
  - `clone + fill_implicit_tile_padding` for TILE input with H or W not 32-aligned (`:760`).
- **N/C dims:**
  - sum/mean on floats → `FastReduceNC` (`:571,790`);
  - otherwise a transpose chain (`:240-300`).
- **dense-RM W/H path:** ROW_MAJOR, interleaved, bf16/fp32. The W MAX case is excluded on Quasar (`reduce_op.cpp:163-180`).
- **SFPU vs FPU:**
  - only bf16 MIN uses the SFPU on Quasar, since there is no fp32 SFPU reduce (`:214-230`);
  - other MIN goes to the `*_neg` kernels (`:233`).
- **H-split** (`:100-118, 470`). Taken when the axis is H, the tensor is interleaved, and N·C·Wt < grid cores (32 on tt-sim), with:
  - Ht ≥ 20 for TILE, or Ht ≥ 16 for dense RM;
  - dtype bf16/fp32, or bfp for sum/mean. MX never splits.
- **Memory kinds:** these pick the sharded vs interleaved reader/writer sources.
- **keepdim.**

`shrink` candidates that keep the H-split: H set to 640, 641, 512 or 1024.

## Other reduction and index ops

| op | factory / path (Quasar) | key extras | cite |
|---|---|---|---|
| argmax | **NC path:** rank ≥ 3 and dim < rank-2 → `argmax_nc`. **RM over H:** W%32==0 → reshape + NC path, else TILE + SingleCore. **RM over last dim or all dims:** `ArgMaxMultiCore`. Everything else: `ArgMaxSingleCore` (reader variants RM / tile-H / tile-W) | dtype, keepdim, reduce_all | `reduction/argmax/argmax.cpp:24-113`, `device/argmax_device_operation.cpp:14-26` |
| topk | always `SingleCore` on Quasar (multicore is gated off by arch, `topk_device_operation.cpp:58`) | `GENERATE_INDICES`, pad (W%64), largest/sorted/stable | `topk_device_operation.cpp:108-169`, `topk_single_core_program_factory.cpp:233-300` |
| experimental.topk_large_indices | BLACKHOLE-only: `TT_FATAL` on Quasar | body mode from snapped K' (512/1024/2048, program_factory.cpp:39-47,165-178); shrink: rows->2, width->33*K' (Classic) / K' (FusedEndToEnd) | `experimental/quasar/topk_large_indices/device/*device_operation.cpp:30` |
| cumsum | `Accumulation`. **Tile-axis kernel:** dim H/W, forward, TILE, bf16 (fp32 excluded on Quasar); `SCAN_WIDTH` for W. **General kernel** otherwise; on Quasar it needs fp32/int32 | SCAN_W/H, int/float, COMPENSATED_SUM | `reduction/accumulation/device/accumulation_device_operation.cpp:98-133`, `accumulation_program_factory.cpp:265,322-340,492` |
| experimental.fast_reduce_nc | single factory. Kernel: `reduce_nc.cpp`, or `reduce_nc_sfpu.cpp` for int32 (fp32 SFPU forced off on Quasar). One launch per dim | number of dims, dtype | `experimental/reduction/fast_reduce_nc/*` |
| sampling | single factory, **U cores (one per user)**. On Quasar the indices/k/output must be INT32 | dtypes | `reduction/sampling/device/sampling_device_operation.cpp:34-159`, `sampling_program_factory.cpp:152` |
| plus_one | single factory. Interleaved → 1 core (`NEEDS_NOC_COPY`). Sharded → self-loop buffer, which the source notes Quasar rejects | skip_negative_entries, dtype | `experimental/plusone/device/plusone_program_factory.cpp:31-114` |
| gather | **RM:** `RmSingleRowMultiCore` when W_index > 1920, else `RmSingleRowSingleCore`. **TILE:** `SingleRowMultiCore` when Wt > 60, else `SingleRowSingleCore`. The codegen route is WH/BH only | layout, dtypes | `data_movement/gather/device/gather_device_operation.cpp:34-58`, `common/common.cpp:1406` |
| scatter / scatter_add | `ScatterReduceBfloat16` iff a reduction is given and the input is bf16; else `Scatter`. The wrapper converts to RM and moves the dim last | reduce type, dtypes | `data_movement/scatter/device/scatter_device_operation.cpp:15-22`, `scatter.cpp:224-288` |

## Un-shrinkable or partially shrinkable cases

- **bfp-only paths** (`key_changed_by_dtype = True`): BFLOAT16 is used and the key changes. These paths cannot be reached on Quasar:
  - compares (`lt`/`eq`/…) with bfp operands: FPU vs SFPU;
  - addcmul/lerp with bfp and subtile broadcast: composite fallback vs LLK;
  - bfp8 max/min with non-aligned H/W: typecast wrap;
  - bfp padding widen: div/reciprocal/rsqrt/log with bfp output and W%16 ≠ 0.
- **topk_large_indices:** BH-only, so the record is returned unchanged with a note.
- **sampling with `sub_core_grids`:** unchanged, because a preallocated output is then required.
- **Sharded records whose outer dims differ between operands,** and ND_SHARDED records: the reshard keeps the original memory spec. The search can then fall back to unchanged.

## Forced > 2 cores

- **Reduce H-split cases:** Ht = 20 gives 20 slices, i.e. 20 cores on the 32-core tt-sim grid. On the 2-node emulator the split becomes 2 slices only when N·C·Wt = 1.
- **Device-path zeros/ones/full:** they need ≥ 128 KiB, i.e. 64 bf16 tiles or 32 fp32 tiles, which spreads over every core of the grid. The same happens for gather/argmax multicore variants kept above their width thresholds: gather `SingleRowMultiCore` keeps W = 1952.
- **sampling:** needs U cores. It is shrunk to U = 1.

## Removed from the key (no factory, kernel-source or define change)

These properties only change runtime args, core counts or the output reshape, so records that differ only in them now share one key:
- **binary:** the `uneven` shard flag (uneven only matters through the native/accessor decision, which stays in the key) and `inplace` (the op just writes its output into the lhs buffer).
- **sum/mean/max/min:** `keepdim`. It only reshapes the result (`generic_reductions.cpp:162` `adjust_shape`); the MX native-path gate still reads it.
- **topk:** `sorted`. Only `largest` and `stable_sort` are compile-time args (`topk_single_core_program_factory.cpp:402-403`).
- **argmax multicore:** `keepdim`. It only sizes the output (`argmax_multi_core_program_factory.cpp:204`). In the single-core factory keepdim is a compile-time arg and stays.

These stay in the key, because each selects different kernels or adds device ops:
- **Reduce H-split:** stage 1 writes row-major partials and stage 2 is the dense-RM H kernel `reduce_rm.cpp` (`reduce_op.cpp:470-530`, `reduce_op_multi_core_h_program_factory.cpp:560,640`).
- **Multi-tile HW reduce:** decomposed into W then H instead of `SingleCoreHw`.
- **Non-aligned TILE reduce:** adds `fill_implicit_tile_padding` (`generic_reductions.cpp:760`).
- **128 KiB device-fill gate:** decides host vs device.
- **topk `TOPK_PAD_*`:** a define.
- **gather Wt > 60:** a different factory.

## Ops added after extraction

| op | path on Quasar | cite |
|---|---|---|
| isinf, isnan, logical_not, sign, square, expm1, alt_complex_rotate90 | unary `ISINF`/`ISNAN`/`LOGICAL_NOT_UNARY`/`SIGN`/`SQUARE`/`EXPM1`/`ALT_COMPLEX_ROTATE90`, no params | `eltwise/unary/unary.cpp:170-224` |
| softcap | unary `SOFTCAP(cap)`. It **fails with TT_FATAL unless BLACKHOLE**, so the key is prefixed `BLACKHOLE-only` and the op cannot run on Quasar | `unary.cpp:281`, `unary/device/unary_device_operation.cpp:261` |
| bitwise_and, bitwise_right_shift | Tensor-tensor → binary_ng `BITWISE_AND`/`RIGHT_SHIFT`, SFPU for int dtypes. A scalar with no activations → unary SFPU (`SFPU_OP_BITWISE`/`SHIFT` includes, runtime scalar). Only the presence of `sub_core_grids` matters; shrink rewrites it to `[[0,0,1,0]]` | `binary/binary.cpp:410-460,1507-1519`, `binary_ng_device_operation.cpp:48`, `unary/common/unary_op_utils.cpp:101-106` |
| mac | Ternary `MAC`, variant TTT/TTS/TST. **Composite `_mac` fallback** when the broadcast is invalid, there is a bfp input with subtile broadcast (**bfp**), or any input is an int dtype. Two scalar operands → unary `MAC_TSS` | `eltwise/ternary/ternary.cpp:313-383,676` |
| swiglu | Composite: `split` (two slices) + `swish` (unary SILU) + multiply (bf16 → SFPU). The fused SILU_GLU binary is BLACKHOLE-only. The key carries whether each half is tile-aligned | `unary/device/unary_composite_op.cpp:360-387` |

bfp-only path among the new examples: a bfp8 `mac` with a row broadcast falls back to the composite `_mac`; in BFLOAT16 it runs the LLK, so the record is flagged `key_changed_by_dtype`.

## tt_dit VAE / encoder ops

| op | path on Quasar | cite |
|---|---|---|
| erf | Unary `ERF(fast_and_approximate_mode)`, same as exp/log. `output_tensor` in-place does not change the key | `eltwise/unary/unary.cpp:245` |
| triu | Composite: a host `index_triu` mask (TILE, bf16 or the int dtype) followed by `ttnn.multiply` (binary_ng MUL), the same as tril. **bfp**: the model's BFLOAT4_B input forces the FPU multiply. The composite cannot pass `fast_and_approximate_mode`, so BFLOAT16 runs SFPU and the record is flagged `key_changed_by_dtype` | `eltwise/unary/device/unary_composite_op.cpp:394-438` |
| experimental.rgb_to_yuv | A single `RgbToYuvProgramFactory`. It uses the **legacy CircularBuffer + Reader/WriterDataMovementConfig** API, not Metal2/DFB, so it is unported on Quasar. Key parts: `wide_rows` (writer CTA) and, in the wide path only, the `T%4==0` word-copy vs byte-copy branch. Removed from the key: coefficients (runtime args), H/W/T sizes, and the partial last T tile (a runtime branch). Shrink sets H=2 and T≤32 (keeping T%4), which gives 1 work unit and so 1 core. C=3 and even H/W are kept | `experimental/rgb_to_yuv/device/rgb_to_yuv_program_factory.cpp:84,222-241`, `device/kernels/dataflow/writer_yuv_planes.cpp:109,143`, `rgb_to_yuv_device_op.cpp:34-59` |
