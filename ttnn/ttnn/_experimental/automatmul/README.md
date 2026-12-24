# automatmul

`ttnn.experimental.automatmul` is a Blackhole matmul, `out[M, N] = act(a[M, K] @ W[K, N] + bias)`, on one die or SPMD
on a mesh. It plans its own execution per call signature from a cost model; there is no program config to tune. The
weight's storage dtype and math fidelity are the only choices left to the model.

The op is C++ (`ttnn/cpp/ttnn/operations/experimental/automatmul`: the planner, the cost models, the program factories,
the weight preparation); this package is its Python face (argument checks, the torch-side weight split, the weight
objects; see Files). The Python planner that the C++ op was ported from (`_pyref`) was removed on 2026-12-11 (DESIGN.md
§2.34). Python module names in the dated sections below (`_bands.py`, `_cost_bands.py`, `_cost2d.py`, `_mode1d.py`,
`_rowsmode.py`, `_l1s.py`, `_hw.py`, `_clockcal.py`, ...) name that removed code; the C++ op carries the same functions
under `device/model/` (pricing and planning), `device/<mode>/` (program factories) and `device/amm_hw.cpp`.

```python
import ttnn
amm = ttnn.experimental.automatmul

w = amm.prepare_weight(device, torch_weight_KxN, dtype=ttnn.bfloat8_b, math_fidelity="LoFi")   # once, at load
y = amm.matmul(a, w)                                    # a: [..., M, K] TILE, DRAM or L1, interleaved or sharded
y = amm.matmul(a, w, memory_config=ttnn.L1_MEMORY_CONFIG)
y = amm.matmul(a, w, activation="silu")                 # fused activation epilogue ("relu", "silu", "gelu", ...)
y = amm.matmul(a, w_ttnn)                               # a ttnn weight on device, read in place (no prepare step)
w_gu = amm.prepare_weight(device, (w_gate, w_up), swiglu=True)          # gate / up paired in one weight
y = amm.matmul(a, w_gu, activation="swiglu")            # silu(a @ W_gate) * (a @ W_up), fused (see "SwiGLU epilogue")
y = amm.matmul(a, w, dtype=ttnn.float32)                # the fp32 accumulator as the output
y = amm.linear(x, w, bias=b, program_config=pc, compute_kernel_config=ckc)   # ttnn.linear's arguments, no tuning
y = amm.linear(x, w_ttnn, fallback=True)                # a call automatmul refuses runs ttnn.linear instead (opt-in)
amm.warmup(w, [32, 128, 1024])                          # plan and build signatures before a trace capture
```

Bringing up a model that uses `ttnn.linear`: read "Migrating from ttnn.linear" first. The sections from "Weight
layout" on are dated design notes; where they and the sections above them differ, the sections above are current
(tree ed7043f203c, 2026-12-17). Decisions and their evidence: DESIGN.md.

## Inputs and outputs

Every configuration is one of:

* **native**: the kernels read or write the tensor as given: no reshard, no copy, no weight preparation;
* **converted**: one ttnn op runs before or after the call; each conversion costs one extra op (SUPPORT_MATRIX.md
  "Costs") and is listed in `w.last_info["io"]`;
* **refused**: an error before anything runs; the message names the fix where there is one.

The full matrix, with the serving mode, the conversion cost and the test of each cell:
[SUPPORT_MATRIX.md](../../../cpp/ttnn/operations/experimental/automatmul/SUPPORT_MATRIX.md).

### Native

| | native |
|---|---|
| activation `a` | `[..., M, K]` bf16 / bf8 / bf4 / fp32 in 32x32 tiles (bf16 / bf8 / bf4 also in 16x32 tiles up to 256 rows, bf16 in 8x32 tiles up to 128 rows); DRAM or L1 interleaved; L1 width / height / block sharded at any M (any grid, ROW_MAJOR or COL_MAJOR, uneven last shard); leading dims folded into M as a view; `transpose_a` for an interleaved 32x32-tile input of one batch with an interleaved output; `in0_column_offset` (a tile-aligned K-column window of a wider interleaved TILE input, ttnn.linear's argument: read in place by every interleaved family, NAT5) |
| weight, a ttnn tensor read in place | DRAM interleaved (any N), DRAM WIDTH_SHARDED (a partial last shard too), any other DRAM-sharded layout incl. ND shard specs (tile by tile, NAT6), `[N, K]` with `transpose_b=True` (interleaved or DRAM-sharded), 32x32 tiles stored transposed (`ttnn.Tile((32, 32), transpose_tile=True)`), 32x16 tiles (`ttnn.Tile((32, 16))`: 1D / 2D, the output in [32, 16] tiles as tt-metal; NAT8, DESIGN 2.73), L1 interleaved / WIDTH_SHARDED / BLOCK_SHARDED, bf16 / bf8 / bf4 / fp32, K not a multiple of 32 (computed on the zero-padded tile, as tt-metal) |
| batched second operand `[..., B, K, N]` | DRAM interleaved, DRAM HEIGHT_SHARDED by batch, any other DRAM-sharded layout (NAT6), L1 interleaved (a GDN state, attention's K); a runtime operand re-allocated every call is wrapped and planned once per tensor spec, not per address |
| weight, prepared | `prepare_weight(device, torch_w)`: the strip layout, still the fastest for bf4, small weights and mid M (see "Weight layout") |
| output | bf16 / fp32 / bf8 / bf4 (block-float in 32x32 and 16x32 tiles), tiles of the input's height; DRAM (default) or L1 interleaved; L1 sharded with a spec (ROW_MAJOR or COL_MAJOR) or `L1_WIDTH_SHARDED_MEMORY_CONFIG`; a preallocated output of that spec; `dtype=None` gives the input's dtype, as `ttnn.matmul` |
| epilogue | fused activation: relu, silu, gelu, gelu_approx, gelu_tanh, tanh, sigmoid, sigmoid_approx, relu6, hardsigmoid, hardtanh, selu, softplus (strings, `ttnn.UnaryOpType` or `ttnn.UnaryWithParam`, or `program_config.fused_activation`); SwiGLU on a paired weight; a row bias (`[N]`, `[1, N]`, `[1, 1, 1, N]`) fused as `act(a W + b)` in BANDS / GATHER / 2D / 1D / ROWS (NAT5: wdist distributes it with the weight) |
| arguments | `compute_kernel_config` (fidelity; `fp32_dest_acc_en`), `program_config` on the whole grid (see below), `sub_device_id` on a rectangular sub-device, `global_cb` (the DRAM prefetcher: `ttnn.dram_prefetcher` feeds the weight, activation and output L1 width-sharded on the global CB's receivers as tt-metal's gather_in0; DESIGN.md 2.64), `output_tile` = the output's tile, `prefetcher_pipes` (tt-metal's PrefetcherPipe transport, worker- or DRAM-sender pipes from `ttnn.dram_prefetcher` / the tensor prefetcher, with the `MatmulMultiCoreReuseMultiCast1DProgramConfig` tt-metal requires: gather_in0 or mcast_in0; DESIGN.md 2.74), trace capture of warmed signatures, the program cache |
| devices | Blackhole dies with 8 DRAM banks and an 11 x 10 (QB2 / p300c) or 12 x 10 (Galaxy) worker grid; one die or a mesh (one program on every die; weights replicated or split per device) |

`program_config`: on the whole grid it is accepted; its `fused_activation` and `untilize_out` are used, and its
blocking fields (`in0_block_w`, subblocks, `per_core_*`, `num_workers_per_dram_bank`, `hop_cores`, ...) are ignored,
since automatmul plans those itself. A config with a smaller grid is refused (below).

### Converted (one extra op each)

* activation: ROW_MAJOR (tilize; tt-metal refuses it), DRAM sharded (to interleaved; tt-metal refuses it)
  or an ND / unusual L1 shard spec (to interleaved; tt-metal moves it to DRAM itself), sharded / tiny-tile / batched
  `transpose_a` (ttnn.transpose; tt-metal refuses tiny-tile and multi-tile sharded transpose_a, reads a batched
  interleaved one in place: open, NAT5);
* output: bf8 / bf4 in 8x32 tiles or with a bias added after the call (typecast), DRAM sharded (to_memory_config;
  tt-metal refuses it), a preallocated output of another dtype / placement / layout (copy; tt-metal refuses it),
  `untilize_out` / a ROW_MAJOR output_tensor outside the row-major programs' reach (sharded I/O, tiny tiles,
  batched weights, SwiGLU, transpose_a, block-float out; to_layout, listed in last_info()["io"]). Elsewhere it is
  native (NAT12b / NAT17, DESIGN.md 2.82): the BANDS, ROWS, 1D and 2D programs write row-major pages, or, where the
  planner prices it lower, the best tiled plan + to_layout runs (io says so). tt-metal's own untilize_out returns wrong data on BH (T-10);
* epilogue: a full `[M, N]` bias, a row-major bias, or a row bias with a batched weight (one ttnn.add after the call
  with the activation, selu / softplus included, as its post-op; tt-metal adds these after too, then runs its
  activation as one more op; it fuses a full bias only in an explicit reuse program config: open, NAT5). A row bias is
  fused on every plan, the L1S conversion route included, also with tiny-tile input (in the input's tiles) and into
  an `output_tensor` in place (NAT6); an
  activation outside the pack-thread list (`exp`, `sqrt`, `mish`, any UnaryOpType / UnaryWithParam: fused too, NAT12,
  DESIGN.md 2.81: tt-metal's own SFPU op on the final Dst tiles after the bias, where ttnn.linear runs a trailing
  ttnn.unary_chain and tt-metal's matmul throws on it in program_config.fused_activation).

Every conversion left is one of: a configuration tt-metal's matmul refuses (served here with one op, beyond tt-metal),
one where tt-metal runs the same extra op itself, or one marked "open" (tt-metal reads it in place; not yet native).

### Refused

| call | error | instead |
|---|---|---|
| `amm.sparse_matmul` with `core_grid` (ttnn.sparse_matmul refuses it with the program config it requires) or `prefetcher_pipes` (`global_cb` is accepted and ignored, as ttnn.sparse_matmul ignores it) | ValueError naming it (`fallback=True` runs `ttnn.sparse_matmul`) | `fallback=True`, or ttnn.sparse_matmul |
| `core_grid` | ValueError: `automatmul: core_grid is not supported: automatmul plans its own grid over the whole device. ...` | a rectangular `sub_device_id`, or ttnn.matmul |
| `program_config` with `compute_with_storage_grid_size` smaller than the device's worker grid (tt_transformers' 8 x 8 on 11 x 10) | ValueError: `automatmul: program_config.compute_with_storage_grid_size (x, y) is smaller than the device's X x Y worker grid: ...` (not checked with a `sub_device_id`) | drop the config, give it the whole grid, or pass a `sub_device_id` |
| `prefetcher_pipes` without tt-metal's 1D config (gather_in0 / mcast_in0), with `transpose_b` / `in0_column_offset`, a bias or `transpose_a` with gather_in0, mcast_in0 with `fuse_batch=False` and a batched activation, a DRAM width-sharded or a height / block-sharded activation (`transpose_a` with mcast_in0 is native) | ValueError naming it (tt-metal refuses every one of these too) | pass the 1D config; `fallback=True` for the rest (DESIGN.md 2.74 PIPE-2..4) |
| a bias ttnn.add cannot take: integer, in non-32x32 tiles with 32x32-tile input, or not fusable with 8x32-tile input (tt-metal's linear fails or is wrong on each) | ValueError before anything runs (NAT6) | a float `[1, N]` bias in 32x32 tiles (or the input's tiny tiles) |
| a weight in 32x16 tiles with a bias other than a [1, N] bf16 / fp32 row in 32x16 tiles (fused), transpose_b, transposed tiles, a batch dimension, a tiny-tile or L1-sharded input / output, untilize_out, or in a fused collective | ValueError: `with a weight in 32x16 tiles a bias is fused as a [1, N] bf16 / fp32 row in 32x16 tiles; ...` (and the like) | the weight in 32x32 tiles; interleaved 32x32-tile I/O |
| a weight that is row-major, L1-sharded `[N, K]` under transpose_b, or not in 32x32 / 32x16 tiles | ValueError: `a ttnn weight is read in place only ...; convert it once with ttnn.experimental.automatmul.prepare_weight(device, w)` | `prepare_weight(device, w)` once (host, single device) |
| an L1 HEIGHT_SHARDED single weight | ValueError: `an L1 HEIGHT_SHARDED weight is not supported (tt-metal refuses it too); ...` | L1 interleaved / WIDTH / BLOCK_SHARDED |
| `prepare_weight` from torch with a per-device K that is not a multiple of 32 | ValueError: `per-device K = ... must be a multiple of 32` | the ttnn weight read in place (K is padded to whole tiles) |
| an unknown keyword argument | TypeError: `automatmul: unknown argument(s) [...] (pass fallback=True to run such a call as ttnn.linear / ttnn.matmul)` | |
| an unknown activation string | ValueError: `activation '...' not supported; one of [...]` | |
| a float32 activation in 16x32 / 8x32 tiles (NAT5: before it, a typecast to bf16 that is wrong on BH) | ValueError: `a float32 activation in 16x32 tiles is not served yet (open, DESIGN 2.59: ...)` | 32x32 tiles, or `fallback=True` (ttnn.matmul reads them correctly); open |
| 16x32-tile inputs above 256 rows, with no tiny-tile plan at that M, or with a bias the plan cannot fuse (NAT11: their retile to 32x32, to_layout, returned wrong data on BH, SUPPORT_MATRIX T-3) | ValueError: `... ttnn's retile of 16x32 tiles to 32x32 (to_layout) returns wrong data on Blackhole ...` | 32x32 tiles, or `fallback=True` (ttnn.matmul reads them correctly); native via the tiny 1D / 2D programs: open |
| 8x32-tile inputs above 128 rows; block-float inputs in 8x32 tiles or in 16x32 tiles above 256 rows; tile widths other than 32 | ValueError naming 16x32 or 32x32 tiles (tt-metal refuses block-float 8x32 too; for the others ttnn's retile returns wrong data on BH, NAT-5) | 16x32 or 32x32 tiles |
| integer dtypes; rank-1 inputs; an `output_tile` other than the input's tile height x 32; L1 height / block-sharded output configs without a shard spec; DRAM block sharding; a bias with `activation="swiglu"`; a preallocated output not `[..., M, N]` | ValueError | |
| a call signature first seen inside a trace capture | ValueError: `automatmul: trace capture: ...: this call signature was not warmed up before the capture. ...` (never falls back) | one eager call or `amm.warmup(w, Ms, ...)` before `begin_trace_capture` |
| any other device (Wormhole, p100-class parts, other grids) | ValueError: `automatmul: unsupported device: ...` | ttnn.linear / ttnn.matmul |

**The fallback (opt-in, off by default).** With `fallback=True` on the call, or `AMM_FALLBACK=1` for calls that do not
pass `fallback`, a call that raises ValueError, TypeError or NotImplementedError (unknown keyword arguments included)
runs `ttnn.linear` (with a bias, `in0_column_offset`, or from `amm.linear`) or `ttnn.matmul` with the caller's arguments.
`last_info` then reads `{"mode": "ttnn.linear" | "ttnn.matmul", "fallback": "<type>: <message>"}`, and the refusal is
logged once per (refusal, shapes). It needs a weight ttnn can read (a ttnn tensor, or `prepare_weight` of one read in
place; not a strip weight from torch). It never catches the trace-capture refusal or a RuntimeError.

`prepare_weight(device, torch_w)` returns an `AutoMatmulWeight` that owns the converted device tensor. The layout is
not tt-metal's interleaved or DRAM-sharded weight layout: each of the 8 DRAM channels holds 4 column strips, each
stored as one contiguous K-major byte range (`HEIGHT_SHARDED` `[8 * T * 32, 32]` tensor). Columns are dealt to the
strips channel-interleaved (strip 0 of every channel, then strip 1, ...), so adjacent columns come from different
channels. Convert from torch through `prepare_weight` only. `mlp()` keeps its own narrower checks (SUPPORT_MATRIX.md); the
fused collectives take what tt-metal's fused ops take ("Fused collectives").

## Using it in a ttnn model

Weights are prepared at load time, or not at all. Three ways in:

* a ttnn weight the model already has on device, passed as it is (`amm.matmul(x, w_ttnn)`): read in place, no copy,
  and the same tensor still works with `ttnn.linear` (the native weight kinds are listed above);
* `prepare_weight(device, ttnn_weight)`: the same in-place wrap, made explicit (and a one-time host conversion for the
  few kinds that are not read in place);
* from the host (torch) weight, in the strip layout (fastest for bf4, small weights and mid M); a strip-layout
  weight works only with `automatmul.matmul`. The trade-off is in "Weight layout" below.

```python
amm = ttnn.experimental.automatmul

# at load, per linear layer: torch weight as y = x @ W, i.e. [in_features, out_features]
#   (a torch.nn.Linear stores [out, in]: pass state_dict[name].T)
w_q = amm.prepare_weight(mesh_device, state_dict["q_proj.weight"].T, dtype=ttnn.bfloat8_b,
                         math_fidelity="HiFi2", mesh_shard_dim=1)       # column-parallel over the mesh
w_o = amm.prepare_weight(mesh_device, state_dict["o_proj.weight"].T, dtype=ttnn.bfloat8_b,
                         math_fidelity="HiFi2", mesh_shard_dim=0)       # row-parallel: reduce outputs yourself

# in forward: x is [1, 1, M, K_per_device] bf16 TILE, DRAM or L1 interleaved, on every device of the mesh
q = amm.matmul(x, w_q)                                         # [1, 1, M, N / devices] per device
o_partial = amm.matmul(attn, w_o)                              # then all-reduce / reduce-scatter as for ttnn.linear
```

* **Mesh:** `prepare_weight` on a `MeshDevice` with `mesh_shard_dim=1` gives device d columns
  `[d·N/D, (d+1)·N/D)`, the same split as `ttnn.ShardTensorToMesh(mesh, dim=-1)` on `[1, 1, K, N]`.
  `mesh_shard_dim=0` splits K, and `None` replicates; you can also pass a list of per-device `[K', N']` tensors.
  One program runs on every device (SPMD), planned and priced on a fixed column model that does not depend on any
  die's harvest (HRV2, DESIGN.md §2.53); the kernels address cores through translated coordinates, so every die runs
  it correctly. The broadcast guard (K5-K7) checks each die's true columns.
* **Memory:** the converted weight takes the same DRAM bytes as the tiled weight (columns padded to whole tiles
  only). Drop the torch copy after conversion.
* **Activations:** DRAM or L1 interleaved, or the previous op's L1-sharded tensor as it is (see "Sharded L1
  activations and outputs" below). 32x32 tiles always work; at M <= 16
  `amm.input_tile_height(w, M)` gives the tile height that saves activation bytes (8 or 16), if the producer can
  emit tiny tiles.
* **Outputs:** DRAM interleaved by default, in the input's dtype; `memory_config=ttnn.L1_MEMORY_CONFIG` for L1, or an
  L1 sharded config. `activation=` fuses an activation; `bias=` is fused into the kernels (`act(a W + b)`, as
  ttnn.linear) except for a full `[M, N]` bias (or a SwiGLU pair), where `ttnn.add` runs after the call.
* **Host cost and tracing:** the first call of a call signature (weight, whole input tiles Mt and tile height, input /
  output placement, activation, dtypes, bias) plans it (~6 ms median, ~79 ms max offline; DESIGN.md §2.39-2.40),
  places its argument tables (one blocking L1 write per new table) and builds its programs (kernels compile once and
  stay in the JIT cache across processes). Plans are keyed on whole tiles: M 33 and M 64 share one; programs on the
  exact shape, so a new M builds a program. The plan cache is an LRU of 256 signatures per weight. Every later call
  costs about what a ttnn op costs: 11-12 us of host time untraced on one die (ttnn.linear 8 us), 15-19 us on a 1x4
  mesh (ttnn.linear 10.5-11.4 us); traced, execute_trace's (0.6 / 1.4 us). 2D at large M launches 2-8 programs per
  call (DESIGN.md §2.16). **Warm every call signature up before a trace capture** (`amm.warmup(w, Ms, ...)`, or one
  eager call): a signature first seen inside a capture raises ValueError. That is tt-metal's rule for every op
  (ttnn.linear included): no new program can be loaded while a trace is captured. If the caller's L1 grows into the
  op's CB region, the next call re-plans by itself.
* **Environment:** nothing needs setting ("Environment switches" below).
* **L1 used by the op outside its programs:** per-core arguments live in a persistent L1 table store. Its first chunk
  is 16 KB per core, made at the first `prepare_weight` / in-place wrap on a device (normally while L1 is still empty,
  so it sits at the top of L1); the fused collectives' weights ask 32 KB. It grows by doubling up to 64 KB per core.
  Why 16 KB and not smaller (DESIGN.md §2.18 N13 / X7): a growth chunk made after the model holds L1 tensors would land
  below them and take that much of every later program's CB region, so it is refused; the refused tables' kernels keep
  per-core runtime args, which costs device time in traced replays (tiny bf8 M=1 4.54 -> 5.43 us). Measured use: 2-7
  KB per core for one weight shape across all M; 10-16 KB for three large shapes up to M = 4096; tables are shared by
  every weight of the same shape. `amm.reserve(device, kb)` sizes it up front (right after opening the device);
  `amm.release(device)` frees it (programs built before are rebuilt on their next call; release traces holding
  automatmul calls first; refused inside a capture and after a fused collective ran on the device). A refused growth
  logs one warning. `amm.stats(device)` shows the store (held, used, largest, writes, refusals). The store is ordinary
  allocated L1, so the CB-room logic counts it.
* **Fidelity and dtype** are fixed when the weight is prepared; prepare another copy to change them. A plain ttnn
  weight takes its dtype from the tensor and the fidelity from `math_fidelity=` or `compute_kernel_config` (default
  HiFi2, ttnn.linear's).
* **Weight caching:** `prepare_weight` from torch reorders tiles on the host (seconds for a large weight). If load time
  matters, cache the host tensor it uploads (`AutoMatmulWeight.W` is a normal ttnn tensor, `HEIGHT_SHARDED` in DRAM
  over the 8 banks, shard `[T·32, 32]`) with the usual ttnn tensor cache, keyed by shape, dtype and mesh split.

## Migrating from ttnn.linear

`amm.linear` / `amm.matmul` take `ttnn.linear` / `ttnn.matmul`'s arguments, so a call site changes its function name
(and, for the fastest layout, its weight prepared once). What differs:

* **Warm up before a trace capture.** Run each call signature once (or `amm.warmup(w, Ms, ...)` with the model's
  keyword arguments) before `begin_trace_capture`. A signature first seen inside a capture raises ValueError naming
  the warm-up. ttnn.linear is no different: tt-metal refuses to load any new program while a trace is captured
  (`Cannot load new binaries during trace capture`, mesh_workload.cpp). A second weight of an already warmed shape
  needs no warm-up (its plan is host-only, its program is cached). Plans are shared per whole input tile, programs are
  per exact M: warm the Ms the trace runs.
* **Refusals and the fallback.** "Inputs and outputs" lists what is refused and the opt-in fallback.
* **Arguments.** `core_grid` and a `program_config` with a smaller grid raise ValueError (automatmul plans its own
  grid over the whole device, so the cores left free would be used). Many tt_transformers configs carry an 8 x 8 grid:
  on Blackhole's 11 x 10 / 12 x 10 grids those calls are refused; drop the config, give it the whole grid, or pass a
  `sub_device_id`. A whole-grid config's blocking fields are ignored; its `fused_activation` and `untilize_out` are
  used.
* **Numerics** differ in the accumulation order and the activation code ("Numerics").
* **sparse_matmul (MoE experts).** `amm.sparse_matmul(a, experts, sparsity=..., program_config=..., nnz=...,
  is_input_a_sparse=..., is_input_b_sparse=..., indices=..., ...)` takes `ttnn.sparse_matmul`'s arguments: b-sparse,
  a-sparse, both, indexed; the expanded output (inactive slots zero, written by the same program: no separate fill
  op), the indexed output and the compact `[1, nnz, M, N]` output; the experts `[1, E, K, N]` read in place (DRAM
  interleaved / height-sharded, L1 interleaved or sharded, natural or transposed 32x32 tiles, or 32x16 tiles: the
  output then in [32, 16] tiles as tt-metal's, with a 32x32-tile activation, DESIGN §2.87);
  activations in any th x 32 tiles (th 1 .. 32, the output in the same tiles); outputs in DRAM or L1, interleaved or
  sharded. Unlike
  ttnn.sparse_matmul, a wrong `nnz` cannot hang (the item count comes from the mask on device). The required
  `program_config` is a tuning field here: its grid (models pass 3 x 4 .. 11 x 8) is overridden, planned on the whole
  grid or on a `sub_device_id`'s rectangle, and logged once per grid. The indexed mode's per-group `bias` is fused.
  Default fidelity as ttnn.sparse_matmul's (a
  program config is always given): LoFi, HiFi4 for float32 a and b. Refused (fallback=True runs ttnn.sparse_matmul):
  see "Refused". DESIGN §2.43 R1.
* **Hang safety** ("Hang safety").
* **L1.** A persistent argument-table store of 16-64 KB per core ("L1 used by the op outside its programs" above);
  `amm.reserve` / `amm.release` / `amm.stats(device)`.

## Hang safety

automatmul's programs are built to stay clear of the Blackhole DRAM hangs on record (DESIGN.md §1.1, §2.41):

* **Posted DRAM writes with a read-back fence.** Every automatmul DRAM output write is posted (no ack). Each writer
  completes its own writes: per DRAM bank it wrote, one 64 B read of the last 64 B it wrote there, through the same door
  and on the same static VC, then a read barrier. No automatmul program issues an acked DRAM write, so the response-VC
  lock found in the GLM QB2 hang (a DRAM read reply stopped part-way, acked DRAM writes to that tile, a second stopped
  reply on the same links) cannot form from automatmul's own traffic. The 1D writer issues its fence reads early (a
  per-program pick by price); the BANDS / ROWS writers flush first. Device race tests (a producer call writing DRAM, a
  consumer on the other NoC reading it at once, 100 k calls per path on QB2 and Galaxy) found no stale word.
* **The launch check.** Every program automatmul builds (matmul / linear, mlp, the fused collectives) is checked before
  its first launch: the DRAM doors per (bank, NoC), any response-VC lock exposure, and the fence on every posted
  writer (with the fabric routers' writes counted under the fabric bit), the door rules under both of tt-metal's door
  tables, next to the K5-K7 multicast rules. A program that fails is refused with a RuntimeError and never reaches the
  device. The check runs once per built program, never on a cached call.
* **The DRAM door rule (BH-76 / BH-100).** Every DRAM access uses tt-metal's bank-id addressing for the issuing RISC's
  own NoC: NoC0 enters a bank through its MRISC door, NoC1 through tt-metal's worker endpoint, the third door is never
  used, NoC0 and NoC1 never share a door, and DRAM requests stay on static VCs. The offline audit found every built
  program clean under both of tt-metal's door tables (legacy and firmware-relocated).
* **Fabric-enabled meshes.** tt-metal's fabric routers write incoming payloads to local DRAM with acked writes on
  NoC1, outside automatmul's control. So with fabric enabled on a mesh of more than one device (tt-metal's
  `GetFabricConfig(mesh) != DISABLED`), every automatmul call is planned and built under the "fabric bit": every NoC1
  DRAM read is at most 1 KiB per command (larger reads only on NoC0), the planner prices the split reads and picks
  accordingly (the 1D path may then use a dedicated in0 sender core that reads the activation on NoC0), and the launch
  check counts the routers' NoC1 writes. The bit is part of the plan and program-cache keys; one die, or fabric off,
  plans and builds exactly as before. The fused collectives always run under it. DESIGN.md §2.41 item 4.
* **Outside automatmul.** tt-metal's fast-dispatch dispatcher writes host data to DRAM acked on NoC0; with two command
  queues those writes can run next to any program's large DRAM reads (tt-metal's own matmuls included). Nothing in
  automatmul covers that case.

## Performance model

* **What is priced.** Each call signature is planned once on the host: every candidate configuration (BANDS, 1D, 2D,
  ROWS, GATHER, the batched mode) is priced in closed form from the mechanisms it exercises (DRAM channels and doors,
  NoC links and multicast, request issue, compute cycles, the clock), and the cheapest runs. There are no per-shape
  tables and nothing is tuned per shape (~6 ms median per signature offline). Every constant in the cost model
  carries its provenance in the code (DESIGN.md §2.42); those still tagged FITTED are open items, not the target.
* **The clock contour.** The planner needs the AICLK the die sustains at each busy-core count and precision under its
  TDP. Each MeshDevice has its own clock model, chosen at its first sight (DESIGN.md §2.57):
  1. the file named by `AMM_DIE_CONTOUR`, if set;
  2. else the mesh's cache record `$AMM_CACHE_DIR/contour_<chip ids>.json` (default `~/.cache/automatmul`), written by
     `amm.calibrate(device)` and used only when its firmware version matches and its TDP is within 0.5 W of the
     mesh's cap;
  3. else the measured record for the mesh's TDP cap: the record with the largest cap at or below it. Two records
     exist: the 75 W Galaxy chip (bh-glx-110-a08u02) and the 125 W QB2 die (qb2-120-p03t08, the default). A cap
     between them takes the 75 W record, a cap above 125 W (Galaxies at 130-190 W) the 125 W one: a record measured
     under a lower cap, so (on a like die) a lower clock than the die's own at every load (margin, not a model of the
     cap: the power model does not carry a contour from one cap to another within a few %, §2.57).

  The cap is every die's hwmon `power1_max`, read once per device; the lowest over the mesh's dies is used (an SPMD
  program runs at its slowest die). Sustained times of TDP-limited calls also lock to the firmware's DVFS loop, which
  the planner does not price (DESIGN.md §0.1 items 5-6). The source, the cap and every die's cap where they differ are
  logged once per device (log_info) and returned by `amm.clock(device)`.
* **Calibration.** `amm.calibrate(device)` measures the device's contour with automatmul's own L1-resident compute
  probe (telemetry-free: the cores' wall clock against host time), writes the mesh's cache record and prices this
  device's later plans on it; later processes read the record. Opt-in: run it once per machine with the device
  otherwise idle (about 1.5 min on a QB2 die, 7 min on a Galaxy chip; `precisions=` / `cores=` measure a subset,
  merged into the record). Without a record the plans are those of step 3 above.
* **A pinned clock.** A model that runs with AICLK forced (e.g. prefill under tt_umd's `arc_msg 0x33`) runs at that
  clock whatever its load. `amm.set_clock(device, mhz)` (800-1350; `None` clears it) or `AMM_AICLK_MHZ=<mhz>` makes
  the planner price every candidate at that clock instead of the contour's (precedence: `set_clock`, then the
  environment variable, then the contour chain above). The pin is part of the plan-cache key, so a change re-plans;
  `amm.clock(device)` says which applies. It does not set the device's clock (DESIGN.md §2.47).
* **Mesh.** A mesh runs one program, SPMD, on every die. It is planned and priced on the harvest-free column model
  (DESIGN.md §2.53), the same on every die; each die runs it through translated coordinates, possibly a little off its
  own best.
  Every die must have die 0's translated worker map and DRAM bank table (checked at the mesh's first sight: a
  ValueError otherwise). Each MeshDevice has its own clock model and plans: opening another device or a submesh, or
  pinning its clock, changes no other device's plans.
* **Inspecting a decision.** `w.plan(M, th=32, io="dram" | "l1")` returns the pick and the priced candidates;
  `w.last_info` says what the last call ran (with its price terms, "Stats, price terms and plan files");
  `amm.stats(device)` gives the planning counters and the store.

## Benchmarking: burst and sustained times (the QB2 / Galaxy power limiter)

A Blackhole die runs under its firmware's power limiter: AICLK is lowered until the die's power stays under its TDP
(125 W QB2 p300c, 75-190 W Galaxy chips). That shapes every timing of a compute-heavy call (DESIGN.md §0.1 items 4-6,
§1.8):

* **Burst vs sustained.** After about 2 s idle a die starts near the 1.35 GHz cap and the limiter takes 75-110 ms to
  pull the clock down to its equilibrium. A single call, a short loop or the first window after a pause measures this
  *burst* clock; a model running continuously sees the *sustained* clock, which for a TDP-limited call is lower. The
  two can rank configurations differently.
* **Phase lock.** Sustained times of TDP-limited calls lock to the firmware's DVFS loop: a replayed call's time lands
  on k x T, T the loop step (83.0-83.5 us; the QB2's TDP loop is 1.0008 ms), instead of the kernel's own time. A
  sustained number within 0.12 % of k x T (k >= 2) measures the loop, not the kernel.
* **Data-dependent power.** Power, and so the sustained clock, depends on the values: all-zero operands never throttle,
  uniform random inputs run about 7 % faster clocks than randn, real activations differ again.
* **What the planner assumes.** Each candidate is priced at the equilibrium clock its own busy-core count and
  precision sustain under the die's TDP (the contour, "Performance model"), at randn-like power, continuous (not
  locked to the loop's steps), and not at the burst clock. A pinned clock (`amm.set_clock`) replaces the contour.

How to benchmark automatmul (or any matmul) on these parts:

1. Use data like the model's (at least randn x 0.5 activations and weight / sqrt(K)), never zeros.
2. Time **sustained**: a traced loop of the call (10 calls per trace), about 1 s of load first, then the median of
   5 windows of 0.2 s (calls under 60 us at M <= 32: 0.3 s + 3 x 0.1 s).
3. Time **burst** separately: one 0.2 s window after 2 s idle, if the model's calls come in bursts (decode after a
   pause, interactive use).
4. Flag sustained times within 0.12 % of k x T (T from the run's own times) as locked; decide a comparison with a
   locked side by its burst times.
5. Compare against tt-metal on the same die in a separate process (automatmul's argument-table store and prepared
   weights stay in L1 and can make tt's large-CB configs fail in the same process), back to back; dies differ by up
   to 11 % at 110 cores.

The release comparison contract (DESIGN.md §0.1) is this protocol.

## Numerics

* **Accumulation.** The Dst accumulates in fp32 by default; `compute_kernel_config.fp32_dest_acc_en=False` is honoured
  (a bf16 Dst and bf16 partials; a float32 output keeps the fp32 Dst). automatmul sums K in its own K blocks (and some
  plans split K and add the partial sums), so the accumulation order differs from ttnn's: results are not bit-exact
  with ttnn.linear, but their accuracy against fp32 is equal or better. One plan replays bit-identically; the plan
  depends on the die, its contour and the L1 left at the first call, and another plan rounds differently. Judge
  results by accuracy against fp32 (PCC 0.997-0.998 on quantized operands), not by bit equality with ttnn.
* **Fused activations.** For a bf16 (or bf8 / bf4) output, silu, sigmoid, gelu (erf), gelu_tanh and SwiGLU run
  automatmul's form-H SFPU code, within 1 bf16 ulp of fp32-accurate, unless the call's `compute_kernel_config` sets
  `math_approx_mode=False`: then tt-metal's fp32-accurate code runs, as `ttnn.linear` with that config (DESIGN.md
  §2.47). Without a config (where ttnn.linear defaults to `math_approx_mode=False`) and with `True`, form H runs: it
  is at least as accurate as tt-metal's approximate forms, and within 1 bf16 ulp of its accurate ones. The other
  activations, and every activation with a float32 output, run tt-metal's code ("Fused activation").
* **Ignored arguments.** `packer_l1_acc` and `dst_full_sync_en` are accepted and ignored.
* **Inputs.** fp32 activations are unpacked as tf32, as tt-metal does.

## Logging and silent behaviours

Logged (log_info, once per device): which clock source its plans use (a pinned clock and where it came from, or the
contour: `AMM_DIE_CONTOUR`, the mesh's cache record, the record for its TDP cap and why, and a cache record present
but not used), with the TDP cap (the lowest over the dies, and every die's where they differ); every `amm.set_clock`
change; and an `amm.calibrate` result installed.

Logged (a warning, once):

* a fallback to ttnn: once per (refusal, shapes);
* an argument table that could not be placed (growth refused below the caller's L1 tensors, or the store full): once
  per store, naming `reserve()`;
* a die whose physical (harvested) columns could not be inferred from the NoC hop distances (no distances, or none or
  several layouts fit): the per-die broadcast guard then infers them from the DRAM anchor (planning does not use
  them: DESIGN.md §2.53).

Not logged (still silent):

| behaviour | where to see it |
|---|---|
| `program_config` blocking fields, `packer_l1_acc`, `dst_full_sync_en` ignored | this README |
| a plan evicted from the per-weight LRU | `amm.stats()["evicted"]` |

## Stats, price terms and plan files

**Logged** (USE2, DESIGN.md §2.51), besides the list above:

* log_info once per device, at its first call: the argument-table store held per worker core and the plan-cache
  bound per weight;
* log_info once per kind and process, when a conversion route runs (one ttnn op before or after the call: a retile,
  a typecast, a sharded-to-interleaved copy, a bias added after the call, a slice for `in0_column_offset`, an
  activation run after the call); `amm.last_info(w)["io"]` lists every call's;
* log_warning when a call is planned again because the caller's L1 tensors grew into the circular-buffer room it was
  planned in (`amm.stats()["replanned"]`).

**The CB room check.** A plan's circular buffers never exceed the L1 room it was planned in (the room below the lowest
L1 buffer, less an output the call allocates). When a launch fails, automatmul asks tt-metal's allocator for the room
now: if it shrank below the plan's, the call is planned again for the room left and launched once more; otherwise the
error propagates unchanged. No error message is parsed.

**`amm.stats(device=None, w=None)`** returns:

| key | meaning |
|---|---|
| calls, planned, replanned, imported | matmul calls; call signatures planned; planned again after a CB room loss; served by an imported plan |
| plan_ns, plan_max_ns | host time spent planning (sum, largest one) |
| evicted, plan_cache_max | signatures dropped by the per-weight LRU; its bound (256 per weight) |
| store_bytes_per_core, store_l1_bytes_total | with a device: the argument-table store held on each worker core, and on the whole device (cores x dies) |
| store_used_bytes_per_core, store_max_bytes_per_core, store_chunks | used, largest held, chunks |
| store_writes, store_write_ns, store_refused_n13, store_refused_full | table writes and their host time; refused growths |
| store_converted, store_kept_store, store_kept_unwrappable, store_release_epoch | kernels moved to tables / kept on per-core args; `release()` count |
| last | with a weight: `last_info(w)` |

**`last_info(w)["terms"]`** is the price of the plan that ran, as its model reports it (us unless noted); `t_us` is
the price. By mode:

* BANDS: `clk` (GHz), `t_bank` (the busiest DRAM bank's read time), `t_link`, `act_end`, `w_end` (last weight block
  in), `comp_end`, `t_w`, `wr_delay`, `end`, `busy_cyc` (busy core-cycles, the TDP activity), `cores`, `dram_bytes`,
  `noc_bytes`;
* 2D: `f` (GHz), `rho` (in0 read duty), `fill` (block 0's critical path), `compute`, `exp_in0` / `exp_in1` (compute's
  waits on the in0 / in1 chains), `out_tail`, `busy`, `period`, `cores`, `nb`, `disp` / `replay10` (dispatch); several
  chunks report `chunk<i>.<term>`;
* 1D: `f`, `fill`, `compute`, `reload`, `blk_c`, `blk_in0_rd`, `blk_in0_mc`, `blk_in1_rd`, `exp_in0`, `exp_in1`,
  `out_w`, `out_tail`, `cyc`, `busy`, `cores`, `nb`, `disp` / `replay10`;
* ROWS: `clk`, `busy_cyc`, `dram_bytes`, `noc_bytes`, `act_max`, `act_med`, `t_w`, `t_ch`, `comp_max`, `t_out`;
* GATHER, the fused MLP and a conversion route's outer call: none (`{}`).

**Errors.** Every check of user input raises `ValueError` (C++ `std::invalid_argument`) or `TypeError` and names the
fix: shapes, dtypes, layouts, placements, devices (operands on different devices), forced plans that leave no program,
weight preparation (K not a multiple of 32, a SwiGLU pair of odd tiles, a host weight of the wrong size, a per-device
list of the wrong length), unsupported hardware, a signature first seen inside a trace capture. A `RuntimeError` is an
internal invariant or the launch check's hang-safety refusal ("Hang safety"), never a user-input check. The fused
collectives' checks: "Fused collectives".

**Plan files: skip first-call planning in a deployment.** Planning a call signature takes ~6 ms median (up to ~100 ms)
of host time on its first call. A deployment can plan once and load the plans:

```python
# once, on a machine like the deployment's (same tree, firmware, TDP / Galaxy setup, AMM_* switches)
for w, Ms, kw in model_calls:                 # every weight with the Ms and keyword arguments its calls use
    amm.warmup(w, Ms, **kw)                   # plans, places tables, builds and compiles each signature
amm.export_plans("plans.json", device)

# deployment: after opening every device, before the first call
amm.import_plans("plans.json", device)        # ValueError if the identity differs (nothing is read then)
for w, Ms, kw in model_calls:                 # still warm up before a trace capture: programs are built per process
    amm.warmup(w, Ms, **kw)                   # (now without planning: amm.stats()["imported"] counts the signatures)
```

* `warmup(w, Ms, input_dtype=, input_memory_config=, input_tile=, **matmul_kwargs)` runs one call per M on a zero
  input with the model's keyword arguments (bias, activation, dtype, memory_config, transpose_a, ...): it plans the
  signature, places its argument tables, builds and compiles its programs and any conversion op, so the same calls
  inside a trace capture only replay. Plans are shared per whole input tile; programs are per exact M: warm the Ms
  the trace runs.
* A file holds JSON: a format version, the planning identity (the tree it was built from, the firmware bundle, the
  grid, the Galaxy settings, a fingerprint of the clock contour in use, the debug hooks and the `AMM_*` switches other
  than paths), and one entry per signature keyed by the weight layout's fingerprint and the call key. One file serves
  every weight of a layout (shape, dtype, fidelity, placement), on any die of the same kind: planning is
  harvest-free (HRV2, DESIGN.md §2.53), so a layout carries the column model, not its die's harvested columns.
* `import_plans` refuses a file whose format version or any identity field differs (ValueError listing the fields),
  reading nothing. A debug hook, a newly opened device or a pinned clock afterwards drops the imported plans
  (planned again). A signature not in the file is planned as usual; an imported plan whose CB room the caller's L1
  no longer leaves is planned again (the room check above).

**Known limitation of this version: first-call planning time on Galaxy hosts.** A call signature is planned once per
process, then cached: repeat calls and trace replays do no planning (an untraced repeat call costs ~11-19 us of host
time). On QB2 hosts the first call plans in at most ~50 ms (one die) and ~56 ms (4-die fused collectives). On a Galaxy
host (EPYC 9354P, 8 x 4 mesh at 75 W, measured 2026-12-23) some first calls take longer:

| first call of | host time |
|---|---|
| row-major activations (e.g. a 27B QKVG projection at M 128 / an M 256 call) | up to ~140 ms / ~115 ms |
| fused all-gather + matmul at S 8192 on the 8 x 4 mesh | ~90-270 ms (the largest FF2 weight worst) |
| other single calls (tiled, attention) | up to ~100 ms |

Warm up before a trace capture (needed anyway: programs are built per process). Plan files (above) skip the single
calls' planning; the fused collectives' plans are not in plan files yet. Tracked in DESIGN.md §4 PLAN2-1.

**Memory footprint.**

* L1: the argument-table store, 16 KB per worker core from the first `prepare_weight` / wrap on a device, growing to
  at most 64 KB per core ("L1 used by the op outside its programs" above): `amm.stats(device)["store_bytes_per_core"]`
  and `["store_l1_bytes_total"]`. `amm.reserve(device, kb)` sizes it before the model's L1 tensors exist;
  `amm.release(device)` frees it. Programs' circular buffers use the room below the lowest L1 buffer at their first
  call (released after each program like any op's).
* `release` and traces: a captured trace replays its programs with the table addresses they had. Release
  (`ttnn.release_trace`) every trace holding an automatmul call, then `amm.release(device)`; later calls rebuild
  their programs with new tables (the release epoch is in the program-cache key); warm up and capture again.
  `release` is refused inside a capture and on a device that ran a fused collective.
* DRAM: a weight prepared from torch holds its own strip copy (the tiled weight's bytes, columns padded to whole
  tiles); a ttnn weight read in place costs nothing. A conversion route allocates its one converted copy for the
  call's duration. The fused collectives keep persistent gather / scatter buffers per mesh and shape.

## Fused collectives (all-gather + matmul, matmul + reduce-scatter)

Two collectives with the matmul fused in, on one axis of a mesh (QB2's (1, 4) ring; a Galaxy's 8 x 4 mesh on either
axis, ring or line as the fabric connects each group). GCL2 (2026-12-17, DESIGN.md §2.52): they take what tt-metal's
fused ops take, under tt-metal's own signatures, so a model swaps the call:

```python
amm = ttnn.experimental.automatmul   # (ttnn._experimental.automatmul)
# was: ttnn.experimental.all_gather_minimal_matmul_async(x, w, ...)[0]
y = amm.all_gather_minimal_matmul_async(x, w, multi_device_global_semaphore=sems, num_links=2, cluster_axis=0,
                                        memory_config=mc, dtype=ttnn.bfloat16, compute_kernel_config=ckc,
                                        persistent_output_buffer=gather_buf, fuse_swiglu=False, bias_tensor=b)[0]
# was: ttnn.experimental.minimal_matmul_strided_reduce_scatter_async(x, w, 3, sems, offset, ...)
mm, rs = amm.minimal_matmul_strided_reduce_scatter_async(x, w, 3, sems, offset, cluster_axis=0, bias=b,
                                                         compute_kernel_config=ckc, dtype=ttnn.bfloat16)
# also amm.all_gather_matmul_async (-> [ag, mm]) and amm.matmul_reduce_scatter_async (-> [mm, rs])
# automatmul's own calls (priced path choice, prepared weights too):
y = amm.all_gather_matmul(x, w, cluster_axis=0, dtype=ttnn.bfloat16, memory_config=mc, bias=b)
z = amm.matmul_reduce_scatter(x, w_rs, cluster_axis=0)
```

* **Weights** are the same ttnn tensors tt-metal's ops read, read in place: per die [K, N'] for the all-gather (K the
  gathered width; tt-metal's fuse_swiglu tile-pair layout with `fuse_swiglu=True` / `swiglu=True`), [K_r, N] for the
  reduce-scatter; bf16 / bf8_b / bf4_b / fp32, DRAM interleaved or DRAM width-sharded. No torch-side preparation. The
  torch-prepared weights (`prepare_ag_weight` / `prepare_rs_weight`) still work with `all_gather_matmul` /
  `matmul_reduce_scatter`.
* **x**: [..., S, K'] per die (leading dims fold into M), S a multiple of 32, bf16 / bf8_b / bf4_b / fp32, gathered as
  they are by automatmul's gather (bf16 2 tiles per fabric packet, bf8_b / bf4_b 4, fp32 1: a bf8 x halves the
  gathered bytes and the packets; DESIGN 2.55); any placement (DRAM interleaved is read in place, others are copied
  there first). Under a 2D fabric config (FABRIC_2D) the same gather runs on the 2D packet header (GCL9); a group whose
  dies are not fabric neighbours falls back to ttnn.all_gather.
* **Options**: `dtype` (default x's, as tt-metal), `memory_config` (DRAM / L1 interleaved native, sharded converted),
  `bias` / `bias_tensor` (per die [..., 1, N']; the reduce-scatter adds each die's to its partial, as tt-metal), a
  persistent output (written in place), the gather buffer (`persistent_output_buffer` in tt-metal's signatures,
  `gather_buffer` in `all_gather_matmul`), `fused_activation` (the all-gathers only; the reduce-scatters refuse it
  with ValueError, see Refused), `fuse_swiglu`, `chunks` / `chunk_sizes` (converted: one ttnn.slice per chunk after) and
  the addcmul ternary (`scalar`, `addcmul_input_tensor1` / `2`: y = a + s (x W + bias) b; a [.., S, N'], b that or one
  row [.., 1, N']; no activation with it, as tt-metal). The all-gather applies the addcmul in its 2D programs (the fused
  path, the split path's 2D plan, interleaved or L1-sharded output; DESIGN 2.76): with an addcmul the split path's
  planner offers 2D plans only, never a ttnn.addcmul after. The reduce-scatter's addcmul (on the RS output) runs in the
  RS's last step on a closed ring (tt-metal's ring strided RS program, where its MMRS applies it), the output placed as
  asked; off a closed ring (beyond tt-metal: its MMRS is Ring only), one ttnn.addcmul after the RS.
  `all_gather_matmul` takes the same three keywords.
* **Ignored** (automatmul places its own workers on the fabric the mesh has): semaphores, links, workers, buffers per
  channel, core offsets, configs, topology, force_transpose. **Refused** (ValueError): FSDP weight gathers,
  transpose_a / b, sub-devices and core grids, SwiGLU with a bias, a two-tensor reduce-scatter input, a fused
  activation before the reduce-scatter's reduction.
* **Paths**: the all-gather prices its fused program against the split (its own gather, then automatmul on the full
  grid) per call shape. The reduce-scatter's fused programs serve bf16 x and output, DRAM interleaved, a prepared
  weight, no bias; any other call runs automatmul's matmul then tt-metal's reduce_scatter_minimal_async (the tt-metal
  signatures always do: they return the matmul's output too). Open the mesh with FABRIC_1D or FABRIC_1D_RING; under a
  2D fabric config the all-gather is automatmul's own (fused or split) and the reduce-scatter is tt-metal's after
  automatmul's matmul.
* After a fused collective ran on a device, `amm.release(device)` is refused.

## Environment switches

Nothing needs setting. The user-relevant switches:

| switch | effect |
|---|---|
| `AMM_FALLBACK=1` | calls that do not pass `fallback` fall back to ttnn.linear / ttnn.matmul when refused ("Inputs and outputs"); a boolean: 1 / true / yes / on enable it, 0 / false / no / off or empty disable it (any case), any other value raises ValueError |
| `AMM_DIE_CONTOUR=<file>` | use this contour file for every device instead of the cache and the defaults ("Performance model"); read at a device's first sight; an unreadable file raises RuntimeError |
| `AMM_CACHE_DIR=<dir>` | where the per-mesh contour cache is looked up and `amm.calibrate` writes it (default `~/.cache/automatmul`) |
| `AMM_AICLK_MHZ=<mhz>` | price every device's plans at this pinned AICLK (800-1350) instead of the contour, for a model run with the clock forced; `amm.set_clock(device, mhz)` overrides it per device; read at a device's first sight; a bad value raises ValueError ("Performance model") |
| `AMM_PLAN_THREADS=<n>` | threads the fused collectives' 2D plan search uses (default half the cores, at most 16; 1 = the calling thread only); the plans are the same at any count, only the planning time changes (DESIGN.md 2.80); read at every plan |
| `AMM_KERNEL_DIR=<dir>` | read the kernel sources from this directory instead of the package's `kernels/` (part of every program-cache key); read at import |
| `AMM_DEBUG="NAME=value,..."` | experiment hooks (`_debug.py`); never needed for speed or correctness; read at import |
| `AMM_GLX_WLAT=0` | Galaxy only: price the BANDS first fill's door wait the pre-11-27 way (`WLAT_START` off; DESIGN.md §2.21). `0` turns it off; unset or any other value leaves it on (the default); read at a device's first sight |

The other `AMM_*` switches (`AMM_1D*`, `AMM_2D_FORCE`, `AMM_2D_OUT_LINKS`, `AMM_BATCHED`, `AMM_BL1`) are experiment switches: they force or exclude choices the planner already prices. They are described where they are read (`_debug.py`, DESIGN.md). Those read when a signature is planned
need `amm._debug.reset_caches()` after a change inside a running process.
## Weight layout: strips or tt-metal's DRAM-sharded weight

`prepare_weight(device, torch_weight)` stores each of the 32 strips as one contiguous K-major range.
`prepare_weight(device, ttnn_weight)` accepts tt-metal's standard DRAM-sharded weight (`WIDTH_SHARDED` over the 8 banks,
N in 8 equal shards: the same tensor `ttnn.linear` uses with `MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig`)
already on device and reads it in place, with no copy. The kernels are the same for both layouts; with the
DRAM-sharded weight each K row of a strip is a separate read. (A torch weight converted into the DRAM-sharded layout,
`prepare_weight(layout="dram_sharded")`, was removed 2026-11-25: it is never faster than the strips, and a model that
shares a weight with `ttnn.linear` already holds the ttnn tensor.)

Same kernels, same die, traced (QB2, 2026-11-10), DRAM-sharded relative to strips:

| regime | DRAM-sharded vs strips |
|---|---|
| prefill (2D path, M >= 256) | equal (±1 %) |
| decode, one K row of a strip >= ~4 KB (bf8/bf16, >= 4 tiles per strip) | +0 to +5 % (+0.2–0.8 µs) |
| decode, ~2.3 KB rows (bf4, 4 tiles per strip: 14336 × 4096) | +25 % |
| decode, 1 KB rows (1 tile per strip: 256–640 columns at K = 2560) | 1.4–2.4× slower |
| mid M (BANDS P = 2) | +2 to +30 % |

With the DRAM-sharded weight every K row of a strip is its own DRAM request, so the cost follows the row size
(strip width × tile bytes): requests below ~4 KB lose a large part of the channel rate. Use it (or wrap the model's
existing weight) for bf8/bf16 weights with at least ~128 columns per DRAM bank when sharing one copy with
`ttnn.linear` matters; use strips for bf4, small weights and the mid-M range.

## How it chooses an execution (interleaved activations)

A matmul moves the weight (K x N), moves the activation (M x K) and computes (M x K x N). Which of the three
dominates depends on M and on the weight's shape, so automatmul has a few modes, each built to make one of them cheap.
Each mode has a first-principles cost model of what its kernels do, with measured Blackhole rates and latencies; for
every call signature the planner prices every configuration that fits and runs the cheapest. Nothing is tuned per
shape. (Since P6-P8, DESIGN.md §2.37-2.39, the prices are closed forms; the block-by-block simulations described below
are offline A / B tools behind the debug hooks 2D_SIM / BANDS_SIM / 1D_SIM.)

| mode | data movement | strong when | weak when |
|---|---|---|---|
| **BANDS(P)**: weight streaming | Each of the 32 weight strips (8 DRAM channels x 4) is read once, by the core next to its channel, and forwarded to its P - 1 partners. The grid is cut into P row bands; band i computes M-slice i; its activation slice is read once and multicast to the band by up to 4 senders. | The weight dominates (decode; small M): every weight byte is read once at channel rate. Few kernels, so it starts fast (~0.5 us). | Only 32 x P cores (x cs). The activation multicast is one band's slice per sender, and each extra band forwards every strip once more. |
| BANDS, column split (cs = 2, 3) | 2-3 cores share a strip, each reading its column slice row by row. | Compute at small M: up to 96 cores per band (gdn_out M=64 13.4 us vs 16.4 with two bands). | Smaller DRAM requests. |
| BANDS, K split (ks = 2) | Two bands take half of K each; band 1 sends its fp32 partials to band 0. | Long K at decode: each band streams half the activation. | ~1 us of partial reduction. |
| **2D** | A gx x gy grid; core (x, y) computes pcm x pcn tiles. One sender per grid row multicasts the activation along the row, one per column multicasts the weight down the column. | Large M and N (prefill): every core works and both operands are read once. | The activation of a whole grid row comes from one core in column 0; ten such readers in one column top out at ~230 GB/s of DRAM reads, so narrow N at large M is bound by it. Nine kernel ranges: ~1.5 us to start. |
| 2D, read-ahead (1-2 M tiles per core) | The weight sender reads block k + 1 while it multicasts block k; K-blocks of 4-8 tiles. | Mid M where distributing the weight dominates. | Small blocks cost handshakes where compute dominates. |
| 2D, M / N chunks | Consecutive programs when one config does not fit L1 (M), or when a wide N would leave K-blocks thinner than ~4 tiles (N). | Fitting L1. | Each N chunk re-reads the whole activation. |
| **ROWS** (narrow N, M >= 110 row tiles) | Every core computes whole output rows (1-2 row tiles over all 110 cores) and reads its own activation rows; the weight is resident in every core, multicast once per grid rectangle. | The activation dominates: its reads are spread over the whole grid (~365 GB/s, vs ~230 from 2D's one reader column). qsa_kv M=4096 98 us vs 108 for 2D. | The weight must fit L1 next to the activation; cores with two rows set the tail. |

**Cost models** (C++ `device/model/`: `cost2d.cpp`, `cost_bands*.cpp`, `cost_rows.cpp`, `cost1d*.cpp`, `clock.cpp`,
`noc.cpp`; derivation, constants and validation in qwen38-mm-bw/fp_model
REPORT_2D.md / REPORT_BANDS.md, constants in MEAS_dm.md / MEAS_cp.md). Every constant carries its source and a
provenance tag next to it (Measured / Derived / FITTED; DESIGN.md §2.42); the ones still tagged FITTED are open items.

* 2D: program_2d simulated K block by K block: per grid row the activation sender (page reads, linked multicast from
  the far corner, flag; tt-metal's sender or automatmul's read-ahead one, with the CB slots program_2d allocates), per
  grid column the weight sender (strip-row requests, busiest DRAM bank, row-0 aggregate, stock or read-ahead), every
  core's compute (cycles per pair + per-block cost + reload of the partials) and output writer (one subblock in flight,
  write round trip vs the die's write rate); program period = dispatch floor or span + per-op overhead.
* BANDS: program5 rebuilt from the op's own layout code and simulated engine by engine on every member core: weight
  readers sharing their DRAM channel (and the busiest physical NoC link), forwarding to partners, activation senders
  (page issue, one linked multicast run per rectangle with path reservation by the physical span or the wrong-corner
  27 hops), compute with spill packs, output writes, the launch gap.
* ROWS: per-core activation reads against the NoC links on their routes and the DRAM channels, the weight multicast per
  grid rectangle, compute, output.
* AICLK: the die's TDP contour of busy core-cycles per second per precision (where it comes from: "Performance
  model" above; default die qb2-120-p03t08), with DRAM and NoC bytes counted as activity; solved as a fixed point per
  candidate.

Measured / model on the 2026-11-13 sweep (off the throttle step, the plan that ran): BANDS 236 points median 0.996,
median |err| 2.6 %; 2D 182 points median 1.009, median |err| 4.5 %.

The search is exact but bounded: each candidate has a valid lower bound (compute, operand streams and writer at the
highest clock the TDP allows for its activity); candidates are priced in order of the bound and the search stops when
the bound passes the best time found. A plan is computed once per call signature (whole input tiles Mt, tile height,
I/O placement, activation, dtypes, bias), with the L1 room of that first call, and cached (a CB clash later re-plans). Planning time (offline, one core, the 332 release cases,
DESIGN.md §2.40): median 5.65 ms, p90 14.8 ms, max 78.7 ms. (The Python planner of 2026-11 took median ~50 ms, worst
~175 ms on the 454 sweep points.)

**Which candidates are listed**, and why:

| rule | why |
|---|---|
| M <= 32: BANDS only | Decode reads every weight byte once at channel rate in BANDS P = 1; no other mode reaches that. |
| BANDS P = 1-10 (each band at least one row tile), column split 1-3 (a split that splits no strip is skipped: same cores, smaller requests), K split at P = 1: every ks dividing Kt up to the grid rows (QKV, 2026-11-26; qsa_kv k8 5.04 us vs k2 6.41) | The plan space program5 builds; the model prices each. The K-split exchange itself is measured (MEAS_dm s9C: 205 + 33 cycles per 2 KB idle); only C_COPY_ACC is NM in the model. |
| 8/16-row tiles only for M <= 16 and P = 1 | They cut activation bytes at decode; 32-row tiles are what upstream ops produce above that. |
| ROWS only when every core gets a row and the weight plus the activation fit L1 | Its weight is resident in every core. |
| BANDS only up to M = 256 (unless forced) | Kept: the BANDS model has no measurement above M = 256 and already runs 5-15 % fast at M = 64-256 (REPORT_BANDS s11); above, it would pick unvalidated BANDS plans for narrow N (2560 x 256 at M = 512-2048, P = 8-10). |
| 2D whenever its cores hold one output tile each (narrow N at M = 64) | Kept: the BANDS model cannot decide this case. It prices qsa_kv / shared_fused M=64 BANDS P2 at 9.2 / 7.8 us (DRAM / L1 I/O) where 9.3-9.9 / 12.2-13.6 were measured (L1-input swapped P2 at M = 64: +56-73 %, unexplained), against 2D's measured 8.8-9.1 / 8.3-8.9. |
| 2D: every grid split, subblock (one row of the widest width <= 4 dividing the last column, below HiFi4 also the widest dividing pcn with the last column padded), every K block up to the cap that fits L1, both activation senders, both weight senders where program_2d builds the read-ahead one (pcm <= 2), M chunks (fewest that fit) x N chunks 1-4 | The configuration space program_2d builds; the model prices each (K blocks that are not multiples of the 8 banks are priced by the bank balance of their pages, two-block configs by the reload, padding by the padded compute, each N chunk's activation re-read as a program of its own). |

**Data-movement choices inside a BANDS program**: priced per candidate (`variants()`), the cheapest is built
(`w.last_info`: `swap`, `compact`, `corner`, ...):

| choice | options | how it is decided |
|---|---|---|
| which kernel gets NoC0 | the weight (activation on NoC1) or the activation | priced: weight reads on NoC1 at the endpoint-row / path-bound channel rates, the activation multicast from its start corner or the wrong one |
| activation senders per band | **one crossing rectangle**: one sender group multicasting a single rectangle across the middle DRAM column; or **a sender per side rectangle**, both multicasting at once | priced: MEAS_dm s7 measured 666-740 cycles per 16 KB chunk for the crossing rectangle, 540-608 for two senders at once, 1101-1275 for the two side rectangles in turn from one sender (the old default; `AMM_ONERECT` was removed: the choice is priced). On p03t06 (auto plans) the crossing rectangle was never slower than the side rectangles in turn and all PCC unchanged: router M=1 10.66 -> 10.43 us, k512 M=64 / 128 9.01 -> 8.72 / 13.30 -> 12.51, gdn_out M=64 13.41 -> 12.97, gdn_inproj bf8 M=128 37.97 -> 31.81, lm_head M=128 66.44 -> 65.20, sq4k M=128 53.66 -> 52.14, ff1_8b M=128 164.43 -> 158.24 (equal at decode for large weights). Model ties go to the crossing rectangle. |
| decode layout | strip cores next to their banks, or one compact block (4 NoC columns west of the middle DRAM column) | priced: one small rectangle with no idle cores against the weight responses funnelled down the block's columns (busiest-link bound) |
| both streams on NoC0 (dynamic NoC mode) | never | the activation multicasts and the weight's DRAM responses then share NoC0's links: 30-60 % slower everywhere measured (k16k M=64 63.5 -> 84.5 us, M=96 75.5 -> 114.5, decode M=1 +25-45 %). (It also needs unlinked multicasts: a linked one stalls the other RISC's reads on the same NoC.) |
| L1-interleaved activation at decode | BANDS like a DRAM activation (the pull-relay rule was removed 2026-11-18: it never measured faster than the noswap BANDS variants, MEAS_dm s10.12-10.18; 5120x1024 HiFi4 M=8 15.65 vs 14.27 us on one die, 42 vs 15 us on the 27B 1x4 mesh) | priced |


**Choices inside a 2D program**: all priced (`cost2d::choose`), including tt-metal's vs automatmul's activation sender
and the read-ahead weight sender. Where the model prices two configs within 0.05 % (a tie), the activation sender that
measured faster wins (automatmul's below HiFi4 with <= 8 M tiles per core, tt-metal's at HiFi4), then fewer cores.

Known model misses (measured, REPORT_2D v2 "Open"): k16k M=512 (11 x 8 padded 1x3 99.7 us beats 8 x 8 113.8, which the
model ranks first), qsa_kv M=1024 DRAM (8-tile K block 30.7 us beats 4 tiles 35.0), L1-I/O activation-bound 2D (qsa_kv /
shared_fused M >= 512 run 14-25 % faster than modelled).

Inspect a decision with `w.plan(M, th=32, io="dram" | "l1")` (the chosen plan and the candidates that were priced) and,
after a call, `w.last_info`. Force a path with `amm.matmul(a, w, plan="2D" | "BANDS" | "ROWS" | P)`. There is no
offline (device-free) planner entry point in the package since the Python planner was removed (DESIGN.md §4 NPY-1).

Tiny tiles: with M <= 16 the planner prefers 8- or 16-row tiles (`amm.input_tile_height(w, M)`). 32-row tiles always
work; at decode they cost only the extra activation bytes.

Plans are cached per call signature on whole input tiles (an LRU of 256 per weight), program descriptors per (exact
shape, plan, variant, buffer types); later calls only patch tensor addresses, so the op can be traced like any other
once each signature is warmed up.

## Sharded L1 activations and outputs (decode in a model)

Decode layers keep the activation in L1, width-sharded along K over C cores (what tt-metal's
`MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig` takes), and want the output width-sharded in L1. Pass those
tensors as they are.

```python
x = ...                      # [1, 1, M, K] bf16 TILE, WIDTH_SHARDED in L1 (any grid, ROW_MAJOR; 8/16/32-row tiles)
y = amm.matmul(x, w, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)   # tt-metal's default sharded output
y = amm.matmul(x, w, memory_config=my_width_sharded_mc)                   # or exactly the spec the next op wants
y = amm.matmul(x, w, memory_config=ttnn.L1_MEMORY_CONFIG)                 # or interleaved (L1 / DRAM)
```

| | Supported |
|---|---|
| activation | L1 `WIDTH_SHARDED` (any core grid, uneven last shard allowed), `HEIGHT_SHARDED`, `BLOCK_SHARDED` (row-major) |
| output | L1 `WIDTH` / `HEIGHT` / `BLOCK_SHARDED` with an explicit shard spec, `L1_WIDTH_SHARDED_MEMORY_CONFIG`, or interleaved |
| default sharded output | tt-metal's: first `ceil(Nt / wN)` cores of the grid row-major, `wN = ceil(Nt / C)`, shard `[Mt th, wN 32]` |

`ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG` (no shard spec) gives the layout tt-metal's DRAM-sharded matmul produces for a
model that sets `per_core_N = ceil(Nt / C)`, so the next op sees the same tensor. An interleaved input with a sharded
output works too.

Two ways to run, chosen per call by the same cost models:

| mode | how | strong when | weak when |
|---|---|---|---|
| **GATHER** (BANDS on the shards) | BANDS' activation senders read contiguous runs straight out of the input shards (one read per tile row and shard), up to four senders. At decode the K split is also considered for strips of at most 2 tiles. | No conversion: decode and small M (every decode point and 17 of 20 mid-M Qwen points faster than tuned tt-metal). | BANDS' limits: narrow N at M >= 128 has only 8-20 strips. |
| **2D on the shards** (NAT, 2026-12-04) | The 2D program reads the sharded input through the tt in0 sender's TensorAccessor (each page from its shard core) and its writers write the output's shards (or an interleaved output) through theirs. | Prefill and mid M: no conversion at any M. | Senders whose rows share one shard share its core's NoC port (priced: `in0_shard_cap`), e.g. a width-sharded input read by many grid rows. |
| convert + interleaved planner (fallback) | The input is converted to interleaved L1, the interleaved planner's choice runs, the output is converted back. | Only where no 2D configuration fits. | Two conversions. |

The planner prices GATHER (BANDS) against the native 2D plan and takes the cheaper; the conversion route runs only
where no 2D plan fits. Above M = 256 (`BANDS_MAX_M`) GATHER is not priced unless forced (`plan="gather"`, `"BANDS"` or a
band count), as in the interleaved planner: the 2D program runs on the shards. The kernels write sharded outputs in L1 only; a DRAM-sharded `memory_config` or `output_tensor` is written DRAM
interleaved and converted (IO, 2026-12-01; refused on both routes from 2026-11-27 to then).

**L1 room.** With L1 inputs or outputs, the planners budget their circular buffers to the L1 the caller's tensors
leave: L1 buffers are allocated top-down at one address in every bank, so the room is the gap from the allocator base
to the lowest allocated L1 buffer (`ttnn.get_memory_view`), less the output about to be allocated. tt-metal refuses
to launch a program whose buffers reach past it (lm_head M=256 sharded on 40 cores; k16k M=256 with 1 MB shards on 8
cores, where an L1 copy for the conversion does not fit either, so that copy goes to DRAM).

Each core writes its output tiles straight into the output's shards (one write per shard row segment).
`w.last_info["mode"]` is `L1S_GATHER`; `plan="gather:ks=2,S=4"` forces the K split and sender count for experiments.

Same die, same protocol, identical input and output memory configs, against tt-metal's DRAM-sharded matmul tuned over
workers per bank (1-3), input core count and in0_block_w (QB2, 2026-11-12): decode (23 shapes x M = 1, 8, 32) faster
on 69 / 69, median 0.88x, worst 0.99x (k16k), best 0.74x; with 8-row input tiles at M <= 16 median 0.87x; mid M (Qwen
shapes, M = 64, 128) faster on 17 / 20, median 0.70x, losing up to 5 % on narrow N (mtp_fc). Large weights run at
86-95 % of the busiest DRAM channel's rate.

Kernels: `l1s_astream.cpp` (activation senders and output writer), with the stock `wstream.cpp` and `compute.cpp`.
Program builder: C++ `device/l1s/` with the BANDS factory (`device/bands/bands_program.cpp`). Tests: `tests/ttnn/unit_tests/operations/matmul/test_automatmul_l1s.py`.

## Fused activation

```python
y = amm.matmul(x, w, activation="silu")                         # strings as ttnn.linear(activation=...)
y = amm.matmul(x, w, activation=ttnn.UnaryOpType.RELU)
y = amm.matmul(x, w, activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 1.0))   # fast gelu
```

Accepted: `None`, `"relu"`, `"silu"`, `"gelu"` (accurate, erf; what `ttnn.linear(activation="gelu")` means),
`"gelu_approx"`, `"gelu_tanh"`, `"tanh"`, `"sigmoid"`, `"sigmoid_approx"`, `"relu6"`, `"hardsigmoid"`, `"hardtanh"`,
`"selu"`, `"softplus"`, or the `ttnn.UnaryOpType` / `ttnn.UnaryWithParam` of those (parameters as tt-metal's
`get_activation_params`). NAT12 (DESIGN.md 2.81): ttnn.linear's other activation strings (`exp`, `sqrt`, `mish`, ...)
and a UnaryOpType / UnaryWithParam of any other op are fused as well: tt-metal's own SFPU op (its `get_defines`) on the
math thread over the final Dst tiles, after the bias, priced per op; no op runs after the call. An unknown string raises
`ValueError`. Every fused path supports it: BANDS (all P / column split / K split, tiny tiles), 2D, ROWS, and the L1-sharded
GATHER and conversion paths, with DRAM or L1 I/O.

**How.** As tt-metal's matmuls: relu is the packer's ReLU (`pack_relu_config`), enabled only for the final bf16 packs
(never for fp32 partials), so it is free. The others are `bmm_fused_activation.hpp`'s SFPU ops, run by the pack thread over
the final Dst tiles right before they are packed (`apply_activation_from_pack`), with the kernel parameters passed as
defines (`AMM_SFPU_ACT`, `AMM_ACT_P0..2`). Where it runs:

| path | when the activation runs |
|---|---|
| BANDS, Dst accumulation (`m_r x w <= 8`) | after all of K, on the one Dst block, before its pack |
| BANDS spill (fp32 partials in L1) | in the copy-out: partials copied to Dst, activated, packed to bf16 |
| BANDS K split | band 0 only, in the copy-out, after the other band's partials were added (band 1 sends raw partials) |
| 2D | the last K block, per output subblock, after the partials reload and the last block's matmul |
| ROWS, L1S | as BANDS (same compute kernel) |

**Implementations (2026-11-18, `kernels/amm_act.h`, C++ `hw::act_variant`).** The epilogue form rides in P2 of the
activation key (tt-metal's third kernel parameter, unused by every fused op), so plans, programs and prices are keyed
on it. For silu, sigmoid, gelu (erf), gelu_tanh and SwiGLU, a bf16 (or bf8 / bf4) output runs form 4 (since
2026-11-24: form H's instructions on an SFPLOADMACRO co-issue modulo schedule, at the issue-slot floor; see below and
DESIGN.md §2.15) with the rows form at decode (the SFPU on the valid rows only), unless `math_approx_mode=False` (then
tt-metal's fp32-accurate code, DESIGN.md §2.47); an
fp32 output, and the other activations, run tt-metal's code. (Form H in order, form 3, and tt-metal's code on a bf16 output stay
reachable as the tests' references; the earlier exp_21f forms 1 / 2 were removed 2026-11-25, DESIGN.md §3.)

**FAST=4 (A3, measured on QB2, aa12bcf and 27250736).** SFPU cycles per 32-lane row, in-order form H -> co-issue
schedule: silu 20.86 -> 13, sigmoid 19.82 -> 12, gelu_tanh 24.17 -> 16, erf gelu 30.19 -> 21, SwiGLU 15 per pair row
(7.5 per tile; was 11.43). Each is at its floor: the issue slots bind (the MAD unit needs 10-16 cycles per row); with 4
macro templates and one simple op per macro at most N - 3 instructions can ride macros, and a CP-SAT search over units,
latencies, the delay window, LRegs and the 32-entry replay buffer proves the next-lower period infeasible
(`qwen38-mm-bw/fp_model/act/a3/floors.txt`). Results are form H's bit for bit, except SwiGLU ((s u) g order: 1 bf16 ulp on
<= 3e-5 of outputs). End to end, over the call without activation: 2560x4096 silu M=512 +1.4 us, erf gelu M=512 +4.4 us,
27B SwiGLU M=128 +0.9 us. Decode rows-form (4-12 rows) keeps form H: the pipeline fill would cost more than it saves.
`kernels/amm_act.h` carries its own SFPU code (no ckernel_sfpu_* calls), so it builds on both tt-metal trees.

* **Form H** (bf16 output only; `dtype=ttnn.float32` keeps tt-metal's fp32-accurate code). tt-metal's fp32 silu spends
  ~53 SFPU cycles per 32-lane row (fp32 exp + a twice-refined reciprocal); a bf16 result needs ~12 bits. sigmoid(x) =
  1 / (1 + 2^t), t = -x / ln2, per row:
  v = t + 127 clamped to [0, 254] by two SFPSWAPs (against the zero register and a programmable constant, so no
  constant copy); n = round(v) (SFPSTOCHRND to uint8), nf = float(n), S = n << 23 = 2^(n - 127) (n = 0 gives +0);
  f = v - nf in [-0.5, 0.5]; d = P(f) S + 1 with P a cubic for 2^f (2^-13.25, c3 bf16-exact); the hardware
  reciprocal and one Newton step (y + y (1 - d y)). d is in [1, 1.42 2^127] for every finite input because v is
  clamped before f is formed (no inf / NaN anywhere). 9 MAD-unit ops, 2 swaps, round, cast, shift, recip, 2 loads (x
  is reloaded for the product), 1 store: 18 SFPU instructions against 24 for the exp_21f form (which also rebuilt 2^t
  from the bits with exexp / exman / shft / exexp / exman / cast and loaded two constants per row). Every op is a
  dependent chain, so rows are software pipelined: row r's tail (polynomial .. store) is issued interleaved with row
  r + 1's head (load .. f), which hides the MAD latency within 5 working LRegs, and the Dst row advance (TTINCRWC, not
  an SFPU instruction) sits in the cycle after a SFPSWAP, which no SFPU instruction may use. silu, sigmoid, SwiGLU
  (the Dst base set on the gate tile so the up / out offsets are static and the row sequence replays) and gelu_tanh as
  x sigmoid(2 sqrt(2/pi)(x + 0.044715 x^3)).
* **erf gelu (form H).** gelu(x) = x Phi(x) = x sigmoid(g(x)), g = logit Phi, odd: t = -g / ln2 = x Q(x^2) with Q of
  degree 4 in x^2 (q4 bf16-exact), a weighted minimax fit: 2^-11.6 relative error in Phi wherever |gelu| > 1e-3
  (|x| <= 3.6), 2.6e-7 absolute error in gelu beyond. No clamp on x^2 is needed: q4 < 0 makes t grow without bound
  with the right sign, and the form-H clamp takes it from there (any finite x). Pipelined as above; LReg 11 (SFPI's
  -1.0, never read by this code) holds one constant during the tile call and is restored after it. Replaces tt-llk's
  piecewise bf16 form (75 cycles per row, less accurate).
* **Accuracy on device** (bf16 weights at HiFi4 against fp64 torch, every path, inputs N(0, 1) and N(0, 4),
  `qwen38-mm-bw/fp_model/act/a2/a2_bench.py acc`): correctly rounded share within 0.16 points of tt-metal's fp32 code
  for silu / sigmoid, 0.4 for SwiGLU, 0.74 for erf gelu (tt-llk's piecewise form: 1.4), gelu_tanh as the earlier form;
  rms error equal (within 4 %); max ulp equal. Emulated in fp32 (a2/emu_h.py, emu_gelu.py): 99.4 % of the activation's
  own bf16 outputs correctly rounded (erf gelu 98.2-98.7 %), max 1 ulp. Saturation and tiny inputs (-1e4 .. 1e4
  through an identity weight; emulated to +-3e38): all finite and within 1 bf16 ulp or 1e-5 absolute.
* **Rows form.** One SFPU row is 4 tile rows x 8 columns, and a face holds 8 of them (rows 0-3 cols 0-7, rows 0-3 cols
  8-15, rows 4-7 ...). When every output tile keeps its valid rows in its top R <= 16 (M <= 16 with 32-row tiles, or
  16-row tiles), the SFPU runs faces 0-1 and the first 2 ceil(R / 4) rows of each: for M <= 4, 4 of the tile's 32 rows
  (faces 0-1 only: 16). The other rows hold the plain matmul result, which is padding. Bit-identical to the faces 0-1
  form on every valid row (tested for silu, gelu, SwiGLU, tanh at M = 1-16, 32- and 16-row tiles, every form). 8-row
  tiles keep faces 0-1.
* Packing tile by tile so the packer overlaps the SFPU was tried and removed: a tile's pack costs 25 cycles (1-2 % of
  the SFPU work), no timing changed, and one 1D case was not bit-identical.

**Floor and gaps.** The SFPU is one unit per Tensix core: 32 lanes, one issued instruction per cycle from whichever
TRISC issues it; spreading the work over the TRISCs adds nothing. Measured cycles per row = the compiled instructions
per row + 1 per SFPSWAP (its next cycle takes no SFPU instruction) + unfilled MAD-latency stalls + ~0.8 (replay /
loop): silu 19 + 2 -> 20.9, gelu_tanh 22 + 2 -> 24.2, SwiGLU 21 + 2 per pair row -> 11.4 per computed tile, sigmoid
17 + 2 -> 19.8, erf gelu 28 + 2 -> 30.2 (38.7 one row at a time: 11 unfilled MAD-latency stalls). So with in-order
issue every form is at its instruction count (the floor of plain issue). The remaining reducible gap is co-issue: SFPLOADMACRO can run one simple, one MAD, one round and one store op
per cycle next to the issued instruction, but only from 4 instruction templates whose operand registers are fixed
except the macro's own. For form H's row (9 MADs, 2 swaps that each also block the MAD unit for a cycle, round, cast,
shift, recip) the MAD unit bounds it at 11 cycles, but the dependent cast / shift / round / recip and 7 of the MADs
must still be issued; a modulo-schedule search over the unit, swap and latency rules (`a2/lm/search.py`) finds no
schedule below 15 cycles per row; 15 needs 6 working LRegs (one more than the constants leave) and 16 fits (13
issued instructions + 3 slots where only a swap or a scheduled MAD can run). With the pipeline fill of a 32-row tile
that is ~17 against 20.9 cycles per row, -18 % of the SFPU time (~1.6 us at the 2560 x 4096 silu M = 512 point, 2 %):
the named, reducible gap, not done here (hand-allocated registers, no SFPI). The other overlap is the
pack thread's SFPU against the math thread's next subblock. It already holds in 2D / 1D (last K block, subblock by
subblock). In the full-sync BANDS Dst path nothing remains to overlap: all of K ends at once. That path's remedy is
fewer tiles per core, i.e. the column split, which the planner prices.

**Cost** (C++ `hw::act_ab`, a + b r cycles per output tile, r = SFPU rows covered; `kernels/act_probe.cpp`, QB2
p02t05 / p01t01, 2026-11-18; a2_bench.py probe; fit residual <= 9 cycles):

| op | tt-metal fp32 (b / row; 32 / 16 / 4 rows) | exp_21f form 1, removed (b; 32 rows) | form H (b; 32 / 16 / 4 rows) |
|---|---|---|---|
| silu | 53.1; 1714 / 863 / 227 | 31.4; 1027 | 20.9; 703 / 359 / 119 |
| sigmoid | 52.1; 1682 / 847 / 223 | 29.4; 963 | 19.8; 667 / 341 / 113 |
| gelu (erf) | 87.9; 2831 / 1431 / 371 | 75.1; 2418 (tt-llk piecewise) | 30.2; 1010 / 514 / 166 |
| gelu_tanh | 60.1; 1938 / 975 / 255 | 35.4; 1155 | 24.2; 811 / 412 / 135 |
| SwiGLU, per computed tile | 28.1; 905 / 455 / 119 | 16.7; 546 | 11.4; 384 / 195 / 63 |
| tanh | 46.3; 1514 / 759 / 219 | (no bf16 form) | |

relu stays free (packer). The *_approx LUT variants (~210 cycles per tile) are unchanged.

**End to end** (us over the same call without an activation; traced, DRAM I/O, QB2 qb2-120-p01t01 die 0, 2026-11-18;
`a2_bench.py time`, jobs 220352 / 220411 / 220456). FAST=1 = the previous default; H = form H (default). unfused =
automatmul without an activation + ttnn.silu / ttnn.gelu (SwiGLU: two automatmul calls + ttnn.silu + ttnn.mul):

| point | M=1 FAST=1 / H / unfused | M=32 | M=128 | M=512 |
|---|---|---|---|---|
| 27B MLP SwiGLU 5120 x 2x4352 bf4 LoFi | -0.6 / -0.6 / +7.1 | +0.4 / 0.0 / +7.2 | +3.4 / +2.0 / +23.5 | +2.1 / -1.2 / +63.9 |
| 27B MLP gate silu 5120 x 4352 bf4 LoFi | +0.4 / +0.3 / +3.8 | +8.5 / +2.5 / +3.9 | +6.1 / +4.1 / +6.3 | |
| 2560 x 4096 bf8 HiFi2 silu | +1.3 / +1.3 / +3.8 | +2.4 / +2.0 / +3.8 | | +8.8 / +4.5 / +16.5 |
| 2560 x 4096 bf8 HiFi2 gelu (erf) | +1.5 / +1.4 / +5.5 | +4.0 / +2.0 / +5.5 | | +28.3 / +9.4 / +31.9 |
| 2560 x 4096 bf8 HiFi2 gelu_tanh | | +2.6 / +2.2 | | +8.6 / +5.5 |

erf gelu at M = 2048: +95.0 (FAST=1) / +32.4 (H) / +116.8 (unfused). (SwiGLU's "without an activation" is the raw pair product, twice as wide, so the fused call can be faster.) The 27B
gate silu at M = 32 was the model's outlier with FAST=1 (planner picks column split 3, device +8.5 us against a modelled
+2.4: W3's column-split price); with form H's cheaper SFPU the planner keeps column split 1 and pays +2.5.

**K-split / spill partials** (the Python `_hw.p32_partials`, removed; the C++ factories size them). compute.cpp copied the fp32 partials into Dst
through SrcA (TF32). That cost accuracy on the K-split sum: 83.4 -> 85.6 % correctly rounded, up to 25-77 ulp on
near-zero outputs. It also limited an fp32 output to 6.5e-4 / 4.9e-4 relative error, against 3.1e-4 on the Dst path.
Now cb_recv (the K-split partials) always unpacks straight to Dst (UnpackToDestFp32, as the 2D / 1D kernels do):
39.20 -> 39.24 us. cb_part (the spill copy-out) does so for an fp32 output only, because for a bf16 output it is
bit-identical and costs +1.2 %.

Kernels: `amm_act.h` (with `compute.cpp`, `mm2d_compute.cpp`; `act_probe.cpp` measures). Tests: `test_automatmul_act.py`,
`test_automatmul_act_fast.py`. Bench and analysis: `qwen38-mm-bw/fp_model/act/` (form H: `act/a2/`).

## SwiGLU epilogue and fp32 output (2026-11-18)

```python
w_gu = amm.prepare_weight(device, (w_gate, w_up), dtype=ttnn.bfloat4_b, math_fidelity="LoFi", swiglu=True)  # [K, n] each
y = amm.matmul(x, w_gu, activation="swiglu")             # [..., M, n] = silu(x @ W_gate) * (x @ W_up)
y = amm.matmul(x, w, dtype=ttnn.float32)                 # any weight, any activation: fp32 output
```

**SwiGLU.** `prepare_weight(..., swiglu=True)` takes the pair `(W_gate, W_up)` (torch `[K, n]` each; on a mesh
`mesh_shard_dim=1` splits both column-parallel, or pass per-device pairs) and builds one weight of 2 n32 columns (n32: n
padded to whole tiles) in gate / up tile pairs `[g0 u0 g1 u1 ...]` (tt-metal's `prepare_for_fused_swiglu` order), in the
strip layout. Every strip, column-split slice and 2D / 1D core block holds whole
pairs (strips of even widths; the 2D / 1D candidates keep pcn, the subblock width and the N chunks even). The compute
kernels fold each pair on the pack thread, `silu(gate) * up` into the gate tile (one binary SFPU pass, fp32 Dst: the
accurate sigmoid of `silu_tile`; moe_compute's / minimal_matmul's pack-thread SwiGLU pattern, `kernels/amm_act.h`
`AMM_SWIGLU`), and pack only those, so the output CB, the writes and the output tensor are half as wide. Where it runs is
the fused activation's (BANDS Dst: after all of K; spill and K split: in the copy-out, after the partials; 2D / 1D: per
subblock of the last K block; ROWS, L1S as BANDS; faces 0-1 only at decode). The writers get halved output geometry: the
BANDS / ROWS / L1S writers through `AMM_OUT_PAIR` (output column c0 / 2, width w / 2), tt-metal's 2D / 1D writers through
their arguments only. Without `activation="swiglu"` a paired weight gives the raw `[M, 2 n32]` pair product. Plain ttnn
weights cannot be paired (their columns are not in pair order): prepare from torch.

**fp32 output.** `dtype=ttnn.float32`: the output CB and tensor are fp32 and the fp32 Dst / partials are packed as they
are (after the activation or SwiGLU); everything else is unchanged. The bf16 output is this tensor rounded by the packer.

**Pricing** (the activation's hook pattern): `hw::act_tail_cycles` with `act_ab["SWIGLU"]` per computed tile (estimate
882 / faces 0-1 445 cycles, one silu + one multiply per pair over two tiles, until `test_automatmul_epi.py::
test_swiglu_sfpu_cycles` measures it); `hw::out_scale(act, dtype)` (output bytes per computed tile vs bf16: 0.5 SwiGLU,
2 fp32) scales every model's output writes, output DRAM / NoC bytes and output CBs (`cost_bands` BANDS / ROWS, `cost2d`
and `cost1d` through the candidates' `oscale` / `ocb`); the planner passes the pair constraint to the 2D / 1D
candidates. Plans and programs are cached per (activation, output dtype).

Model prices (offline, `qwen38-mm-bw/fp_model/gaps`), us per call, fused vs the two matmuls (gate with fused silu + up,
the `ttnn.mul` not counted): 27B MLP 5120 x 2 x 4352 bf4 LoFi M = 1 / 32: 55.8 / 57.1 vs 60.6 / 61.7; M = 128 / 160 (1D):
76.7 / 82.2 vs 98.0 / 114.0; M = 512 (2D): 176.9 vs 199.1. Flash-Next shared 2560 x 2 x 160 bf8 M = 32: 10.6 vs 16.5;
M = 2048: 58.7 vs 108.5. fp32 output: +0-4 % (Flash-Next GR down 2560 x 384 bf16 HiFi4), up to +17 % where the output
dominates (27B GDN o_proj 1536 x 5120 M = 128: 29.1 vs 24.9). Not measured on hardware yet.

Tests: `test_automatmul_epi.py` (every mode for SwiGLU, fp32 output and both, sharded and DRAM-sharded layouts, cache
alternation, pricing, the SFPU cycle probe); timing against the unfused sequences: `qwen38-mm-bw/fp_model/gaps/epi_timing.py`.

## Plain ttnn weights (no `prepare_weight`)

```python
w = ttnn.from_torch(W.reshape(1, 1, K, N), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)  # interleaved
y = amm.matmul(x, w)                                     # read in place; fidelity HiFi2 (ttnn.linear's default here)
y = amm.matmul(x, w, math_fidelity="LoFi", activation="silu")
y = amm.matmul(x, w_dram_sharded)                        # tt-metal's DRAM-sharded weight, read in place
```

`matmul` accepts a device weight `[1, 1, K, N]` or `[K, N]` (or batched `[..., B, K, N]`) in TILE layout with 32x32
tiles (stored transposed too), bf16 / bf8 / bf4 / fp32 (the native kinds: "Inputs and outputs"): dtype from the tensor,
fidelity from `math_fidelity=` (default HiFi2, `ttnn.linear`'s for a bf16 activation without a program config). It is
wrapped once (no copy) and the wrapper, with its plan and program caches, is cached per tensor spec (device, shapes,
dtype, layout, tile, memory config, fidelity, transpose_b; not the buffer address: NWT R3, DESIGN.md §2.43), LRU of 1024.
The cache keeps no reference to the tensor between calls; every call reads the tensor it is given, at its own address,
so same-spec weights and a runtime operand re-allocated every call share one entry and one plan per signature.
`prepare_weight(device, ttnn_weight)` does the same wrap explicitly.

**DRAM-sharded** (`WIDTH_SHARDED` in DRAM over the 8 banks, the `ttnn.linear` DRAM-sharded weight): see "Weight
layout" above.

**DRAM-interleaved.** Tile (k, n) is page p = k Nt + n, in bank p % 8 at bank offset (p // 8) x page bytes (tt-metal
`Buffer::page_address`; the kernels' TensorAccessor). When Nt % 8 == 0, every tile of column n sits in bank n % 8 and bank
b's columns n = b + 8 j occupy bank pages k Nt / 8 + j: bank b holds a row-major [Kt, Wb] array, Wb = Nt / 8. That is
tt-metal's DRAM-sharded layout up to the column permutation "sharded column b Wb + j = tensor column b + 8 j". The
wrapper uses the DRAM-sharded strips unchanged, so every program computes the columns in that bank-major order, and the
output writers put computed column c at output column (c % Wb) x 8 + c // Wb (`AMM_OUT_PERM_WB`): `astream_out.cpp`
(BANDS, ROWS), `l1s_astream.cpp` (interleaved and sharded outputs; one write per tile into the shards),
`mm2d_in1_sender_writer.cpp` and `mm2d_in1_receiver_writer.cpp` (a copy of tt-metal's 2D receiver-writer, used only for
this layout). Verified on hardware bit for bit (`test_raw_interleaved_column_map`: one-hot rows select K rows of a bf16
weight, BANDS / 2D / ROWS).

**⌈N/32⌉ % 8 != 0** (Nt = ⌈N/32⌉ not a multiple of 8; e.g. N = 1000 has Nt = 32 and is read as strips): a column's
tiles then change bank from one K row to the next, so no strip read covers them. Since NAT (2026-12-04) such a weight,
and an `[N, K]` weight with `transpose_b=True`, is read in place tile by tile through its TensorAccessor by the 1D / 2D
programs, as tt-metal reads it (no ValueError, no copy). `prepare_weight(device, w)` still converts it once into
strips where those are faster (bf4, small weights, mid M). No conversion is hidden: (1) it would silently double the
weight's DRAM; (2) a conversion cached by buffer address goes stale when the tensor is updated in place or its address
reused (wrong results), whereas in-place reads are always current.

**Cost** (traced, bf8, HiFi2, DRAM I/O, QB2 p04t03, 2026-11-17, us per call; `*` throttle step):

| K x N | M | strips (prepared) | DRAM-sharded in place | interleaved in place |
|---|---|---|---|---|
| 2560 x 4096 | 1 / 32 | 25.5 / 25.5 | 26.6 / 26.6 | 26.3 / 26.3 |
| 2560 x 4096 | 128 / 256 / 512 | 32.4 / 55.1 / 87.4 | 32.3 / 57.7 / 84.8 | 32.4 / 60.5 / 90.1 |
| 2560 x 9728 | 1 / 128 | 58.5 / 75.0 | 58.4 / 75.0 | 57.6 / 76.4 |
| 2560 x 9728 | 256 / 512 / 2048 | 128.5 / 199.4 / 664.5* | 134.0 / 198.3 / 664.4* | 139.9 / 199.4 / 815 |
| 4096 x 14336 | 1 / 128 | 131.6 / 169.6 | 131.2 / 168.9 | 131.5 / 170.3 |
| 4096 x 14336 | 256 | 266.3 | 281.0 | 288.5 |

Decode and mid M (BANDS): all three within ~4 % (these strips are >= 4 KB per K row; small weights and bf4 favour strips,
see "Weight layout"). 2D prefill: in-place interleaved is +3-5 % over DRAM-sharded at M = 256 and up to +20 % at M = 2048
(2560 x 9728; partly the throttle step): the reads are identical, but in the permuted order the tiles of one output
subblock all go to one DRAM bank (the 2D writers keep several subblocks in flight for this layout, which recovered ~3 %).
Prepared strips remain the fast path; prepare the weight once where prefill time matters.
Tests: `test_automatmul_raw.py`.

## 1D activation-multicast mode (M = 33-512; W2, 2026-11-17)

C++ `device/mode1d/`: tt-metal's `MatmulMultiCoreReuseMultiCast1DProgramConfig` (mcast_in0) rebuilt on the automatmul weight.
n = ceil(Nt / pcn) cores, each with the whole activation (per_core_M = Mt) and pcn output columns; one in0 sender reads
each K block (DRAM or L1 interleaved) and multicasts it, from NoC1's start corner (SE), into the cores' bounding box;
every core reads its own weight columns (strip rows, `mm2d_in1_sender_writer.cpp` with `SKIP_MCAST`) and writes its
output; compute is `mm2d_compute.cpp`. Kernels: tt-metal's in0 sender or `mm2d_in0_sender.cpp` (3-slot read-ahead),
tt-metal's in0 receiver; no new kernels. Tests: `test_automatmul_1d.py`. The planner prices: core count, K block,
subblock, in0 sender, 2 / 3 weight slots, and the placement of the N slices: row-major ("blind", tt-metal's order) or each
slice on the free core nearest its DRAM bank's endpoint ("near"). An in-place DRAM-interleaved ttnn weight is read tile by
tile as tt-metal reads it (natural column order, no output permutation).

Switches: `AMM_1D` (default 1: in the planner since 2026-11-18, see the last two bullets below; `AMM_1D=0` leaves it
out; `plan="1D"` forces it); experiments
`AMM_1D_PLACE=blind|near`, `AMM_1D_IN0=tt|amm`, `AMM_1D_CORNER=0|1`, `AMM_1D_IBW`, `AMM_1D_SUB=HxW`.

Cost model (C++ `device/model/cost1d*.cpp`, on `cost2d`'s constants and terms: page reads incl. the 34-cycle L1 page and issue costs,
request queue, linked multicast + MC_2S, own-core slot chain, per-reader cap, compute, reload, writer table, TDP clock).
Its own terms: the start-corner reservation over the rectangle span (MEAS_dm s3), and the DRAM delivery of the per-core
strip reads, measured directly with the 1D read pattern alone (`stream/probes/fp/w2_rd1d.py`, 17 configurations of 9
shapes, `fp_model/results/w2_1d/rd1d.jsonl`): busiest channel 44.4 GB/s row-major, 42.6 near-bank (medians; range
37-56 by geometry, not explained by request count or by a NoC-link fluid model). MEAS_dm s2 run A's median channel
(54-59 GB/s), used for near placement before, was 25-35 % fast for this pattern: ff1_8b M=256 reads its 62 MB in 198 us
with no compute at all, so the 1D pick ran 245 us against BANDS' 177 (exabox sweep_rc3h). The per-reader cap (30 GB/s)
never binds here (a 1D core reads 3-12 GB/s on average).

Measured (QB2 p04t03, TTOP; one die; sustained protocol; results in `qwen38-mm-bw/fp_model/results/w2_1d/`):
- With tt-metal's own config the program ties tt-metal where the weight is light (k512 M=128 11.11 vs 11.19 us) and is
  4-6 % slower where it binds row-major (one core reads one bank; tt-metal spreads each core over 8 banks); near
  placement recovers 8-25 % there. Of the 9 points where the release loses to tt-metal's tuned 1D, forced near 1D wins
  6 (lmh_odd M=256 both I/O, gdn_inproj bf16 / lm_head / ff2_70b M=256 L1, sq4k M=128 L1) and ties 3 (gdn_inproj bf16
  M=256 DRAM, ple_key M=256 L1, qsa_qg M=128 DRAM, within 0.5 %); the planner's picks win 5, tie 2, and leave sq4k M=128
  L1 and qsa_qg M=128 DRAM on the release (2-3 % behind tt-metal).
- Planner (offline on the 80 measured points, this tree's models): picks the measured best of (release modes, 1D row,
  1D near) within 2 % on 75 of 80; total 4877 -> 4796 us (-1.7 %; best possible 4770). Misses: ple_key M=256 DRAM (1D near
  picked, +14 %: 1D estimate 57.7 vs 2D 57.9, both near-ties in the model), lm_head M=512 L1 (+3.6 %), and near 1D not
  picked where it wins: sq4k M=128 L1 / DRAM (-13 / -8 %), qsa_qg M=128 DRAM (-3 %).
- Open residuals (meas / model): weight-bound bf8 DRAM M <= 128 1.15-1.3 (the channels deliver ~27 B/clk, run A's
  aggregate says ~33: run A with the 1D reader-to-bank maps would settle it), and many-small-block in0-heavy points
  (sq4k M=512, qsa_qg M=256-512 L1, ibw 1-2) 1.3-1.4, never picked.
- 2026-11-18, with the measured read rates (this tree's models, p04t03, planner picks with 1D on vs off in one process,
  12 shapes x M = 64-512 x DRAM / L1): 8 of 96 picks change, 2 faster (ff1_8b M=512 L1 0.92x, bf16_hifi4 M=256 L1
  0.97x), 6 slower (lm_head M=256 DRAM 1.16x, ple_key M=256 1.07-1.11x, lm_head M=256 / 512 L1 1.03x, bf16_hifi4 M=256
  DRAM 1.03x); the exabox rc3h regressions (ff1_8b M=256, bf16_hifi2 M=128) go back to BANDS. The 1D estimate is still
  6-29 % fast where the weight-read geometry is bad (lm_head pcn 3: slices straddle 8-tile strips, 37 GB/s) and at HiFi4
  one-tile subblocks (ple_key, bf16_hifi4): hence off by default at that stage.
- 2026-11-18 (later): weight-read price by physical route (NOC-27 / NOC-20, die S map): a channel whose NoC0 responses
  share a physical link with another channel's runs at 34.8 B/clk (median of 52 probed row-major / near layouts; NOC-27:
  ~32), one sharing nothing at 47; the busiest physical link (64 B/clk) bounds as well. New placement "rows" (each
  channel's slices in its endpoint row, on its side of the DRAM column, <= 44 slices on die S): measured 44-50 B/clk
  (model 0.94-1.07), 30-45 % above row-major. Row-major / near keep a +-15-25 % geometry error (lm_head pcn 3 28 B/clk,
  ple_key pcn 1 38.5), so the planner offered only "rows" at that stage (superseded by W8, 2026-11-19: all three placements again, see the
  last bullet). A/B with AMM_1D=1,
  18 shapes x M = 64-512 x DRAM / L1 (144 points, p04t03): 5 picks change, sq4k M=128 0.95x (L1) / 0.98x (DRAM),
  bf16_hifi2 M=128 1.00x, attn_70b_tp4 M=64 DRAM 1.09x and ff2_8b M=64 DRAM 1.03x (rows 1D priced 9-12 % fast against
  BANDS K-split at long K: the DRAM-input in0 sender's read-ahead, open). Still off by default at that stage.
- 2026-11-18 (last): the read time per K block is now the max of the core's own path (link, requests, per-reader cap,
  plus its first response) and the busiest channel's (a channel serving several readers stays busy across one reader's
  barrier gap: the read probe shows no per-block latency); a DRAM input's activation pages count in the channel bytes.
  Same-die A/B (AMM_1D=1 vs 0, 144 points): 13 picks change, total -2.5 % on them; 10 faster or equal (ff2_8b M=64
  0.93-0.94x, ff2_70b M=128 DRAM 0.93x, qkv4k M=128 0.95x, sq4k M=128 0.95-0.98x, ...), 2 slower: attn_70b_tp4 M=64 L1
  1.09x (rows ibw 32 picked over ibw 16 at a 0.1 us model tie; the profile shows the slowest core's in1 waits growing
  1.4k -> 15.3k cycles and its matmul 61k -> 77k at ibw 32, a straggler the model does not have) and sq4k M=64 DRAM
  1.03x (model tie with BANDS). Kept off at that stage until that straggler was priced.
- 2026-11-18 (final): profiler zones (stream/probes/fp/w2_prof1d.py) at attn_70b_tp4 M=64 L1, rows ibw 32 vs 16: the
  in0 row multicast costs 383 cycles per further 16 KB packet, not 452: MC_2S applies only to the rectangle's cores
  that take a weight stream (32 of 109 in rows placement), now scaled so; in1 then binds, and with 3 in1 slots the
  reader issues block k + 1 before it pushes block k (measured 3 vs 2 slots at ibw 32: 44.7 vs 43.0 us L1, 46.8 vs
  45.4 DRAM; equal at ibw <= 16), now modelled; the planner picks ibw 16 there (40.9 us vs BANDS 42.6). A/B (144
  points, AMM_1D=1 vs 0): 13 picks change, -3.4 % on them, 11 faster (0.92-0.98x), qkv4k M=64 DRAM 1.007x, and sq4k M=64
  DRAM 1.03x, where 1D (priced within 1.4 %) beats the BANDS estimate by 0.4 % but BANDS is priced 3 % slow (W3's
  model). On this A/B (-3.4 % on the 13 changed picks, 11 faster) 1D was turned **on by default** (`_mode1d.enabled`,
  `AMM_1D` default 1; `AMM_1D=0` disables); the qkv4k / sq4k M=64 DRAM picks are the open BANDS-side pricing error.
- 2026-11-19 (W8): the planner offers all three placements again (`_mode1d.PLANNER_PLACES = PLACES`). "rows" alone
  cannot place more than ~27-37 cores at Mt = 8 (ple_key / lm_head / gdn_inproj M=256 need pcn >= 3 / 7 / 5), so it
  priced M=256 at 103-143 us against 60-95 us measured for row-major 80-96 cores (the rc4 1D regressions); priced with
  blind / near, the rc3h M=256 1D points come out at measured / model 0.88-1.02 (fp_model/w8_1d.py).

## Files

The package (`ttnn/ttnn/_experimental/automatmul/`):
* `__init__.py`: public API, argument checks, the torch-side weight split, the weight objects; every call goes to the
  C++ op (`ttnn.experimental.automatmul_*` bindings, `automatmul_nanobind.cpp`)
* `_ccl.py`: the fused collectives' prices, path choice and persistent buffers (from the C++ op), for tests
* `_debug.py`: the C++ op's experiment hooks (`AMM_DEBUG`, `force()`)
* `kernels/`: the device kernels the C++ factories build from (the package passes their directory as `kernel_dir`):
  `amm_act.h` (fused activation epilogue, half-tile form), `act_probe.cpp` / `act_probe_io.cpp` (SFPU cycle
  measurement, not used by the op), `mm2d_in1_receiver_writer.cpp` (tt-metal's 2D receiver-writer with permuted output
  columns, in-place interleaved weights only), `wstream.cpp` (BANDS weight stream + forwarding), `astream_out.cpp` (activation senders + output writer;
  also ROWS' per-core reader), `l1s_astream.cpp` (the same reading input shards), `compute.cpp` (BANDS / ROWS
  compute), `mm2d_compute.cpp` (2D compute), `mm_fast.h` (the matmul inner loop: one MOP run per output row, unpack
  addresses advanced in hardware, within 0.1-1 cycle per tile pair of the FPU), `mm2d_in1_sender_writer.cpp` (2D weight
  sender reading the strips), `mm2d_in0_sender.cpp` (2D activation sender with read-ahead),
  `wdist.cpp` (ROWS weight distribution); `clk_*.cpp`: `amm.calibrate`'s probe (`calibrate.cpp`); `coord_probe.cpp`
  belonged to the removed Python coordinate probe (no C++ user)

The op (`ttnn/cpp/ttnn/operations/experimental/automatmul/`):
* `automatmul.cpp`, `native_matmul.cpp`, `matmul_io.cpp`, `automatmul_ops.cpp`: the call path (I/O conversions, planning
  per call signature, launch); `weight_prep.cpp`: `prepare_weight`'s layouts; `die_contour.cpp`: the per-die clock
  contour and the per-device clock models; `calibrate.cpp`: `amm.calibrate`; `ccl_ops.cpp`: the fused collectives; `automatmul_nanobind.cpp`: the bindings
* `device/model/`: the planner (`planner.cpp`, `plan_bands.cpp`, `call_path.cpp`) and the cost models (`cost_bands*.cpp`,
  `cost_rows.cpp`, `cost2d.cpp`, `cost1d*.cpp`, `il_req.hpp`, `clock.cpp`, `noc.cpp`, `dispatch.cpp`)
* `device/bands/`, `device/mm2d/`, `device/mode1d/`, `device/rows/`, `device/l1s/`, `device/mlp/`, `device/ccl/`: the
  program factories; `device/amm_hw.cpp` (cycle tables, activation keys and defines, strip widths), `device/amm_guard.hpp`
  (the K5 / K6 / K7 broadcast rules), `device/arg_tables.cpp`, `device/amm_debug.cpp`

Tests: `tests/ttnn/unit_tests/operations/matmul/test_automatmul.py`, `test_automatmul_l1s.py`, `test_automatmul_act.py`,
`test_automatmul_epi.py` (SwiGLU, fp32 output)
(fused activation), `test_automatmul_raw.py` (plain ttnn weights).

## Multicast sender placement (W1, 2026-11-17)

A path-reserved multicast first travels from its sender to the rectangle's start corner on its NoC (NoC0: NW, NoC1: SE)
and then fans out. From the start corner a 16 KB packet costs 256 + 14 + 16.06 x span cycles and concurrent senders do
not interfere; from the far corner the reservation runs around the whole torus (~710 cycles) and two such senders at
once take 2.05-2.3x each (MEAS_dm s3, s9A). The BANDS activation senders on NoC1 sat at the far (NW) corner.

* `AMM_ACT_CORNER=start` (historical switch, removed: the start-corner senders are the only form; set by the W1 A/B
  below: -4..-34 % on noswap BANDS, never slower than +0.3 %): every BANDS activation group (onerect, aside, split, P > 1 bands, the
  L1-sharded GATHER senders and the L1 pull-relays) takes as senders its members with the shortest NoC route to the
  start corners of the rectangles they multicast to (`_bands.start_corner_order`; the start corner itself first, a
  member on every recorded layout). Only the sender choice changes: rectangles, ack counts and semaphores as before.
  Swapped plans (activation on NoC0) already sent from the NW start corner and do not change.
* 2D east in0 sender (W1's `AMM_2D_IN0_EAST=1`, removed 2026-11-25): the 2D in0 sender of each row in the east column
  (the start end of its NoC1 row multicast) instead of column 0; the sender column's interior cores wrote on NoC0.

Measured on p03t06 d0 (same plan, switch off / on in one process, traced; `qwen38-mm-bw/stream/probes/fp/w1_ab.py`,
raw lines in `qwen38-mm-bw/fp_model/results/w1_ab*.log`): start corner -4..-34 % on noswap BANDS plans (k16k M=64
64.6 -> 50.8 us, bf16_hifi2 M=256 67.4 -> 51.9, L1 router M=1 pull-relay 14.3 -> 9.3), no point slower than +0.3 %;
2D east -1..-6 % on narrow N (qsa_kv, shared_fused, mtp_fc M = 128-2048) but slower on wide-N prefill (tiny M=2048
+6.5 %, gdn_out M=2048 +1.6 %), so it needs pricing per config before it is turned on.
* ROWS start corner (W1's `AMM_ROWS_CORNER=start`, a removed switch; the only placement since 2026-11-25: -0.4..-2.4 %, never slower
  than the mid-rectangle sender): ROWS' weight sender (`wdist.cpp`, NoC1) of each grid rectangle at its SE
  start corner instead of mid-rectangle. Measured: qsa_kv M=4096 L1 87.2-87.5 -> 85.2 us (two runs), shared_fused
  M=4096 DRAM 97.4 -> 95.7, qsa_kv M=4096 / 8192 DRAM unchanged (81.5, 126.0 -> 125.5); never slower.
* `AMM_2D_N0W=both` (a diagnostic, removed 2026-11-25): interior columns 0 and xe both wrote on NoC0. tiny M=2048 (the east sender's worst
  loss): west sender 42.0 / west + both 42.2 / east 44.4 / east + both 43.3 us. Moving column 0's writer to NoC1 costs
  ~1.1 us of the east loss, column xe writing on NoC0 costs nothing; the remaining ~1.2 us is the east sender itself
  (its NoC1 DRAM reads; not isolated). No variant wins everywhere (east + both: qsa_kv M=1024 +0.3 % vs east).

## W4 switches (2D compute and in0 placement pricing, 2026-11-17)
* `AMM_2D_FASTBLK=1` (historical switch, removed: the fast block is always built; set by the A/B in this bullet: no
  loss anywhere; shipped in release 2026-11-18): `kernels/mm2d_compute.cpp` without the per-K-block partials wait / pop on the
  L1-accumulation path (nb > 2): the partials are reserved once, packed out of order to fixed offsets, pushed once after
  block nb - 2. Measured (p03t06, same session, PCC unchanged): compute-bound prefill -0.5..-2.1 % (qkv4k M=2048 -2.1 %,
  k512 M=512 -1.7 %, ff2_8b M=1024 -1.4 %), sender-bound points +-0.4 %, no loss; one core -3..-20 % per pass
  (fp_model/MEAS_cp.md s10). `_cost2d` prices it by default (`FASTBLK`, with FB_POWER_SAME = 1: the removed drain
  becomes a wait at the same power; MEAS_cp s11).
* `_cost2d` can price an east in0 sender (`cfg["in0_pos"]` = "east", kept for W1's sweeps); the planner offers only
  west since the east builder path was removed (2026-11-25): the east column's NoC0 writes cost wide-N prefill
  +1.5..+6.4 % (unmodelled; fp_model/MEAS_dm.md s11). A per-config east sender would come back as a priced candidate.

## BANDS cost-model update (W3, 2026-11-17)

`_cost_bands.py` changes (measurements: qwen38-mm-bw/fp_model/MEAS_dm.md s10; each rule has a `Consts` switch):
- **Pull-relay removed** (was the L1-interleaved decode rule `_l1s.pr_wins` / `gather:pr=1`): it never measured faster
  than the BANDS noswap variants and was picked where it loses (mtp_fc / router L1 decode 11.8-14.2 vs 8.6-8.7 us; the 27B
  drafter q 42 vs 15 us on a 1x4 mesh). L1-interleaved decode now runs program5 like any BANDS plan; `gather:pr=...`
  raises ValueError.
- **Conflicting far-corner linked multicasts starve** (`MC_STARVE`, `MC_CONFLICT_K` 1.04): one sender keeps the path for
  its stream while the other waits (s10.5).
- **Route-route turn-taking only for single-rectangle senders** (`MC_RR_SINGLE_RECT`); 'split' stacked senders cost
  1.17x per chunk (`MC_RR_SPLIT_K`).
- **Sender order follows `_bands.start_corner_order`** (W1's AMM_ACT_CORNER): start-corner senders priced as placed.
- Kept off: `SND_RISC_SERIAL`, `MC_SAME_RECT_K`, `MC_FAR_CONC` (probe-only effects; see s10.1-s10.2).

## Blackhole Galaxy (2026-11-27)

`matmul` and `prepare_weight` run on Blackhole Galaxy chips as on a p300c die: one chip, or a mesh of them (the
8 x 4 Galaxy and a 1 x 8 row tested; one SPMD program, every chip has the same translated core map). A Galaxy chip
has 12 x 10 = 120 workers (p300c 11 x 10); the planner uses the grid the device reports.

* **Clock.** Galaxy sites cap each chip's TDP (75 W on exabox `bh_110a_sc16`; 130-190 W on other racks; firmware
  default 130 W). At 75 W a chip runs on the 0.800 GHz floor from about 88 busy cores up. automatmul ships a measured
  75 W contour and uses it for a Galaxy whose lowest chip cap is 75 W. Under a higher cap (130-190 W) a Galaxy is
  priced on the 125 W QB2 record (measured under a lower cap; not measured on such a Galaxy): run
  `amm.calibrate(mesh)` once on such a Galaxy to price it on its own contour (the cache is keyed by the chips, the firmware and the cap; "Performance model").
* **Fused collectives (GCL, 2026-12-01).** `all_gather_matmul` / `matmul_reduce_scatter` run on the 8 x 4 mesh on
  either axis: pass `cluster_axis` to `prepare_ag_weight` / `prepare_rs_weight` (0: the four 8-die columns, the TP8
  axis; 1: the eight 4-die rows). Weights: one per rank (the same on every group) or one per mesh die (row-major); x
  per die [..., S, K'] with leading dims folded into M (gather: K' = K / n; reduce-scatter: K' = K_r; "Fused
  collectives" above). Every group of the axis runs at once, as a ring
  where the fabric connects its ends (FABRIC_1D_RING on a torus-cabled Galaxy) or as a line (FABRIC_1D); the kernels
  use the 1D fabric, so open the mesh with FABRIC_1D or FABRIC_1D_RING (under a 2D config: tt-metal's collectives
  around automatmul's matmul). `_ccl.topology(mesh, axis)` says which. On a line the reduce-scatter runs the split
  path (automatmul + tt-metal's reduce-scatter). DESIGN.md §2.23, §2.52 ("Fused collectives" above).
* **Versus tt-metal main** (the strongest tt config per point, same chip, DESIGN.md §0.1; 35 shape-precisions x 10 M,
  exabox 75 W chips: geomean automatmul / tt 0.857 over 643 pairs, 13 tt wins with their mechanisms): see DESIGN.md §2.21.
