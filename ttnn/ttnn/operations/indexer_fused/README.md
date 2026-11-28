# indexer_fused

## What it computes

The fused DSA indexer stem of a sparse-MLA prefill layer, one call per layer per prefill chunk, on a 2D Blackhole mesh with a sequence-parallel axis `sp_axis` and a tensor-parallel axis `tp_axis = 1 - sp_axis` (TP group of G devices, fabric 2D). It replaces eight ops (wk matmul + reduce-scatter, all-gather, `layer_norm`, cache write, `wq_b` linear, `nlp_create_qkv_heads`, weights_proj matmul + reduce-scatter) with one program per chip. It produces the queries and per-head weights that `ring_indexer_score_dsa` scores next, and writes the chunk's index keys into the persistent index key cache. The target models are Kimi K3.1 (`nope`), and GLM-5.3 and DeepSeek-V3.2 (`rope_hadamard`).

On device (s, t), with D = 128 and r = S/G:

```
k            = layer_norm(Σ_t' hidden[s,t'] @ wk[s,t'], eps) · k_norm_weight + k_norm_bias        (S, D)
k, q         ← rope(·, pos) @ rotation                                    (rope_hadamard only)
cache        ← k rows at their global positions, bfloat8_b (device t writes only its own stripe)
weights[s,t] = (Σ_t' hidden[s,t'] @ weights_proj[s,t'])[t·r : (t+1)·r]                          (1, 1, r, H)
q[s,t]       = heads(qr[s,t] @ wq_b)            head h = columns h·D .. (h+1)·D                  (1, H, r, D)
```

| Tensor | Per-device shape | Dtype | Placement |
|---|---|---|---|
| `hidden_states` | (1, 1, S, Hs), TP rank t's slice of the hidden dim | bfloat16 | TILE, DRAM interleaved |
| `qr` | (1, 1, S/G, Q), normalized q_a rows of rank t | bfloat16 | TILE, DRAM interleaved |
| `wk` / `weights_proj` | (Hs, 128) / (Hs, H), rank t's slice | `weight_dtype` / bfloat16 | TILE, DRAM interleaved |
| `wq_b` | (Q, H·128), replicated | `weight_dtype` | TILE, DRAM interleaved |
| `k_norm_weight`, `k_norm_bias` | (128,), replicated | bfloat16 | TILE |
| `index_kv_cache` | (users·layers, 1, T_local, 128), written in place | bfloat8_b | TILE, DRAM ND-sharded in 32-row pages |
| `slot_idx`, `kv_actual_global`, `valid_global` | [1, 1, 1, 1] | uint32 | ROW_MAJOR, DRAM, read on device only |
| `rope_tensors`, `rotation` (rope_hadamard) | cos/sin (1, 1, T_rope, 64), trans (1 tile), rotation (1, 1, 128, 128) | bfloat16 | TILE, DRAM |
| output `q` | (1, H, S/G, 128) | bfloat8_b | TILE, DRAM interleaved |
| output `weights` | (1, 1, S/G, H) | bfloat16 | TILE, DRAM interleaved |

The cache is TP-deduplicated and block-cyclic over the sp·G stripes. Rows in `[kv_actual_global, ceil32(valid_global))` are written into slot `slot·num_layers + layer_idx`, and every other cache element stays bit-identical. Positions are read on device, so one trace can be replayed for every chunk. In production (Galaxy 8×4, 5120-token chunk) S = 640 rows per SP chip and 160 per TP rank. Hs is 1792 (Kimi, DeepSeek) or 1536 (GLM), Q is 1536 or 2048, and H is 32 or 64.

## API

<!-- generated:api -->
```python
ttnn.operations.indexer_fused.indexer_fused(hidden_states: 'ttnn.Tensor', qr: 'ttnn.Tensor', wk: 'ttnn.Tensor', k_norm_weight: 'ttnn.Tensor', k_norm_bias: 'ttnn.Tensor', wq_b: 'ttnn.Tensor', weights_proj: 'ttnn.Tensor', index_kv_cache: 'ttnn.Tensor', slot_idx: 'ttnn.Tensor', kv_actual_global: 'ttnn.Tensor', valid_global: 'ttnn.Tensor', *, layer_idx: 'int', num_layers: 'int', sp_axis: 'int', tp_axis: 'int', epsilon: 'float' = 1e-06, rope_tensors: 'dict | None' = None, rotation: 'ttnn.Tensor | None' = None, topology=Topology.Linear, num_links: 'int | None' = None, compute_kernel_config: 'ttnn.ComputeConfigDescriptor' = None)
```

Default `compute_kernel_config` (`default_compute_kernel_config()`): `math_fidelity=HiFi2`, `fp32_dest_acc_en=True`, `math_approx_mode=False`, `dst_full_sync_en=False`, `bfp8_pack_precise=False`.
<!-- /generated:api -->

## Support

<!-- generated:support -->
| Axis | Supported values |
|---|---|
| `dtype` | `BFLOAT16` |
| `weight_dtype` | `BFLOAT8_B`, `BFLOAT16` |
| `layout` | `TILE` |
| `variant` | `nope`, `rope_hadamard` |
| `fp32_dest_acc_en` | `False`, `True` |
| `sp_axis` | `0`, `1` |
| `topology` | `Linear`, `Ring` |
| `num_links` | `1`, `2` |

No excluded combinations.

`validate()` raises `NotImplementedError` for any input outside this table.
<!-- /generated:support -->

## Performance

<!-- generated:performance -->
No optimization ledger: this op has no recorded performance cases.
<!-- /generated:performance -->

## How it works

One `ttnn.generic_op` on a `MeshProgramDescriptor` runs one program per chip. Plan geometry and CB sizes are in `indexer_fused_program_descriptor.py` (`Plan`, `_q_cbs`, `_a_cbs`). Each chip runs three concurrent streams that share DRAM. The Q stream (`qr @ wq_b`) never waits on the fabric. The A stream computes the k / weights partials, reduce-scatters them over the TP group, normalizes the keys and writes the cache and weights. The ports move the A stream's chain entries over the fabric.

**Core layout** (Blackhole 11 × 10 grid). The numbers in brackets are for the Kimi S = 640, G = 4 ring, 2-link case.

| Role | Cores | Kernels (RISC / NoC) |
|---|---|---|
| Q group | `Q_GRID` = 8 × 8 rectangle at (0, 1). Columns are split over whole rows of 8: 64 cores × 2 tile-columns for nope (H = 32), 32 × 4 for rope_hadamard with H = 32, 64 × 4 for H = 64 | `q_reader.cpp` (NCRISC, NoC0; NoC1 for half of bank 4's cores), `q_compute.cpp`, `q_writer.cpp` (BRISC, the other NoC) |
| qr injector | 1 core on the free row below the Q rectangle, (0, 9) | `qr_injector.cpp` (NCRISC, NoC1 multicast) |
| A cells | right of the Q rectangle, x 8..10, y 1..9 (27 cells). Each cell owns R = ceil(S_t / cells) tile-rows [R = 1, 20 cells busy] | `indexer_fused_reader.cpp` (NoC0), `indexer_fused_compute.cpp`, `indexer_fused_writer.cpp` (NoC1) |
| [wk \| weights_proj] injector | (gx − 1, 0) | `wkwp_injector.cpp` (NoC1 multicast) |
| Ports | 2 · num_links cores centred on row 0, one per (direction, link) [4 cores] | `port_reader.cpp` (NoC0), `port_sender.cpp` (NoC1, one fabric connection each) |

**Q stream.** The qr injector reads qr in Rb × kb_q blocks (Rb = S/(32·G) tile-rows, `kb_q` = largest divisor of Q/32 ≤ `KB_Q_MAX` = 4 that fits L1) [5 × 4 tiles, 12 K-blocks]. It multicasts each block into `cb_qr_block` (depth `DEPTH_Q` = 2) on the Q rectangle. Every Q core reads its own kb_q × C block of `wq_b` per K-block into `cb_wqb_block`, with one block in flight. For nope, `Q_COL_MAP = "bank_stride"` maps columns so that core i owns columns n0 + 8j, which sit in one DRAM bank at adjacent slots. Each k-row of the block is then a single C-tile read. On Blackhole the NoC0 endpoints of banks 0 and 4 share a link, so the first half of bank 4's Q cores read on NoC1 and write on NoC0 (`WQB_NOC1_BANKS = (4,)`). `q_compute.cpp` runs raw `matmul_block_k` per K-block and accumulates fp32 partials in `cb_q_interm` through the packer's L1 accumulation. This is fp32 even when the caller asks for bf16 DEST (`Q_FP32_ACCUMULATE`). The last K-block reloads the partials, adds its product and packs bf8 into `cb_q_out` one output row group at a time. `q_writer.cpp` drains each group as it lands, to the head-split page `(h·Rb + i)·4 + j` of column n = 4h + j.

**A stream.** Each A cell reads its resident hidden band (R × Hs/32 tiles) from DRAM once into `cb_hidden_band`. The [wk | weights_proj] injector multicasts the wk K-blocks (kb_a × 4, `kb_a` = largest divisor of Hs/32 ≤ `KB_A_MAX` = 14 [14]) into `cb_wk_block` (depth `DEPTH_A` = 2). The weights_proj K-blocks follow into `cb_wp_block`, which is deepened up to `DEPTH_WP_MAX` = 4 K-blocks as L1 allows. The compute runs with fp32 DEST in this order:

1. The k partial (R × 4 fp32 tiles).
2. The k chain entries this chip starts.
3. The k relays, before the w partial (`EARLY_K_RELAY`), so a relay chip forwards k as soon as it lands.
4. The w partial (re-pushing the same band, no second DRAM read).
5. The w starts and relays.
6. The FIN rows.

**Reduce-scatter.** Each tile-row's partial is reduced only onto the device that needs it. That is the cache-stripe owner for k: `((m + o_t) mod S_t) / Rb`, where o_t is the rotation of a chunk that starts mid-slab, computed on device from `kv_actual_global`. For weights it is `m / Rb`. On a ring, each row travels in both directions: G = 4 gives one 2-hop chain and one 1-hop chain. A Linear line uses one direction per side. Chain roles (START / RELAY / FIN) come from integer math in `indexer_fused_roles.hpp`, which every kernel shares.

Chain entries cross the fabric in bf16. Compute packs an entry into `cb_kw_send`, and the A writer bumps the cell's mailbox slot on the serving port. The port reader pulls the entry into `cb_port_stage` (depth `DEPTH_PORT` = 8). The port sender writes it, as one fabric packet with a fused atomic increment, into the same logical cell's landing CB on the neighbour. Cells are assigned to links per direction with relay and multi-hop cells first. A per-call ready fence between facing ports keeps a chip from writing into a neighbour that has not started the call. The A writer polls the four arrival counters ((k, w) × (fwd, bwd)) in one loop that also handles its entry posts and cache writes.

**Combine and key LayerNorm.** A relay adds the arrival to its fp32 partial through packer L1 accumulation (`CB_RELAY_ACC`). A FIN row keeps the fp32 partial in DEST and adds each bf16 arrival through an fp32 identity matmul. No cross-device sum passes through a SrcA/SrcB register. The LayerNorm then runs in place on the SFPU in `key_ln_sfpu.hpp`: a two-pass mean and variance over the 128 channels, and the normalize. Gamma and beta are applied on the FPU with a row broadcast, and the result is packed bf8 into `cb_k_cache`. The A writer writes the 4 tiles of each fin-k row whose positions fall in `[kv_actual_global, ceil32(valid_global))`. The w FIN packs bf16 weights straight into `cb_weights_out`.

**rope_hadamard.** RoPE and the Hadamard rotation fold into one K = 6 matmul per row (`indexer_fused_rope.hpp`): `rope(x) @ Rot = [x0·s, x1·s, x0·c, x1·c, x2, x3] @ [T@Rot(0,:); T@Rot(1,:); Rot]`. Keys take this step between the LayerNorm (fp32 into `cb_k_norm`) and the bf8 pack. Queries take it after the matmul, from the fp32 `cb_q_interm`, in chunks of `ROPE_ROWS_MAX` = 2 tile-rows with `DEPTH_ROPE` = 2 chunks in flight, so the q writes overlap the rope compute. The rotation, trans matrix and the TP rank's cos / sin rows are read once per chip. They ride the existing multicast channels, after the qr blocks for Q and after the weights for A. Each Q core holds whole heads and the column map is contiguous.

**Knobs** (host constants in `indexer_fused_program_descriptor.py`, current values): `Q_GRID` (8, 8), `KB_Q_MAX` 4, `KB_A_MAX` 14, `DEPTH_Q` 2, `DEPTH_A` 2, `DEPTH_WP_MAX` 4, `DEPTH_PORT` 8, `EARLY_K_RELAY` on, `QR_MCAST_NOC` / `KW_MCAST_NOC` NoC1, `Q_COL_MAP` `bank_stride`, `WQB_NOC1_BANKS` (4,), `ROPE_ROWS_MAX` 2, `DEPTH_ROPE` 2, `Q_FP32_ACCUMULATE` on, `EXCHANGE_DTYPE` bfloat16. Parked at the values that measured best: `QR_SENDERS_MAX` = `KW_SENDERS_MAX` = 1 (one fixed multicast sender, no rotation), `WQB_ON_WRITER` off, `WQB_READ_AHEAD` 1.

**Why it is fast.** Every production case is DRAM-bound, and most of the bytes are the replicated `wq_b` (6.7 MB per chip for Kimi). The design streams `wq_b` from 64 cores at close to bank rate. The two small reductions, the LayerNorm and the cache write hide behind that stream on the A cells, and the op pays one program's fixed cost instead of eight.

Measured on a QuietBox 2 (4-chip snake ring opened 1 × 4, TP 4 ring, SP 1, 2 links; eval harness, 5 experiments, fastest / slowest chip), against the per-chip roofline of the op's specification:

| Case (S = 640) | Measured µs | Roofline µs | Roofline / measured |
|---|---|---|---|
| Kimi K3.1, nope, bf8 weights, bf16 DEST | 27.99 / 31.21 | 20.6 (DRAM) | 74% / 66% |
| GLM-5.3, rope_hadamard | 50.02 / 52.17 | 24.6 (DRAM) | 49% / 47% |
| DeepSeek-V3.2, rope_hadamard | 61.56 / 64.86 | 35.3 (DRAM) | 57% / 54% |

On Kimi the Q stream ends last on every chip. Measured against its parts' speed of light:

- `wq_b` alone in a bench: 14.08 µs vs 13.1 µs at 512 GB/s.
- Q compute: 12.1 µs vs 11.4 µs.
- k matmul on the A cells: at its SOL.

For comparison, the unfused eight-op chain sums to 104 µs in-trace on a Galaxy 8 × 4, a different machine from the measurements above.

## Limits and remaining headroom

**Input limits.** Some limits come from the design itself:

- `S % (32·G) == 0`, and Hs and Q must be multiples of 32. H must be a multiple of 32, since the weights row is whole tiles. Inputs outside these raise `ValueError`.
- Each Q core owns whole rows of the 8-wide Q rectangle, so the q tile-columns (4·H) must split over 8, 16, 32 or 64 cores.
- rope_hadamard needs whole heads per core. For H = 32 this leaves 32 Q cores of 4 columns each, half the `wq_b` read parallelism of nope, on the contiguous column map (each core reads 4 banks). The `bank_stride` map and the bank-4 NoC swap do not apply there.
- The hidden band stays resident on each A cell with no streaming fallback. S beyond roughly 7700 rows at Kimi dims raises `ValueError` at plan time.
- A cell's rows must not span more than two TP ranks (`R ≤ Rb`, asserted).
- The Q and A blocks must fit L1 after the per-call exchange scratch. Otherwise the plan raises `ValueError`.
- Per-mesh arrival counters, the port ready counter and the port mailboxes are allocated on the first call and never freed.

Only bfloat16 activations and TILE layout are built; these are the only values the op's target asks for.

**Precision.** The A side always accumulates in fp32 DEST, and the Q matmul does too (`Q_FP32_ACCUMULATE`), so results do not depend on `fp32_dest_acc_en`. Partials cross the fabric in bf16, which gives the weights a constant −0.3% median bias, inside tolerance. Measured on Kimi S = 640 over all devices and three chunks:

| Output | Rel-RMS | Tolerance |
|---|---|---|
| q | 0.0083 | 0.024 at bf16 DEST |
| weights | 0.0045 | 0.007 |
| cache | 0.0092 | 0.024 at bf16 DEST |

Accumulating the Q matmul in bf16 DEST raised q rel-RMS to 0.0145 (vs 0.0081) and was not adopted.

**Remaining headroom.** These are the gaps on the three perf cases measured above.

| Case | Fastest chip vs roofline | Spec target (roofline / 0.75) |
|---|---|---|
| Kimi nope | 7.4 µs above | 27.5 µs: fastest chip 0.5 µs above it, slowest chip 3.7 µs above it |
| GLM rope_hadamard | 25.4 µs above | — |
| DeepSeek rope_hadamard | 26.3 µs above | — |

On Kimi the Q stream is co-paced by `wq_b` and the qr multicast:

- The qr multicast of 480 KB takes 19.5 µs against a 5.6 µs part SOL. Its sender issues one tile read at a time (~44 GB/s).
- The tail after the qr stream (last K-block and q writes) takes 4.1–4.3 µs against 2.3 µs. The q writes run at ~267 GB/s, within ~10% of the best write pattern measured in a bench.

On the A side, the chain after the k matmul costs 12.7 µs against roughly 3 µs plus the 2.8 µs w matmul. This is hidden today because Q ends later. On the rope cases the remaining gap is the Q tail (rope stage ~4.8 µs, writes ~2.5 µs on GLM) and the halved Q core count.

Tried without a whole-op gain:

- **Multicast senders:** rotating multicast senders for qr (2, 8) and [wk | wp] (2, 4).
- **wq_b streaming:** `wq_b` streamed by the Q writer, and 2–3 `wq_b` blocks in flight on the reader. Both were slower: more `wq_b` traffic delays the A cells' reads.
- **NoC placement:** the qr multicast on NoC0, and all of bank 4's Q cores on NoC1.
- **K-block size:** `kb_q` of 2, 3, 6, 8, 12 and 16.
- **[wk | wp] injector reads:** per-bank stateful reads (regressed GLM), two 16 KiB rounds per handshake, two senders, dual NoC. Each was null or slower; the bound is the sender's per-tile read issue.
- **Fabric transport:** packets capped at 4 KiB or 2 KiB, and direct 2-hop sends without relays. Direct sends hang on Linear, which needs the wrap link, and regress with 1 link.
- **LayerNorm:** a five-phase helper LayerNorm, and a one-pass variance, which loses precision at large mean / sd.

The next levers named by the measurements:

- Batched DRAM reads on the qr sender, instead of one tile at a time.
- More Q cores or a cheaper Q tail for rope_hadamard.
- If the A chain ever becomes critical, the 2D A split (rows × columns with a cross-core LayerNorm combine) or an on-chip K split of the A matmul.

## Testing

<!-- generated:testing -->
```bash
scripts/run_safe_pytest.sh eval/golden_tests/indexer_fused/   # golden suite
python3 -m eval.ledger measure indexer_fused                  # re-measure the ledger cases
```
<!-- /generated:testing -->
