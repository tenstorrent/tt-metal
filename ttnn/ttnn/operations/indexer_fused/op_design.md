# Operation Design: indexer_fused

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (two local matmul streams + a rows-scattered fabric reduce-scatter + key LayerNorm + in-place cache write), one `ttnn.generic_op` on a `MeshProgramDescriptor` per call |
| Goal | Replace the eight-op DSA indexer stem (wk RS + AG, layer_norm, cache write, wq_b linear, head split, weights_proj RS) with one device program per chip that streams `wq_b` at DRAM rate on most of the grid while the key/weight partials are reduce-scattered over the TP group and normalized behind it. |
| Math | per device (s, t), D = 128, r = S/G: `P = hidden[s,t] @ [wk[s,t] \| weights_proj[s,t]]` (S x (D+H)); `K = Σ_t' P_k[s,t']` row-scattered by stripe owner, `k = layer_norm(K, eps)·γ + β` → cache (bf8); `weights[s,t] = (Σ_t' P_w[s,t'])[t·r:(t+1)·r]`; `q[s,t] = heads(qr[s,t] @ wq_b)` (1, H, r, D) bf8 |
| References | `eval/golden_tests/indexer_fused/helpers.py` (executable contract: `rotated_chip_positions`, `cache_location`, `cache_writes`, `pytorch_indexer_fused`); `ttnn/cpp/ttnn/operations/experimental/ccl/matmul_reduce_scatter_prefill/` (rows-scattered fused matmul + RS: port reader/sender, relay-with-add, ready fence, re-arm by decrement); `ttnn/ttnn/operations/examples/fabric_ring_exchange/`, `fabric_reduce_scatter/`, `fabric_all_gather/` (transport, port placement, `setup_fabric_connection`, ready fence, measured fixed costs); `ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/update_padded_kv_cache/device/kernels/dataflow/` (on-device position reads `cache_dataflow_helpers.hpp:18-27`, `local_cache_offset`, valid clamp); `.../rotary_embedding_indexed/` (deferred variant); `models/demos/deepseek_v3_d_p/tt/mla/indexer.py` (`write_k`, `score`); `ttnn/ttnn/operations/examples/master.md` entries `shared_input_reuse`, `mcast_topology`, `double_buffer`, `compute_block_size`, `tensix_all_reduce_compute`, `fabric_ring_exchange`; `.claude/references/blackhole-fabric.md` §6 rules 1-10 |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `hidden_states` | Tensor (1,1,S,Hs) | yes | bf16, TILE, DRAM interleaved; `S % (32·G) == 0`, `Hs % 32 == 0` | — | address: common RT |
| `qr` | Tensor (1,1,S/G,Q) | yes | bf16, TILE, DRAM interleaved; `Q % 32 == 0` | — | address: common RT |
| `wk` | Tensor (Hs,128) | yes | `weight_dtype`, TILE, DRAM interleaved | — | address: common RT |
| `k_norm_weight`, `k_norm_bias` | Tensor (128,) | yes | bf16 TILE (logical [1,128] → 4 tiles, row 0 valid) | — | address: common RT |
| `wq_b` | Tensor (Q, H·128) | yes | `weight_dtype`, TILE, DRAM interleaved; `H % 32 == 0` | — | address: common RT |
| `weights_proj` | Tensor (Hs,H) | yes | bf16 TILE DRAM interleaved | — | address: common RT |
| `index_kv_cache` | Tensor (U·L,1,T_local,128) | yes | bf8 TILE, DRAM ND-sharded `[1,1,32,128]` round-robin (helpers.create_index_cache); `T_local % 32 == 0`; dim0 % `num_layers` == 0 | — | address: common RT |
| `slot_idx`, `kv_actual_global`, `valid_global` | Tensor [1,1,1,1] uint32 RM DRAM | yes | values read **on device only** | — | address: common RT |
| `layer_idx`, `num_layers` | int | yes | `0 ≤ layer_idx < num_layers` | — | **common RT** (not CT: one program serves every layer) |
| `sp_axis` / `tp_axis` | int | yes | {0,1}, `tp_axis == 1 - sp_axis` else ValueError | — | per-device RT (`s`, `t`); `sp`, `G` CT |
| `epsilon` | float | no | > 0 | 1e-6 | CT (float bits) |
| `rope_tensors`, `rotation` | dict / Tensor | no | both None (`nope`) or both given (`rope_hadamard`); one without the other → ValueError | None | — |
| `topology` | Topology | no | Linear, Ring (Ring needs a wrap link along `tp_axis`, else ValueError; Ring with G == 2 runs the Linear schedule) | Linear | CT |
| `num_links` | int or None | no | 1..`L_disc` (min over the group's hops of `len(ttnn.get_forwarding_link_indices(a,b))`); above → ValueError; None → `L_disc` | None | CT (`L`) |
| `compute_kernel_config` | ComputeConfigDescriptor | no | precision floor | `default_compute_kernel_config()` = HiFi2, `fp32_dest_acc_en=True`, `math_approx_mode=False` | CT |

Support contract (op file, implementer writes it): `INPUT_TAGGERS = {}`; Phase 0 `SUPPORTED` = dtype {bf16}, weight_dtype {bf8_b}, layout {TILE}, variant {nope}, fp32_dest_acc_en {False, True}, sp_axis {0,1}, topology {Linear, Ring}, num_links {1,2}; `EXCLUSIONS = []`. `validate()` reads the eight axes from the call (variant derived from `rope_tensors`/`rotation`, `num_links=None` resolved to `L_disc` before the check) and raises `UnsupportedAxisValue`/`ExcludedCell`; caller errors (list above) raise `ValueError`. Topology enum imported as `from ttnn.operations.ccl import Topology`. Structural impossibilities: none beyond `feature_spec.INVALID = []`.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | see Parameters; identical per-device shapes on every device |
| Dtype | hidden/qr bf16; wk/wq_b `weight_dtype` (Phase 0 bf8_b); weights_proj, k_norm affine bf16; cache bf8_b; positions uint32 |
| Layout | TILE (positions ROW_MAJOR) |
| Memory | DRAM interleaved (cache: DRAM ND-sharded, page = one 32x32 tile, shard = one 32-row x 128 tile-row = 4 tiles) |

### Output

| Property | Value |
|----------|-------|
| Shape | `q` (1, H, S/G, 128); `weights` (1, 1, S/G, H); cache updated in place |
| Dtype | q bf8_b; weights bf16 |
| Layout | TILE |
| Memory | DRAM interleaved (q page = `(h·Rb + i)·4 + j`; weights page = `i·Hw + j`) |

Symbols used below: `S_t = S/32` (tile-rows per chip), `Rb = S_t/G` (tile-rows per TP rank), `Kt_a = Hs/32`, `Kt_q = Q/32`, `Nq_t = H·4` (q tile-columns), `Hw = H/32` (weights tile-columns), `CG = sp·S` (chunk_global), `w = S/G`.

## Blocking Model

Semantics: `.claude/references/blocking-model.md`. The op is three independent work streams sharing one program and the chip's DRAM:

| Stream | Work | Depends on remote data | Cores |
|--------|------|------------------------|-------|
| **Q** | `qr @ wq_b` → q heads (≈75% of DRAM bytes) | no | Q group |
| **KW** | `hidden @ wk` and `hidden @ weights_proj` partials | no | A group |
| **Combine** | fabric relay chains, fp32 sum, key LayerNorm, cache + weights write | yes | the same A group (the owner core of each row) |

The Q stream is the stall shadow of the exchange: it never waits on the fabric, so the chain hops, LayerNorm and cache write run on the A group while the Q group streams `wq_b`.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `a_row` (chip rows of hidden / k / weights partial, `S_t` tiles) | independent — each row's projection, sum and LayerNorm involve only that row | `rows_per_a_core` | `ceil(S_t / num_a_cores)` = 1 for S ≤ 32·`a_region` (Kimi 640: 1) — the whole per-core assignment, one block | host constant derived from `num_a_cores`; CT | split across A cores, contiguous rows, `num_a_cores = min(S_t, a_region_cells)` | knob-turn (more/fewer A cores) |
| `hs_k` (contraction, `Kt_a` tiles) | dependent on-chip (contraction) and across TP (the caller shards Hs over the TP group; the fabric chain is the combine) | `kb_a` (K tiles per block) | 4 (op-model rank 1 for this matmul; largest divisor of `Kt_a` ≤ 4) | host constant; CT | not split on chip (whole per A core, K-blocked); split across TP by the caller | scheme-change on chip (`a_ksplit` regime, deferred) |
| `kw_col` ([wk \| weights_proj] columns, 4 + Hw tiles) | independent, but **LayerNorm needs all 4 k tiles of a row on one core** | `k_cols` = 4, `w_cols` = Hw | whole (4 and Hw) | derived from D=128 and H; CT | not split — the reason the A split is by rows only | scheme-change (`a_2d` regime, deferred) |
| `ln_ch` (the 128 key channels = 4 tiles) | dependent — mean / variance span the row | none (always the whole 4 tiles) | 4 | constant D/32 | not split (on the row's owner core) | — |
| `tp_rank` (device axis, G) | dependent — partials of all G ranks sum into each row | `G` | mesh extent along `tp_axis` | mesh shape; CT | one device per rank; rows scattered by stripe owner (k) / by `t·Rb` (weights) | — |
| `sp_chip` (device axis, sp) | independent — TP groups never communicate | `sp` | mesh extent along `sp_axis` | mesh shape; CT | one TP group per SP index, concurrent | — |
| `q_row` (`Rb` tiles) | independent; **wq_b is reuse-shared across it** (does not vary by row) | `q_rows_per_block` | `Rb` (whole; Kimi 5) — splitting it re-reads wq_b, the dominant tensor | host constant; CT | not split (every Q core owns all rows) | knob-turn only under L1 pressure (Rb ≥ 20 at S=2560 still fits, see ledger) |
| `q_k` (contraction, `Kt_q` tiles) | dependent (contraction) | `kb_q` | 4 (Refinement 4, measured: 8 → 4 is −1.9 µs on Kimi; op-model rank 1 was 8; largest divisor of `Kt_q` ≤ `KB_Q_MAX` whose in0 block fits L1) | host constant; CT | not split (K-split partials would be Rb x cols per core to combine — rejected) | — |
| `q_col` (`Nq_t` tiles; head h = cols 4h..4h+3) | independent; **qr is reuse-shared across it** | `q_cols_per_core` | `ceil(Nq_t / num_q_cores)` = 2 (Kimi/GLM), 4 (DeepSeek) | host constant from `num_q_cores`; CT | split across Q cores; nope: `bank_stride` columns (n0 + 8j, one bank, one C-tile read per k-row; Refinement 4, measured −3.2 µs), rope_hadamard: contiguous whole heads; `num_q_cores` = 64 (op-model curve rank 1) | knob-turn; rope_hadamard needs `q_cols_per_core % 4 == 0` (whole heads) |
| `entry` (per A core: `rows_per_a_core` x {k, w} chain entries) | independent across entries | none (one entry = one row-part) | k entry 4 tiles, w entry Hw tiles | derived | owned by the row's A core | — |

Per-stage data re-tagged (the Step-1 table re-run on intermediate results):

| Stage data | Axes | Assignment | Why it is not on one designated core |
|------------|------|------------|--------------------------------------|
| k/w partials (S_t x (4+Hw)) | a_row, kw_col | each row on its A core | produced where computed |
| relay sums | a_row (one entry each) | the same-coordinate A core on every chip of the chain | landing is addressed to the core that owns the row everywhere |
| fp32 k sums + LayerNorm (Rb rows per rank) | a_row, ln_ch | the Rb A cores owning those rows (1 row each at Phase 0) | spread over Rb cores, not gathered |
| weights rows (Rb x Hw) | a_row | the owner A cores | same |
| q tiles | q_row, q_col | Q cores | — |

Port cores and the two multicast injectors hold **communication roles only** (pull/send, read/multicast); no stage's computation runs on them.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_qr_block` (Q, mcast receiver) | `depth_q` | 2 | injector multicasts K-block k+1 while the core multiplies k (`shared_input_reuse`: double-buffer so the injector prefetches) |
| `cb_wqb_block` (Q) | `depth_q` | 2 | wq_b K-block k+1 in flight during compute of k; DM sweep `b3912789` rank 1 is batch 8 = one 8x2-tile K-block per barrier |
| `cb_q_out` (Q) | none (single block) | 1 block | written once per call |
| `cb_wk_block`, `cb_wp_block` (A, mcast receivers) | `depth_a` | 2 | injector multicasts the next K-block during compute |
| `cb_hidden_band` (A) | none — resident band | whole band (`rows_per_a_core·Kt_a`) | the band is pushed twice (k pass, w pass) without a second DRAM read |
| `cb_port_stage` (port) | `depth_port` | 2 entries | port reader pulls entry j+1 while the sender sends j |
| `cb_qr_stage`, `cb_wkwp_stage` (injectors) | `depth_q`, `depth_a` | 2 | DRAM read of round k+1 during multicast of round k |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Fabric packet payload (`ttnn.get_tt_fabric_max_payload_size_bytes()`, 14336 B prod.) | bytes per chain entry: k entry `4·2048` = 8192 B, w entry `Hw·2048` | `packets_per_entry = ceil(entry_bytes / payload)`; Phase 0 entries are ≤ 8 KiB → 1 packet | a packet larger than the router slot corrupts the neighbour's landing zone / hangs the sender |
| Multicast transfer size | bytes per multicast (DM sweep `6f5c20db`, `09753f04`: transfers above 16 KiB refused) | injector splits one K-block round into `ceil(round_bytes / 16384)` multicasts | not estimated; per-tile (2 KiB) multicasts measured 4-5x slower in the same sweep (`59183906`: 72.8 µs vs 16.9 µs) |
| `kb_a` must divide `Kt_a`, `kb_q` must divide `Kt_q` | K-block extents | largest divisor ≤ knob (Kimi 56→4, GLM 48→4; Q 48→8, 64→8) | ragged last K-block read past the operand |
| Resident hidden band | `rows_per_a_core · Kt_a · 2048 B` | ≤ A L1 budget (ledger); S=2560: 4·56·2 KiB = 448 KiB fits; otherwise raise `num_a_cores` | L1 overflow at program creation |
| Q in0 block | `depth_q · Rb · kb_q · 2048 B` | lower `kb_q` to the largest divisor fitting the Q budget (S=2560, Rb=20: kb_q 8 → 640 KiB fits) | L1 overflow |
| DEST (fp32, full-sync: 8 tiles) on A cores | output block per matmul pass: `rows_per_a_core x 4` (k), `x Hw` (w) | none at this layer — `matmul_block` subblocks internally; LayerNorm/combine walk ≤ 4 tiles per DEST window | — (helper-owned) |
| Global semaphore ids ≤ 16 per core | A core: 4 arrival counters + program sems; port: ready + 2 per fabric connection | declare op semaphores before `setup_fabric_connection` (blackhole-ccl-kernels.md: "Semaphore id N already in use") | id collision at program creation |
| Packet headers ≤ 12 per RISC | port sender | allocate all headers before the loop; Phase 0 uses ≤ 4 (ready + data ring) | header pool exhaustion |
| `kv_actual_global % 32 == 0` (contract) | rotation offset `o_t` is whole tiles | none (contract) | partial-tile rotation would split a cache tile-row across stripes |

### Regimes

Minimum data movement, named boundary **DRAM**: every input read once, q / weights / the cache window written once. Cross-device boundary **fabric**: each row's partial crosses each hop of its chain once (ring: (G-1)/2·B per link direction, line: up to (G-1)·B, B = r·128·2 + r·H·2).

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R0 concurrent-streams, row-relay RS** | **built** (Phase 0) | `variant == nope` and the Phase 0 SUPPORTED cell; every shape in INPUTS (S ∈ {128..2560}) | A: `rows_per_a_core x Kt_a` band, K-blocks of `kb_a`; Q: `Rb x kb_q` in0, `kb_q x q_cols_per_core` in1; entries of one row-part | DRAM: minimum (each tensor once; gamma/beta 16 KiB read only by cores holding a fin-k row). Fabric: minimum for a ring/line RS. NoC: qr multicast once to 64 cores, [wk\|wp] multicast once to the A cores, A→port pulls of the non-own rows (Kimi: 15 rows x 10 KiB per chip) | A band: one matmul init + reconfig per pass (2 passes per call: k, w) instead of per row; one multicast round handshake per K-block (`kb_a`, `kb_q`); one fused-inc packet per entry; one landing push per (part, direction) per call |
| R1 rope_hadamard | **built** (Refinement 1; `indexer_fused_rope.hpp`, RoPE folded into a K = 6 rotation matmul, constants multicast, see l1_ledger.md) — originally deferred; reachable: the fin-k block sequence has a slot between `ln_apply_block` and `cache_store_block`, Q cores gain `q_rope_rotate_block` after `q_matmul_block` | `variant == rope_hadamard` | Q: `q_cols_per_core % 4 == 0` (whole heads: Kimi/GLM 32 heads → 32 Q cores x 4 cols or 16 x 8; DeepSeek 64 x 4); k: the fin row (4 tiles) | adds cos/sin reads (Rb rows x 2 tiles per Q core, 1 tile-row x 2 tiles per fin-k core) and the 128x128 rotation (16 tiles bf16) read by every Q core and fin-k core | rotation tiles amortized over the core's whole column block |
| R2 weight_dtype bf16 | deferred — TARGET value; knob-turn: wk / wq_b CB page formats only | `weight_dtype == bfloat16` | same as R0 | +wq_b bytes x 1.88 (bf16 vs bf8) — DRAM bound rises accordingly | same |
| R3 `a_2d` (A split rows x kw_col with hidden multicast along columns) | deferred — under R0 the A chain ends before the Q stream (estimate below: ~19 µs vs ~23 µs), so A is off the critical path; R3 would also need a cross-core LayerNorm stats combine over the 4 k-column cores. Reachable: the entry/chain protocol is per tile-row-part and unchanged; only who computes a row's columns changes | when A becomes critical (measured) | 1 output tile per core, `kb_a` | same DRAM; NoC + hidden row multicast to 5 cores per row; op model 2D design: 59 cores 11.0 µs vs 20 cores 15.3 µs | — |
| R4 `a_ksplit` (split `hs_k` on chip + local combine before the chain) | deferred — same reason as R3; reachable: the combine is one more `kw_combine_block` input (a local partial in a landing slot) | when A is critical | `rows x (Kt_a/ksplit)` | same DRAM; adds (ksplit-1) x rows x 10 KiB local NoC per row | — |
| R5 sequential phases on the full grid (A on all cores, then Q) | rejected — superseded by R0: serializes A in front of Q (op model: A ≥ 11.0 µs on 59 cores + Q 23.1 µs ≈ 34 µs vs R0 ≈ 23-25 µs) | — | — | same DRAM | — |
| R6 per-core re-read of shared operands (qr by every Q core, [wk\|wp] by every A core) | rejected — stepping stone whose successor R0 builds directly: +31.5 MB (qr x 64) and +6.8 MB ([wk\|wp] x 20) on an op whose whole DRAM minimum is 10.6 MB | — | — | 3-4x the DRAM bytes | — |
| R7 q split by rows (bands) | rejected — re-reads wq_b per band (op model: 2 bands 31.1 µs, 4 bands 55 µs vs 23.1 µs) | — | — | +wq_b x (bands-1) | — |
| R8 q split by K | rejected — each core's partial is `Rb x Nq_t` tiles to combine; NoC traffic ≫ any saving (DRAM already minimal) | — | — | + (ksplit-1)·Rb·Nq_t tiles NoC | — |
| R9 direct multi-hop sends (no relay) | rejected — `fabric_ring_exchange` measured direct 1.1-1.7 µs slower than relay at every size (2-hop ready fence) | — | — | same fabric bytes, 2-hop fence | — |
| R10 k reduce-scattered to fixed rows `t·Rb` + second fabric shift of normalized rows to the stripe owner on rotated starts | rejected — superseded by R0's runtime-destination chains (one exchange; the shift costs a second fixed fabric round on every rotated call) | — | — | +1 fabric round (Rb x 4 bf8 tiles) on the boundary chip | — |
| R11 k all-reduce (today's RS by columns + all-gather) | rejected — two exchanges; TP-dedup means each rank needs only its stripe rows | — | — | + all-gather (G-1)·r·128·2 per rank | — |

Regime selection: only R0 is built; the selection predicate is the SUPPORTED gate in `validate()`. R0 is grid-independent (no regime switches with grid size), so no regime-pinned tests are needed beyond the golden matrix.

### Traffic ranking

Per chip, Kimi S=640, G=4 (bytes per tier; DRAM is the binding resource for every case, roofline.py):

| Candidate split | DRAM | Cross-core NoC | Fabric | Rank |
|-----------------|------|----------------|--------|------|
| **R0**: Q split by columns + qr multicast; A split by rows + [wk\|wp] multicast; k/w RS by row chains | 10.6 MB (minimum) | qr 0.49 MB x 1 tree, [wk\|wp] 0.36 MB x 1 tree, partial pulls 0.15 MB | (G-1)/2·B ring | **1 (chosen)** |
| R3 2D A (rows x cols, hidden multicast) | 10.6 MB | + hidden 2.3 MB multicast to 5 cores per row, LN stats gather | same | 2 (more NoC, same DRAM) |
| R4 A with on-chip K split | 10.6 MB | + (ksplit-1)·0.2 MB partial combine | same | 2 |
| Split the dependent `hs_k` across all cores (no rows split) | 10.6 MB | + up to (n-1)·0.2 MB partial combine (n = 56: 11 MB) | same | 4 |
| R7 Q by rows | 10.6 + 6.7·(bands-1) MB | — | same | 5 |
| R6 re-read shared operands | 49 MB | — | same | 6 |

Chosen: R0 — it is the cheapest-traffic split on every tier among those that keep LayerNorm row-local; the independent-axis preference was not needed as a tiebreaker. Occupancy is not the criterion: Q uses 64 cores because the op-model curve flattens there (65 cores 23.1 µs, 101 cores 25.6 µs), not because the grid has more.

### Split search (op model)

Commands (from the tt-metal root):

```
python3 .claude/tools/perf_calculator/op_model.py matmul 5 48 128 --fidelity HiFi2 --a-dtype bf16 --b-dtype bfp8_b --c-dtype bfp8_b --in0 dram,mcast --kb 2,4,8,16 --top 8
python3 .claude/tools/perf_calculator/op_model.py matmul 20 56 5 --fidelity HiFi2 --a-dtype bf16 --b-dtype bfp8_b --c-dtype bf16 --designs --c-mem l1 --kb 4,8,14 --top 8
python3 -c "import op_model as m; m.matmul(20,56,5,bands=4,cores_per_band=5,in0='mcast',in1='mcast',kb=4,a_noc=0,b_noc=1,c_mem='l1',a_dtype='bf16',b_dtype='bfp8_b',c_dtype='bf16')"   # (in .claude/tools/perf_calculator)
```

Q stream (`qr @ wq_b`, Kimi 5 x 48 x 128 tiles) shortlist:

| Rank | Cores | Bands | kb | in0 | n_assign | µs | DRAM LB | Compute LB |
|------|-------|-------|----|-----|----------|----|---------|------------|
| 1 | 65 (64 + sender) | 1 | 8 | mcast | bank_stride | 23.06 | 15.38 | 12.14 |
| 2 | 65 | 1 | 8 | mcast | bank_spread | 23.61 | 15.38 | 12.14 |
| 3 | 65 | 1 | 4 | mcast | bank_stride | 24.51 | 15.38 | 12.14 |
| 4 | 65 | 1 | 8 | mcast | contiguous | 25.00 | 15.38 | 12.14 |
| 6 | 101 | 1 | 8 | mcast | contiguous | 25.61 | 15.38 | — |

Curve (best µs per core count): 9 → 101.3, 17 → 51.9, 33 → 28.9, **65 → 23.1**, 101 → 25.6, 110 → 96.7 (dram in0). Phase 0 takes 64 Q cores + 1 qr injector, 1 band, `kb_q = 8`, contiguous columns (rank 4 is a tie with rank 1 within the 10% band; contiguous is the simpler kernel — bank_stride is a lamp). Per-core dispatch cost (~0.65 µs per core used, perf-calculator §"What a number can be used for") was weighed: 65 vs 101 cores is a tie on the curve, so the smaller core count is taken.

KW stream (`hidden @ [wk|wp]`, Kimi 20 x 56 x 5 tiles) shortlist (`--designs`, C in L1):

| Rank | Cores | Bands x cols | kb | in0 / in1 | µs | DRAM LB | Compute LB |
|------|-------|--------------|----|-----------|----|---------|------------|
| 1 | 59 | 9 x 5 | 4 | mcast / mcast | 11.01 | 5.08 | 4.25 |
| 4 | 47 | 7 x 5 | 4 | mcast / mcast | 11.15 | 5.08 | 4.25 |
| — | 20 | 4 x 5 (point eval) | 4 | mcast / mcast | 15.31 | 5.08 | 7.08 |

Curve: 23 → 13.9, 35 → 13.1, 47 → 11.15, 59 → 11.0. The chosen A layout (20 row bands x 1 core, all 5 columns, [wk|wp] multicast) is not expressible by the tool ("does not fit the grid": it lays bands in grid rows); the closest expressible point with identical per-core work and compute bound is the 20-core 4x5 design, 15.3 µs. The tool's rank 1 (2D, 59 cores) is regime R3, deferred because it needs a cross-core LayerNorm combine and A is off the critical path (estimate below). Disagreement with the byte ranking: the tool ranks R3 faster in isolation (it counts compute and multicast latency, which bytes do not); in the fused op the A stream runs concurrently with the 23 µs Q stream, so its 15 µs is hidden.

Phase 0 timeline estimate (Kimi, per chip, from the two tool results and the transport measurements of `fabric_ring_exchange`; rank only):

| Event | µs |
|-------|----|
| Q stream (qr multicast + wq_b stream + q write), 64 cores | ≈ 23 (op model) |
| A: k partial (wk multicast-bound, ~2/3 of 15.0) | ≈ 10 |
| A: w partial (rest of the [wk\|wp] multicast) | ≈ 15 |
| k chain, ≤ 2 hops (G=4 ring) after the k partial; ready fence already paid during the matmul | ≈ +3 → 13 |
| fin: LayerNorm + cache write | ≈ +1.5 → 15 |
| w chain + weights write | ≈ 18-19 |
| op end | ≈ max(23, 19) + launch ≈ 24-25 (target 27.5, roofline 20.6) |

### Block schedule

```cpp
// Q group (64 cores), every call
q_matmul_block();          // Rb x q_cols_per_core output, K in Kt_q/kb_q blocks; in0 = multicast qr block, in1 = own wq_b block
q_store_block();           // Rb x q_cols_per_core bf8 tiles → q pages (h·Rb+i)·4 + j

// A group (num_a_cores), every call; entries = this core's rows x {k, w}
read_positions_block();    // slot, kv_actual_global, valid_global from DRAM (each kernel its own copy)
kw_partial_block(k);       // band x 4 fp32 partial (pass 1 over the resident hidden band, in1 = wk multicast)
kw_send_block(k, START);   // pack bf16, post to the direction port
kw_partial_block(w);       // band x Hw fp32 partial (pass 2, same band re-pushed, in1 = weights_proj multicast)
kw_send_block(w, START);
kw_combine_block(k, RELAY);   // partial + upstream arrival (fp32 DEST) → bf16 → port
kw_combine_block(k, FIN);     // partial + fwd + bwd arrivals → fp32 sum in place
ln_stats_block();             // mean, rstd per row (fin-k rows)
ln_apply_block();             // (x-mean)·rstd·γ+β → bf8
cache_store_block();          // window-clamped, 4 tiles per fin-k row
kw_combine_block(w, RELAY);
kw_combine_block(w, FIN);     // → bf16 weights tiles
weights_store_block();

// Port cores (per direction x link), every call
ready_fence_block();       // send ready to the upstream peer, wait own ready (≥1), decrement
port_relay_block();        // for each expected post (role-derived count): pull the entry from the A core, one fabric packet with fused inc
port_rearm_block();        // re-arm mailbox and ready by subtracting what was consumed
```

| Operation | Block shape | Resident across it | Intended frequency of inits / multicast / barriers |
|-----------|-------------|--------------------|-----------------------------------------------------|
| `q_matmul_block` | out `Rb x q_cols_per_core`, K blocks `kb_q` | output block in DEST/interm across all K blocks | 1 matmul init per call; 1 multicast round (≤16 KiB transfers) + 1 handshake per K block; wq_b: 1 read barrier per K block (`kb_q·q_cols_per_core` tiles = DM sweep batch 8) |
| `q_store_block` | `Rb x q_cols_per_core` tiles | — | 1 write barrier per call (DM sweep `085af8da`: batch 10, NoC1) |
| `read_positions_block` | 3 x 4 B | values in a scratch page | 1 per kernel per call (`invalidate_l1_cache()` after the read, as `cache_dataflow_helpers.hpp:18-27`) |
| `kw_partial_block` | out `rows x 4` (k) / `rows x Hw` (w), K blocks `kb_a` | the hidden band (both passes) | 1 matmul init + 1 in1-format reconfig per pass (2 per call); 1 multicast round per K block; hidden: 1 read barrier per `kb_a·rows` tiles, band read from DRAM once |
| `kw_send_block` | one entry (4 or Hw tiles) | — | 1 pack per entry, 1 local mailbox NoC inc per entry; no barrier |
| `kw_combine_block` | one entry | fp32 partial | 1 eltwise init per role class per call; waits on the landing CB once per (part, direction) per call |
| `ln_stats_block`, `ln_apply_block` | `rows_fin_k x 4` tiles | gamma, beta, scaler, the fp32 row block | 1 init per phase per call (not per row) |
| `cache_store_block` | 4 tiles per fin-k row | — | 1 write barrier per call |
| `weights_store_block` | Hw tiles per fin-w row | — | 1 write barrier per call |
| `ready_fence_block` | header-only packet | — | 1 per port per call |
| `port_relay_block` | one entry = 1 packet | — | 1 fused write+inc per entry (blackhole-fabric rule 4: entries ≪ 8 packets, so every packet carries the inc); flush only before header/stage reuse (rule 3) |

Refinement 3 (`EARLY_K_RELAY`): the k RELAYs run right after the k STARTs, before `kw_partial_block(w)`, so a relay chip forwards k as soon as it lands instead of after its own w matmul; send order k STARTs, k RELAYs, w STARTs, w RELAYs (`for_each_send`). `cb_wp_block` is deepened so the weights_proj multicast is not held up by a relay cell waiting for its arrival.

Intended order on an A core (stall-shadow reorder): the **w partial is computed between posting the k starts and waiting for the k arrivals**, so the window in which this core waits for its upstream's k partial is filled with independent work. Legal because the w and k projections share only the read-only hidden band (no algebraic permission needed). No floating-point order changes. The relay/fin LayerNorm cannot start before its arrivals: LayerNorm is not linear, so nothing in it commutes with the sum.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| A starved of DRAM by Q | 20 A cores issue hidden reads while 64 Q cores saturate DRAM; with per-requestor fairness the hidden band may take ~3x its isolated 5.8 µs and push the k chain toward the Q end | gate the wq_b stream start on a "hidden band landed" semaphore from the A cores; or 33 Q cores (op model 28.9 µs) |
| [wk\|wp] multicast bound (DM `09753f04`: 15.0 µs for 358 KB) | A's critical path is the multicast, not compute (7 µs) | two injectors (wk and weights_proj on separate trees, concurrent) — `shared_input_reuse`: win grows with concurrent injectors |
| Grid synchronization: 64 Q cores | op-model curve ties 65 vs 101; per-core dispatch cost and multicast receiver count grow with cores | 48 or 101 Q cores |
| q column assignment | op-model rank 1 is `bank_stride` (23.06) vs contiguous (25.0) | `bank_stride` (columns n0, n0+8 per core) — **built** (Refinement 4, `Q_COL_MAP`; `bank_spread` measured 1.1 µs slower) |
| `kb_q` 8 vs 4, `kb_a` 4 vs 8 | ties in the op model; multicast rounds vs L1 | `kb_q` 4 **built** (Refinement 4; 2 / 3 / 6 / 8 / 12 / 16 measured slower or skewed); `kb_a` open |
| qr multicast NoC | NoC0 shares links with the NoC0 wq_b reads (DM sweep ranks NoC0 alone) | qr multicast on NoC1 (sweep: 20.7 vs 16.9 µs isolated) |
| Port placement | Phase 0 places ports in logical row 0 without probing (`fabric_ring_exchange` style); FAB rule 6 measured 48.5 vs 40.6 GB/s for the nearest cell — bandwidth effect, the payload here is latency-bound | probe-based nearest-eth placement (`fabric_all_gather` `probe_ethernet_cores` + `_worker_nearest_noc1`) |
| k and w entries as separate packets | in the aligned case (`o_t = 0`) both go to the same rank; two fused incs per row | one packet per row when `d_k == d_w` |
| Per-core runtime args | ~3 µs flat per call more than common args (perf_measure guidance) | move core-invariant args to common RT; merge core sets into rectangles (CoreRangeSet.merge) |
| Exchange dtype bf16 | precision floor met; fp32 would remove one rounding per relay hop | fp32 exchange (2x fabric bytes, still latency-bound) — only if the cache/weights tolerance is tight |
| Overlap: landing pushed per (part, direction) once all expected arrivals of that class landed | with `rows_per_a_core > 1` (S ≥ 2560) a core waits for its last row before combining the first | per-entry landing push |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| positions | uint32 | each kernel that needs them: `TensorAccessor` read of page 0 (4 B) of slot_idx / kv_actual_global / valid_global into its own scratch CB, `noc_async_read_barrier`, `invalidate_l1_cache()` | A reader also writes them into `cb_meta` for compute (compute reads via `read_tile_value`, cb_api.h:202); A writer and port reader read their own copies (one producer, one consumer per CB) |
| qr | bf16 tiles | qr injector reads `Rb x kb_q` tiles per K block (pages `i·Kt_q + k`) into `cb_qr_stage`, multicasts into `cb_qr_block` on the Q rectangle (`ttnn.Mcast` host + `McastArgs` kernel, ≤16 KiB transfers, NoC0) | receivers ack per round (helper handshake) |
| wq_b | bf8 tiles | each Q core reads its `kb_q x q_cols_per_core` block per K block, NoC0, one barrier per block | page `k·Nq_t + n` |
| q | bf8 tiles | Q compute packs bf8 into `cb_q_out`; writer writes page `(h·Rb + i)·4 + j` for column `n = 4h + j`, NoC1, one barrier per call | |
| hidden | bf16 tiles | each A core reads its band rows (`rows x Kt_a`) once, per K block into `cb_hidden_band`; after pass 1 the reader re-pushes the whole band without writing (credit only; the ring closed exactly at capacity) | |
| wk, weights_proj | bf8 / bf16 tiles | [wk\|wp] injector reads `kb_a x 4` wk tiles then (after all wk blocks) `kb_a x Hw` wp tiles per K block, multicasts into `cb_wk_block` / `cb_wp_block` on the A cores | wk stream first (k chain is the longer tail) |
| k/w partials | fp32 tiles (A compute runs with fp32 DEST) | `cb_k_partial`, `cb_w_partial` | |
| chain entry send | bf16 | compute packs the entry into `cb_kw_send`; A writer waits the entry, `noc_semaphore_inc` on the port's mailbox slot for this A core; port reader pulls from `A core noc_xy + cb_kw_send base + entry_offset` into `cb_port_stage` (NoC0); port sender (NoC1, fabric connection on its link) writes it to the **same logical core** on the neighbour chip at `landing_base(part, dir) + row_local·entry_bytes`, fused atomic inc on that core's `arrive_{part}_{dir}` global semaphore | landing CBs sit at the same L1 address on every chip (identical CB declaration order) |
| landing | bf16 | A writer (Refinement 3; was the reader, which is blocked in the multicast rounds while the first arrivals land) polls `arrive_{part}_{dir} ≥ expected_{part,dir}` (role-derived, may be 0) in one non-blocking loop with its entry posts and cache-row writes, then pushes the whole landing CB (credit only; the fabric wrote the bytes) and decrements the counter by `expected` | 4 landing CBs / 4 counters: (k, w) x (fwd, bwd) so the k chain never waits on w |
| fin k | fp32 → bf8 | combine in place in `cb_k_partial`, LayerNorm, pack bf8 into `cb_k_cache`; A writer writes 4 tiles per row at cache page `(b·T_local/32 + Lc/32)·4 + j` when the row's positions are in the window | b = slot·num_layers + layer_idx |
| fin w | fp32 DEST → bf16 | combine packs straight into `cb_weights_out` (pack into the destination); writer writes page `(m - t·Rb)·Hw + j` | |

### Chain roles (the Tensix-to-Tensix contract; one shared header used by every kernel)

All values read on device; `p = t` (this device's TP index), per-device RT; `G`, `sp`, `S_t`, `Rb`, topology CT.

| Quantity | Definition |
|----------|------------|
| boundary chip | `b = (kv / S) % sp`; rotation `o_t = (s == b) ? (kv % S) / 32 : 0` |
| k destination of row m | `d_k(m) = ((m + o_t) mod S_t) / Rb` (the stripe owner; equals helpers.cache_writes) |
| w destination of row m | `d_w(m) = m / Rb` |
| Linear (also Ring with G == 2) | `p < d`: dir FWD, START if `p == 0` else RELAY; `p > d`: dir BWD, START if `p == G-1` else RELAY; `p == d`: FIN expecting FWD iff `d > 0`, BWD iff `d < G-1` |
| Ring (G ≥ 3), both directions | `n_fwd(m) = (G - m % 2) / 2`, `n_bwd = G-1-n_fwd`; `df = (d - p) mod G`, `db = (p - d) mod G`; `1 ≤ df ≤ n_fwd`: FWD, START iff `df == n_fwd`; else BWD, START iff `db == n_bwd`; FIN expects FWD iff `n_fwd ≥ 1`, BWD iff `n_bwd ≥ 1` |
| RELAY in dir X | expects one arrival in `landing_{part}_X` (from `p-1` for FWD, `p+1` for BWD), sends to the next chip in X |
| entry send order on an A core | k STARTs (rows asc), w STARTs, k RELAYs, w RELAYs — `entry_offset` in `cb_kw_send` = cumulative tiles of earlier sends in this order |
| port (dir X, link l) expected posts | Σ over A cores `c` with `c % L == l` of entries whose role is START/RELAY in dir X |
| link of an A core | `c % L`; port (X, l) exists iff the chip has a neighbour in X |
| ready fence | port (Y, l) on chip p sends one header-only inc over its own connection to the `ready` global semaphore of port (−Y, l) on chip `p+Y` (the port that writes into p), then waits its own `ready ≥ 1` (sent by port (−Y, l) of `p+Y`, meaning that chip's previous call is finished and its landing CBs are free) before its first data packet, then subtracts 1 |

Position / cache math on a fin-k row m (mirrors helpers.rotated_chip_positions and cache_location; all in rows):

| Quantity | Formula |
|----------|---------|
| `update_idxt(s)` | `slab = kv / CG`; `s < b`: `(slab+1)·S`; `s == b`: `slab·S + kv % S`; `s > b`: `slab·S` |
| row position | `lr = update_idxt + 32·m`; `p = (lr / S)·CG + s·S + lr % S` (32 contiguous positions) |
| cache local row | `Lc = (p / CG)·w + p % w` |
| write predicate | `kv ≤ p` and `p < 32·ceil(valid / 32)` (whole tile-rows; everything else untouched) |

TARGET axes as regimes: `variant=rope_hadamard` is R1 (scheme-change on the Q column unit plus a fin-k stage); `weight_dtype=bfloat16` is R2 (knob-turn: CB formats); `fp32_dest_acc_en`, `sp_axis`, `topology`, `num_links` are Phase 0 (`sp_axis` only permutes which mesh coordinate is `s` and `t`; `topology` selects the role table; `num_links` sets the port count `2·L` and the A-core-to-link map).

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | Q: a `Rb x q_cols_per_core` column block; A: a `rows_per_a_core`-row band (all 4+Hw columns) and its 2 x rows chain entries; port: the entries of its (direction, link) |
| Grid | `gx x gy = compute_with_storage_grid_size()` (QB2/Galaxy Blackhole: 11 x 10). Row 0: port cores (`2·L` with two neighbours, fewer on line ends), qr injector, [wk\|wp] injector. Q rectangle `q_grid_x x q_grid_y` = 8 x 8 at x 0..7, y 1..8. A region: x 8..gx-1, y 1..gy-1 (27 cells); A cores = first `num_a_cores` cells in column-major order; multicast to them with the Mcast helper's receiver set (irregular mode when the count does not fill the rectangle). Every core set is built as merged rectangles. |
| Per-core work | Q: Kimi/GLM 2 columns, DeepSeek 4; A: `rows_per_a_core = ceil(S_t / num_a_cores)` (S ≤ 864: 1 row; S = 2560: 80 rows on 27 cores → 3 rows, last core 2) |
| Remainder | ragged last A core / Q core keeps nominal CB push counts and narrows reads/compute (blocking-model §2 ragged rule); all tile counts are `ceil` of a per-image extent (`S_t = S/32` exact by the `S % (32·G)` contract; `Nq_t = H·4`, `Hw = H/32` exact by `H % 32 == 0`) |

`num_q_cores = 64`, `num_a_cores = min(S_t, a_region_cells)` are host constants (single source); if the device grid is smaller, Q takes `min(64, cells - a_needs)` and the column split is recomputed. One regime, so no regime-selection function.

## Circular Buffers

Rows = `rows_per_a_core` (written `R`), `E = 4 + Hw`. Formats follow the DEST width (A compute always fp32 DEST; Q compute per `fp32_dest_acc_en`).

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_qr_stage` | 0 | 2048 | `depth_q·Rb·kb_q` | qr injector: spans q_row, kb_q; streams q_k | Float16_b | reader (injector) | reader (same kernel: multicast source) | call |
| `cb_qr_block` | 1 | 2048 | `depth_q·Rb·kb_q` | Q: spans q_row x kb_q; streams q_k | Float16_b | reader (Q; multicast receive credit) | compute | call |
| `cb_wqb_block` | 2 | 1088 | `depth_q·kb_q·q_cols_per_core` | spans kb_q x q_col; streams q_k | Bfp8_b | reader (Q) | compute | call |
| `cb_q_interm` | 3 | 2048 / 4096 | `Rb·q_cols_per_core` | K-block accumulation of the output block (num_k_blocks > 1; must not be the bf8 out) | Float16_b / Float32 | compute | compute | call |
| `cb_q_out` | 4 | 1088 | `Rb·q_cols_per_core` | whole output block | Bfp8_b | compute | writer (Q) | call |
| `cb_wkwp_stage` | 5 | 2048 | `depth_a·kb_a·max(4·1088/2048, Hw)` rounded up | injector staging for one wk or wp round | raw bytes | reader (injector) | reader (same kernel) | call |
| `cb_meta` | 6 | 32 | 1 | slot, kv, valid for compute | UInt32 | reader (A) | compute | call |
| `cb_meta_writer` | 7 | 32 | 1 | writer's own copy | UInt32 | writer (A) | writer (A) | call |
| `cb_hidden_band` | 8 | 2048 | `R·Kt_a` | resident band, spans a_row x hs_k (predicate: ledger bound) | Float16_b | reader (A) | compute | both passes |
| `cb_wk_block` | 9 | 1088 | `depth_a·kb_a·4` | spans kb_a x 4 | Bfp8_b | reader (A; multicast credit) | compute | pass 1 |
| `cb_wp_block` | 10 | 2048 | `depth_a·kb_a·Hw` | spans kb_a x Hw | Float16_b | reader (A; multicast credit) | compute | pass 2 |
| `cb_k_partial` | 11 | 4096 | `R·4` | k partial → in-place fin sum → in-place centered (fin rows) | Float32 | compute | compute | call |
| `cb_w_partial` | 12 | 4096 | `R·Hw` | w partial | Float32 | compute | compute | call |
| `cb_kw_send` | 13 | 2048 | `R·E` | every send entry of the call, no wrap | Float16_b | compute | writer (A) | call |
| `cb_landing_k_fwd` / `_k_bwd` | 14 / 15 | 2048 | `R·4` each | fabric landing, fixed offsets per row | Float16_b | writer (A; credit only) | compute | call |
| `cb_landing_w_fwd` / `_w_bwd` | 16 / 17 | 2048 | `R·Hw` each | same | Float16_b | writer (A; credit only) | compute | call |
| `cb_ln_stat` | 18 | 4096 | `R` | mean, then rstd (FIFO, disjoint) | Float32 | compute | compute | fin |
| `cb_k_sq` | 19 | 4096 | `R·4` | (x-mean)² for the variance reduce | Float32 | compute | compute | fin |
| `cb_gamma` / `cb_beta` | 20 / 21 | 2048 | 4 each | row-0-valid affine | Float16_b | reader (A) | compute | fin |
| `cb_reduce_scaler` | 22 | 2048 | 1 | 1/128 for REDUCE_ROW SUM | Float16_b | reader (A) | compute | call |
| `cb_k_cache` | 23 | 1088 | `R·4` | normalized k rows | Bfp8_b | compute | writer (A) | fin |
| `cb_weights_out` | 24 | 2048 | `R·Hw` | head weights | Float16_b | compute | writer (A) | fin |
| `cb_port_stage` | 25 | 2048 | `depth_port·4` | one k entry (largest) per slot | Float16_b | reader (port) | writer (port sender) | call |
| `cb_port_mailbox` | 26 | 16 | `ceil(num_a_cores / L)` | one uint32 post counter per served A core (remote incs) | UInt32 | A writers (remote NoC incs; not a CB handshake) | reader (port) | persistent, re-armed |
| `cb_port_meta` | 27 | 32 | 1 | port reader's positions | UInt32 | reader (port) | reader (port) | call |

`cb_port_mailbox` is an L1 region declared as a CB only to pin a same-address allocation; it carries counters, not CB credit, so its "producer" is the set of remote NoC incs and it never sees `push_back`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `q_matmul_block` | `Rb x q_cols_per_core`, `Kt_q/kb_q` K blocks | nope: raw `matmul_block_k` (row MOP), L1 accumulation to the end + one bf8 copy pass pushed per row group (Perf 1); rope_hadamard: `matmul_block` | `cb_qr_block` (`Rb·kb_q`/block), `cb_wqb_block` (`kb_q·cols`/block), popped per K block | `cb_q_out` (`Rb·cols`), `cb_q_interm` as interm | out pushed once |
| 2 | `q_store_block` | `Rb·cols` tiles | dataflow | `cb_q_out` | DRAM q | popped |
| 3 | `read_positions_block` | 3 words | dataflow | DRAM positions | `cb_meta` / own scratch | — |
| 4 | `kw_partial_block(k)` | `R x 4`, `Kt_a/kb_a` K blocks | yes (`matmul_block`) | `cb_hidden_band` (`R·kb_a`/block), `cb_wk_block` | `cb_k_partial` (`R·4`) | band fully popped; reader re-pushes it |
| 5 | `kw_send_block` | one entry | yes (`copy`) | `cb_k_partial`/`cb_w_partial` tiles of the entry (fp32) | `cb_kw_send` (entry tiles, bf16) | partial tiles of sent entries popped |
| 6 | `kw_partial_block(w)` | `R x Hw` | yes (`matmul_block`) | `cb_hidden_band` (re-pushed), `cb_wp_block` | `cb_w_partial` | band popped |
| 7 | `kw_combine_block(RELAY)` | one entry | yes (`eltwise_chain` / `add`) | partial (fp32) + landing (bf16) | `cb_kw_send` (bf16) | landing popped at end of call |
| 8 | `kw_combine_block(FIN, k)` | `R_fin_k x 4` | yes | `cb_k_partial` + `cb_landing_k_fwd` + `cb_landing_k_bwd` | `cb_k_partial` in place (fp32, real credit: pop then push) | holds fp32 sums |
| 9 | `ln_stats_block` | `R_fin_k x 4` → `R_fin_k x 1` | yes (`reduce`, `sub`, `square`, chain with `AddUnary`+`Rsqrt`) | `cb_k_partial`, `cb_reduce_scaler` | `cb_ln_stat` (mean, then rstd), `cb_k_partial` in place (centered), `cb_k_sq` | centered rows resident |
| 10 | `ln_apply_block` | `R_fin_k x 4` | yes (`mul` Col bcast, `mul`/`add` Row bcast) | `cb_k_partial`, `cb_ln_stat`, `cb_gamma`, `cb_beta` | `cb_k_cache` (bf8) | all fin CBs drained |
| 11 | `cache_store_block` | 4 tiles per fin-k row | dataflow | `cb_k_cache` | DRAM cache (predicate-gated) | popped (also when not written: nominal counts) |
| 12 | `kw_combine_block(FIN, w)` | `R_fin_w x Hw` | yes | `cb_w_partial` + `cb_landing_w_*` | `cb_weights_out` (bf16, pack into destination) | — |
| 13 | `weights_store_block` | `R_fin_w·Hw` | dataflow | `cb_weights_out` | DRAM weights | popped |
| 14 | `ready_fence_block`, `port_relay_block`, `port_rearm_block` | one packet / entry | dataflow (fabric) | `cb_port_stage`, `cb_port_mailbox` | fabric | mailbox and ready re-armed by subtraction |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| boot (Q, A compute) | raw_api | `compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out)` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:60` | first matmul's CBs | — | — | — |
| `q_matmul_block` | helper | `compute_kernel_lib::matmul_block` | `ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp:358` | `packer_l1_acc=true`, `LastBlockTarget::Out`, default policies; `MatmulBlockShape::of(...)` (`:160`) with block `Rb x q_cols_per_core`, `in0_block_k = kb_q`, `num_k_blocks = Kt_q/kb_q`; interm = `cb_q_interm` (num_k_blocks > 1, format = DEST width; `:247-252`) | `cb_qr_block`, `cb_wqb_block` | `cb_q_out` | block h x w, `kb_q`; subblocks left to the helper |
| `kw_partial_block` (k, w) | helper | `matmul_block` | `matmul_block_helpers.hpp:358` | two invocations per call, each over all K blocks: (hidden band, wk) → `cb_k_partial`, then (re-pushed band, wp) → `cb_w_partial`; `reconfig=INPUT_AND_OUTPUT` (in1 format bf8 → bf16 between them, `:125`) | `cb_hidden_band`, `cb_wk_block` / `cb_wp_block` | `cb_k_partial` / `cb_w_partial` (interm = out: fp32 SubblockMajor spill may share out, `:247-252`) | `R`, `kb_a` |
| `kw_send_block` | helper | `compute_kernel_lib::copy` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:113` | `IterationShape::tiles(entry_tiles)`; output bf16 | partial (fp32) | `cb_kw_send` | entry size |
| `kw_combine_block` | helper | `eltwise_chain` with `CopyTile` (partial, fp32 unpacked to DEST), `BinaryFpu<Add>` or binary-SFPU add of the bf16 arrival(s), `PackTile` | `eltwise/api/chain.hpp:620` (`CopyTile :554`, `BinaryFpu :568`, `PackTile :588`, `output(...)` with `DestAccumulation`/`L1Accumulation` `:442-452`, enums `:297-312`); convenience `add` `convenience.hpp:52` | sum in fp32 DEST; the fp32 partial must not pass through SrcA/SrcB (tf32) — unpack-to-dest fp32; **no `DestReuseBinary`** (`master.md` `tensix_all_reduce_compute`: dest-reuse round-trips a bf16 Src register) | partial, landing CBs | `cb_kw_send` / `cb_k_partial` / `cb_weights_out` | entry size |
| `ln_stats_block` mean / var | helper | `compute_kernel_lib::reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, ...>` | `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp:673`; `ReduceInputBlockShape` `:300` (`row(4, R_fin_k)`) | input policy keeps `cb_k_partial` resident (`WaitUpfrontNoPop`) for the mean; `PostReduceOp` = `AddUnary{eps}` + `Rsqrt` for the variance reduce (`:669`) | `cb_k_partial` / `cb_k_sq`, `cb_reduce_scaler` | `cb_ln_stat` | `R_fin_k` |
| centering, square | helper | `sub<…, input(cb_ln_stat, BroadcastDim::Col)>`, `square` | `convenience.hpp:61`, `:80`; `BroadcastDim` `chain.hpp:330` | `IterationShape::grid(R_fin_k, 4)` | `cb_k_partial`, `cb_ln_stat` | `cb_k_partial` (in place), `cb_k_sq` | `R_fin_k` |
| eps + rsqrt | helper | `AddUnary`, `Rsqrt` | `eltwise/unary/scalar.hpp:26`, `eltwise/unary/math.hpp:38` | eps as float bits (CT) | var | rstd | — |
| `ln_apply_block` | helper | `mul<…, input(cb_ln_stat, Col)>`, `mul<…, input(cb_gamma, Row)>`, `add<…, input(cb_beta, Row)>` (one chain where the helper allows two broadcast operands, else three passes in place) | `convenience.hpp:70`, `:52`; `input(..., BroadcastDim)` `chain.hpp:410-431` | `grid(R_fin_k, 4)`; final pack bf8 | `cb_k_partial`, `cb_ln_stat`, `cb_gamma`, `cb_beta` | `cb_k_cache` | `R_fin_k` |
| reduce scaler | helper | `dataflow_kernel_lib::prepare_reduce_scaler<cb_reduce_scaler, PoolType::SUM, ReduceDim::REDUCE_ROW>(dfb, 1.0f/128)` | `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp:70` | bf16 packed, pool-type-aware | — | `cb_reduce_scaler` | — |
| compute reads positions | raw_api | `read_tile_value(cb_meta, 0, i)` | `tt_metal/hw/inc/api/compute/cb_api.h:202` | mailbox-broadcast to MATH/PACK | `cb_meta` | — | — |
| qr / [wk\|wp] multicast | helper | `dataflow_kernel_lib::McastArgs` sender/receiver; host `ttnn.Mcast` | `ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp:310`; `mcast/host/mcast.hpp:96` (`McastConfig`), `:108` (`McastFixedSenderConfig`), `:131` (`Mcast`); Python binding `ttnn/cpp/ttnn-nanobind/mcast_host.cpp:55` | one channel per injector; `attach()` before fabric setup (semaphore ids) | `cb_qr_stage`, `cb_wkwp_stage` | `cb_qr_block`, `cb_wk_block`, `cb_wp_block` | bytes per round = K block |
| DRAM reads/writes | raw_api | `TensorAccessor` + `noc_async_read/write` | `tech_reports/tensor_accessor/tensor_accessor.md`; cache via `TensorAccessorArgs(cache.buffer())` (ND shard resolved by the accessor, as `update_padded_kv_cache` writer) | batch = DM sweep rank 1 | — | — | batch |
| position read | raw_api | pattern of `kv_cache_dataflow::read_metadata` | `ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/update_padded_kv_cache/device/kernels/dataflow/cache_dataflow_helpers.hpp:18-27` | copy the pattern (4 B read, barrier, `invalidate_l1_cache`) | — | own scratch | — |
| fabric send / ready | raw_api | `WorkerToFabricEdmSender::build_from_args`, `fabric_set_unicast_route(hdr, chip_id, mesh_id)`, `to_noc_fused_unicast_write_atomic_inc`, `to_noc_unicast_atomic_inc`, `send_current_slot_non_blocking`, host `ttnn.setup_fabric_connection` | `ttnn/ttnn/operations/examples/fabric_ring_exchange/kernels/port.cpp:129-237`; `fabric_reduce_scatter/program_descriptor_with_inline_kernels.py:362-575, 708`; `matmul_reduce_scatter_prefill/device/kernels/port_sender.cpp:129-197` | 2D routing by node id, one hop | `cb_port_stage` | remote landing | packets per entry |

**Helpers considered and rejected (raw_api rows):**

| Raw row | Candidate helper | Mismatch (file:line) | Why |
|---------|------------------|----------------------|-----|
| fabric send / ready | `dataflow_kernel_lib::ccl::FabricStreamSender` | `ttnn/cpp/ttnn/kernel_lib/ccl/ccl_helpers_dataflow.hpp:297-302` (`unicast_route(num_hops)` builds a **1D line** route) | the mesh runs FABRIC_2D_TORUS_XY and the examples route by destination node id (`fabric_set_unicast_route(hdr, chip_id, mesh_id)`); the implementer may use the helper only if its route type accepts a 2D node route |
| position read in compute | none in kernel_lib (`dfb_helpers_compute.hpp` exposes no value read) | — | `read_tile_value` is the compute API that distributes a value to all three TRISCs |
| DRAM tile reads | none: kernel_lib has no TensorAccessor tile-read helper (only `tilize_helpers_dataflow.hpp:28` `read_sticks_for_tilize`, row-major sticks) | `tilize_helpers_dataflow.hpp:28` | inputs are TILE |

Known helper gap (record, do not block): `matmul_block`'s packer L1 accumulation restarts per invocation (`matmul_block_helpers.inl:414` `llk_pack_reconfig_l1_acc(block == 0 ? 0 : 1)`), so k and w cannot be two per-K-block invocations accumulating into one region; the design therefore runs **two whole-K invocations over a resident hidden band** instead.

## Broadcast Verification

| Phase | Op | CB_A Valid Region | CB_B Valid Region | Broadcast Dim |
|-------|-----|-------------------|-------------------|---------------|
| kw_combine | add | `cb_k_partial` / `cb_w_partial` All | `cb_landing_*` All | None |
| ln center | sub | `cb_k_partial` All | `cb_ln_stat` Col0 (REDUCE_ROW out) | Col |
| ln scale | mul | `cb_k_partial` All | `cb_ln_stat` Col0 | Col |
| ln gamma | mul | All | `cb_gamma` Row0 (1D [128]) | Row |
| ln beta | add | All | `cb_beta` Row0 | Row |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Rotated start (`kv % S ≠ 0` on the boundary chip) moves k rows to other ranks | the k stripe owner of row m is `((m + o_t) mod S_t)/Rb`, not `m/Rb`; weights stay fixed. Chunk 2 of every golden cell is rotated (`o_t = S_t - 2`) | runtime-destination chains (role table) computed on device from kv; k and w are separate entries with separate landing CBs/counters |
| Positions frozen in a trace | test_regression::test_trace_replay rewrites the three tensors between replays | every kernel reads them from DRAM each call with `invalidate_l1_cache()`; `layer_idx`, `num_layers`, addresses in common RT args; nothing position-derived in CT args or the hash |
| Cache stray writes | every non-window cache element must stay bit-identical | writer computes the window predicate per tile-row and skips (still pops) rows outside `[kv, ceil32(valid))` |
| Global semaphores not at their initial value after a call | next call deadlocks or lands early | re-arm by subtracting what was consumed, never storing 0 (blackhole-ccl-kernels.md); semaphores created once per (mesh, core sets) with one `synchronize_device`, cached at module level; first call is untraced |
| `generic_op` hash collision | programs differing only in per-core RT layout collide and hang (`fabric_ring_exchange/README.md:98-103`) | set `program.custom_program_hash` from (shapes, dtypes, G, sp, topology, L, fidelity, fp32, grid layout, eps) |
| bf8 matmul output with K-blocking | spilling K-block partials into a bf8 out CB rounds every block | separate `cb_q_interm` in the DEST-width format + `packer_l1_acc`, final pack to bf8 |
| fp32 partial through SrcA | FPU binary unpack truncates fp32 to tf32 | partial enters DEST via fp32 unpack-to-dest copy (`UnpackToDestFp32` on `cb_k_partial`, `cb_w_partial`); arrivals bf16 are exact in DEST |
| A compute precision | the cross-device adds and LayerNorm must be fp32 even when the caller passes `fp32_dest_acc_en=False` | A compute kernel always uses `fp32_dest_acc_en=True` (precision floor allows going above); Q compute uses the caller's setting |
| Landing addresses differ across chips | the fabric writes to `landing_base` computed on the sender | identical CB declaration order on every chip; peers addressed by the same logical core coordinates |
| Port deadlock on Linear ends | a line-end chip has one neighbour | ports exist only for existing neighbours; each port both sends one ready and waits one ready per call; expected posts may be 0 |
| Head-of-line blocking at a port | a relay entry of one A core is posted late | port polls its A cores' mailbox counters round-robin, serving whichever is posted |
| Hidden band re-push | a second DRAM read would add 2.3 MB | reader re-pushes the band without writing after compute popped it; capacity = band exactly so the ring closes (blocking-model §2 ring-wrap rule) |
| L1 budget at S=2560 | Rb = 20 grows the Q in0 block and the A band | clamps in Mechanism caps (`kb_q`, `num_a_cores`); ledger total stated per knob |
| Dispatch-bound calls | one CoreRange per core makes the dispatcher write binaries core by core | build core sets as merged rectangles; common RT args for addresses |
