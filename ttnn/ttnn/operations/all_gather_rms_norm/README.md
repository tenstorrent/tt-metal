# all_gather_rms_norm

## What it computes

A fused all-gather plus RMSNorm (or LayerNorm) across one axis of a 2D device mesh. Each device holds a slice `x[p]` of
shape `(..., M, W_local)` of a hidden dim that is split across the `G` devices of a `cluster_axis` group. Every member
of the group returns the same normalized full row, with `W = G·W_local`:

```
full = concat_p x[p]                                              (..., M, W)
rms_norm:   out = full / sqrt(mean_w(full²) + eps) · gamma
layer_norm: out = (full − mean_w(full)) / sqrt(var_w(full) + eps) · gamma + beta    (biased 1/W variance)
```

- **Input**: TILE layout, rank 2–4, float32 / bfloat16 / bfloat8_b. DRAM interleaved, or L1 HEIGHT_SHARDED /
  WIDTH_SHARDED, with the same per-device shape on every chip.
- **gamma / beta**: full-W, replicated on every device, interleaved. TILE `(1,1,1,W)` or ROW_MAJOR sticks
  `(1,1,ceil(W/32),32)`, in float32 or bfloat16. beta is accepted only with `norm_type="layer_norm"` and only together
  with gamma, in gamma's dtype and layout.
- **Output**: per device `(..., M, W)` in the input dtype and TILE layout. Slice `p` occupies columns
  `[p·W_local, (p+1)·W_local)`. The output can be DRAM or L1 interleaved, or an L1 HEIGHT / WIDTH shard spec of the
  gathered shape. A preallocated `output_tensor` is accepted.

Groups along the other mesh axis run independently. The op replaces "all-gather, then norm" on the tensor-parallel axis
of DeepSeek-V3 / Kimi K3 / GLM MLA:
- the q_a latent RMSNorm: 640 × 384 per chip, 640 × 1536 out;
- the indexer-k LayerNorm with gamma and beta: 640 × 32 per chip, one tile per slice, 640 × 128 out (the ledger case);
- the hidden-size norm before the dense FFN: 640 × 1792 per chip.

The production group is G = 4 on a ring under `FABRIC_2D_TORUS_XY` with 2 links.

## API

<!-- generated:api -->
```python
ttnn.operations.all_gather_rms_norm.all_gather_rms_norm(input_tensor: 'ttnn.Tensor', *, cluster_axis: 'int', gamma: 'Optional[ttnn.Tensor]' = None, beta: 'Optional[ttnn.Tensor]' = None, norm_type: 'str' = 'rms_norm', epsilon: 'float' = 1e-06, topology=Topology.Linear, num_links: 'Optional[int]' = None, compute_kernel_config: 'Optional[ttnn.ComputeConfigDescriptor]' = None, memory_config: 'Optional[ttnn.MemoryConfig]' = None, output_tensor: 'Optional[ttnn.Tensor]' = None) -> 'ttnn.Tensor'
```

Default `compute_kernel_config` (`default_compute_kernel_config()`): `math_fidelity=HiFi4`, `fp32_dest_acc_en=True`, `math_approx_mode=False`, `dst_full_sync_en=False`, `bfp8_pack_precise=False`.
<!-- /generated:api -->

## Support

<!-- generated:support -->
| Axis | Supported values |
|---|---|
| `dtype` | `FLOAT32`, `BFLOAT16`, `BFLOAT8_B` |
| `fp32_dest_acc_en` | `True`, `False` |
| `layout` | `TILE` |
| `alignment` (derived from the input shapes) | `tile_aligned`, `w_non_aligned`, `h_non_aligned` |
| `rank` (derived from the input shapes) | `2`, `3`, `4` |
| `gamma_mode` | `gamma`, `no_gamma` |
| `gamma_dtype` | `FLOAT32`, `BFLOAT16`, `none` |
| `gamma_layout` | `TILE`, `ROW_MAJOR`, `none` |
| `norm_type` | `rms_norm`, `layer_norm` |
| `beta_mode` | `beta`, `no_beta` |
| `memory_layout` | `INTERLEAVED`, `HEIGHT_SHARDED`, `WIDTH_SHARDED` |
| `output_placement` | `dram_interleaved`, `l1_interleaved`, `l1_sharded` |
| `cluster_axis` | `0`, `1` |
| `topology` | `Linear`, `Ring` |
| `num_links` | `1`, `2` |

Excluded combinations:
- `dtype=FLOAT32`, `fp32_dest_acc_en=False`
- `dtype=BFLOAT8_B`, `alignment=w_non_aligned`

`validate()` raises `NotImplementedError` for any input outside this table.
<!-- /generated:support -->

## Performance

<!-- generated:performance -->
Device kernel time (excludes host dispatch), median of k runs; the last measurement of the current op version per case and board from `optimization_ledger.json`, which lists every case the op was optimized on.

| Case | Inputs | Config | Median ns | SOL ns | % of SOL | Board | Date |
|---|---|---|---|---|---|---|---|
| indexer_k_640x32 | 1x1x640x32 | dtype=BFLOAT16, fp32_dest_acc_en=False, layout=TILE, gamma_mode=gamma, gamma_dtype=BFLOAT16, gamma_layout=TILE, norm_type=layer_norm, beta_mode=beta, memory_layout=INTERLEAVED, output_placement=dram_interleaved, cluster_axis=1, topology=Ring, num_links=2, epsilon=1e-06, math_approx_mode=False, math_fidelity=HiFi2 | 9286 | — | — | blackhole, 11x10 cores, 8 DRAM ch | 2026-11-28 |
<!-- /generated:performance -->

## How it works

One `ttnn.generic_op` (one `MeshProgramDescriptor`, built in `all_gather_rms_norm_program_descriptor.py`) runs on every
chip. Each chip has two kinds of core:

- **Port cores**: 2·`num_links` per chip, one per (direction, link), each placed next to its Ethernet core. Each runs
  `all_gather_rms_norm_port_reader.cpp` (NCRISC) and `all_gather_rms_norm_port_sender.cpp` (BRISC, fabric). The link-0
  port of each direction is also a **hub** that holds the stats table.
- **Workers**: every other core, or the input's shard cores when the input is sharded. Each runs
  `all_gather_rms_norm_reader.cpp`, `all_gather_rms_norm_compute.cpp` and `all_gather_rms_norm_writer.cpp`.

The op has two schemes. The host picks one per call; the general one is described first.

### General scheme: stats first, then gather the normalized slices

1. **Work split.** The `R` tile-rows of the local slice are split over row-groups. Each row-group has `k` W-members,
   chosen by `select_split` with cost `rows·(slice + ceil(G·k/32))`. `k` is capped so that `P = G·k ≤ 128` partitions
   and the stats table fits 256 KiB.
   - WIDTH_SHARDED: `k` is the shard count, and the members pre-combine their rows on a row owner.
   - HEIGHT_SHARDED: `k = 1`, and `cb_x` sits zero-copy on the shard.
   - x stays resident in `cb_x` for the whole call, because the normalize needs it after the stats round.
2. **Local stats** (compute):
   - RMS: Σx² is accumulated in DEST, then a row reduce.
   - LayerNorm: shifted sums per row — the mean `m`, the shift `K`, and `T = Σ(x − K)²`.
   - Each stat is packed as a Float32 tile into `cb_partial`. The writer extracts column 0 into 128 B fp32 records
     and writes them into both hubs' stats tables.
3. **Stats round** (hubs).
   - Each hub sends the chip's slot to the next chip.
   - On a 4-chip 2D ring, each chip also sends its slot straight to the ring-opposite chip as a 2-hop unicast on link 1
     (`STATS_DIRECT_FAR = 1`, `STATS_FAR_LINK = 1`).
   - Each hub multicasts each slot as it completes into the workers' `cb_stats_table`, with a per-slot ready count.
     The multicast covers only the active workers' bounding box (`STATS_MC_ACTIVE = 1`).
   - Workers place each slot's records as they land (progressive gather).
4. **Combine + normalize** (compute). Each worker combines all `P` partitions of its own rows; no second round is
   needed.
   - LayerNorm uses a one-pass exact combine against the own shift: `d = Σn_j(m_j − c)/W`, then
     `M2 = Σ[T_j − n_j(m_j − K_j)² + n_j(m_j − c)²] − W·d²`.
   - Under 16-bit DEST with one gather tile and one tile-column, the combine and the normalize
     `((x − K) − d)·rstd·γ + β` run in one DEST window and one SFPU pass. `d` and `rstd` are column-broadcast with an
     SFPI lane rotate.
   - The result goes to `cb_out_block`.
5. **Bulk all-gather** (ports).
   - Workers write their normalized pages to the own output pages. Where a lane's own entry fits the port CB, workers
     also write them straight into the ports' `cb_port_chunks` packet slots (`STAGE_DIRECT = 1`). Otherwise they go
     to `cb_stage` chunk homes.
   - The port sender scatter-writes up to `SCATTER_RUNS = 4` destination-contiguous runs per packet directly into the
     peers' final output pages. No receive-side kernel touches them.
   - Interleaved lanes are DRAM banks per link. `LANE_BLOCK = 1` uses contiguous bank blocks when that balances the own
     entry over both links.
   - The far chip on a 4-chip ring:
     - For unbalanced slots (< 64 tiles), each own packet is sent a second time as a 2-hop unicast to that chip
       (`BULK_FAR = 1`).
     - Balanced slots keep the store-and-forward relay, which reads the forwarded pages back from the local output.
       This was measured faster for those slots.
   - Arrival counters are incremented every `INC_EVERY = 8` packets and on each entry's last packet.
   - Each counter returns to 0 at the end of every call, so the program can be traced.
6. **Unaligned `W_local`** (not a multiple of 32): the normalized padded slices are gathered into a slot-contiguous DRAM
   staging scratch. Each chip then assembles its own output tiles by element-shifted copies.

Port knobs: `BATCH_CHUNKS = 4` packets per port-CB batch (`cb_port_chunks` = 2 batches), and `READ_DEPTH = 4` packets
with reads in flight, each with its own transaction id and pushed as soon as its reads land (`EAGER_PUSH = 1`). Packet
descriptors go from the port reader to the sender through `cb_port_desc`. All knobs are module constants that can be
overridden with `AGRN_<NAME>` environment variables.

### Gather-first scheme (`AGRN_GF`, the ledger case)

**Selection.** `GF = 1` replaces the general scheme when all of the following hold:
- LayerNorm with 16-bit DEST;
- `k = 1` and one gather tile;
- interleaved, tile-aligned input and output;
- a 4-chip 2D ring with the direct far route and an unbalanced far slot;
- at least 2 links and `R ≥ L`;
- `G·active ≤` the worker count.

**Raw x over the fabric.**
- At kernel start, each port reader reads its lane's raw x tile-rows of the own slice into `cb_port_chunks`.
- After the fence, the sender scatters them, `GF_PACK = 4` tiles per packet and one tile per chunk, directly into
  `cb_x` of the destination workers on the near peer and on the far chip.
- This runs in parallel with the stats round.

**Every chip normalizes all G slices.**
- On the ledger case (640×32, `R = 20`, `Wlt = 1`, 11×10 grid, 4 port cores), 20 workers take the own slice, one tile
  each.
- Three full-width rectangles of 20 workers (11 × 2 cores each) take the three remote slices.
- Each sending link increments a notifier counter on the receiving chip's (fwd, 1) port. That port wakes a slice's
  whole rectangle with one multicast.

**Remote-slice workers** run no local stats.
- The reader writes a one-hot selector into `cb_ln_shift`, and compute picks the slice's shift exactly out of the
  gathered row means (`K == m` bit for bit under 16-bit DEST).
- Compute runs the combine before x lands and holds `rstd` and `−d·rstd` in DEST as raw 16-bit halves. It normalizes
  when x arrives, with the same expression as the own-slice path, so the output is bit-identical.

**Output.** Every output page is written locally by its worker's writer. There is no bulk of normalized pages and no
own-entry staging.

**Other paths on this case.**
- The writer loads the 1.0 scaler and the γ / β slices, which keeps the reader free for the early raw-x landing.
- Local stats (m and T) run in one SFPU body in one DEST window.
- The stats table carries 2 stats per row, because K is dropped under 16-bit DEST.

**Why it is fast.** On the ledger case the call is about 9.3 µs on the fastest chip and 9.85 µs on the slowest (the
general scheme measured 25.6 µs on the same case). The work is latency-bound, not bandwidth-bound: each chip moves
40 KB of raw x and normalizes 80 tiles. With gather-first, the raw exchange, the stats round (~2 µs of fixed fabric and
NoC latency) and the combine overlap, and only the final normalize waits for remote x to land.
- In the last zone timeline, the stats are seen at ~5.9 µs, the raw slices land at 6.0, 7.6 and 7.95 µs, and the last
  page is written at 9.36 µs.
- The ledger records no SOL figure for this case. The golden suite's roofline for this shape is 0.6 µs. That roofline
  counts only DRAM and link bytes and excludes fence and handshake latency, which dominate a 20-tile slice.

## Limits and remaining headroom

**Not supported:**

| Case | Status | Reason |
|---|---|---|
| float32 input with `fp32_dest_acc_en=False` | Structural | Excluded by the precision convention. |
| bfloat8_b with a non-tile-aligned `W_local` | Structural | The element-shifted assembly cannot address 16-datum shared-exponent blocks. |
| ROW_MAJOR input | Not built | |
| BLOCK_SHARDED input | Not built | |
| L1 interleaved input | Not built | |
| DRAM-sharded input | Not built | |
| Sharded gamma / beta | Not built | |

**Capacity limits.** x stays resident per worker across the stats round, and a row-windowed stats round is not built.
The op raises `RuntimeError` in these cases:
- a worker's block does not fit L1;
- the stats table exceeds 256 KiB on a hub;
- there are too few free cores for the port cores.

**Topology limits.**
- `num_links` cannot exceed the usable links per hop.
- Ring needs a wrap link on the chosen axis.

**Scheme coverage.**
- **Gather-first** is used only on the configuration listed under "How it works". Every other cell runs the general
  stats-first scheme. Gather-first is untested on wide shapes, where every chip would normalize G× the tiles.
- **One-pass combine + normalize** exists only for 16-bit DEST with one tile-column per member:
  - fp32 DEST cannot hold its 7 DEST tiles (half-sync fp32 DEST holds 4);
  - members with more than one tile-column keep a separate combine chain.

**Precision.**
- The ledger case measures PCC 0.999995 and rel RMS 0.0034 (limits 0.999 / 0.015).
- The RMS path has a small systematic low bias: median ratio 0.9969 in bf16, 0.9985 in fp32. It comes from tf32
  operand truncation in the FPU `x·inv·γ` multiply. LayerNorm normalizes in SFPU fp32 and sits at 0.9998.
- Every precision-baseline case passes its tolerance with 2.5–5× margin on rel RMS.

**Remaining headroom on the ledger case** (`indexer_k_640x32`, 9.29 / 9.85 µs fastest / slowest chip; no SOL figure
in the ledger, so there is no SOL gap to report):
- **Far-direction ports.** These ports carry both the near and the far raw traffic, about twice the bytes of the other
  direction. This is also why the fastest-to-slowest spread grew to ~0.57 µs. The named next lever is relaying half of
  the far slice through the other direction; it is not built.
- **Stats round.** About 2 µs is fixed fabric / NoC latency. These were tried without success:
  - fence-free stats: flat;
  - half-slot sends: +0.28 µs;
  - 1280 B packets: +0.29 µs;
  - CPU record placement: +1.0 µs.

  A fabric packet cannot carry a NoC multicast write. Only payload size is left (≤ 0.22 µs for a half slot).
- **Own hand-off.** A parked patch (per-packet readiness, flushed writes, early rstd wait) was null in combination
  with the other changes (−0.17 µs, inside noise).
- **Fabric multicast** of the far slice measured equal within noise or slower than the 2-hop duplicate (+0.23 µs on
  top of merged runs).

## Testing

<!-- generated:testing -->
```bash
scripts/run_safe_pytest.sh eval/golden_tests/all_gather_rms_norm/   # golden suite
python3 -m eval.ledger measure all_gather_rms_norm                  # re-measure the ledger cases
```
<!-- /generated:testing -->
