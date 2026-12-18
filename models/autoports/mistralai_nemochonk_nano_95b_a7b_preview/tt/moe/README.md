# Latent shortcut MoE (tt/moe)

Math: ARCH.md §5. TP=4 split: DESIGN.md. Results and open items are at the end of this file.

## Expert weight layout (decode and prefill share it)

Each chip holds its 1/4 hidden slice of every routed expert: hidden units `chip*1024 .. +1024`, which is 32 hidden
tiles `h`. A **unit** (e, h) is 48 contiguous tiles:

- 24 w1 tiles: `W1_e[h rows, k=0..23]`, shape [N=hidden, K=latent];
- then 24 w2 tiles: `W2_e[n=0..23, h cols]`, shape [N=latent, K=hidden].

Tiles are stored [N, K], in checkpoint orientation, and used with in1 transpose. The format is bfp8_b (1088 B per
tile). bfp8_b holds MXFP4 e2m1 values exactly, which was verified on the host. bfp4_b is also supported but is
lossy, with about 8.6% relative error per tile.

Bank `b` (0..7) holds hidden tiles 4b..4b+3, so its 4 units are contiguous. Expert e is at
`base + e*expert_stride + j*unit_bytes` in bank b:

- `unit_bytes` = 52,224 B;
- `expert_stride` = 4 × 52,224 = 208,896 B for bfp8;
- one layer is 855.6 MB per chip.

The device tensor is a ROW_MAJOR uint32 tensor `[512*8, expert_stride/4]` per chip, with row `r = e*8 + b`. In an
interleaved DRAM buffer, page r sits in bank r%8, so its row r//8 = e is at `e*expert_stride` in bank b. Streamer
jobs therefore address expert e as `base + e*stride` in the bank they read.

Host conversion uses `tt/moe/layout.py` and `tt/moe/bfp.py`. `bfp.py` is a vectorized port of tt-metal's
`row_scalar` packer: RNE, a shared exponent per 16-element face row. Its output matches the C++ packer bit for bit
(`tests/test_moe_bfp_host.py`).

- Run it with `python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.moe.layout --blocks all --threads 6`.
- It writes `cache/moe_experts_bfp8/bNN_c{chip}.bin`.
- It is resumable per block: each file is written to `.tmp` and renamed when complete.
- One block takes 86 s at 8 threads with 6 GB RSS. All 28 MoE blocks took about 1 h with 2 processes.
- `prepare_moe_weights` converts a missing block on demand.

## Decode stage interfaces (reusable headers, explicit CB ids and runtime args)

### `kernels/expert_stage.hpp`: routed experts

- **NCRISC** `nemo_moe::expert_reader<cb_w, tile_bytes, pkt_tiles, cb_w_tiles, U>(bank, w_base, unit_off, expert_stride, ids, ne)`
  - Streams the worker's U units of each selected expert from its bank.
  - Keeps 2 experts in flight, using NoC transaction ids 1 and 2.
  - Uses one-packet-with-state reads of pkt_tiles×tile_bytes (≤ 16 KB).
  - `ids` is an L1 pointer to the route record.
- **TRISC** `nemo_moe::expert_compute<cb_x, cb_w, cb_route, cb_a, cb_y, U>(ne)`
  - For each expert, per unit:
    - `a = w_e * relu(16 tanh(x W1_h^T / 16))^2` (custom_mm, Compact DEST layout, SFPU activation, routing weight folded in);
    - then `y += a W2_h^T`.
  - y is a [1,768] fp32 partial in 24 [1,32] tiles. DEST accumulates over the U units; the packer L1-accumulates over experts.
  - `cb_x` holds 24 bf16 [1,32] tiles and is not popped. `cb_route` holds 1 page and is not popped. `cb_y` is pushed once.
  - Define `NEMO_MOE_ACT_RND` to round `a` to 6 explicit mantissa bits before LoFi (see Accuracy).
- **Route record** (128 B, L1): uint32 `ids[16]`, then fp32 `wts[16]`.
- **Workers:** 8 banks × W workers. Worker (b, j) owns hidden tiles `4b + jU .. 4b + jU + U - 1`, with U = 4/W.
  `expert_op.worker_cores(mesh, noc, W)` picks the bank's optimal core and its nearest free neighbours.

### `kernels/router_stage.hpp`: router

- **TRISC** `router_scores<cb_logit, cb_bias, cb_p, cb_key>(n_tiles)`:
  - takes fp32 logits (unpack-to-dest fp32);
  - computes sigmoid (exact SFPU) and `key = p + bias`;
  - packs fp32 `p` and `key`.
- **DM, integer only** (the RISC-V cores have no FPU):
  - `router_local_topk(keys, p, n, id_base, cand)` writes a candidate record: top-10 by order-preserving key bits,
    ties to the lower id, NaN treated as +inf. The record is 48 words: `ord[16] | id[16] | pbits[16]`.
  - `router_finalize(cands, n_rec, route)` takes the top-10 over the candidate records and writes the route record
    with weights `p/sum*3.16` (softfloat).
- **TP use:** each chip scores its 128 experts (gate column split) and makes one candidate record. The records
  (192 B each) are all-gathered, and every chip runs `router_finalize` on the 4 records. This is exactly the global
  top-10. The multicast of the route record to the expert workers belongs to the fused program.

### `kernels/combine_stage.hpp`: combine

- **TRISC** `combine_local<cb_part, cb_out>(n)`: sums n worker partials. The [768] vector is viewed as one 32x32
  fp32 tile, with face 4 zero.
- **TRISC** `combine_chips_norm<cb_chips, cb_r, cb_sq, cb_s, cb_scaler, cb_g, cb_rn>(n_chips)`:
  - sums the 4 chip partials in chip order (so every chip gets the same bits);
  - applies RMSNorm (eps 1e-5) × routed_expert_norm weight;
  - outputs bf16 `rn` [768]: the up-proj input (192 per chip after the row split).

The fused framework moves the partials between chips. The test stands in for that with a reader that assembles
`cb_chips`.

## Prefill API (`tt/moe/prefill.py`)

```python
w = prepare_moe_weights(mesh, block, fmt="bfp8", fidelity="hifi2")   # cached on disk (layout files + common.cached)
z = moe_prefill(w, g, u)    # g, u replicated bf16 [1,1,T,3072], T % 32 == 0
                            # -> per-chip partial [1,1,T,3072] bf16 = routed + shared, before the block's all-reduce
```

The routed-latent all-reduce happens inside `moe_prefill`. Steps:

1. **Router** on device: fp32 logits with HiFi4; the gate is replicated.
2. **Routing on the host:** sigmoid, then + bias, then a stable top-10 with ties to the lower index, then weights.
   The host then builds an expert-sorted row plan; each expert's rows are padded to 32.
3. **Gather:** `x = u W_down^T` is computed and its rows are gathered into expert order (`ttnn.embedding`).
4. **Experts:** one `generic_op` (`kernels/prefill_experts_{reader,compute,writer}.cpp`).
   - It is expert-parallel over all worker cores and reads the decode layout.
   - Each work entry covers ≤ 8 row tiles of one expert.
   - Entries are balanced over cores with LPT.
   - The output is bf16 `Y_g` [Npad, 768], this chip's partial.
5. **Combine:**
   - multiply by the row weights (fp32);
   - gather back slot-major (embedding);
   - sum the 10 slots;
   - all-reduce (fp32);
   - RMSNorm;
   - `mesh_partition` to 192 latent per chip;
   - multiply by the row-split W_up.
6. **Shared expert:** W1s column-split, then relu(16tanh)^2, then W2s row-split, both bfp8 as in `glue.DenseFFN`.

## Tools

`kcheck.py` compile-checks a kernel offline with the JIT's compiler command (compute: 3 TRISCs; ncrisc/brisc), no
device: `python tt/moe/kcheck.py compute K.cpp --ct 0,1,2`. A TensorAccessorArgs of an interleaved DRAM tensor is
`2,PAGE_BYTES`. A kernel compile error on device is a TT_THROW, which makes devjob.sh reset the boards.

## Results

Decode expert stage, block 3, 10 random experts, real weights, standalone generic_op, trace of 200 ops:

| variant | us/op | GB/s per chip | floor (16.71 MB / 512 GB/s) |
|---|---|---|---|
| NOC0, 4 workers/bank (U=1) | 51.4-51.8 | 325 | 32.6 us |
| NOC1, 4 workers/bank | 59.1 | 283 | |
| NOC0, 2 workers/bank (U=2) | 54.5 | 307 | |
| NOC0, 1 worker/bank (U=4) | 55.9 | 299 | |
| NOC0, 4/bank, standard [E,N,K] tensor access pattern (timing only) | 56.7 | 295 | |

Accuracy vs fp64 golden of the same bf16 x (sum over 32 workers and 4 chips): PCC 0.999996, rel 9.5e-3,
gain 0.991 (identical for all worker splits).
