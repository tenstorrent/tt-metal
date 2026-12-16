# DeepSeek V4.1 Flash prefill graph on one Galaxy

This is a source trace for performance modeling. Paths below are relative to
[models/demos/deepseek_v41_flash_d_p at 554541d6bae](https://github.com/tenstorrent/tt-metal/tree/554541d6bae/models/demos/deepseek_v41_flash_d_p).
Read with `git show 554541d6bae:models/demos/deepseek_v41_flash_d_p/tt/model.py` in a repository containing that revision.
The comparison base is `c2ef87409a1`. These are code defaults and logical counts, without runtime measurements.

## Scope and multiplicity

Assume the full serving adapter, `DS41_DECODER_SKIP=decode`, automatic prefill weight load, a single aligned chunk of S valid new tokens starting at position P, and one slot.
The reference graph is in `reference/ds41_ref.py` (Config, block_steps).
Apply the serving cut from `tt/model.py` (KV_STEPS, kv_only, TtDS41Model constructor)
and `tt/runners/adapter.py` (layer loop). The standalone skip default is off.

| Layers (zero based) | Calls per chunk | Work beyond the common full block |
|---|---:|---|
| 0 | 1 | Window only |
| 1 | 1 | Engram, window only |
| 2, 8 | 2 | Ratio-2 source, index search, sparse attention |
| 14 | 1 | Engram plus ratio-2 source, search and sparse attention |
| 3–7, 9–13, 15–19 | 15 | Sparse attention with the preceding source's KV and selection |
| 20 | 1 partial | Only attention mHC, collapse, norm and ratio-1 compressor including index-key generation |
| 21–39 | 0 blocks | Protocol acknowledgements only |

One embedding, 20 full attention and MoE blocks, 41 logical mHC/collapse/norm groups, 40 residual updates, two Engram inputs, four compressor calls, three searches and 18 sparse readers including the sources. Window attention is part of the sparse call on those 18 layers. All 40 layer acknowledgements occur in order after the corresponding writes. Count the selected acknowledgement transport separately. No final model norm, logits, layer-20 query, candidate pool or decoder re-indexing runs in this prefill path. The slim load omits unused decoder weights while preserving protocol storage.

## Logical dependencies and shapes

Leading singleton dimensions are omitted. H = 5,120. Shapes describe mathematical rows before tiling. Device formats below refer to the whole-row path with `tt/settings.py` defaults and `tt/common.py` dtype helpers. Account separately for physical padding, scale metadata, persistent capacity and conversion traffic.

1. **Input.** Token IDs [S] → embedding [S,H] → four BF16 streams [S,4H]. Initialize pending pre-mix to select stream zero. On L1 and L14 join the streams with a host n-gram lookup from IDs and the preceding three mapped IDs. Upload the rows, project [S,6144] → [S,5H], gate and add into streams. Host lookup can start before its consumer. Preserve valid ID history per slot. See `tt/model.py` (_embed_rest, take_engram_rows), `tt/engram.py` and `tt/engram_kv.py`.
2. **Attention input.** Streams produce FP32 mixes [S,24] (4 pre, 4 post, 16 combinations). Collapse the streams with the *incoming* pre and RMS-normalize to [S,H]. This feeds the Q/KV projection and, where applicable, compressor and index weighting. On L20 only the compressor branch remains.
3. **Window and queries.** One fused [H,1792] projection yields a normalized 1280-wide query latent and a 512-wide window KV branch. Normalize and rotate KV. Expand queries to [S,64,512] and rotate. Keep the most recent 128 window positions per layer, including carry across chunks. Dense FP8-checkpoint matrices and eligible GEMM inputs default to BFP8 on device, with BF16 activations and possible direct BFP8 producer outputs. See `tt/q_a.py`, `tt/kv.py` and `tt/attention.py`.
4. **Long history.** L2/8/14 project KV and gates [S,1024] and softmax-weight adjacent pairs per channel. L20 projects KV directly [S,512]. Normalize the latent and produce one rotated 512-wide compressed row and one projected, normalized and rotated 128-wide index key per completed group. For ratio r this adds S/r rows of each. The served defaults are BF16 compressed KV and 192-byte index records (128 FP8 values, FP32 scale and padding). Working history uses BFP4. See `tt/compressor.py`, `tt/index_keys.py` and `tt/runners/kv_contract.py`.
5. **Selection at L2/8/14.** From the query latent form [S,32,128] index queries, and from normalized input form [S,32] head weights. Score BFP4 queries against decoded BFP8 keys across history. Reduce weighted rectified scores over heads. At absolute position p only floor((p+1)/2) compressed keys are visible. Distinguish this from the physical score extent. Select up to 512 entries per query, storing [S,512] 32-bit indices with invalid slots masked. See `tt/indexer.py`.
6. **Attention output.** Each query reads its causal window and, on L2–19, the selected rows. Keys equal values. Sparse SDPA needs both the table and indices. Apply inverse rotation, grouped output projection (eight groups, each 4096 → 1024) and 8192 → H. Merge the result with input streams using attention mixes. See `tt/sparse_attention.py`.
7. **FFN.** Compute new mixes from updated streams, collapse using attention pre and normalize. Router [S,384] selects six experts per valid token. Dispatch, gated expert MLPs (H → two 2304-wide projections → H), combine and add one shared expert. Return to token owners and update residual streams with FFN mixes. Pass streams and pending FFN pre to the next block. Routed weights default to BFP4 with MSE optimization. See `bringup/plan.md` lines 30–39 and `tt/moe_block_v2_adapter.py`.

**Fusion accounting.** In `tt/model.py` (_fns, next_hc), `tt/mhc.py` and `tt/residual.py`, a preceding residual can emit statistics or completed mixes and collapsed inputs for its successor, including norm when eligible. Before Engram the producer changes to the Engram add. An attention residual may feed the MoE head through the fused FFN path. Charge each result once where produced. The MoE head includes shared expert, routing and dispatch preparation, followed by sparse dispatch, fused routed experts plus combine and the tail. Do not add standalone router, shared MLP or residual costs already paid by these programs.

## Reference placement and state lifetime

The 8×4 axis names SP and TP describe different ownership by operation. For S = 5,120 and P = 0:

| Path | Ownership and communication |
|---|---|
| Embedding and Engram | Row groups of 640 tokens. Embedding hidden columns and Engram projection output columns split four ways, then all-to-all into whole rows. Include the host transfer and applicable Engram row gather. |
| Residual and dense attention | Chip (r,c) owns 160 tokens starting at 160(4r+c), all four streams and all 64 query heads. Replicated projections avoid a partial sum. Window rows need exchange. See `tt/layout.py` (OWN_ROWS) and `tt/attention.py`. |
| Cache writes | Gather compressor projections across four columns. Store 80 unique compressed KV rows per chip per ratio-2 source. Its 320 index keys per mesh row are copied on each column. L20 has 160 KV and 640 key rows per chip. Each layer retains its own window. |
| Long attention | Score via eight-chip column rings, retain local top-k [160,512]. Gather compressed history across all 32 chips to working buffers. The authoritative per-slot cache survives reuse of scratch. Account for live prefetch buffers separately from rows transferred. |
| MoE | 384/32 = 12 routed experts per chip. Sparse dispatch and combine cross the mesh. Use actual busiest-chip assignments when available. 5,120 × 6 = 30,720 assignments per layer implies a mean of 960 per chip, not a peak. |

**Hand checks.** Three ratio-2 sources and one ratio-1 source yield 3 × 2560 + 5120 = 12,800 new logical KV rows and as many keys. Before replication or padding this is 13,107,200 KV bytes and 2,457,600 key bytes. Six reader layers per ratio-2 group use one selection per query from the group source. Across all full layers the balanced-size example has 614,400 routed assignments.

**Gather deadlines.** For single requests, `tt/model.py` (take_engram_rows) starts prefetch at the L1 Engram wait. With a 5,120 chunk the default history path uses serial prefetch for prior complete periods. The interruptible engine requires at least 8,192 chunk tokens and 917,504 history tokens under default thresholds and a compatible mesh. It can progress during the wait and eligible attention phases, stopping around conflicting work. Drain remaining history at the source's first table read before sparse attention at L2, L8 and L14. New rows require the current compressor writes. There is no old history to download at P = 0. See `tt/single_gather.py`, `tt/history_gather.py` and `tt/settings.py`.

**Replay and packing.** Under `bringup/serving_contract.md` lines 178–224, protect compressed history below global_write_start, skip compressors including the L20 head for wholly cached chunks, recompute encoder windows on replay and exclude padding. Export L0–19 window snapshots, valid history and required aliases. Decode rebuilds L20–39 windows and runs its prompt tail separately. For packed calls use per-segment positions, histories and slots. The packed engine can overlap transfers from L0, with key readiness required before scoring and history before sparse attention. Use the actual plan selection and grouped calls in `tt/gather_hide.py` and `tt/packed_glued.py` rather than multiplying single-request launches by lane count.

## Proposed stage cuts to model

All cuts need streams, pending coefficients and request metadata. Account for any fused next-layer work by moving its output or recomputing it on the receiving stage. Check which weights that requires. Use real predecessor outputs when timing stages.

- **Before L8 or L14** keeps source groups intact. The destination needs its own history immediately. Test whether it knows the slot and prefix early enough to prefetch. L14 also requires host Engram state.
- **Before L10** splits L8–13. L10–13 need L8's selected indices and access to L8's compressed rows. They do not repeat L8's index search. Price old history residency or movement separately from forwarding new rows. A direct full-chunk transfer of unpadded indices alone is 5120 × 512 × 4 = 10 MiB. This is one candidate representation, not a mandatory wire format.

These cuts are hypotheses. Stage balance depends on actual layer roles, expert load, cache traffic, contention and overlap.
