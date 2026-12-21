# MoE prefill dispatch and combine

[`TtMoe.forward`](tt_moe.py) routes a token to each of its top-k experts. Dispatch groups
the token copies by expert on the destination chips. Combine returns each expert result
to its source chip and top-k slot. The [reduction step](tt_reduce.py) applies the router
weights and sums the contributions for each token.

This guide covers the direct dispatch and combine path. Packed forwards and forwards
with device-side chunk metadata use the [MoE block](../moe_block/).

## Follow one token

Consider a 4 × 2 mesh with dispatch along axis 0, 16 experts and two experts per token.
Each column forms a dispatch group. With the default contiguous placement, each chip
hosts two experts.

| Mesh row | Column 0, group 0 | Column 1, group 1 |
|---|---|---|
| 0 | Experts 0–1 | Experts 8–9 |
| 1 | Experts 2–3 | Experts 10–11 |
| 2 | Experts 4–5 | Experts 12–13 |
| 3 | Experts 6–7 | Experts 14–15 |

Suppose token 7 on row 1 selects experts 5 and 12, in that order. The input and
expert indices are replicated across columns. Each group handles the selections
that belong to it.

| Top-k slot | Expert | Source → destination | Metadata written at destination |
|---|---|---|---|
| 0 | 5 | (1, 0) → (2, 0) | `[2, 7, 0]` |
| 1 | 12 | (1, 1) → (2, 1) | `[3, 7, 1]` |

The first field is the linearized source coordinate, `row * num_columns + column`.
The other two fields identify the source token and its top-k slot. Combine uses
these three integers to put the results back at token 7, slots 0 and 1, on the
respective source chips. The router weights stay on the source side.

## Routing and buffer layout

[`ExpertMapping.create_dispatch_table`](init_helpers.py) builds one row per group.
Each entry gives the destination rank along the dispatch axis. A value of `-1`
skips an expert outside the group. The final column also contains `-1` so the
padding sentinel `num_routed_experts` skips the token. Shard the table across
groups and replicate it along the dispatch axis.

[`TtMoERoutingSetup`](tt_moe_routing_setup.py) counts selected experts with
`masked_bincount` and passes the histogram to `offset_cumsum`. The wrapper returns
the three outputs of `offset_cumsum` followed by the local histogram.

| Field | How it is used |
|---|---|
| `global_dispatch_offsets` | Starting row where this source writes each expert's tokens on the destination chip |
| `total_counts_per_expert` | Number of live rows per expert across the dispatch group |
| `expert_region_offsets` | First row of each expert's tile-aligned region on the destination chip |
| `expert_histograms` | Local counts before the cross-device sum |

All local experts share one flat buffer per destination chip. The region offsets
and counts identify the rows for each expert. For example, if the first expert
has 35 tokens and the tile height is 32, its rows are 0–34 and the next nonempty
expert starts at row 64. The gap contains no live tokens.

### Per-device tensors

Here `S` is the token count per source chip, `K` is the number of experts per
token, `H` is the routed embedding width and `M` is the total row capacity per
destination chip. For latent MoE, `H` is the latent width.

| Tensor | Shape | Contents |
|---|---|---|
| Dispatch input | `(1, S, H)` | BF16 activations in tile or row-major layout |
| Expert indices | `(1, S, K)` | Expert IDs for each token |
| Dispatch output | `(1, 1, M, H)` | BF16 row-major activations in expert regions |
| Dispatch metadata | `(1, 1, M, 3)` | INT32 row-major triples of source coordinate, token index and top-k slot |
| Combine input | `(1, 1, M, H)` | Expert outputs in the same regions, BF16 or tiled BFLOAT8_B |
| Combine output | `(1, 1, S, K, H)` | Unweighted contributions in token order |

[`TtDispatchModule`](tt_dispatch.py) writes each token at its source's next
offset for the selected expert. The routed FFN processes the live rows.
[`TtCombineModule`](tt_combine.py) reads those rows using the same region offsets,
counts and metadata. Only slots owned by the group receive contributions.
With `init_zeros=False`, callers must ignore unwritten slots.

### Sizing the buffer

[`compute_constants`](init_helpers.py) returns `experts_per_chip`, `metadata_len`,
`max_dispatch_buffer_token_size` and `max_dispatched_tokens_per_expert`, in that order.
`metadata_len` must be 3. For an evenly partitioned mesh with one copy of each expert,
`experts_per_chip = num_routed_experts // num_devices`.

The capacity factor must cover the maximum number of token copies routed to a
single chip. The helper reserves extra space for tile alignment across local experts.

```python
max_dispatched_tokens_per_expert = dispatch_group_size * seq_len_per_chip
raw_capacity = max_dispatched_tokens_per_expert * dispatch_buffer_capacity_factor
max_active_experts = min(raw_capacity, experts_per_chip)
max_dispatch_buffer_token_size = raw_capacity + ttnn.TILE_SIZE * (max_active_experts - 1)
```

For the mesh above, 32 tokens per source chip and a capacity factor of 2 give
128 possible tokens per expert, 256 raw rows per chip and 288 rows after alignment.

## Tests

Run these commands from the repository root in the TT-Metal test environment.
The first command exercises the [PyTorch dispatch](../../reference/tt/moe/dispatch.py)
and [combine](../../reference/tt/moe/combine.py) references. The second requires
a supported device mesh.

```bash
pytest models/demos/deepseek_v3_d_p/tests/torch/test_torch_dispatch_combine.py

pytest models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_prefill_dispatch.py \
       models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_prefill_combine.py \
       models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_ttnn_dispatch_combine.py
```
