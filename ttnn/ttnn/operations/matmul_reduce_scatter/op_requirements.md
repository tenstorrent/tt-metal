# Operation Requirements: matmul_reduce_scatter

## Definition
- **Formula**: per group along `cluster_axis` (G devices, position p): `P = sum_g A[g] @ W[g]` summed by the stock line
  chain (`F = P_0; F = add(P_k, F)`, `B = P_{G-1}; B = add(P_k, B)`, `out = add(add(P_p, F), B)`), then
  `out[p] = P[..., p*M/G:(p+1)*M/G, :]` (scatter_dim -2) or `P[..., :, p*N/G:(p+1)*N/G]` (scatter_dim -1).
- **PyTorch Reference**: `eval/golden_tests/matmul_reduce_scatter/helpers.py::pytorch_matmul_reduce_scatter`
- **Import Path**: `from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter`
- **Function Signature**: `matmul_reduce_scatter(input_tensor, weight, *, cluster_axis, scatter_dim=-2,
  topology=Topology.Linear, num_links=None, compute_kernel_config=None, memory_config=None,
  output_dtype=ttnn.bfloat16) -> ttnn.Tensor`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases (acceptance test incl. the bit-exact
> cases, golden `test_op` + `test_regression` + `test_fabric_configs`).
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N`. Follow-ups of a `[~]` partial are `Refinement Nb`, `Refinement Nc`, … placed right after their parent.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED weight_dtype**: [bfloat16, bfloat8_b]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: alignment = tile_aligned
- **SUPPORTED op-specific axes**: cluster_axis ∈ {0, 1}, scatter_dim ∈ {-1, -2}, topology ∈ {Linear, Ring},
  num_links ∈ {1, 2}; output_dtype ∈ {bfloat16, float32} (keyword, not a registry axis)
- **Cores**: 2D-multicast matmul on up to 11×10 cores, ports (one per link and direction) in the last grid column
- **Numerics**: bit-exact with stock `ttnn.linear(fp32, HiFi4, fp32 DEST)` + `ttnn.reduce_scatter(Linear)` on the
  Mistral-5-Flash cases (fp32 output; bf16 output = `ttnn.typecast(stock)`)

### [x] Refinement 1 — Narrow operand formats: bfloat8_b activations and bfloat4_b weights

**Goal**: add `bfloat8_b` to `SUPPORTED["dtype"]` and `bfloat4_b` to `SUPPORTED["weight_dtype"]` (the whole
TARGET − SUPPORTED gap). The matmul reader already takes the operand tile size from the tensor (CB page = the operand's
tile bytes) and the matmul helper unpacks block-float formats; check the bf4b tile size / page alignment through the
2D multicast (`TILE_BYTES`), that bf8b A keeps the resident-A slab exact-size, and that the bit-exact bf16 × bf8b path is
untouched. Cells that fail out of the box go to `EXCLUSIONS` with a reason, not to a new refinement.

**Implementation skill**: /numeric-formats-metal

**Done when**: the golden `test_op` cells with dtype=bfloat8_b and weight_dtype=bfloat4_b pass (no xpass drift, no
xfail_wrong_mode), the acceptance test (incl. bit-exact cases) and `test_regression.py` stay green.

### [ ] Refinement 2 — Fastest chip: keep the end chip's links busy from the first piece

**Type**: perf

**Goal**: the perf-flagged Mistral-5-Flash case (640×1792 · 1792×5632, bf16 × bf8b, HiFi4 + fp32 DEST, 1×4 Linear,
2 links, scatter -1, fp32 out; `sol_terms_fp32_wire` matmul 85.0 µs / eth 72.1 µs at the rated 50 GB/s) measures
320.2 µs fastest / 333.3 µs slowest (Phase 0). The fastest chips are the line ends, bound by their outgoing link
(3 fp32 slices, 10.81 MB): stage zones show the end chip's port senders actively sending ~222 µs (~24 GB/s per link,
the measured Galaxy rate) but idle 52 µs waiting for staged data — ~29 µs before the first slice's matmul finishes and
~23 µs because the port reader pulls one 32 KB piece per barrier (TRANSPORT). Levers: pipeline the port pull (several
pieces in flight, transaction ids), and start the link earlier (OVERLAP: a smaller first round / the first-send slice
in sub-rounds). Patterns: `examples/master.md` (fabric_reduce_scatter, trid_double_issue, read_coalescing).

**Calculator**: `pipeline_spec.py pipeline_spec.json --sweep` ranks the current design (110 cores, block 4,
concurrent) first at 275.95 µs; the transport levers above are inside the relay pattern's link term (the calculator
assumes the link busy from the first block), i.e. they close the gap between the measured 320 µs and that estimate.

**Done when**: measured fastest-chip device-ns on the flagged case drops beyond noise (eval/ccl_perf compare), the
slowest chip does not regress, both model cases stay bit-exact, golden green, no regression on the guard set
(K=640 model case, 2048×2048×4096 scatter -2, a 1-link cell).

### [ ] Refinement 3 — Slowest chip: relay adds as soon as arrivals land

**Type**: perf

**Goal**: on the flagged case the middle chips finish ~50 µs after the end chips: their relay adds start only after all
four matmuls of the round (MM_LEAD = G, adds from 117 µs) and the static step order makes the backward chain wait on
the forward one (OVERLAP). Turn MM_LEAD and the step order (knobs) and/or reorder so the relay chain is cut-through.

**Done when**: slowest-chip device-ns drops beyond noise with the fastest chip not regressing; bit-exact; golden green;
guard set as in Refinement 2.

### [ ] Refinement 4 — Matmul at its HiFi4 floor

**Type**: perf

**Goal**: the matmul stage measures 117 µs on the flagged case against the 85 µs HiFi4 SOL on 110 cores (2×4 pieces,
kb=14, spill between K-blocks, one A/W multicast per K-block). It sets the first-send latency and, with MM_LEAD = G, the
middle chips' tail. Levers: larger kb (fewer spills), subblock shape, multicast pipelining (`examples/master.md`:
matmul_block_k, matmul_output_subblock, mcast_topology).

**Done when**: measured matmul stage time (zones) and whole-op device-ns improve beyond noise on the flagged case;
bit-exact; golden green; guard set.
