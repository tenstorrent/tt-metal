# Testing Flash blocks

Start with the [repository setup](README.md#local-checks). Use a high-power Blackhole
Galaxy with the realtime profiler enabled for timing. Run each block on its assigned
4×4 tray half. Keep other work off the timed stage.

## Local iteration

Run the affected host contract first, then the smallest device test that exercises
the change. For a DSA edit, start with the rotated chunk case on one stage.

```bash
python -m pytest "$pkg/tests/mistral_5_flash/test_dsa_reference.py" -q
M5_RANK=0 bash "$launcher" --half top -- \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py::test_sparse_mla_rotated_chunked \
    -k "mistral_5_flash and 4x4" -q
```

Select the affected shared case with the same launcher.

| Check | Test under `models/demos/deepseek_v3_d_p/tests` | Select with `-k` |
| --- | --- | --- |
| GDP gated normalization and the KDA relay | `kda/components/test_relay_chunk_scan.py` | `galaxy4x4 and raw_output` |
| MoE real checkpoint and mask replay | `moe_block/test_moe_block_models.py::test_moe_block_accuracy` | `mistral_5_flash and checkpoint` |
| Routed weight sources and gather | `moe_block/test_flat_gather.py::test_flat_gather_device` | `mistral_5_flash and 4x4` |
| Three-stream residual read and shortcut | `mistral_5_flash/layers/test_layer.py::test_flash_wide_norm_staging` | `4x4` |
| Dense FFN rounding and packed prefixes | `pcc/test_ffn.py::test_ffn_packed_prefix_matches_full` | `flash and 4x4` |
| F1 and F4 MoE layouts | `moe_block/test_moe_block_models.py::test_head_plan_weight_traffic` | `mistral_5_flash and 4x4` |
| Grouped and chunk-aligned MoE heads, including compact replay | `moe_block/test_moe_block_models.py::test_moe_block_packed_prefix` | `mistral_5_flash and 4x4` |
| F1/F4 switching and shared expert lanes | `moe_block/test_moe_block_models.py::test_moe_block_chunk_switch` | `mistral_5_flash and 4x4` |

For recorded layers, run `test_prefill_block_chunked.py::test_layer_vs_trace` with
`-k "mistral_5_flash and family"` for four representative layers on the selected stage.
The same suite accepts `mixed-width`, `prefix-F1`, `prefix-F4` or `resident` for longer checks.
Set `M5_RANK`, `M5_CHECKPOINT` and `M5_GOLDEN` for the selected stage and its recording.
The Mistral Large 4 cases use the same stream checks with their own per-family limits.

For a weight-free allocation check, run `test_kv_cache_table.py::test_two_stage_cache_footprint`
on a 4×4 stage. It uses each stage's manifest, checks ML4 and Flash with their real slot
counts, and compares per-bank DRAM usage against the expected slab sizes. The rotated
sparse MLA migration case also checks the last local DSA layer through the producer's live table.
It gates each live cache field, index recall, the output effect of selection, and attention
with matched IDs. The ordinary rotated case gates the combined output against independent CPU IDs.
At L48 on the seeded 641-token continuation the combined NRMSE was 0.1045, including
0.0826 from selection and 0.0649 with matched IDs. These errors do not add linearly.

For GDP state changes use `test_kv_cache_table.py::test_hybrid_kv_cache_table -k mistral_5_flash` and the shared KDA `kda/layer/test_dynamic_trace.py::test_multi_update_relay_trace`. The Flash relay case compares
the projection and exported state with the serial reference before replaying
the same inputs on the production L1 placement. For the isolated scan run
`tests/ttnn/integration_tests/kda/test_prepare_chunk_recurrence.py -k multi_update`.

For a quick checkpoint-free check, run `mistral_5_flash/layers/test_layer.py::test_interleaved_split_stage`.
It compares serial users on two dense GDP layers with interleaved users across a three-plane boundary.
For exact replay, run `test_prefill_chunk_traced_vs_eager.py::test_traced_matches_eager -k mistral_5_flash`.
F1 covers slot reuse. F4 mixes a new user with three lanes that span the dispatch switch.
Select `F1-interleaved` for the first one-token continuation after five full traces.
Select `F1-dispatch` to reuse a 1M-token history for both transports, the rotated
boundary, short tails and slot recycling. The plain `F1` and `F4` cases use four layers.
For the rank-zero packed tail, point `M5_REAL_REPLAY` at a recording of four or
more full chunks and select `F4-tail`. Both the full fallback and the shorter replay
must match all 59 output and state digests of a full-loop control with the same MoE grouping.
At one or three live chunks the shorter replay cannot group pairs, so BF16 accumulation
order differs. The shared MoE prefix test compares those groupings with PCC ≥ 0.999
and NRMSE ≤ 0.01. The correctness test also verifies stable allocation across repeated
replays. Use the performance suite to time production traces.
Use the same selector for a failed case and reuse its input records. Reserve
the full [local checks](README.md#local-checks) for qualification.

| Path | Storage and math |
| --- | --- |
| Dense FFN | BFP8_B weights and HiFi4 for both projections. Keep the up result and soft cap in FP32, then round the activation to BF16 for the down projection. |
| DSA | BFP8_B Q/K/V/O weights with HiFi4. Row-major E4M3 main cache with FP32 scales. V and K each have 256 channels. Sparse SDPA returns BF16. Its HiFi2 program [selects LoFi](../../../../../ttnn/cpp/ttnn/operations/transformer/sdpa/device/sparse_sdpa_program_factory.cpp) for the QK and PV matmuls over scaled FP8 with BF16 queries. |
| [Indexer](../mla/direct_mqa.py) | BF16 direct query and projection weights. Cache keys in tiled BFP8_B. The shared [score operation](../../../../../ttnn/cpp/ttnn/operations/experimental/indexer_score/device/indexer_score_device_operation.cpp) uses HiFi2 for these inputs and LoFi when both operands are block float. |
| GDP | Three updates per token. BFP8_B input and output weights with HiFi2 and HiFi3 respectively. The relay stores and transfers only the 128×64 FP32 carry for each head. The convolution keeps three BF16 samples per channel. Preparation and scan use HiFi4, with HiFi3 relay. |
| MoE | [BF16 router weights](../../../../../ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/head_weights.cpp) with FP32 bias and logits. The [router matmul](../../../../../ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/compute/shared_expert_compute.cpp) uses HiFi3. Shared BFP8_B experts use HiFi2. Routed W1 and W2 use BFP4_B and LoFi. ReLU squared with soft cap 16 is fused into the up pass. |

Expert placement spreads positively correlated router rows across chips. On a held-out
10,240-token coding prompt, mean MoE time across all 36 layers fell from 1.356 to
1.306 ms at F1 and 3.580 to 3.400 ms at F4 versus `block_order_perm`. Positive
cosine similarity needed no exponent. Powers 2, 4 and 8 were all slower. This
permutation changes weight placement, so a cache from a different order cannot serve it.

## Feed-forward and attention timings

Use a JSON array of at least 2,560 input token IDs in `$token_file`. Reuse matching
existing records when available. The offline recorder can save block inputs during the same
verified pass as the golden trace. Keep the output directories separate. It writes full retained
chunks only. Omit `--block-layers` for every layer or combine it with `--layer-tail-chunks`
to bound disk usage on long prompts.
If a fixture lacks the projected BFP4_B reference, the tests reuse it in the
checkpoint's TTNN cache after the first evaluation. The key includes the layer,
input tensors, routing, conversion code and CPU math settings. Device outputs
and timings are always measured again.

```bash
export M5_GOLDEN="$work/golden" M5_BLOCK_INPUTS="$work/blocks-in"
python -m "$mod.reference.mistral_5_flash.golden" "$M5_CHECKPOINT" "$M5_GOLDEN" \
    --token-file "$token_file" --chunk-size 2560 --layer-records-only \
    --block-inputs "$M5_BLOCK_INPUTS" --block-layers 0 2 3 5 41
moe="$pkg/tests/moe_block/test_moe_block_models.py"
M5_RANK=0 bash "$launcher" --half top -- \
    "$pkg/tests/pcc/test_ffn.py::test_ffn_checkpoint_perf" \
    "$pkg/tests/kda/perf/test_layer_perf.py::test_checkpoint_layer_perf" \
    "$pkg/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_checkpoint_perf" \
    "$moe::test_moe_block_checkpoint_perf" -k "not moe41" -s
M5_RANK=1 bash "$launcher" --half bottom -- "$moe::test_moe_block_checkpoint_perf" -k moe41 -s
```

For an existing compact trace missing inputs, recover the standalone extractor with
`git show f6b18ad7988:models/demos/deepseek_v3_d_p/tests/mistral_5_flash/block_inputs.py > "$work/block_inputs.py"`.
Run `python "$work/block_inputs.py" --help` to choose the layer, chunk and optional offline BFP4_B report.

For the full block sweep, select all four test nodes on each half, set `M5_SWEEP_BLOCKS=1`
and omit the layer filter. Each rank collects 46 blocks and checks 84 start positions.
Use `M5_MOE_START` and `M5_MOE_CHUNKS` for consecutive complete MoE inputs.

For a single-chip expert change, test both weight layouts and the isolated activation.

```bash
TT_VISIBLE_DEVICES=0 python -m pytest -q \
    tests/ttnn/integration_tests/deepseek_moe/test_flat_routed_expert_weights.py \
    tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert/test_flat_routed_expert.py
```

Use `-rs` to see why a checkpoint or replay case skipped. Set `M5_CHECKPOINT` and select
the shared `moe_block/test_moe_block_models.py::test_moe_block_accuracy` case with
`-k "mistral_5_flash and checkpoint"`. The branch checks and handoff replay reuse
the same layer 5 weights and the first eight rows from `M5_BLOCK_INPUTS`.
Without them, the fixture uses saved replay inputs or runs the small reference prompt.
When a saved input lacks the projected BFP4_B result, repeated layer measurements
can reuse its CPU control under `PREFILL_TTNN_CACHE`. The cache key covers the
checkpoint, layer, routing, inputs, conversion code and CPU math settings. Device
measurements always run again.

Use the [FFN](../../tests/pcc/test_ffn.py) seven-sample device median, the 15-replay trace median for
[KDA](../../tests/kda/perf/test_layer_perf.py) and [DSA](../../tests/sparse_mla/test_sparse_mla_perf.py),
and both trace and [per-program limits for MoE](../../tests/mistral_5_flash/moe_reference.py). The F1 MoE ceiling applies to any complete 2,560-token chunk.
Route imbalance can change how many rows the slowest chip processes. Compare against
both original and stored weights. The [converter](../moe_block/routed_weights.py) uses only
checkpoint weights and the standard transposed BFP4_B packing groups of 16 outputs.
The stored-weight result isolates kernel error. Only the checkpoint result qualifies
model accuracy. The long-context cases in `test_sparse_mla_checkpoint_perf` use synthetic prefixes.

### MoE on both stages

Use the same `PREFILL_TTNN_CACHE` for F1 and F4. Set `M5_BLOCK_INPUTS` and
`M5_GOLDEN` for the first three chunks. Set `M5_MOE_EXTRA_REPLAYS` to a JSON array
with one object containing `inputs`, `golden` and `start` (53760) for a second prompt.
Select one routed layer per half to check only those two layers and their eight
recorded inputs. Omit `M5_MOE_PAIR` for all 18 layers on each half.

```bash
inputs=M5_CHECKPOINT,M5_GOLDEN,M5_BLOCK_INPUTS,M5_MOE_EXTRA_REPLAYS,M5_MOE_PAIR,PREFILL_TTNN_CACHE
manifest="$pkg/tt/runners/manifests/mistral_5_flash_4x4.json"
M5_MOE_PAIR=5,41 bash "$launcher" --both "$manifest" --env "$inputs" -- \
    python -m pytest "$pkg/tests/moe_block/test_moe_block_models.py::test_serving_moe" -s
```

Use `mistral_5_flash_4x4_packed.json` to pack the same four inputs into one F4 call per layer.

On a cold network filesystem, you can read just the selected layers into the
OS page cache before opening the Galaxy. This optional step reuses existing
shards. The loader still checks checkpoint identity and converts missing weights.

```bash
find "${PREFILL_TTNN_CACHE:?}/mistral_5_flash/4x4_sp0" -type f \
    \( -path '*/projected-v1/layer_5.local_*.tensorbin' -o -path '*/projected-v1/layer_41.local_*.tensorbin' \) \
    -print0 | xargs -0 -r -n1 -P4 cat -- >/dev/null
```

Use the median of 15 synchronized replays for the full call. The shared MoE
profiler measures five separate device replays after warmup. Each component
keeps its slowest-chip limit. `moe_span_us` measures from head start to tail
finish on each chip and takes the maximum per replay. It excludes the input
gather. Adding component maxima can count the same wait twice.

## Regression checks for shared blocks

Use the reference model's mesh, power class and existing limits. Compare the same
input and context on the base revision when a timing falls outside a two-sided band.
Keep the result of the original gate, including a faster-than-expected failure.

| Area | Kimi K3.1 | GLM | Mistral Large 4 |
| --- | --- | --- | --- |
| KDA recurrence and state | [Dynamic trace](../../tests/kda/layer/test_dynamic_trace.py), [relay](../../tests/kda/components/test_relay_chunk_scan.py) and [layer timing](../../tests/kda/perf/test_layer_perf.py) with one update per token | No recurrent block | No recurrent block |
| Dense projections and collectives | KDA output projection, SiTU-GLU and distributed RMSNorm | GLM 5.3 [FFN PCC and ring × ring timing](../../tests/pcc/test_ffn.py) | [Distributed RMSNorm](../../tests/pcc/test_rmsnorm.py) and the shared expert path |
| Routing, expert weights and combine | F1 and packed F4 on ring × ring | GLM 5.3 single and packed inputs, GLM 5.4 two-bank block | 4×4 stage plus the 8×4 skew case |
| Sparse attention and transport | One NoPE indexer per DSA layer, trace replay and padding overflow | GLM 5.3 full and shared indexer and rotated chunks, GLM 5.4 [presend versus inline dispatch](../../tests/glm54/test_glm54_two_bank.py) | [Full and shared indexer at layers 16–17](../../tests/test_mistral_large_4_indexer.py) and scaled FP8 timing |
| Cache ownership and migration | Live KDA carry and history, sparse KV and index keys | Sliding-window carry across both banks | [35/37 split and BF16 fallback capacity](../../tests/test_mistral_large_4_layout.py) plus page padding |

Run the relevant [MoE accuracy and per-program gates](../../tests/moe_block/test_moe_block_models.py)
and [sparse MLA timing cases](../../tests/sparse_mla/test_sparse_mla_perf.py). GLM 5.4 has a
[separate two-bank block benchmark](../../tests/glm54/test_glm54_two_bank_transformer_block_perf.py).
The Flash attention writer also computes the FFN input from the rounded BF16
streams before sending them to DRAM. The block test checks the fused read
against a separate read with the same coefficients. Run it directly in
`tests/ttnn/unit_tests/operations/experimental/transformer/test_residual_mix.py`.

## Sparse MLA on InfiniteBench code_debug

Use the original GLM 5.3 prompt text and the Flash tokenizer. A prepared capture has
202 full chunks, BF16 input shards for each of 12 DSA layers and absolute top-k
IDs at 19 depths. Set `M5_DSA_TRACE` to that private directory. The shared
benchmark checks the saved IDs and counts distinct historical rows per chip
before timing the two representative layers.

```bash
mla=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf
bash "$launcher" --half top -- "$mla" -k "flash and L23" -s
bash "$launcher" --half bottom -- "$mla" -k "flash and L32" -s
```

Count distinct IDs strictly before each chunk, per destination chip, then rank layers
by the mean over 16 chips. At 512,000 prior tokens L23 is the upper median (43,564.5)
and L32 is the maximum (66,068.3). They also occupy these ranks at 256,000. Rebuild
one prefix per layer in increasing depth order. Before advancing, rewrite the
measured chunk with the same prefix writers as the other chunks. Check the
absolute IDs and trace output independently at every depth.
The two-sided timing gates at 61,440 and 512,000 prior tokens use the minimum of ten
eager calls (±5%) and one traced replay (±3%). Report 128,000 and 256,000 separately.

The crossover test covers all 12 layers at three adjacent starts. It compares medians
of 13 alternating pairs after two warmups. For dispatch traffic, add the current
rows to the historical rows per chip. Each trace must match its own eager call
because top-k ties may differ between paths. All 12 DSA layers on both stages use
one cutoff. Below 174,080 prior tokens, run flat top-k alongside the full KV gather.
From that point use block maxima, two-level top-k and compact KV dispatch. The deepest
live F4 lane selects the transport for the entire pack. Shorter lanes can still use
flat top-k. The layer distributions guide benchmarking only.

For the separate transport comparison, pass `"$pkg/tests/sparse_mla/test_sparse_mla_perf.py::test_dsa_crossover"`
with `-k stage0` on top and `-k stage1` on the bottom. Add `and long` to limit
each filter to long contexts.
L23 and L32 use captured inputs at 512,000 and the shared synthetic prompt at
512,000 and 1,044,480 prior tokens. The latter is the last aligned full chunk.
Only this diagnostic reserves extra rows to force HBAG. Compare dispatch with
HBAG on the same populated cache. Both versions of Flash already use dispatch
at these depths, so comparing buffer sizes measures a different effect.

The last 32-aligned gather can end at 176,608, rounded to 176,640 rows. Dispatch can
need 160 × 2,048 distinct rows per chip. One shared scratch buffer holds the larger
count for either width. Each scratch row occupies 704 aligned bytes, or 220 MiB per
chip for 327,680 rows. This excludes persistent state and indexer scores.

Flash uses [sparse MQA](../../reference/mistral_5_flash/model.py) with independent K and V projections.
The [direct-MQA block](../mla/direct_mqa.py) stores the scaled-FP8 latent
as 256 values followed by 256 keys, four FP32 scales and an unused 128-byte RoPE field.
The [standard sparse SDPA](../../../../../ttnn/cpp/ttnn/operations/transformer/sdpa/sparse_sdpa.hpp)
accepts a query padded to \`[0, Q, 0]\`, so only the keys contribute to the
attention scores. Keep the scale at 1/16 and use the first 256 channels of
the weighted sum for V. Both transports carry the full 656-byte row.

### Preparing a new capture

Use the [archived capture tool](https://github.com/tenstorrent/tt-metal/blob/aa380f63b74/models/demos/deepseek_v3_d_p/tests/mistral_5_flash/pipeline/generate.py)
in its own checkout for a new coding prompt. The block tests consume the saved
capture in `M5_DSA_TRACE` across all 12 layers. Keep token IDs and activations private.

## Roofline and capacity

Each stage owns six DSA and 20 GDP layers. A pair of 1M slots costs 80.51 MiB
per bank including padding. F4 adds 39.99 MiB once for token scratch. The
[per-bank calculation](kv_layout.py) rounds each state type to whole pages.

For each stage, add allocated state back to free space after trace capture and
subtract the desired reserve. Use the tighter stage budget. At 64 slots the layout requires
2,576.31 MiB per bank in F1 and 2,616.30 MiB in F4 for user state and scratch.
These figures exclude weights, shared workspaces and traces. Verify allocation,
last-slot retirement and reuse on both stages before increasing the slot limit.

For a full host address audit run
`M5_FULL_TABLE=1 python -m pytest "$pkg/tests/test_kv_chunk_table.py::test_adapter_answers_match_the_published_table" -k full`.
Both widths use all 64 slots at 1M. The smaller table case runs with the ordinary host tests.
