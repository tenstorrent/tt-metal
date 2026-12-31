# Testing Flash blocks

Start with the [repository setup](README.md#local-checks). Use a high-power Blackhole
Galaxy with the realtime profiler enabled for timing. Run each block on its assigned
4×4 tray half. Keep other work off the timed stage.

## Local iteration

Run the affected host contract first, then the smallest device test that exercises
the change. For a DSA edit, start with the rotated chunk case on one stage.

```bash
python -m pytest "$pkg/tests/mistral_5_flash/test_dsa_reference.py" -q
bash "$launcher" --half top -- \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py::test_sparse_mla_rotated_chunked \
    -k "mistral_5_flash and 4x4" -q
```

For one checkpoint projection, pass
`"$pkg/tests/sparse_mla/test_sparse_mla.py::test_sparse_mla_accuracy_chunked[blackhole-mistral_5_flash-4x4-L3]"`.
Select the function with `-k mistral_5_flash` to cover all twelve DSA layers.
The same driver checks outputs, main KV and index keys on GLM, K3.1 and Flash.
When a case supplies top-k IDs, the driver reports the effect of selection,
the math on the selected keys and the combined error. A failed numerical check
does not suppress cache or slot checks. Use `test_sparse_mla_rotated_chunked`
with `-k "mistral_5_flash and tail"` for the last sparse layers of both stages.
These inputs include a 641-token continuation after 2,560 tokens, a rotated
write after 672 tokens and one-token slot reuse.

Select the affected shared case with the same launcher.

| Check | Test under `models/demos/deepseek_v3_d_p/tests` | Select with `-k` |
| --- | --- | --- |
| GDP gated normalization and the KDA relay | `kda/components/test_relay_chunk_scan.py` | `galaxy4x4 and raw_output` |
| MoE real checkpoint and mask replay | `moe_block/test_moe_block_models.py::test_moe_block_accuracy` | `mistral_5_flash and checkpoint` |
| Routed weight sources and gather | `moe_block/test_flat_gather.py::test_flat_gather_device` | `mistral_5_flash and 4x4` |
| Three-stream residual read and shortcut | `mistral_5_flash/test_layer.py::test_flash_wide_norm_staging` | `4x4` |
| Dense FFN rounding and packed prefixes | `pcc/test_ffn.py::test_ffn_packed_prefix_matches_full` | `flash and 4x4` |
| F1 and F4 MoE layouts | `moe_block/test_moe_block_models.py::test_head_plan_weight_traffic` | `mistral_5_flash and 4x4` |
| Grouped and chunk-aligned MoE heads, including compact replay | `moe_block/test_moe_block_models.py::test_moe_block_packed_prefix` | `mistral_5_flash and 4x4` |
| F1/F4 switching, per-lane router IDs and weights, and shared expert inputs | `moe_block/test_moe_block_models.py::test_moe_block_chunk_switch` | `mistral_5_flash and 4x4` |

Use `test_prefill_block_chunked.py::test_layer_vs_trace` with a 7,680-token
recording in `PREFILL_TRACE_DIR`. Select `-k "mistral_5_flash and stage0 and family"`
on the top half or `stage1` on the bottom. Each selection covers four representative
layers. The shared driver feeds three chunks through each layer, one at a time in F1
and in a single partial pack in F4. It checks the three streams and state after
each live write. At F4 the same weights also run serially on a second slot.
Every stream and state field must match F1 at PCC ≥ 0.99 and NRMSE ≤ 0.01,
in addition to passing the checkpoint limits. Drop `family` for all layers
or add a layer ID to narrow the run.
Mistral Large 4 uses this driver with its own per-layer limits at F1.
Select `mistral_5_flash/test_layer.py::test_embedding_and_readout` for the embedding,
sampled vocabulary logits and last tile.

Use `test_kv_cache_table.py::test_two_stage_cache_footprint` for a weight-free
check of ML4 and Flash at their configured slot counts. It compares per-bank DRAM
with the expected slab sizes. Sparse MLA rotated and accuracy cases compare the
output, main cache and index cache with an independent reference. The shared hybrid
table test reads all four published caches through the producer on each half. A
separate host check calculates the expected physical address of each Flash record.

For GDP state changes use `test_kv_cache_table.py::test_hybrid_kv_cache_table -k mistral_5_flash` and the shared KDA `kda/layer/test_dynamic_trace.py::test_multi_update_relay_trace`. The Flash relay case compares
the projection and exported state with the serial reference before replaying
the same inputs on the production L1 placement. For the isolated scan run
`tests/ttnn/integration_tests/kda/test_prepare_chunk_recurrence.py -k multi_update`.

For a quick checkpoint-free check, run `mistral_5_flash/test_layer.py::test_interleaved_split_stage`.
It compares serial users on two dense GDP layers with interleaved users across a three-plane boundary.
For exact replay, run `test_prefill_chunk_traced_vs_eager.py::test_traced_matches_eager -k mistral_5_flash`.
F1 covers slot reuse. F4 mixes a new user with three lanes that span the dispatch switch.
Select `F1-interleaved` for the first one-token continuation after five full traces.
Use `test_sparse_mla_dispatch_layers_chunked -k 1M-partial` for the partial last
chunk at 1,048,576 tokens. It also compares dispatch with gather and repeats
the dispatch with 64 KiB of additional worker L1 occupied. Both the result and
the number of cached programs must stay unchanged.
The plain `F1` and `F4` cases use four layers.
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

The [expert placement](moe.py) uses positive cosine similarity between router rows
to separate experts likely to receive the same tokens. The weight cache must match
this permutation because it determines which chip owns each expert.

### GDP relay precision

The relay applies all three updates, writes the corrected FP32 row for the last
update of each token and leaves gating to the dense normalization op. The raw
path still computes `E @ state` at each hop and `(FI - F0) @ seed` in the
correction. On the 4×4 split-tail reference case (seed 992, updates 992–3295,
64 output channels), maximum output NRMSE was 1.495% at HiFi2, 0.296% at HiFi3
and 0.273% at HiFi4. HiFi3 is the lowest fidelity that passed the 1% limit.

### QKV reduction order

F1 and F4 both project one 2,560-token chunk at a time. Each chip multiplies
`[640, 1408] × [1408, 8704]`. TP4 divides the 5,632 hidden channels into 44 K
tiles per chip. `k_block=11` gives four groups, one output chunk, a super-block
of one and a balanced ring split on K. The [stage](stage.py) also requests
`deterministic=True`. This solves from bank capacity minus `l1_headroom` and
checks available L1 before launch, including space for the new Q output.
Fixing the divisor alone still allows a two-chunk resident plan with a
super-block of two and a ring split on M. That changes the order of FP32
accumulation and the rounded BF16 inputs to attention.

On a 4×4 Blackhole stage, a layer-23 prompt chunk with BFP8_B weights and HiFi4
took 270 µs at 11 tiles, 288 µs at 4 and 275 µs at 22 (median of 17 device
samples at the default headroom). Switching from 11 to 4 changed 10.8% of Q
and 8.8% of KV elements. Relative L2 error against FP32 matmul with the stored
weights stayed near 0.217% for Q and 0.204% for KV. The plan preserves identical
results across pack widths. Other divisors are valid for independent workloads.
The [op tests](../../../../../tests/ttnn/unit_tests/operations/ccl/blackhole_CI/box/nightly/test_matmul_reduce_scatter_prefill_bh.py)
exercise both output variants with extra live L1 and a smaller explicit budget.

## Feed-forward and attention timings

Use a JSON array of at least 2,560 input token IDs in `$token_file`. Reuse matching
existing records when available. The offline recorder can save block inputs during the same
verified pass as the golden trace. Keep the output directories separate. It writes full retained
chunks only. Omit `--block-layers` for every layer or combine it with `--layer-tail-chunks`
to bound disk usage on long prompts.
If a fixture lacks the projected BFP4_B reference, the tests store the CPU result under
`ttnn.CONFIG.cache_path/mistral_5_flash/reference` after the first evaluation. The key includes the layer,
input tensors, routing, conversion code and CPU math settings. Device outputs
and timings are always measured again.

```bash
export PREFILL_TRACE_DIR="$work/golden" M5_BLOCK_INPUTS="$work/blocks-in"
python -m "$mod.reference.mistral_5_flash.golden" "$PREFILL_HF_MODEL" "$PREFILL_TRACE_DIR" \
    --token-file "$token_file" --chunk-size 2560 --layer-records-only \
    --block-inputs "$M5_BLOCK_INPUTS" --block-layers 0 2 3 5 41
moe="$pkg/tests/moe_block/test_moe_block_models.py"
bash "$launcher" --half top -- \
    "$pkg/tests/pcc/test_ffn.py::test_ffn_checkpoint_perf" \
    "$pkg/tests/kda/perf/test_layer_perf.py::test_checkpoint_layer_perf" \
    "$pkg/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_checkpoint_perf" -k stage0 -s
bash "$launcher" --half top -- "$moe::test_moe_block_perf" \
    -k "mistral_5_flash and checkpoint and L5 and not packed" -s
```

Set `M5_SWEEP_BLOCKS=1` to enumerate every layer for each isolated test.
For FFN, KDA and DSA select `stage0` or `stage1`. For MoE select `checkpoint`
and filter on the layer IDs. Make sure recordings cover those layers.

For a single-chip expert change, test both weight layouts and the isolated activation.

```bash
TT_VISIBLE_DEVICES=0 python -m pytest -q \
    tests/ttnn/integration_tests/deepseek_moe/test_flat_routed_expert_weights.py \
    tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert/test_flat_routed_expert.py
```

Use `-rs` to see why a checkpoint or replay case skipped. Set `PREFILL_HF_MODEL` and select
the shared `moe_block/test_moe_block_models.py::test_moe_block_accuracy` case with
`-k "mistral_5_flash and checkpoint"`. It checks routing and individual expert
contributions on the first eight live rows of layer 5. The input comes from
`M5_BLOCK_INPUTS`, then `PREFILL_TRACE_DIR`, with a short CPU reference prompt
as the fallback. Use the same input directory and cache when comparing revisions.

Use the [FFN](../../tests/pcc/test_ffn.py) seven-sample device median, the 15-replay trace median for
[KDA](../../tests/kda/perf/test_layer_perf.py) and [DSA](../../tests/sparse_mla/test_sparse_mla_perf.py),
and both trace and [per-program limits for MoE](../../tests/prefill_cases/mistral_5_flash.py). The F1 MoE ceiling applies to any complete 2,560-token chunk.
Route imbalance can change how many rows the slowest chip processes. Compare against
both original and stored weights. The [converter](../moe_block/routed_weights.py) uses only
checkpoint weights and the standard transposed BFP4_B packing groups of 16 outputs.
The stored-weight result isolates kernel error. Only the checkpoint result qualifies
model accuracy. The long-context cases in `test_sparse_mla_checkpoint_perf` use synthetic prefixes.

### MoE on both stages
The shared `test_moe_block_perf` path checks both the real recording and the stored
weights. F1 uses the first 2,560-token chunk. F4 adds the next two chunks of that
request and the chunk at offset 53,760 from a second prompt. Use `M5_BLOCK_INPUTS`
and `PREFILL_TRACE_DIR` for the first prompt. Set `M5_LONG_BLOCK_INPUTS` and
`M5_REAL_REPLAY` to the block inputs and golden trace of the independent prompt.
Each input must match its manifest. The default cases use layers 5 and 41. Both widths
read the same [shared TTNN weights](README.md#shared-weights-and-golden-traces).

```bash
bash "$launcher" --half top -- "$moe::test_moe_block_perf" \
    -k "mistral_5_flash and checkpoint and L5" -s
bash "$launcher" --half bottom -- "$moe::test_moe_block_perf" \
    -k "mistral_5_flash and checkpoint and L41" -s
```

On a cold network filesystem, you can read just the selected layers into the
OS page cache before opening the Galaxy. This optional step reuses existing
shards. The shared cache must be complete and match the checkpoint.

```bash
cache=${PREFILL_TTNN_CACHE:-/mnt/weka/model-cache/scratch/mistralai/Mistral-5-Flash-Cache/prefill}
find "$cache/mistral_5_flash/4x4_sp0" -type f \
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
HBAG on the same populated cache. At these depths the serving
path uses dispatch. Changing the gather buffer size alone leaves that path unchanged.

The last 32-aligned gather can end at 176,608, rounded to 176,640 rows. Dispatch can
need 160 × 2,048 distinct rows per chip. One shared scratch buffer holds the larger
count for either width. Each scratch row occupies 576 aligned bytes, or 180 MiB per
chip for 327,680 rows. This excludes persistent state and indexer scores.

Flash uses [sparse MQA](../../reference/mistral_5_flash/model.py) with independent K and V projections.
The [direct-MQA block](../mla/direct_mqa.py) uses the standard row-major scaled-FP8
format with zero RoPE channels. Each 528-byte row holds 256 E4M3 values, 256 E4M3 keys
and four FP32 power-of-two scales, one per 128 channels. Blackhole rounds the row
stride to 576 bytes. Gather and dispatch both transfer aligned pages. A 7,232-byte
fabric payload holds 12 rows, including room for the 128-byte dispatch header and
row descriptors. Migration copies 32 aligned rows per 18,432-byte record. The
receiving cache must use the same stride. The index cache remains tiled BFP8_B.

The [standard sparse SDPA](../../../../../ttnn/cpp/ttnn/operations/transformer/sdpa/sparse_sdpa.hpp)
accepts the query `[0, Q]`, so only the keys contribute to attention scores.
Keep the scale at 1/16 and use the first 256 channels of the weighted sum for V.

### Capture format

The [attention case](../../tests/prefill_cases/mistral_5_flash.py) reads the
following private artifacts from `M5_DSA_TRACE` for all 12 DSA layers.

- `metadata.json` contains the 517,120 prompt IDs in `token_ids`. The suite
  checks their count and hash.
- `decoder_io/attention_input_layer_{layer}/` contains sharded BF16 layer inputs.
- `selected/{start}-L{layer}.safetensors` stores selected KV row IDs under `ids`.

## Roofline and capacity

Each 4×4 stage owns six DSA and 20 GDP layers. One 1M user costs about
34.16 MiB per DRAM bank. Only F4 reserves a private KV slot (33.90 MiB per bank).
The defaults allocate 78 KV slots, using 2,138.91 MiB for scaled FP8 main KV and
505.02 MiB for BFP8_B index KV per bank. The [layout](kv_layout.py) rounds each
slab to whole pages. All figures below are MiB per bank, including padding.

| Mode | Users | FP32 carry | BF16 history | Total state and scratch | Free after capture, stage 0 / 1 | Largest free block, stage 0 / 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 78 | 18.28 | 2.36 | 2,664.56 | 156.4 / 244.4 | 153.9 / 243.6 |
| F4 | 77 | 18.05 | 2.33 | 2,664.30 | 139.2 / 227.2 | 129.0 / 220.8 |

Stage 0 sets both limits. Adding one user would leave about 122 MiB per bank
in F1 or 105 MiB in F4, below the 128 MiB budget for free space. Recheck both stages after
trace capture, full-depth retirement and slot reuse before increasing capacity.

For a full host address audit run
`M5_FULL_TABLE=1 python -m pytest "$pkg/tests/test_kv_chunk_table.py::test_adapter_answers_match_the_published_table" -k full`.
The audit covers every user at 1M for both widths. The ordinary host tests use a smaller table.
