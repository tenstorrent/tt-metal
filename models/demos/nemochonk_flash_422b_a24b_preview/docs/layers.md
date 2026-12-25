# Layer checks and checkpoint comparisons

[Flash prefill](../README.md) · [Environment and setup](../README.md#reproduce-the-results)

For the 7,680-token test, compare the first three chunks from the same raw
recording. Each layer sees its own input from the checkpoint run and retains
its own state on the Galaxy. See [Blaze accuracy](blaze.md#single-galaxy-ci)
for the comparison with earlier layers connected.

- [Device boundaries](#device-boundaries)
- [Isolated and packed layers](#isolated-and-packed-layers)
- [Check the routed activation independently](#check-the-routed-activation-independently)
- [Shared MoE input](#shared-moe-input)
- [Trace buffer lifetimes](#trace-buffer-lifetimes)
- [Isolate error over a three-chunk prefix](#isolate-error-over-a-three-chunk-prefix)
- [Compare the same device request to both references](#compare-the-same-device-request-to-both-references)
- [Check a long prompt with the same CPU graph](#check-a-long-prompt-with-the-same-cpu-graph)
- [Diagnose chained error](#diagnose-chained-error)

## Device boundaries

Each 4×4 stage owns 26 global layers, with six DSA and twenty GDP layers. The sequence axis uses a line and the tensor axis uses a ring. Stage 0 owns layers 0–25 and stage 1 owns 26–51. A 2,560-token chunk gives each SP row 640 tokens. The two stage tests run separately. Concurrent handoff and seam bandwidth require a two-rank run.

| Area | Implementation and remaining work |
|---|---|
| Input and readout | Reuses K3.1 TtParallelEmbedding and expands each local slice to three streams. The validation-only head compares 1,024 sampled vocabulary logits with BF16 weights and FP32 accumulation and output. |
| Wide residual and dense | BF16 streams, FP32 mixing, BFP8_B dense weights and HiFi4 with FP32 accumulation. All decoder inputs use the shared sharded RMSNorm. GDP and dense F1 share K3.1’s TP gather with the input projection, using an 11-tile K block for the 44-tile shard. Packed dense FFNs gather once after normalization and use DRAM for their larger intermediate. |
| DSA | K3.1 TtIndexer, SparseKvTransport and the scaled FP8 cache writer. Compute and score exactly eight index heads from BF16 weights with fused TP query normalization. The TP gate projection uses one 32-column tile. Expose only eight columns to the ring scorer. The shared converter folds 1/√(8 × 128) into the gate weights. Index keys are tiled BFP8_B. Q/K/V/O matrices are BFP8_B. One row-major KV record stores V, K, four FP32 scales and a zero rotary field. The shared sparse SDPA uses `SCALED_FP8_VK` to score only the 256 keys at 1/16 scale and return the 256 values directly. The original 656-byte record still occupies a 704-byte physical row. |
| GDP | K3.1 fused QKV, output-gate, decay and beta input projection with BFP8_B weights and HiFi2. Each TP column projects ten live Q/K/V heads. The 8,448-channel projection shares zero tiles across the two unused lanes. The convolution and outgoing carry use the same tile map. Each rank keeps 640 tokens through Kimi’s convolution history exchange and sequence-parallel relay. Each TP column stores 3, 3, 2 and 2 heads across SP. The FP32 128×64 carry uses temporary zero columns for the square relay. Pack exactly three updates per token, so each rank scans 1,920 rows. Use one log decay per head on the first update. The shared KDA preparation computes prefix, suffix and causal interval decays from nonpositive log sums to handle eleven −20 decays in one tile. KDA prepares at HiFi4 and relays at HiFi3. The raw relay computes the 64 output columns consumed by Flash while the FP32 hop and reduction remain 128 wide. On a 12×10 grid six preparation terms stay in L1. Only the BF16 `final_decay` spills to DRAM (5.625 MiB per chip including tile padding). Flash reads update three, applies SiLU before RMSNorm and uses the TP reduce-scatter projection. Replay covers two slots, rotations, short tails and dirty-slot resets. |
| MoE | FlashMoE adapts the checkpoint to TtMoEBlockFfn. The shared block_order_perm maps router rows, selection bias and both expert matrices into the same column order. Placement checks use physical IDs. Route comparisons invert the mapping to checkpoint IDs. The shared head uses FP32 logit bias for selection and unbiased sigmoid weights. A single head call takes the independent shared input through the donor’s shared_input argument. The TP gather borrows the existing TT_CCL high-bandwidth buffer and semaphores. The head consumes the result before the next layer reuses the buffer. Dispatch, routed experts plus combine and the latent tail each run once. Both expert paths implement squared ReLU with a tanh cap of 16. Shared weights use BFP8_B and HiFi2. Routed weights use BFP4_B and LoFi. For batch one, the shared K3.1 rectangular tail splits each 24-tile K half across eight owners. Each sends three BF16 tiles (6,144 bytes) in one packet and the two panels can project independently. BFP8_B is a control. The down projection uses the eight-way K split adapted from `25184ecc211`. Its BF16 partials reduce on 48 workers, with 24 writers supplying the existing combine. |
| State | The common K3.1 schedule maps six DSA layers and 20 GDP layers per stage. KdaStates holds one FP32 carry and one BF16 history per head. Configs 00 and 01 are KVPE and index, 02 and 03 are the live recurrent and convolution slabs. F4 adds a token scratch slot, excluded from the migration table. |

The table tests round-trip a two-stage protobuf at reduced depth and at 16 users × 1,048,576 positions. The full table contains 54,958,592 entries. The tests verify all 12,915,712 live records, reject nonzero bytes on inactive rows and check every address against the state layout. Keep physical padding and the F4 scratch slot out of the exported address space. The exporter also checks that each bank has room in its address range and that no slabs overlap. Run `python -m pytest "$pkg/tests/perf/test_full_table.py" -s` on a host with room for the unrolled table. The device allocation test excludes model weights, traces and temporary buffers.

## Isolated and packed layers

Generate a reference prefix once. The independent replay checks every physical row for finite values and scores the real prefix on all three streams. The F4 comparison uses a rotated full chunk followed by 65 rows for the same slot, 123 rows for a second slot and one empty lane. Both users start from the same state in the F1 and F4 trials.

```bash
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export M5_GOLDEN=/tmp/flash-eight
python -m "$mod.reference.golden" "$M5_CHECKPOINT" "$M5_GOLDEN" --tokens 1 1723 123 451 897 612 1111 7
launcher=models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh
M5_RANK=0 bash "$launcher" --half top -- "$pkg/tests/layers/test_packed.py" -sxq
M5_RANK=0 bash "$launcher" --half top -- "$pkg/tests/layers/test_resident.py" -sxq
M5_RANK=1 bash "$launcher" --half bottom -- "$pkg/tests/layers/test_resident.py" -sxq
M5_RANK=1 bash "$launcher" --half bottom -- "$pkg/tests/layers/test_layer.py::test_terminal_state_matches_full_layer" -sxq
```

Blaze requests state only at layer 51 on the final stage. Its GDP scan publishes FP32 carry and BF16 convolution history for each live lane before the completion signal. No later layer needs the gate, output projection, residual writes or dense FFN. The terminal test compares both state fields bit for bit through the producer's table with the full path on disjoint slots. It covers partial and rotated continuations, four chunks for one slot, four users and a mixed tail. The mock variant checks command submission only.

Layer observers, the logits harness and the stage timing report still compute the full output of all 52 layers. Keep these profiles distinct from worker throughput.

Use the same CPU thread counts for the reference and block inputs. The eight-token shortcut and shared inputs for layers 3 and 5 reproduce exactly at eight threads. Changing thread count can change the last BF16 bit.

### Check the routed activation independently

Run `TT_VISIBLE_DEVICES=0 python -m pytest "$pkg/tests/ops/test_flat_expert.py" -k activation -s` on one idle Blackhole chip. The test keeps both weight matrices exact in BFP4_B by embedding and selecting the same 1,536 lanes. It checks five ranges separately, from small values through softcap saturation. Negative inputs must produce zero. It compares each output with `clamped_relu2(x.float(), 16)` on the same BF16 inputs.

The production case uses the 7,168-wide split-K path, two pinned experts, LoFi and BFP8_B intermediates. The precision control uses the column path at width 5,120 to fit BF16 X and H in L1. HiFi4 makes both identity products exact in that control. Both plans process four W1 tiles per worker with the same activation code. The narrower control is only for numerical diagnosis.

The PACK thread drives the SFPU after `tile_regs_wait` and waits for its result before packing. MATH can work on another half of DEST during that interval. The cost exposed to the MoE call depends on the tile schedule, memory traffic and time left to drain the last pass. Measure the full block on real routes before attributing a timing change to that interval.

### Shared MoE input

The Flash head uses the normalized FFN stream for its shared expert and the shortcut for routing and latent projection. With one 640-row block and one row chunk, each shared input sender owns one 2 × 11 BF16 tile step per segment. The head keeps this 44 KiB in the tail of the gathered H buffer across both shared passes. The planner checks the live router buffers, disjoint sender families and the number of steps per shard. The sender waits for the multicast loopback before replacing the step. The H exchange uses this space after all X rounds. Other layouts use the original reads.

This saves one 640 × 5,632 BF16 read per chip per MoE call, or 123.75 MiB over a stage. It adds no persistent storage. The timing analyzer charges the original two reads unless the profile records `moe_shared_reuse`. Math still sets the larger head estimate at 512 GB/s. Run `test_shared_input_steps_match_uncached_head` on each stage to compare 10,240 distinct rows before the tail with the F4 path. Measure the head and the complete MoE on the same layer and prompt before assigning any speedup.

### Trace buffer lifetimes

Before capturing either width, the first DSA layer warms both TP gathers used at rotated starts. The aligned warm-up then uses direct writes for the index and main KV. Otherwise a later rotated chunk can create four persistent semaphore buffers inside trace scratch space.

F4 uses Blaze’s per-lane metadata and packed MoE record. The DSA scalars name the separate scratch slot for an inactive lane. GDP reads the same 12-byte record as the completion op. An invalid slot starts a temporary zero scan and skips the state write. It requires no extra recurrent slot. The worker drops invalid completion records. Use `tests/layers/test_trace.py::test_packed_trace` to check ABCD, AAAA, AABB, empty lanes, a 32-token tail and a rotated continuation against separate eager slots. Enable `TT_METAL_TRACE_ALLOC_TRACKING=1` to catch persistent allocations after capture.

Warm the padded MoE head with one 2,559-token input before capturing F1. The full head has a different program key. Compiling the padded head after capture placed its eight persistent DRAM argument tables in addresses already used for temporary outputs by the full trace on a mock 26-layer stage. Those tables occupy 69,248 bytes per DRAM bank. The stage output is intentionally rewritten on every replay. Keep allocation tracking enabled for the program cache and all state.

All Flash indexers compute fresh selections. Drop the dispatch plan after sending the selected KV so its temporary table, compact indices and rank table do not survive the last partial. Retain the shared inbox and replay buffers. A 1M-token sequence must finish without growing the live DRAM allocation, including when the next request starts on a different trace.

To isolate the first partial MoE after replay, run the layer 3 block on the top stage. The mixed case queues 11 partial calls and five full traces. A control queues 16 full traces. Both then feed one live token at slot 12, position 2,560. It checks the device record against the eager path at tile, TP, SP and chunk boundaries, returns to slot 12, then replays a full block. This check uses repeated activations and a replicated metadata page. The multi-user worker and D2H tests exercise the actual sockets.

```bash
bash "$launcher" --half top -- "$pkg/tests/blocks/test_moe.py" -k partial_after_full_trace -sq
```

For the mixed worker sequence, run the first four layers through the normal Flash runtime and shared producer. The test queues 11 eager partials and five full traces, then returns to slot 12 for one token. It checks the exact UINT32 padding before capture, uses the runner’s persistent input and metadata, and compares outputs after forwards 17 and 21 plus the final live state of all 16 slots with eager execution. It uses deterministic IDs by default. Set `PREFILL_PRODUCER_SLOT_TRACES` to a comma-separated list of 16 trace directories to run a specific prompt set. Their lengths must match `BOUNDARY_LENGTHS` in `tests/producer_inputs.py`. This case isolates execution from D2D sockets and completion traffic. With a mock Blackhole Galaxy descriptor, run `test_mock_mixed_trace_buffers` instead. It submits the same commands and checks cache reuse and persistent addresses. No firmware runs in this mode. The physical output and state checks still have to pass.

To exercise both complete 26-layer programs on a host, use `test_mock_resident_trace_depth`. It opens one 4×4 mock stage at a time and reuses the optional checkpoint-specific expert cache. Each stage submits the mixed sequence, then fills all 16 slots to 1,048,576 tokens twice. After warm-up, allocations and program counts must be stable across the gather/dispatch switch and after the second terminal partial. The traces do not access a real tray.

The resident tests build the real D2H stream service and compile the 20-byte tagged completion op. For F1 they verify the 26 tags in warm-up and in both trace captures and the persistent metadata page used by eager partials. The companion `test_mock_resident_packed_boundaries` runs the six F4 batches twice with host callbacks and once with the D2H operation. Each pass has 21 live lanes and three empty lanes. Check all 546 submissions per stage in layer and lane order, four distinct metadata pages, the 16 terminal prefixes and stable program counts. Only a physical run can verify the records reaching the host and the contents of the KV cache.

```bash
TT_METAL_MOCK_CLUSTER_DESC_PATH="$PWD/tt_metal/third_party/tt-cluster-descriptors/blackhole/single_bh_galaxy_clus_desc/single_bh_galaxy_clus_desc.yaml" \
  TT_METAL_TRACE_ALLOC_TRACKING=1 python -m pytest "$pkg/tests/layers/test_trace.py" -k 'test_mock_' -sq
```

```bash
bash "$launcher" --half top -- "$pkg/tests/layers/test_trace.py" -k mixed_first_continuation -sq
```

For a quicker check use `test_layer.py -k family` on the matching half. The resident test loads the stage, exercises the 26 layers independently on slot 15 and retains the F1 and F4 weights. It then chains those layers only if all isolated comparisons passed. Rank 1 receives a reference boundary in this test. The stage callbacks observe queued work. A live acknowledgment still requires ordered completion and transport. DRAM samples taken between layers exclude transient peaks.

Use the donor BFP4_B packing helper to check the implementation, and keep the original CPU graph for the checkpoint accuracy gate. In the plain BFP4_B control, on the first 2,560 rows of layers 5 and 41 the device matched packed weights within 1.30% and 2.03% relative L2. The corresponding errors against the original checkpoint were 8.00% and 20.91%. Layer 41 remains above the 10% limit. One read of all 512 two-matrix experts per layer costs at least 774 µs for BFP4_B or 1,462 µs for the BFP8_B control at 512 GB/s per chip.

### Isolate error over a three-chunk prefix

Use the original 7,680-token Blaze replay and the serving cache. On each half
run both widths with the same residual input for each layer and chunk. Only
the layer's KV or recurrent state carries across chunks. Compare each new
state through the live migration table before the next lane writes, then
check all three output streams. F4 uses three consecutive chunks for slot
15 and an empty fourth lane. These are untimed diagnostics.

```bash
export M5_GOLDEN="$M5_FLASH_CI_ROOT/gold7680"
export PREFILL_TTNN_CACHE="$M5_FLASH_CI_ROOT/ttnn_cache"
M5_RANK=0 bash "$launcher" --half top -- "$pkg/tests/layers/test_prefix.py" -sq
M5_RANK=1 bash "$launcher" --half bottom -- "$pkg/tests/layers/test_prefix.py" -sq
```

Compare the rows at `start=5120` with the Blaze accuracy verdict. If a field
passes here but fails in the complete model, inspect the input from earlier
layers. A prefix failure with the original input calls for a local block
investigation. Keep the full-model gate in both cases.

## Compare the same device request to both references

Build the storage control from a full-chunk raw replay. Only the two routed projections change to the Blaze BFP4_B representation. The CPU recalculates top-10 routes and carries the resulting state forward. Both manifests, the parent hash, every input record and token IDs are checked before opening the mesh. The test reads the device output and all state fields once per layer and scores those same tensors against both references. Both comparisons retain the original gates. The two-rank trace check also replays the text into a second slot and compares its live state bit for bit.

```bash
python -m "$mod.scripts.stored_replay" "$M5_CHECKPOINT" "$M5_GOLDEN" "$work/rounded"
export PREFILL_HF_MODEL="$M5_CHECKPOINT" PREFILL_FORWARD_TOKENS_BUDGET=2560
M5_REAL_REPLAY="$M5_GOLDEN" M5_STORED_REPLAY="$work/rounded" M5_TIMED_TRACE=1 \
    bash "$pkg/scripts/galaxy.sh" python3 -m pytest "$pkg/tests/pipeline/test_blaze.py" -sq
```

### Check a long prompt with the same CPU graph

For a 56,320-token held-out prompt, keep one full-chunk replay in `M5_GOLDEN` for the independent layer checks. Set `long_ids` to the JSON array of 56,320 token IDs. Generate the long reference once on a host with space for one expanded expert bank, all prompt residual streams and two CPU states. Keep the output directory private.

```bash
python -m "$mod.reference.golden" "$M5_CHECKPOINT" "$work/long" --token-file "$long_ids" \
    --chunk-size 2560 --layer-records-only --layer-tail-chunks 1 --checkpoint-layers 3
M5_REAL_REPLAY="$work/long" M5_REPLAY_TAIL_CHUNKS=1 M5_TIMED_TRACE=1 \
    bash "$pkg/scripts/galaxy.sh" python3 -m pytest "$pkg/tests/pipeline/test_blaze.py" -sq
```

The optional checkpoint keeps one hidden activation per chunk at a completed layer boundary. Allow room for two such files while it is being replaced. If recording stops after a checkpoint, repeat the recorder command with `--resume`. This verifies the prompt, reference code, model metadata, replay options, retained records and hidden tensors before reusing progress. A completed run removes the checkpoint.

The recorder expands one layer’s routed weights at a time and processes its chunks in order. It independently replays every CPU block and checks the intermediate tensors and state exactly. It saves embeddings, final norms and last logits for every chunk. Only the requested final chunks retain the per-layer records. The device test requires that exact coverage and verifies each hash. It compares all 52 hidden outputs and 116 live state fields on each retained chunk. Eager and trace must also agree on all live state at the end of the request.

The long test scores the last 32 positions of every chunk against the checkpoint head applied to the recorded FP32 norm. At least eight positions must have a reference gap of one logit or more and every such top token must match. The existing full-vector and last-token checks stay active. Omit both tail options for complete layer coverage.

The stored-weight control accepts the same retained layer window. It replays the entire prefix using only rounded routed matrices and recomputes the router from its own hidden states. Both references keep all final norms and logit vectors. Use the same `--layer-tail-chunks` as the original, and set `M5_REPLAY_TAIL_CHUNKS` to match. The high-margin test still uses the unrounded reference alone.

```bash
python -m "$mod.scripts.stored_replay" "$M5_CHECKPOINT" "$work/long" "$work/long-rounded" \
    --layer-tail-chunks 1 --checkpoint-layers 3
python -m "$mod.scripts.control_report" "$M5_CHECKPOINT" "$work/long" "$work/long-rounded" \
    --layer-tail-chunks 1 --output "$work/control.json"
M5_REAL_REPLAY="$work/long" M5_STORED_REPLAY="$work/long-rounded" M5_REPLAY_TAIL_CHUNKS=1 \
    M5_TIMED_TRACE=1 bash "$pkg/scripts/galaxy.sh" python3 -m pytest "$pkg/tests/pipeline/test_blaze.py" -sq
```

The CPU control report verifies the replay hashes, parent manifest, checkpoint metadata, embeddings and last logits. It measures the drift due to BFP4_B alone using the same PCC, normalized error and margin tests as F1. Every chunk contributes its last 32 predictions and its final logit vector. Only retained chunks contribute all hidden states, cache fields and routing overlap. A control failure records a source of error and leaves the original device targets unchanged.

Each retained layer also reports `token_error`. It pools all three residual streams by token and reports the position with the most squared error, its share and the share of the ten largest positions. Positions are zero-based in the original prompt. The shares describe concentration of squared error and do not affect the PCC or normalized error tests.

## Diagnose chained error

Use a single-chunk FP32 replay from the golden recorder. Compare two CPU chains that round every attention and feed-forward residual write to BF16. The live chain recomputes routing. The control fixes both expert selection and routing weights to the original FP32 record. Both chains use the same reference kernels and maintain separate state. This isolates sensitivity to router changes after rounding. Neither run can replace the unmodified device accuracy test.

```bash
python -m models.demos.nemochonk_flash_422b_a24b_preview.scripts.route_drift "$M5_CHECKPOINT" "$M5_GOLDEN" > route-drift.jsonl
```

Each JSON line reports PCC and relative L2 error against the original output. On MoE layers it also counts matching top-10 selections across the live rows. An eight-token probe at layer 25 measured 21.47% error with live routing and 0.68% with the control. The same probe on the top Galaxy stage measured 19.91% error across three streams, above the 10% limit.
