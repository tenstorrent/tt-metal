# Historical expert calibration experiments

[Flash prefill](../README.md) · [Environment and setup](../README.md#reproduce-the-results)

These experiments measure how much error a different representation could
remove. They require a separate reference, scratch space and weight cache.
The serving conversion uses neither prompt data nor extra weight matrices.
Follow [the routed expert checks](moe.md) for the current implementation.

- [Offline calibration experiments](#offline-calibration-experiments)
- [Measure selective W1 corrections](#measure-selective-w1-corrections)
- [Propagate the fitted weights through the reference](#propagate-the-fitted-weights-through-the-reference)

## Offline calibration experiments

For an independent calibration trial, use a private JSON array of integer token rows, each exactly 2,560 tokens. The collector runs each sequence from offset zero through the original FP32 reference with BF16 checkpoint weights. It retains only the latent inputs, routes and token IDs. Use separate calibration and evaluation prompts. Collection and loading reject any 24-token span shared with the evaluation replay. The layer files contain prompt data and belong outside the checkout.

```bash
export M5_GOLDEN="$work/replay"
python -m "$mod.scripts.routed_calibration" "$M5_CHECKPOINT" "$M5_GOLDEN" "$work/train_tokens.json" "$work/cal"
python -m "$mod.scripts.routed_precision" "$M5_CHECKPOINT" "$M5_GOLDEN" "$M5_BLOCK_INPUTS" \
    --layers 8 11 --starts 0 2560 5120 --calibration "$work/cal"
M5_MOE_CALIBRATION="$work/cal" M5_RANK=0 M5_SWEEP_MOE_LAYERS=1 M5_MOE_CHUNKS=3 \
    bash "$launcher" --half top -- "$pkg/tests/perf/test_blocks.py" -k 'moe8 or moe11' -sq
```

To reuse each loaded layer for a second prompt, set `M5_MOE_EXTRA_REPLAYS` on the block test to a JSON list such as `[{"inputs":"/path/to/long/blocks","golden":"/path/to/long/replay","start":53760}]`. Each entry selects one full chunk unless it specifies `"chunks"`. Choose distinct offsets because results are keyed by layer and position. Each fixture must match the source record for its own prompt. Calibration checks the checkpoint and excludes shared token spans against every replay before fitting. Every call still uses batch one and the same accuracy and timing gates.

The trial takes two sweeps over each routed matrix at a fixed BFP4_B scale per 16 outputs. W1 minimizes error on 128 latent directions and uses the dominant direction to break ties. W2 uses 128 activation samples per expert to match the original two-matrix output, including the change in clamped ReLU². A penalty on weight changes limits overfitting. Tune `NUMBA_NUM_THREADS` and `OMP_NUM_THREADS` for the CPU allocation. The fitted layer uses about 21 GiB of extra host memory.

Both trial paths check all 1,024 matrices with the existing TTNN packer. The device test uses the normal MoE block and a separate tensor cache key. It recomputes the storage reference for the fitted weights. The CPU and device results include `calibration_sha256`. Require PCC ≥ 0.99 and normalized RMS error ≤ 0.10 against the original checkpoint for every chunk, as well as parity with the new stored-weight reference. Standard qualification runs clear the trial flag. This trial leaves the serving weights unchanged.

## Measure selective W1 corrections

Set `M5_MOE_UP_RESIDUAL=resident` with `M5_MOE_CALIBRATION` and an unset `PREFILL_TTNN_CACHE` to time the fixed eight-layer correction profile below. In this F1 sweep every routed layer uses fitted weights. The separate residency test uses standard weights outside the eight corrected layers. The sweep reports the same `routed_sha256` as the CPU replay for each identical set of W1, W2 and residual matrices. This digest also separates fitted tensor caches when the offline rounding recipe changes. All hashing runs before timing.

For a separate F1 block experiment, set `M5_MOE_UP_RESIDUAL` to the number of corrected experts per chip (1 to 32) and use the same held-out inputs and calibration as the fitted control. Disable the tensor cache so a single-matrix W1 cannot be loaded in place of the two-matrix trial.

```bash
(
    unset PREFILL_TTNN_CACHE
    M5_MOE_CALIBRATION="$work/cal" M5_MOE_UP_RESIDUAL=8 M5_RANK=1 M5_SWEEP_MOE_LAYERS=1 M5_MOE_CHUNKS=3 \
        bash "$launcher" --half bottom -- "$pkg/tests/perf/test_blocks.py" -k 'moe37 or moe38' -sq
)
```

Rank experts within each chip by mean normalized squared routing weight across calibration chunks. Keep the original router order and send each expert to the same chip. The leading local slots get a second BFP4_B matrix containing the rounded difference between checkpoint W1 and fitted W1. Accumulate both matmuls in the same destination before clamped ReLU². The same W2, eight-way K split, dispatch, combine and state layout apply. Verify every extra matrix by TTNN readback. Use the sum of the stored W1 matrices for the packed reference and keep the original checkpoint gate.

Each slot adds 5.90625 MiB per chip per layer. Eight slots add 47.25 MiB. Activation traffic depends on routes. The owner roofline counts only the active extra matrices and their padded rows. Compare the 56 up workers with the 48 down workers and use the larger compute bound. When comparing trials, require the same input digest, ordered logical IDs, BF16 scores, per-chip assignment counts, padded row counts and dispatch traffic. The serving worker uses the standard weight profile. Select the corrections separately for the block benchmark, resident check and CPU replay.

The lower-stage residency test loads the real weights for layers 26–51 and allocates 16 users at full capacity. It uses eight extra W1 matrices per chip for layers 32, 33, 34, 37, 41 and 42, twelve for layer 38 and four for layer 40. These add 378 MiB per chip in total. Each layer shares the routed weights between F1 and F4. Layers with positive correction counts share one workspace per width while keeping their own packed layouts and programs. Standard layers may use the ordinary weight cache. Corrected layers always load from the fitted weights.

Use three original chunks and one chunk from a separate original replay for this test. Set `M5_MOE_EXTRA_REPLAYS` as in [the original controls](#offline-calibration-experiments) with one entry for the second prompt. The test runs all four inputs separately and packed on the corrected layers and two standard controls. It checks every lane against its stored reference and checks each corrected layer against the original checkpoint. Repeating the entire sequence must preserve output hashes and warmed device allocations.

```bash
M5_MOE_CALIBRATION="$work/cal" M5_RANK=1 \
    bash "$launcher" --half bottom -- "$pkg/tests/layers/test_moe_resident.py" -sq
```

## Propagate the fitted weights through the reference

After checking individual experts, repeat the CPU replay with fresh router decisions and recurrent state at each layer. Match the original replay's CPU thread settings to avoid reduction-order differences before the first routed layer. Keep the fitted output in its own directory.

```bash
python -m "$mod.scripts.stored_replay" "$M5_CHECKPOINT" "$M5_GOLDEN" "$work/fitted" \
    --calibration "$work/cal" --checkpoint-layers 2
```

To include the same selective W1 corrections on top of the fitted profile, use the default 4×4 expert placement and a separate output folder. All other routed layers in this CPU run retain their fitted matrices. The replay records the affected layers, counts and owner order and checks them before resuming.

```bash
python -m "$mod.scripts.stored_replay" "$M5_CHECKPOINT" "$M5_GOLDEN" "$work/corrected" \
    --calibration "$work/cal" --checkpoint-layers 2 \
    --up-residual 32 8 --up-residual 33 8 --up-residual 34 8 --up-residual 37 8 \
    --up-residual 38 12 --up-residual 40 4 --up-residual 41 8 --up-residual 42 8
```

Add `--layer-tail-chunks 1` if the source retained only the last chunk's layer records. The entire prefix still runs. To resume at a saved boundary, repeat the same command with `--resume`. A changed calibration file, including one used by an earlier layer, invalidates the saved boundary. The replay checks all expert matrices against the TTNN packer and retains one fitted layer at a time. It reports the hidden outputs, router overlap, state and final logits against the original checkpoint. The calibrated profile is distinct from the standard storage control and is rejected as `M5_STORED_REPLAY` by the standard worker test.

For a paired F1 device check, use the same original prompt and the fitted or corrected replay it produced. Use the same CPU thread settings on each rank as in the reference run. Set the three input directories explicitly. Both ranks validate the parent, prompt, layer coverage, code, calibration files, owner order and correction counts. The first retained boundary of each routed CPU layer carries a digest of every verified W1, W2 and extra W1 by checkpoint expert ID. Compare it to the fresh device-side packer's input before uploading routed weights. Keep every non-routed weight, the resident stage and the normal layer observations on the existing Python path.

```bash
M5_REAL_REPLAY="$M5_GOLDEN" M5_STORED_REPLAY="$work/corrected" \
    M5_MOE_CALIBRATION="$work/cal" NUMBA_THREADING_LAYER=omp NUMBA_NUM_THREADS=8 \
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PREFILL_FORWARD_TOKENS_BUDGET=2560 \
    bash "$pkg/scripts/galaxy.sh" python3 -m pytest "$pkg/tests/pipeline/test_blaze.py" -sq
```

The two-stage test prepares a single routed layer per rank at a time. It releases each layer's fitted CPU matrices after the ordinary F1 block owns its weights. The test requires a complete matching reference even if a calibration folder is already present. Standard worker comparisons continue to reject trial profiles. Pass the original checkpoint checks alongside the paired packed-weight checks before considering a serving change.

For the resident test, point `M5_GOLDEN` at the original replay. Each half holds 16 slots at 1,048,576 tokens and initializes both forward widths sharing routed weights. Check all 2,560 rows on all three streams, the data read by the Blaze producer and the MoE placement table. The four-layer trace test uses distinct eager and replay slots. Aligned full chunks use trace replay. Rotated starts and tails use the eager fallback with the persistent trace buffers. Both paths must produce the same complete output, including padding, and the same live state.

```bash
export M5_GOLDEN="$work/replay"
M5_RANK=0 bash "$launcher" --half top -- "$pkg/tests/layers/test_resident.py" -k resident_stage -sq
M5_RANK=1 bash "$launcher" --half bottom -- "$pkg/tests/layers/test_resident.py" -k resident_stage -sq
bash "$launcher" --half top -- "$pkg/tests/layers/test_trace.py" -sq
```
