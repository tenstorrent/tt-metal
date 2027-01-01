# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device, the 4-chip ring (one LoudBox row): full-size encoder layers, each on its own, the full 27-layer
encoder and the full model against reference outputs saved by `goldens.py`, real weights. Also
`test_model_trace_perf`, which asserts the traced model's time in every bucket (`PERF_CASES`) and checks no output.

The images are `grids.FULL_SIZE_IMAGES`, each with its own saved outputs.

The reference outputs are fp32 (`goldens.py`): the bf16 reference's own
rounding is larger than the device's error in deeper layers. The CPU reference is slow at this
length, so it is not recomputed here: generate it once per size with
`python -m models.experimental.kimi_k3_moonvit_v2.tests.goldens --grid <H>x<W>`.
The tests that check outputs skip when `$MOONVIT_GOLDEN_DIR` is unset, or the saved outputs or the
checkpoint are missing; `test_model_trace_perf` needs only the checkpoint.

Every chip holds real rows (at 256x256 and 510x132, 16,896 on chips 0-2, and 14,848 and 16,632 on chip 3; at 144x496,
18,432 on chips 0-2 and 16,128 on chip 3),
so besides the PCC over the whole image each chip's real rows (in window order, as the device splits
it) are checked on their own; a wrong chip cannot hide behind three right ones.

The other `_trace` variants are the traced perf tests: they capture the same forward in a trace, check its
first replay (it must equal the untraced run exactly and pass the same checks), then time back-to-back
replays on the saved input. The encoder and model ones, and `test_model_trace_perf`, trace the model as
the service does (`ModelTraces`: the encoder trace, then the merge-and-project trace of the grid's frame count, one
frame except for the videos of `test_model_trace_perf`). The layer one runs
TRACE_LAYER only, twice per replay, so that back-to-back replays alternate CCL slots (`layer_forward(twice=True)`).
"""

from __future__ import annotations

import time

import pytest
import torch
from loguru import logger

import ttnn

from models.experimental.kimi_k3_moonvit_v2.reference.checkpoint import checkpoint_path
from models.experimental.kimi_k3_moonvit_v2.tests import goldens
from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    CI,
    GALAXY_SHAPE,
    LOUDBOX_SHAPE,
    ModelTraces,
    REAL,
    ALL_LAYERS,
    RING,
    RING_TRACE,
    Trace,
    assert_quality_parts,
    assert_same_as_untraced,
    build_model,
    logical_length_tensor,
    random_patches,
    ring_parallel,
    sp_gather,
    sp_shard,
)
from models.experimental.kimi_k3_moonvit_v2.tests.grids import FULL_SIZE_IMAGES, PERF_CASES
from models.experimental.kimi_k3_moonvit_v2.tests import host_prep
from models.experimental.kimi_k3_moonvit_v2.tt.bucket_config import BUCKETS, select_bucket
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import compute_kernel_config, resolve_parallel
from models.experimental.kimi_k3_moonvit_v2.tt.rope import TT_Rope
from models.experimental.kimi_k3_moonvit_v2.tt.vision_block import TT_Vision_Block

SEED = 0
TRACE_LAYER = 0
# Against the fp32 outputs, over every row and over each chip's quarter. Relative RMSE is RMS error over
# the golden's standard deviation; limits as in common.py.
LAYER_PCC = 0.99
LAYER_RELATIVE_RMSE = 0.03
ENCODER_PCC = 0.99
ENCODER_RELATIVE_RMSE = 0.15
MODEL_RELATIVE_RMSE = 0.17


@pytest.fixture(params=list(FULL_SIZE_IMAGES.values()), ids=list(FULL_SIZE_IMAGES))
def image_grid(request) -> tuple[int, int]:
    """`(h, w)` of the image, in patches."""
    return request.param


@pytest.fixture
def saved(image_grid):
    """`goldens.load` for this image; skips when the outputs or the checkpoint are missing."""
    h, w = image_grid
    if checkpoint_path() is None:
        pytest.skip("set $KIMI_K3_HF_MODEL to a Kimi-K3 checkpoint folder")
    if goldens.golden_dir() is None:
        pytest.skip(f"set ${goldens.GOLDEN_DIR_ENV} to the folder that holds the saved outputs")
    folder = goldens.case_dir(h, w, SEED)
    if not (folder / "meta.json").is_file():
        pytest.skip(f"no saved outputs in {folder}; run goldens.py --grid {h}x{w}")

    def load(name: str) -> torch.Tensor:
        if not (folder / f"{name}.pt").is_file():
            pytest.skip(f"no {name}.pt in {folder}; run goldens.py --grid {h}x{w} (it resumes)")
        return goldens.load(h, w, SEED, name)

    return load


def check_quality(
    golden: torch.Tensor,
    actual: torch.Tensor,
    pcc: float,
    relative_rmse: float | None,
    config,
    sp_factor: int,
    image_grid: tuple[int, int],
    label: str,
    merged: bool = False,
) -> None:
    """`quality` over every row, then over each chip's real rows. Both in raster order; each chip's rows
    are taken in window order, the order the rows are split across the ring, at the chip's share of
    the image's bucket. `merged`: one row per 2x2 window (merger and projector outputs), already in the order
    the ring splits them."""
    parts = [("all", golden, actual)]
    if merged:
        golden_w, actual_w = golden, actual
    else:
        golden_w, actual_w = (
            host_prep.to_window_order(t, 1, *image_grid, config.merge_kernel_size) for t in (golden, actual)
        )
    rows = select_bucket(config, 1, *image_grid).padded_length // (config.merge_area if merged else 1) // sp_factor
    for chip in range(sp_factor):
        part = slice(chip * rows, min((chip + 1) * rows, golden_w.shape[0]))
        parts.append((f"chip {chip}", golden_w[part], actual_w[part]))
    assert_quality_parts(parts, pcc, relative_rmse, label)


def to_host(t: ttnn.Tensor, mesh_device: ttnn.MeshDevice, config, image_grid) -> torch.Tensor:
    """Gather the device rows and put them back in raster order."""
    h, w = image_grid
    return host_prep.from_window_order(sp_gather(t, mesh_device, h * w), 1, h, w, config.merge_kernel_size)


def share_parameters(source, target) -> None:
    """Point every parameter of `target` at the device tensor of the same parameter in `source`, a module
    tree of the same structure, so the two run on one copy of the weights."""
    for (name, child), (target_name, target_child) in zip(
        source.named_children(), target.named_children(), strict=True
    ):
        assert name == target_name, (name, target_name)
        share_parameters(child, target_child)
    for (name, parameter), (target_name, target_parameter) in zip(
        source.named_parameters(), target.named_parameters(), strict=True
    ):
        assert name == target_name, (name, target_name)
        target_parameter._data = parameter.data


def layer_forward(mesh_device, config, reference, saved, image_grid, layer, *, twice=False):
    """`(forward, parallel)`: `forward()` runs `blocks[layer]` on the saved input to that block (the
    patch-embed output for layer 0, else the previous block's saved output), held on device.
    It can run once: the block frees its input.

    `twice`: `forward()` runs the block on a copy of that input, then on a second copy on CCL slot 1 (the first
    run is on slot 0; same weights), and returns the second output. It can run again. Back-to-back trace replays
    then never run two ring attention calls in a row on the same slot (see `ccl.py`)."""
    parallel = resolve_parallel(mesh_device, *ring_parallel(mesh_device), config)
    kernel_config = compute_kernel_config(mesh_device)
    tt = TT_Vision_Block(
        config, mesh_device=mesh_device, parallel=parallel, compute_kernel_config=kernel_config, ccl_slot=0
    )
    tt.load_torch_state_dict(reference.vision_tower.encoder.blocks[layer].state_dict())

    h, w = image_grid
    bucket = select_bucket(config, 1, h, w)
    x = saved("patch_embed" if layer == 0 else goldens.block_name(layer - 1))
    tt_rope = TT_Rope(config, padded_length=bucket.padded_length, mesh_device=mesh_device, parallel=parallel)
    rope = tt_rope.write(*host_prep.rope_tables(config, 1, h, w, bucket.padded_length))
    x_window = host_prep.to_window_order(x, 1, h, w, config.merge_kernel_size)
    x_dev = sp_shard(x_window, mesh_device, bucket.padded_length, ttnn.float32)
    logical_n = logical_length_tensor(mesh_device, h * w)
    if not twice:
        return (lambda: tt(x_dev, rope, logical_n, bucket.op_configs)), parallel

    tt_slot1 = TT_Vision_Block(
        config, mesh_device=mesh_device, parallel=parallel, compute_kernel_config=kernel_config, ccl_slot=1
    )
    share_parameters(tt, tt_slot1)

    def forward():
        # A block frees its input, so each run gets a copy.
        ttnn.deallocate(tt(ttnn.clone(x_dev), rope, logical_n, bucket.op_configs))
        return tt_slot1(ttnn.clone(x_dev), rope, logical_n, bucket.op_configs)

    return forward, parallel


def check_layer(saved, out, config, parallel, image_grid, layer, label=""):
    check_quality(
        saved(goldens.block_name(layer)),
        out,
        LAYER_PCC,
        LAYER_RELATIVE_RMSE,
        config,
        parallel.sp_factor,
        image_grid,
        f"{label}layer {layer}",
    )


@RING
@REAL
@ALL_LAYERS
def test_full_size_layer(mesh_device, config, reference, saved, image_grid, layer):
    """`blocks[layer]` on the saved input to that block against its saved output. Each layer's own
    error, without the error of the layers before it."""
    forward, parallel = layer_forward(mesh_device, config, reference, saved, image_grid, layer)
    out = to_host(forward(), mesh_device, config, image_grid)
    check_layer(saved, out, config, parallel, image_grid, layer)


@RING_TRACE
@REAL
def test_full_size_layer_trace(mesh_device, config, reference, saved, image_grid):
    """`test_full_size_layer` traced, for `blocks[TRACE_LAYER]`. The trace runs the layer twice on the
    same input (CCL slots 0 and 1, `layer_forward(twice=True)`); the time per layer is half a replay,
    and includes copying the input."""
    layer = TRACE_LAYER
    h, w = image_grid
    forward, parallel = layer_forward(mesh_device, config, reference, saved, image_grid, layer, twice=True)
    out = forward()
    untraced = to_host(out, mesh_device, config, image_grid)
    ttnn.deallocate(out)

    with Trace(mesh_device, forward) as trace:
        out = to_host(trace.replay(), mesh_device, config, image_grid)
        assert_same_as_untraced(untraced, out, f"layer {layer}")
        check_layer(saved, out, config, parallel, image_grid, layer, "traced ")
        milliseconds = trace.time_replays(f"full-size {h}x{w} layer {layer}, run twice")
        logger.info(f"full-size {h}x{w} layer {layer}: {milliseconds / 2:.3f} ms per traced layer")


def model_inputs(mesh_device, config, reference, image_grid):
    """`(model, pixels, grid_thws)`: the full model with the checkpoint's weights, and the pixels `goldens.py` used."""
    tt = build_model(mesh_device, config, reference)
    pixels, grid_thws = random_patches(config, [(1, *image_grid)], SEED)
    return tt, pixels, grid_thws


def check_encoder(saved, out, config, parallel, image_grid, label=""):
    check_quality(
        saved("final_layernorm"),
        out,
        ENCODER_PCC,
        ENCODER_RELATIVE_RMSE,
        config,
        parallel.sp_factor,
        image_grid,
        f"{label}encoder",
    )


@RING
@REAL
def test_full_size_encoder(mesh_device, config, reference, saved, image_grid):
    """Patch embed then all 27 blocks and the final norm on the same pixels `goldens.py` used, against
    the saved patch-embed and `final_layernorm` outputs."""
    tt, pixels, grid_thws = model_inputs(mesh_device, config, reference, image_grid)
    bucket, _ = tt.prepare_inputs(pixels, grid_thws)
    inputs = bucket.encoder_inputs()
    x = tt.vision_tower.patch_embed(inputs["patches"], inputs["pos_emb"], inputs["op_configs"])
    # Checked first so a wrong encoder input is reported as such, not as an encoder error.
    check_quality(
        saved("patch_embed"),
        to_host(x, mesh_device, config, image_grid),
        LAYER_PCC,
        LAYER_RELATIVE_RMSE,
        config,
        tt.parallel.sp_factor,
        image_grid,
        "patch embed",
    )
    out = tt.vision_tower.encoder(x, inputs["rope"], inputs["logical_n"], inputs["op_configs"])
    check_encoder(saved, to_host(out, mesh_device, config, image_grid), config, tt.parallel, image_grid)


@RING_TRACE
@REAL
def test_full_size_encoder_trace(mesh_device, config, reference, saved, image_grid):
    """`test_full_size_encoder` traced as the service traces it: the encoder trace of `ModelTraces` (patch embed
    through the final norm), checked on its output only (`test_full_size_encoder` checks the patch embed), and timed
    on its own."""
    tt, pixels, grid_thws = model_inputs(mesh_device, config, reference, image_grid)
    h, w = image_grid
    bucket, frames = tt.prepare_inputs(pixels, grid_thws)
    out = tt.encode(bucket)
    untraced = to_host(out, mesh_device, config, image_grid)
    ttnn.deallocate(out)

    with ModelTraces(tt) as traces:
        traces.replay(bucket, frames)
        out = to_host(bucket.traces.encoder.output, mesh_device, config, image_grid)
        assert_same_as_untraced(untraced, out, "encoder")
        check_encoder(saved, out, config, tt.parallel, image_grid, "traced ")
        traces.time_encoder_replays(
            f"full-size {h}x{w} patch embed + {config.num_hidden_layers}-layer encoder (encoder trace)",
            bucket,
        )


def check_model(saved, out, config, parallel, image_grid, label=""):
    check_quality(
        saved("mm_projector"),
        out,
        ENCODER_PCC,
        MODEL_RELATIVE_RMSE,
        config,
        parallel.sp_factor,
        image_grid,
        f"{label}model",
        merged=True,
    )


@RING
@REAL
def test_full_size_model(mesh_device, config, reference, saved, image_grid):
    """The full model (patch embed, all 27 blocks, final norm, patch merger, projector) on the pixels
    `goldens.py` used, against the saved `mm_projector` output."""
    tt, pixels, grid_thws = model_inputs(mesh_device, config, reference, image_grid)
    check_model(saved, tt.run(pixels, grid_thws), config, tt.parallel, image_grid)


@RING_TRACE
@REAL
def test_full_size_model_trace(mesh_device, config, reference, saved, image_grid):
    """`test_full_size_model` traced as the service traces it (`ModelTraces`: the encoder trace, then the
    merge-and-project trace of one frame). Host prep, the input writes and the gather stay outside them. Logs the
    traced device time, then one host-in, host-out run that rewrites the inputs, replays and gathers (`run` with the
    traces)."""
    tt, pixels, grid_thws = model_inputs(mesh_device, config, reference, image_grid)
    h, w = image_grid
    merged_n = h * w // config.merge_area
    bucket, frames = tt.prepare_inputs(pixels, grid_thws)
    inputs = bucket.encoder_inputs()

    out = tt(bucket, frames)
    untraced = tt.gather_output(out, logical_n=merged_n)
    ttnn.deallocate(out)

    with ModelTraces(tt) as traces:
        out = tt.gather_output(traces.replay(bucket, frames), logical_n=merged_n)
        assert_same_as_untraced(untraced, out, "model")
        check_model(saved, out, config, tt.parallel, image_grid, "traced ")
        traces.time_replays(
            f"full-size {h}x{w} model ({config.num_hidden_layers} layers, merger, projector)",
            bucket,
            frames,
        )

        # Host in, host out. The inputs are rewritten in place, so the traces read the new values.
        start = time.perf_counter()
        prepared = tt.prepare_inputs(pixels, grid_thws)
        written = time.perf_counter()
        replayed = traces.replay(*prepared)
        ran = time.perf_counter()
        out = tt.gather_output(replayed, logical_n=merged_n)
        done = time.perf_counter()
        assert prepared == (bucket, frames)
        assert all(bucket.encoder_inputs()[k] is inputs[k] for k in ("patches", "pos_emb", "logical_n"))
        assert_same_as_untraced(untraced, out, "model, host in, host out")
        logger.info(
            f"full-size {h}x{w} model host in, host out: {(done - start) * 1e3:.1f} ms "
            f"(host prep + input writes {(written - start) * 1e3:.1f} ms, traced replay "
            f"{(ran - written) * 1e3:.1f} ms, gather {(done - ran) * 1e3:.1f} ms)"
        )


@CI
@RING_TRACE
@REAL
@pytest.mark.timeout(600)  # estimate for the CI Galaxy
def test_model_trace_perf(mesh_device, config, reference):
    """The full model traced as the service traces it, timed in every bucket on its PERF_CASES. For time only: no saved
    outputs, no output checks. Asserts each time per replay (the encoder trace, then the merge-and-project trace of the
    grid's frame count) is within the case's limits for the system mesh; one with no limits there is only logged.
    Every grid is timed before any failure is raised."""
    system_shape = tuple(ttnn._ttnn.multi_device.SystemMeshDescriptor().shape())
    if system_shape not in (LOUDBOX_SHAPE, GALAXY_SHAPE):
        pytest.skip(f"no time limit for system mesh {system_shape}")
    tt = build_model(mesh_device, config, reference)
    failures = []
    with ModelTraces(tt) as traces:
        for bucket_config in BUCKETS:
            padded_length = bucket_config.padded_length
            for name, case in PERF_CASES[padded_length].items():
                t, h, w = case.grid
                bucket, frames = tt.prepare_inputs(*random_patches(config, [(t, h, w)], SEED))
                assert bucket.padded_length == padded_length
                label = f"model in {padded_length} rows, {name} {t}x{h}x{w}"
                milliseconds = traces.time_replays(label, bucket, frames)
                limits = case.limits_ms.get(system_shape)
                if limits is None:
                    logger.warning(f"{label}: no time limit for system mesh {system_shape}")
                elif not limits[0] <= milliseconds <= limits[1]:
                    failures.append(f"{label}: {milliseconds:.1f} ms per traced replay outside {limits} ms")
    assert not failures, f"on {system_shape}: {failures}"
