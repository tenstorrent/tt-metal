# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device, the 4-chip ring (one LoudBox row): full-size encoder layers, each on its own, the full 27-layer
encoder and the full model against reference outputs saved by `goldens.py`, real weights. Also
`test_full_size_model_trace_perf`, random or real weights, which asserts the traced model's time on the largest image
and video sequences (`PERF_GRIDS`) and checks no output.

Three image sizes (`SIZES`), each with its own saved outputs:
  256x256: 65,536 of the 73,728 padded rows real
  510x132: 67,320 real rows, the largest grid the processor makes (`MAX_PROCESSOR_PATCHES`)
  144x496: 71,424 real rows, the patch count of the largest video chunk (`MAX_CHUNK_PATCHES`), as one image

The reference outputs are fp32 (`goldens.py`): the bf16 reference's own
rounding is larger than the device's error in deeper layers. The CPU reference is slow at this
length, so it is not recomputed here: generate it once per size with
`python -m models.experimental.kimi_k3_moonvit_v2.tests.goldens --grid <H>x<W>`.
The tests that check outputs skip when `$MOONVIT_GOLDEN_DIR` is unset, or the saved outputs or the
checkpoint are missing; `test_full_size_model_trace_perf` needs no saved outputs.

Every chip holds real rows (18,432 on chips 0-2; on chip 3, 10,240 at 256x256, 12,024 at 510x132 and
16,128 at 144x496),
so besides the PCC over the whole image each chip's real rows (in window order, as the device splits
it) are checked on their own; a wrong chip cannot hide behind three right ones.

The other `_trace` variants are the traced perf tests: they capture the same forward in a trace, check its
first replay (it must equal the untraced run exactly and pass the same checks), then time back-to-back
replays on the saved input. The encoder and model ones, and `test_full_size_model_trace_perf`, trace the model as
the service does (`ModelTraces`: the encoder trace, then the merge-and-project trace of the grid's frame count, one
frame except for the perf test's video case). The layer one runs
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
    LOUDBOX_SHAPE,
    ModelTraces,
    REAL,
    RING_SIZE,
    SYNTHETIC,
    ALL_LAYERS,
    RING,
    RING_TRACE,
    Trace,
    assert_quality_parts,
    assert_same_as_untraced,
    logical_length_tensor,
    random_patches,
    ring_parallel,
    sp_gather,
    sp_shard,
)
from models.experimental.kimi_k3_moonvit_v2.tt import host_prep
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import (
    compute_kernel_config,
    resolve_parallel,
)
from models.experimental.kimi_k3_moonvit_v2.tt.patch_embed import TT_Patch_Embed
from models.experimental.kimi_k3_moonvit_v2.tt.rope import TT_Rope
from models.experimental.kimi_k3_moonvit_v2.tt.trace import ENCODER_INPUTS
from models.experimental.kimi_k3_moonvit_v2.tt.vision_block import TT_Vision_Block
from models.experimental.kimi_k3_moonvit_v2.tt.vision_model import TT_MoonViT_Encoder, TT_MoonViT_Vision_Model

# Image sizes in patches, each against its own saved outputs (`goldens.case_dir`).
SIZES = {"256x256": (256, 256), "510x132": (510, 132), "144x496": (144, 496)}
SEED = 0
TRACE_LAYER = 0
# Against the fp32 outputs, over every row and over each chip's quarter. Relative RMSE is RMS error over
# the golden's standard deviation; limits as in common.py.
LAYER_PCC = 0.99
LAYER_RELATIVE_RMSE = 0.03
ENCODER_PCC = 0.99
ENCODER_RELATIVE_RMSE = 0.15
MODEL_RELATIVE_RMSE = 0.17
# `test_full_size_model_trace_perf`: (t, h, w) grids of the largest sequence the model is sized for
# (`MAX_CHUNK_PATCHES`), each as the service runs it:
#   image: 144x496, one frame
#   video: 4x496x36, the largest video chunk, through the merge-and-project trace of 4 frames
# and per case and system mesh, the (lower, upper) limits on one traced replay of the model there, with headroom
# around the current time so run-to-run noise does not fail it. Falling below the lower limit means the model got
# faster (or skipped work): check it and tighten both limits. A case with no limits for the system mesh logs its time
# and skips.
# CI runs this test on `bh_sc1`, the 8 kW (power-capped) Galaxy pool; the ring joint SDPA perf job runs on the
# 14 kW pool, `bh_sc1_high_power`.
PERF_GRIDS = {"image": (1, 144, 496), "video": (4, 496, 36)}
GALAXY_SHAPE = (8, RING_SIZE)
MODEL_TRACE_LIMIT_MS = {
    "image": {LOUDBOX_SHAPE: (2450, 2750), GALAXY_SHAPE: (3410, 3770)},
    "video": {LOUDBOX_SHAPE: (2480, 2780), GALAXY_SHAPE: (3410, 3770)},
}


@pytest.fixture(params=list(SIZES.values()), ids=list(SIZES))
def size(request) -> tuple[int, int]:
    """`(H, W)` of the image, in patches."""
    return request.param


@pytest.fixture
def saved(size):
    """`goldens.load` for this size; skips when the outputs or the checkpoint are missing."""
    H, W = size
    if checkpoint_path() is None:
        pytest.skip("set $KIMI_K3_HF_MODEL to a Kimi-K3 checkpoint folder")
    if goldens.golden_dir() is None:
        pytest.skip(f"set ${goldens.GOLDEN_DIR_ENV} to the folder that holds the saved outputs")
    folder = goldens.case_dir(H, W, SEED)
    if not (folder / "meta.json").is_file():
        pytest.skip(f"no saved outputs in {folder}; run goldens.py --grid {H}x{W}")

    def load(name: str) -> torch.Tensor:
        if not (folder / f"{name}.pt").is_file():
            pytest.skip(f"no {name}.pt in {folder}; run goldens.py --grid {H}x{W} (it resumes)")
        return goldens.load(H, W, SEED, name)

    return load


def check_quality(
    golden: torch.Tensor,
    actual: torch.Tensor,
    pcc: float,
    relative_rmse: float | None,
    config,
    sp_factor: int,
    size: tuple[int, int],
    label: str,
    merged: bool = False,
) -> None:
    """`quality` over every row, then over each chip's real rows. Both in raster order; each chip's rows
    are taken in window order, the order the rows are split across the ring, at the chip's share of
    `max_patches`. `merged`: one row per 2x2 window (merger and projector outputs), already in the order
    the ring splits them."""
    parts = [("all", golden, actual)]
    if merged:
        golden_w, actual_w = golden, actual
    else:
        golden_w, actual_w = (host_prep.to_window_order(t, *size, config.merge_kernel_size) for t in (golden, actual))
    rows = config.max_patches // (config.merge_area if merged else 1) // sp_factor
    for chip in range(sp_factor):
        part = slice(chip * rows, min((chip + 1) * rows, golden_w.shape[0]))
        parts.append((f"chip {chip}", golden_w[part], actual_w[part]))
    assert_quality_parts(parts, pcc, relative_rmse, label)


def to_host(t: ttnn.Tensor, mesh_device, sp_axis: int, config, size) -> torch.Tensor:
    """Gather the device rows and put them back in raster order."""
    H, W = size
    return host_prep.from_window_order(sp_gather(t, mesh_device, sp_axis, H * W), H, W, config.merge_kernel_size)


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


def layer_forward(mesh_device, sp_axis, num_links, config, reference, saved, size, layer, *, twice=False):
    """`(forward, parallel)`: `forward()` runs `blocks[layer]` on the saved input to that block (the
    patch-embed output for layer 0, else the previous block's saved output), held on device.

    `twice`: `forward()` runs the block on that input a second time, on CCL slot 1 (the first run is on
    slot 0; same weights), and returns the second output. Back-to-back trace replays then never run two
    ring attention calls in a row on the same slot (see `ccl.py`)."""
    parallel = resolve_parallel(mesh_device, *ring_parallel(mesh_device, sp_axis, num_links), config)
    ckc = compute_kernel_config(mesh_device)
    tt = TT_Vision_Block(config, mesh_device=mesh_device, parallel=parallel, compute_kernel_config=ckc, ccl_slot=0)
    tt.load_torch_state_dict(reference.vision_tower.encoder.blocks[layer].state_dict())

    H, W = size
    x = saved("patch_embed" if layer == 0 else goldens.block_file(layer - 1)[:-3])
    rope = TT_Rope(config, mesh_device=mesh_device, parallel=parallel).write(*host_prep.rope_tables(config, H, W))
    x_window = host_prep.to_window_order(x, H, W, config.merge_kernel_size)
    x_dev = sp_shard(x_window, mesh_device, sp_axis, config.max_patches, ttnn.float32)
    logical_n = logical_length_tensor(mesh_device, H * W)
    if not twice:
        return (lambda: tt(x_dev, rope, logical_n)), parallel

    tt_slot1 = TT_Vision_Block(
        config, mesh_device=mesh_device, parallel=parallel, compute_kernel_config=ckc, ccl_slot=1
    )
    share_parameters(tt, tt_slot1)

    def forward():
        ttnn.deallocate(tt(x_dev, rope, logical_n))
        return tt_slot1(x_dev, rope, logical_n)

    return forward, parallel


def check_layer(saved, out, config, parallel, size, layer, label=""):
    check_quality(
        saved(goldens.block_file(layer)[:-3]),
        out,
        LAYER_PCC,
        LAYER_RELATIVE_RMSE,
        config,
        parallel.sp_factor,
        size,
        f"{label}layer {layer}",
    )


@RING
@REAL
@ALL_LAYERS
def test_full_size_layer(mesh_device, sp_axis, num_links, config, reference, saved, size, layer):
    """`blocks[layer]` on the saved input to that block against its saved output. Each layer's own
    error, without the error of the layers before it."""
    forward, parallel = layer_forward(mesh_device, sp_axis, num_links, config, reference, saved, size, layer)
    check_layer(saved, to_host(forward(), mesh_device, sp_axis, config, size), config, parallel, size, layer)


@RING_TRACE
@REAL
def test_full_size_layer_trace(mesh_device, sp_axis, num_links, config, reference, saved, size):
    """`test_full_size_layer` traced, for `blocks[TRACE_LAYER]`. The trace runs the layer twice on the
    same input (CCL slots 0 and 1, `layer_forward(twice=True)`); the time per layer is half a replay."""
    layer = TRACE_LAYER
    forward, parallel = layer_forward(
        mesh_device, sp_axis, num_links, config, reference, saved, size, layer, twice=True
    )
    out = forward()
    untraced = to_host(out, mesh_device, sp_axis, config, size)
    ttnn.deallocate(out)

    with Trace(mesh_device, forward) as trace:
        out = to_host(trace.replay(), mesh_device, sp_axis, config, size)
        assert_same_as_untraced(untraced, out, f"layer {layer}")
        check_layer(saved, out, config, parallel, size, layer, "traced ")
        milliseconds = trace.time_replays(f"full-size {size[0]}x{size[1]} layer {layer}, run twice")
        logger.info(f"full-size {size[0]}x{size[1]} layer {layer}: {milliseconds / 2:.3f} ms per traced layer")


def encoder_inputs(mesh_device, sp_axis, num_links, config, reference, size):
    """`(patch_embed, encoder, inputs, parallel)`: both modules with the checkpoint's weights, and the
    device inputs for the pixels `goldens.py` used, held on device."""
    parallel = resolve_parallel(mesh_device, *ring_parallel(mesh_device, sp_axis, num_links), config)
    ckc = compute_kernel_config(mesh_device)
    tower = reference.vision_tower
    patch_embed = TT_Patch_Embed(config, mesh_device=mesh_device, compute_kernel_config=ckc)
    patch_embed.load_torch_state_dict(tower.patch_embed.state_dict())
    encoder = TT_MoonViT_Encoder(config, mesh_device=mesh_device, parallel=parallel, compute_kernel_config=ckc)
    encoder.load_torch_state_dict(tower.encoder.state_dict())

    pixels, grid_thws = random_patches(config, [(1, *size)], SEED)
    host = host_prep.prepare_host_inputs(config, patch_embed.pos_emb_weight, pixels, grid_thws)
    inputs = {
        "patches": sp_shard(host["patches"], mesh_device, sp_axis, config.max_patches, layout=ttnn.ROW_MAJOR_LAYOUT),
        "pos_emb": sp_shard(host["pos_emb"], mesh_device, sp_axis, config.max_patches, ttnn.float32),
        "rope": TT_Rope(config, mesh_device=mesh_device, parallel=parallel).write(host["cos"], host["sin"]),
        "logical_n": logical_length_tensor(mesh_device, host["logical_n"]),
    }
    return patch_embed, encoder, inputs, parallel


def check_encoder(saved, out, config, parallel, size, label=""):
    check_quality(
        saved("final_layernorm"),
        out,
        ENCODER_PCC,
        ENCODER_RELATIVE_RMSE,
        config,
        parallel.sp_factor,
        size,
        f"{label}encoder",
    )


@RING
@REAL
def test_full_size_encoder(mesh_device, sp_axis, num_links, config, reference, saved, size):
    """Patch embed then all 27 blocks and the final norm on the same pixels `goldens.py` used, against
    the saved patch-embed and `final_layernorm` outputs."""
    patch_embed, encoder, inputs, parallel = encoder_inputs(mesh_device, sp_axis, num_links, config, reference, size)
    x = patch_embed(inputs["patches"], inputs["pos_emb"])
    # Checked first so a wrong encoder input is reported as such, not as an encoder error.
    check_quality(
        saved("patch_embed"),
        to_host(x, mesh_device, sp_axis, config, size),
        LAYER_PCC,
        LAYER_RELATIVE_RMSE,
        config,
        parallel.sp_factor,
        size,
        "patch embed",
    )
    out = encoder(x, inputs["rope"], inputs["logical_n"])
    check_encoder(saved, to_host(out, mesh_device, sp_axis, config, size), config, parallel, size)


@RING_TRACE
@REAL
def test_full_size_encoder_trace(mesh_device, sp_axis, num_links, config, reference, saved, size):
    """`test_full_size_encoder` traced as the service traces it: the encoder trace of `ModelTraces` (patch embed
    through the final norm), checked on its output only (`test_full_size_encoder` checks the patch embed), and timed
    on its own."""
    tt, pixels, grid_thws = model_inputs(mesh_device, sp_axis, num_links, config, reference, size)
    inputs = tt.prepare_inputs(pixels, grid_thws)
    out = tt.encode(**{k: inputs[k] for k in ENCODER_INPUTS})
    untraced = to_host(out, mesh_device, sp_axis, config, size)
    ttnn.deallocate(out)

    with ModelTraces(tt, inputs) as traces:
        traces.replay()
        out = to_host(traces.encoder.output, mesh_device, sp_axis, config, size)
        assert_same_as_untraced(untraced, out, "encoder")
        check_encoder(saved, out, config, tt.parallel, size, "traced ")
        traces.time_encoder_replays(
            f"full-size {size[0]}x{size[1]} patch embed + {config.num_hidden_layers}-layer encoder (encoder trace)"
        )


def model_inputs(mesh_device, sp_axis, num_links, config, reference, size, frames: int = 1):
    """`(model, pixels, grid_thws)`: the full model with `reference`'s weights (the checkpoint's, or random
    ones for the perf test), and the pixels `goldens.py` used (one frame; `frames` > 1 for the perf test's video
    chunk)."""
    sequence_parallel, ccl = ring_parallel(mesh_device, sp_axis, num_links)
    tt = TT_MoonViT_Vision_Model(config, mesh_device=mesh_device, sequence_parallel=sequence_parallel, ccl=ccl)
    tt.load_torch_state_dict(reference.state_dict())
    pixels, grid_thws = random_patches(config, [(frames, *size)], SEED)
    return tt, pixels, grid_thws


def check_model(saved, out, config, parallel, size, label=""):
    check_quality(
        saved("mm_projector"),
        out,
        ENCODER_PCC,
        MODEL_RELATIVE_RMSE,
        config,
        parallel.sp_factor,
        size,
        f"{label}model",
        merged=True,
    )


@RING
@REAL
def test_full_size_model(mesh_device, sp_axis, num_links, config, reference, saved, size):
    """The full model (patch embed, all 27 blocks, final norm, patch merger, projector) on the pixels
    `goldens.py` used, against the saved `mm_projector` output."""
    tt, pixels, grid_thws = model_inputs(mesh_device, sp_axis, num_links, config, reference, size)
    check_model(saved, tt.run(pixels, grid_thws), config, tt.parallel, size)


@RING_TRACE
@REAL
def test_full_size_model_trace(mesh_device, sp_axis, num_links, config, reference, saved, size):
    """`test_full_size_model` traced as the service traces it (`ModelTraces`: the encoder trace, then the
    merge-and-project trace of one frame). Host prep, the input writes and the gather stay outside them. Logs the
    traced device time, then one host-in, host-out run that rewrites the inputs, replays and gathers (`run` with the
    traces)."""
    tt, pixels, grid_thws = model_inputs(mesh_device, sp_axis, num_links, config, reference, size)
    merged_n = size[0] * size[1] // config.merge_area
    inputs = tt.prepare_inputs(pixels, grid_thws)

    out = tt(**inputs)
    untraced = tt.gather_output(out, logical_n=merged_n)
    ttnn.deallocate(out)

    with ModelTraces(tt, inputs) as traces:
        out = tt.gather_output(traces.replay(), logical_n=merged_n)
        assert_same_as_untraced(untraced, out, "model")
        check_model(saved, out, config, tt.parallel, size, "traced ")
        traces.time_replays(
            f"full-size {size[0]}x{size[1]} model ({config.num_hidden_layers} layers, merger, projector)"
        )

        # Host in, host out. The inputs are rewritten in place, so the traces read the new values.
        start = time.perf_counter()
        prepared = tt.prepare_inputs(pixels, grid_thws)
        written = time.perf_counter()
        replayed = traces.replay(prepared["frames"])
        ran = time.perf_counter()
        out = tt.gather_output(replayed, logical_n=merged_n)
        done = time.perf_counter()
        assert all(prepared[k] is inputs[k] for k in ("patches", "pos_emb", "logical_n"))
        assert_same_as_untraced(untraced, out, "model, host in, host out")
        logger.info(
            f"full-size {size[0]}x{size[1]} model host in, host out: {(done - start) * 1e3:.1f} ms "
            f"(host prep + input writes {(written - start) * 1e3:.1f} ms, traced replay "
            f"{(ran - written) * 1e3:.1f} ms, gather {(done - ran) * 1e3:.1f} ms)"
        )


@RING_TRACE
@SYNTHETIC
@REAL
@pytest.mark.parametrize("case", list(PERF_GRIDS))
def test_full_size_model_trace_perf(mesh_device, sp_axis, num_links, config, reference, case):
    """`test_full_size_model_trace` on PERF_GRIDS[case], for time only: no saved outputs, no output checks. Asserts the
    time per replay (the encoder trace, then the merge-and-project trace of the grid's frame count, as the service
    replays them) is within the system mesh's MODEL_TRACE_LIMIT_MS[case]; with no limits there, logs it and skips."""
    system_shape = tuple(ttnn._ttnn.multi_device.SystemMeshDescriptor().shape())
    if system_shape not in (LOUDBOX_SHAPE, GALAXY_SHAPE):
        pytest.skip(f"no time limit for system mesh {system_shape}")
    t, h, w = PERF_GRIDS[case]
    tt, pixels, grid_thws = model_inputs(mesh_device, sp_axis, num_links, config, reference, (h, w), frames=t)
    inputs = tt.prepare_inputs(pixels, grid_thws)

    # ModelTraces runs the model untraced first: compiles the programs and allocates the ring attention buffers.
    with ModelTraces(tt, inputs) as traces:
        milliseconds = traces.time_replays(
            f"full-size {case} {t}x{h}x{w} model ({config.num_hidden_layers} layers, merger, projector)", frames=t
        )
    limits = MODEL_TRACE_LIMIT_MS[case].get(system_shape)
    if limits is None:
        pytest.skip(f"no {case} time limit for system mesh {system_shape}: {milliseconds:.1f} ms per traced replay")
    lower_limit_ms, upper_limit_ms = limits
    assert (
        lower_limit_ms <= milliseconds <= upper_limit_ms
    ), f"{milliseconds:.1f} ms per traced replay outside [{lower_limit_ms}, {upper_limit_ms}] ms on {system_shape}"
