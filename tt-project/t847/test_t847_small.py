# t847 small-kernel profile (FastH3 #847, item 2 of #806; user #971): one H3 DiT block on the 4x8 ring at the served
# 10 s geometry (T847_ROWS rows per device, 9216), dynamic-length programs, transient CCL buffers, called as the
# transformer calls it: the one-hot gather matrix and the adaLN tile-row tables built once and passed in
# (T847_TILEROW=0: without the tile-row tables, the per-token modulation of the norms).
# The setup is test_minimax_h3_transformer_block_perf's (random weights, the pipeline's own packing sizes),
# without the H3 diffusers fork that test imports.
# Every part of the block's forward is labelled with the device-operation ids it issued (the profiler's run id of a
# program is that id << 10 | chip), so sum847.py can name each program of the device profiler's csv:
#   proj, tables   the adaLN projection and its six tables (the served path projects once per denoise, not per block)
#   gather         _gather_rows, in call order: norm1 weight, norm1 bias, attention gate, norm2 weight, norm2 bias, FF gate
#   norm1, norm2   the fused RMS norm with the modulation as dynamic weight and bias
#   attn           to_qkv, create_heads, norm_q, norm_k (per-head norm + RoPE), the attention itself, concat_heads,
#                  to_out (the gated residual is its epilogue)
#   ff             FF up and FF down (the gated residual is FF down's epilogue)
# T847_MODE=profile: the device profiler is on (exa-small.sh sets its env): two warm calls, a flush, CALLS measured
#   calls with a flush after each; writes profile.json and small.complete.
# T847_MODE=time: no profiler, ITERS timed calls (host wall with a sync each); writes time.json and time.complete.
# Copied into the tree's models/tt_dit/tests/models/minimax_h3/ for one job.
import json
import os
import signal
import statistics
import time
from pathlib import Path

import torch

import ttnn
from models.tt_dit.models.transformers.minimax_h3.adaln_tilerow import tilerow_remap
from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import prepare_rope_tables
from models.tt_dit.models.transformers.minimax_h3.transformer_block_minimax_h3 import MiniMaxH3TransformerBlock
from models.tt_dit.parallel.config import DiTParallelConfig, ParallelFactor
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.minimax_h3.common import (
    GALAXY_RING,
    REAL_BLOCK_CONFIG,
    ROPE_FREQ_DIM,
    ROPE_THETA,
    TT_BLOCK_CONFIG,
    packed_layout,
    upload_rope,
)
from models.tt_dit.pipelines.minimax_h3.packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_FPS,
    MINIMAX_H3_MODALITY_NUM,
    audio_latent_num_frames,
    build_rope_tables,
    packed_sequence_length,
    resolve_canvas_size,
    video_latent_num_frames,
)
from models.tt_dit.pipelines.minimax_h3.policy import align_num_frames
from models.tt_dit.tests.models.minimax_h3.common_av import CALIBRATED_FOX_PROMPT_NUM_TOKENS
from models.tt_dit.utils.tensor import bf16_tensor_2dshard, from_torch

# No import of the H3 diffusers fork or of test_transformer_minimax_h3 (which imports it): exabox's env has no fork
# (job 241744 died on it at collection). _packed_sizes and the logical-length tensor are that test file's.


def _packed_sizes(duration_s, num_text):
    height, width = resolve_canvas_size(16, 9)
    grid_h, grid_w = height // 16 // 2, width // 16 // 2  # VAE spatial downsample 16, patch (1, 2, 2)
    num_frames = align_num_frames(int(duration_s * MINIMAX_H3_FPS))
    num_audio_latents = audio_latent_num_frames(num_frames)
    num_video = video_latent_num_frames(num_frames) * grid_h * grid_w
    return {
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "grid_h": grid_h,
        "grid_w": grid_w,
        "num_video": num_video,
        "num_audio": num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS,
        "num_text": num_text,
        "seq_len": packed_sequence_length(num_text, num_audio_latents, num_video),
    }


def _random_block_state():  # the reference block's 12 tensors by name and shape (as transformer_blocks.0 holds them)
    c = REAL_BLOCK_CONFIG
    hidden, head_dim, ffn = c["hidden_size"], c["attention_head_dim"], c["ffn_dim"]
    inner, adaln = c["num_attention_heads"] * head_dim, 6 * MINIMAX_H3_MODALITY_NUM * hidden
    shapes = {
        "adaln_proj.linear.weight": (adaln, c["time_embed_dim"]),
        "attn.to_q.weight": (inner, hidden),
        "attn.to_k.weight": (inner, hidden),
        "attn.to_v.weight": (inner, hidden),
        "attn.to_out.0.weight": (hidden, inner),
        "ff.net.0.proj.weight": (2 * ffn, hidden),
        "ff.net.2.weight": (hidden, ffn),
    }
    state = {name: torch.randn(shape) * 0.02 for name, shape in shapes.items()}
    state["adaln_proj.linear.bias"] = torch.zeros(adaln)
    for name, n in (("norm1", hidden), ("norm2", hidden), ("attn.norm_q", head_dim), ("attn.norm_k", head_dim)):
        state[f"{name}.weight"] = torch.ones(n)
    return state


def _on_term(signum, frame):  # the job's time limit: unwind like Ctrl-C so the fixture closes the mesh
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, _on_term)

MODE = os.environ.get("T847_MODE", "profile")
ROWS = int(os.environ.get("T847_ROWS", "9216"))
TILEROW = os.environ.get("T847_TILEROW", "1") == "1"
OUT = Path(os.environ.get("T847_OUT", "."))
CALLS, ITERS, NUM_SLOTS = 3, 10, 2

RANGES = []  # [label path, first device-operation id, one past its last] of every labelled call, in call order
_stack = []


def _labelled(name, fn):
    def call(*args, **kwargs):
        _stack.append(name)
        path, first = "/".join(_stack), ttnn._ttnn.get_device_operation_id()
        try:
            return fn(*args, **kwargs)
        finally:
            RANGES.append([path, first, ttnn._ttnn.get_device_operation_id()])
            _stack.pop()

    return call


def _label(obj, attr, name):
    object.__setattr__(obj, attr, _labelled(name, getattr(obj, attr)))


@GALAXY_RING
def test_t847_small(mesh_device, sp_axis, tp_axis, num_links, is_fsdp, topology, reset_seeds):
    sp_factor, tp_factor = tuple(mesh_device.shape)[sp_axis], tuple(mesh_device.shape)[tp_axis]
    sizes = _packed_sizes(10.0, CALIBRATED_FOX_PROMPT_NUM_TOKENS)
    seq_len, padded_len = sizes["seq_len"], ROWS * sp_factor
    assert padded_len >= seq_len, (padded_len, seq_len)
    print(f"[t847] mode {MODE} tilerow {TILEROW} rows {ROWS} seq_len {seq_len} padded {padded_len} sizes {sizes}", flush=True)

    position_ids, tags, timestep_indices = packed_layout(
        sizes["num_text"], sizes["num_audio"], sizes["num_video"], (sizes["grid_h"], sizes["grid_w"]), padded_len
    )
    adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + tags.clamp(min=0)
    rope_cos, rope_sin = build_rope_tables(position_ids, rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)
    rope_cos, rope_sin = prepare_rope_tables(rope_cos, rope_sin, REAL_BLOCK_CONFIG["attention_head_dim"])

    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tp_factor),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=sp_factor),
        cfg_parallel=None,
    )
    tt_block = MiniMaxH3TransformerBlock(
        **TT_BLOCK_CONFIG,
        rotary_dim=2 * 3 * ROPE_FREQ_DIM,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=is_fsdp,
        dynamic_length=True,
        use_persistent_ccl_buffers=False,  # as the 4x8 pipeline preset runs the DiT
    )
    tt_block.load_torch_state_dict(_random_block_state())

    def row_indices(values):  # the pipeline's _row_indices
        return from_torch(
            values.to(torch.int32).reshape(1, 1, 1, values.shape[0]),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.Layout.ROW_MAJOR,
            mesh_axes=[..., None, sp_axis],
        )

    tt_spatial = bf16_tensor_2dshard(
        torch.randn(1, 1, padded_len, REAL_BLOCK_CONFIG["hidden_size"]),
        device=mesh_device,
        shard_mapping={sp_axis: 2, tp_axis: 3},
    )
    tt_temb = from_torch(
        torch.randn(1, 1, NUM_SLOTS, REAL_BLOCK_CONFIG["time_embed_dim"]), device=mesh_device, dtype=ttnn.float32
    )
    tt_adaln = row_indices(adaln_indices)
    tt_rope_cos, tt_rope_sin = upload_rope(rope_cos, rope_sin, mesh_device=mesh_device, sp_axis=sp_axis)
    logical_n = from_torch(
        torch.tensor([seq_len], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.Layout.ROW_MAJOR,
        mesh_axes=[..., None, None],
    )

    # what the transformer builds once per forward and hands to every block
    onehot = tt_block.onehot_table(tt_adaln, NUM_SLOTS)
    tilerow = None
    if TILEROW:
        tile_map, expanded = tilerow_remap(
            adaln_indices, num_rows=NUM_SLOTS * MINIMAX_H3_MODALITY_NUM, sp_factor=sp_factor
        )
        tilerow = tt_block.tilerow_tables(row_indices(tile_map), row_indices(expanded), NUM_SLOTS)
        print(f"[t847] tile-row map {tuple(tile_map.shape)} expanded {tuple(expanded.shape)}", flush=True)

    for attr in ("_compute_adaln_projection", "_modulation_tables", "_gather_rows"):
        _label(tt_block, attr, {"_compute_adaln_projection": "proj", "_modulation_tables": "tables"}.get(attr, "gather"))
    for obj, name in (
        (tt_block.norm1, "norm1"),
        (tt_block.norm2, "norm2"),
        (tt_block.attn, "attn"),
        (tt_block.attn.to_qkv, "to_qkv"),
        (tt_block.attn.norm_q, "norm_q"),
        (tt_block.attn.norm_k, "norm_k"),
        (tt_block.attn.to_out, "to_out"),
        (tt_block.ff, "ff"),
    ):
        _label(obj, "forward", name)
    _label(tt_block.ff, "forward_fused_addcmul", "ff")
    patched = []
    for module, attr, name in (
        (ttnn.experimental, "nlp_create_qkv_heads", "create_heads"),
        (ttnn.transformer, "concatenate_heads", "concat_heads"),
    ):
        original = getattr(module, attr)
        try:
            setattr(module, attr, _labelled(name, original))
            patched.append((module, attr, original))
        except (AttributeError, TypeError) as err:  # left unlabelled: sum847.py lists it by position under attn
            print(f"[t847] {attr} not labelled: {err}", flush=True)

    def run_block():
        start = time.perf_counter()
        out = tt_block(
            tt_spatial,
            logical_n,
            temb=tt_temb,
            adaln_indices=tt_adaln,
            rope_cos=tt_rope_cos,
            rope_sin=tt_rope_sin,
            onehot=onehot,
            tilerow=tilerow,
        )
        ttnn.synchronize_device(mesh_device)
        wall_ms = (time.perf_counter() - start) * 1e3
        ttnn.deallocate(out)
        return wall_ms

    try:
        print(f"[t847] compile call {run_block():.1f} ms, warm call {run_block():.1f} ms", flush=True)
        if MODE == "profile":
            ttnn.ReadDeviceProfiler(mesh_device)
            calls = []
            for _ in range(CALLS):
                del RANGES[:]
                first = ttnn._ttnn.get_device_operation_id()
                wall_ms = run_block()
                calls.append(
                    {"first": first, "last": ttnn._ttnn.get_device_operation_id(), "wall_ms": wall_ms, "ranges": list(RANGES)}
                )
                ttnn.ReadDeviceProfiler(mesh_device)
            print(f"[t847] profiled calls: wall ms {[round(c['wall_ms'], 1) for c in calls]}", flush=True)
            meta = {"rows": ROWS, "tilerow": TILEROW, "seq_len": seq_len, "sizes": sizes, "calls": calls}
            (OUT / "profile.json").write_text(json.dumps(meta) + "\n")
            (OUT / "small.complete").write_text("profile\n")
        else:
            walls = [run_block() for _ in range(ITERS)]
            print(
                f"[t847] BLOCK_WALL rows {ROWS} tilerow {TILEROW} iters {ITERS} min {min(walls):.2f} "
                f"median {statistics.median(walls):.2f} max {max(walls):.2f} ms",
                flush=True,
            )
            (OUT / "time.json").write_text(json.dumps({"rows": ROWS, "tilerow": TILEROW, "wall_ms": walls}) + "\n")
            (OUT / "time.complete").write_text("time\n")
    finally:
        for module, attr, original in patched:
            setattr(module, attr, original)
