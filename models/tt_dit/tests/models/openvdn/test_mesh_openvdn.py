# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The OpenVDN hybrid attention and VDN block on the Blackhole 4x8 mesh (TP 4 over heads, SP 8 over rows) vs the CPU
reference, at all 56 heads and full width, on the frame-aligned layout the pipeline packs.

A small packed sequence: 64 text + 32 audio rows, then 17 latent frames of 6 x 14 = 84 rows (not a whole number of
tiles, as the 768p frame of 24 x 42 is not), so the frame slots' pad rows and the SP pad tail are exercised. Random
weights rounded to bf16 (the checkpoint's dtype); the reference runs in fp32. The one-block transformer's traced
block loop runs on two such layouts of one padded length against its own eager output.

Run: pytest models/tt_dit/tests/models/openvdn/test_mesh_openvdn.py
Needs the pinned diffusers (models/tt_dit/models/MiniMaxH3.md, "Setup").
"""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import prepare_rope_tables
from models.tt_dit.models.transformers.openvdn.hybrid_attention_openvdn import OpenVDNHybridAttention
from models.tt_dit.models.transformers.openvdn.transformer_block_openvdn import OpenVDNTransformerBlock
from models.tt_dit.models.transformers.openvdn.transformer_openvdn import OpenVDNTransformer3DModel
from models.tt_dit.tests.models.minimax_h3.common import (
    MESH_4X8_RING,
    REAL_BLOCK_CONFIG,
    ROPE_FREQ_DIM,
    ROPE_THETA,
    TT_BLOCK_CONFIG,
    packed_layout,
    randomize_norm_weights,
)
from models.tt_dit.tests.models.openvdn import reference_hybrid_openvdn as ref_h
from models.tt_dit.tests.models.openvdn.common import (
    BF16_PCC,
    BF16_RMSE,
    CHUNK,
    DENSE_PCC,
    DENSE_RMSE,
    GLOBAL_ROWS_RMSE,
    RADIUS,
    Packing,
    bf16,
    check,
    layouts,
    parallel,
    randomize_hybrid,
    round_params,
)
from models.tt_dit.utils import tensor
from models.tt_dit.utils.tracing import Tracer

HIDDEN = REAL_BLOCK_CONFIG["hidden_size"]
HEADS = REAL_BLOCK_CONFIG["num_attention_heads"]
HEAD_DIM = REAL_BLOCK_CONFIG["attention_head_dim"]
NUM_TEXT, NUM_AUDIO = 64, 32
NUM_FRAMES = 17
GRID = (6, 14)
NUM_VIDEO = NUM_FRAMES * GRID[0] * GRID[1]
SEQ_LEN = NUM_TEXT + NUM_AUDIO + NUM_VIDEO

MESH = pytest.mark.parametrize(("mesh_device", "device_params"), [MESH_4X8_RING], indirect=True)
# One block's trace at this length is far smaller; the model's whole-denoise reservation is OPENVDN_TRACE_REGION_BYTES.
TRACE_REGION_BYTES = 300_000_000
_MESH_SHAPE, _DEVICE_PARAMS = MESH_4X8_RING.values
MESH_TRACED = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [
        pytest.param(
            _MESH_SHAPE,
            {**_DEVICE_PARAMS, "trace_region_size": TRACE_REGION_BYTES},
            id="4x8_traced",
            marks=MESH_4X8_RING.marks,
        )
    ],
    indirect=True,
)

# The transformer test's config: the real widths, one hybrid block and one refiner block.
TRANSFORMER_CONFIG = dict(
    num_attention_heads=HEADS,
    attention_head_dim=HEAD_DIM,
    hidden_size=HIDDEN,
    num_layers=1,
    num_refiner_layers=1,
    ffn_dim=REAL_BLOCK_CONFIG["ffn_dim"],
    in_channels=24,
    audio_in_channels=32,
    patch_size=(1, 2, 2),
    text_dim=5120,
    freq_dim=256,
    time_embed_hidden_dim=5376,
    time_embed_dim=REAL_BLOCK_CONFIG["time_embed_dim"],
    norm_eps=REAL_BLOCK_CONFIG["norm_eps"],
    qk_norm_eps=REAL_BLOCK_CONFIG["qk_norm_eps"],
    final_norm_eps=1e-5,
)


def _rope(mesh_device, packing: Packing, num_text: int = NUM_TEXT, num_frames: int = NUM_FRAMES):
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed

    num_video = num_frames * GRID[0] * GRID[1]
    position_ids, token_tags, timestep_indices = packed_layout(num_text, NUM_AUDIO, num_video, grid_hw=GRID)
    cos, sin = MiniMaxH3RotaryPosEmbed(rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)(position_ids)
    tt_cos, tt_sin = packing.upload_rope(prepare_rope_tables(cos, sin, HEAD_DIM), mesh_device)
    return (cos, sin), (tt_cos, tt_sin), token_tags, timestep_indices


@MESH
def test_hybrid_attention_mesh(mesh_device: ttnn.MeshDevice) -> None:
    pytest.importorskip("diffusers", reason="pinned diffusers reference not installed")
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention as TorchMiniMaxH3Attention

    gen = torch.Generator().manual_seed(6)
    torch.manual_seed(5)
    orig = TorchMiniMaxH3Attention(
        hidden_size=HIDDEN, heads=HEADS, dim_head=HEAD_DIM, qk_norm_eps=REAL_BLOCK_CONFIG["qk_norm_eps"]
    )
    randomize_norm_weights(orig)
    model = ref_h.HybridAttention(orig, HIDDEN, radius=RADIUS, chunk=CHUNK)
    randomize_hybrid(model, gen)
    model = round_params(model).eval()

    ccl_manager, parallel_config = parallel(mesh_device)
    tt_model = None

    # The same module on a second layout without prompt rows (no text state), after dropping the first one's state,
    # as the pipeline does between requests of different lengths; then on 10 frames, where every window covers every
    # frame: the reference is the dense softmax alone, no linear readout (which the text state would make nonzero).
    for num_text, num_frames in ((NUM_TEXT, NUM_FRAMES), (0, NUM_FRAMES), (NUM_TEXT, 10)):
        ref_layout, tt_layout = layouts(num_text=num_text, num_audio=NUM_AUDIO, num_frames=num_frames, grid=GRID)
        model.layout = ref_layout
        packing = Packing(mesh_device, tt_layout)
        rope, (tt_cos, tt_sin), _, _ = _rope(mesh_device, packing, num_text, num_frames)
        if tt_model is None:
            tt_model = OpenVDNHybridAttention(
                radius=RADIUS,
                chunk=CHUNK,
                hidden_size=HIDDEN,
                num_heads=HEADS,
                head_dim=HEAD_DIM,
                rotary_dim=rope[0].shape[-1],
                qk_norm_eps=REAL_BLOCK_CONFIG["qk_norm_eps"],
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
                parallel_config=parallel_config,
                use_persistent_ccl_buffers=False,
            )
            tt_model.load_torch_state_dict(model.state_dict())
        x = bf16(torch.randn(1, ref_layout.seq_len, HIDDEN, generator=gen))
        with torch.no_grad():
            expected = model(x, rope)[0]

        tt_model.release_layout_state(keep=tt_layout)
        tt_model.layout = tt_layout
        out = tt_model(packing.upload_hidden(x[0], mesh_device), rope_cos=tt_cos, rope_sin=tt_sin)
        out = packing.download_hidden(out)

        vs, ve = ref_layout.video_start, ref_layout.video_end
        name = f"hybrid_attention[text{num_text}-f{num_frames}]"
        if tt_model.full_cover(tt_layout):
            check(f"{name}_video_rows", out[vs:ve], expected[vs:ve], pcc=DENSE_PCC, rmse=DENSE_RMSE)
            check(f"{name}_global_rows", out[:vs], expected[:vs], pcc=DENSE_PCC, rmse=DENSE_RMSE)
            check(name, out, expected, pcc=DENSE_PCC, rmse=DENSE_RMSE)
            continue
        check(name, out, expected, pcc=BF16_PCC, rmse=BF16_RMSE)
        check(f"{name}_video_rows", out[vs:ve], expected[vs:ve], pcc=BF16_PCC, rmse=BF16_RMSE)
        check(f"{name}_global_rows", out[:vs], expected[:vs], pcc=BF16_PCC, rmse=GLOBAL_ROWS_RMSE)


@MESH
def test_transformer_block_mesh(mesh_device: ttnn.MeshDevice) -> None:
    pytest.importorskip("diffusers", reason="pinned diffusers reference not installed")
    from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock as TorchMiniMaxH3Block

    gen = torch.Generator().manual_seed(8)
    torch.manual_seed(7)
    block = TorchMiniMaxH3Block(**REAL_BLOCK_CONFIG)
    randomize_norm_weights(block)
    block.attn = ref_h.HybridAttention(block.attn, HIDDEN, radius=RADIUS, chunk=CHUNK)
    randomize_hybrid(block.attn, gen)
    block = round_params(block).eval()
    ref_layout, tt_layout = layouts(num_text=NUM_TEXT, num_audio=NUM_AUDIO, num_frames=NUM_FRAMES, grid=GRID)
    block.attn.layout = ref_layout

    packing = Packing(mesh_device, tt_layout)
    rope, (tt_cos, tt_sin), token_tags, timestep_indices = _rope(mesh_device, packing)
    num_timesteps = int(timestep_indices.max().item()) + 1
    adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags.clamp(min=0)
    x = bf16(torch.randn(1, SEQ_LEN, HIDDEN, generator=gen))
    temb = torch.randn(num_timesteps, REAL_BLOCK_CONFIG["time_embed_dim"], generator=gen)
    with torch.no_grad():
        expected = block(x, temb, adaln_indices, rope)[0]

    ccl_manager, parallel_config = parallel(mesh_device)
    tt_block = OpenVDNTransformerBlock(
        radius=RADIUS,
        chunk=CHUNK,
        **TT_BLOCK_CONFIG,
        rotary_dim=rope[0].shape[-1],
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=False,
        use_persistent_ccl_buffers=False,
    )
    tt_block.load_torch_state_dict(block.state_dict())
    tt_block.attn.layout = tt_layout
    out = tt_block(
        spatial_1BND=packing.upload_hidden(x[0], mesh_device),
        logical_n=tensor.logical_length_tensor(SEQ_LEN, device=mesh_device),
        temb=tensor.from_torch(temb.reshape(1, 1, *temb.shape), device=mesh_device, dtype=ttnn.float32),
        adaln_indices=packing.upload_adaln_indices(adaln_indices, mesh_device),
        rope_cos=tt_cos,
        rope_sin=tt_sin,
    )
    check("transformer_block", packing.download_hidden(out), expected, pcc=BF16_PCC, rmse=BF16_RMSE)


@MESH_TRACED
def test_transformer_traced_layouts(mesh_device: ttnn.MeshDevice) -> None:
    """The transformer's traced block loop on two layouts of one padded length, one after the other as a traced
    denoise serves two requests: 32 then 96 prompt rows, so the frames start 64 rows apart and the text state
    differs, in 2560 aligned rows both times. Each layout runs eagerly (compiling it), then traced; the traced output
    must match the eager one. A trace selected by the padded length alone would replay the first layout's blocks on
    the second's rows."""
    pytest.importorskip("diffusers", reason="pinned diffusers reference not installed")
    from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM
    from diffusers.models.transformers.transformer_minimax_h3 import (
        MiniMaxH3Transformer3DModel as TorchMiniMaxH3Transformer,
    )

    gen = torch.Generator().manual_seed(10)
    torch.manual_seed(9)
    torch_model = TorchMiniMaxH3Transformer(**TRANSFORMER_CONFIG, rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)
    randomize_norm_weights(torch_model)
    block = torch_model.transformer_blocks[0]
    block.attn = ref_h.HybridAttention(block.attn, HIDDEN, radius=RADIUS, chunk=CHUNK)
    randomize_hybrid(block.attn, gen)
    state = round_params(torch_model).state_dict()
    del torch_model, block

    ccl_manager, parallel_config = parallel(mesh_device)
    tt_model = OpenVDNTransformer3DModel(
        radius=RADIUS,
        chunk=CHUNK,
        **TRANSFORMER_CONFIG,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=False,
        use_persistent_ccl_buffers=True,
    )
    tt_model.load_torch_state_dict(state)
    del state

    padded = set()
    for num_text in (32, 96):
        ref_layout, tt_layout = layouts(num_text=num_text, num_audio=NUM_AUDIO, num_frames=NUM_FRAMES, grid=GRID)
        packing = Packing(mesh_device, tt_layout)
        padded.add(packing.padded_len)
        _, (tt_cos, tt_sin), token_tags, timestep_indices = _rope(mesh_device, packing, num_text)
        num_timesteps = int(timestep_indices.max().item()) + 1
        adaln_indices = packing.upload_adaln_indices(
            timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags.clamp(min=0), mesh_device
        )
        x = bf16(torch.randn(ref_layout.seq_len, HIDDEN, generator=gen))
        temb = torch.randn(num_timesteps, REAL_BLOCK_CONFIG["time_embed_dim"], generator=gen)
        args = (
            packing.upload_hidden(x, mesh_device),
            tensor.logical_length_tensor(ref_layout.seq_len, device=mesh_device),
            tensor.from_torch(temb.reshape(1, 1, *temb.shape), device=mesh_device, dtype=ttnn.float32),
            ttnn.reshape(adaln_indices, (1, adaln_indices.shape[-1])),  # as the model's forward passes them
            tt_cos,
            tt_sin,
        )

        tt_model.set_layout(tt_layout)
        outputs = {}
        for traced in (False, True):
            out = tt_model.run_blocks(*args, traced=traced, tracer_trace_key=(packing.padded_len, False))
            outputs[traced] = packing.download_hidden(out) - x  # the block's contribution, without the residual
        check(f"traced_vs_eager[text{num_text}]", outputs[True], outputs[False], pcc=BF16_PCC, rmse=BF16_RMSE)
    tt_model.set_layout(None)
    Tracer.release_all()
    assert len(padded) == 1, f"the two layouts must pad to one length, got {sorted(padded)}"
