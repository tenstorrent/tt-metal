# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""V41_PREFILL_GLUE_ROPE / V41_PREFILL_GLUE_OPROJ (``tt/v41/attention.py``): the fused glue gives the SAME BITS as the op
chains it replaces, on every chip of the prefill mesh, eager and replayed from a trace (the islands' mode).

* ``_rope_tail`` (one ``rotary_embedding_indexed`` with kv_actual_global = 0) vs slice / slice / rotary_embedding_llama /
  concat, for every shape the prefill rotates per chip at chunk 4096 on 8 x 4, with sin and -sin (V's un-RoPE). x, cos and
  sin differ per SP row, so a chip that read another row of cos / sin than its own [0, S) would not match.
* ``nlp_concat_heads`` vs the o-proj's per-group slice + concat ([1, groups/tp, S, o_lora] -> [1, 1, S, groups/tp * o_lora]).

Bit-identity is checked on the int16 view (a -0 / +0 or NaN-payload difference fails). No checkpoint, no fabric:

    pytest models/demos/deepseek_v3_d_p/tests/pcc/test_v41_glue_ops.py
"""

from __future__ import annotations

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.rope import get_rot_transformation_mat
from models.demos.deepseek_v3_d_p.tt.v41.attention import _rope_tail

ROPE = 64
# (heads, rows, width) per chip: q / V-out [16, 512, 512], window KV [1, 512, 512], ratio-2 entries [1, 256, 512], ratio-1
# entries [1, 512, 512], indexer q [32, 512, 128], index keys [1, 256, 128] / [1, 512, 128]
SHAPES = [(16, 512, 512), (1, 512, 512), (1, 256, 512), (32, 512, 128), (1, 256, 128), (1, 512, 128)]


def _sp_sharded(mesh_device, x):
    """x [sp, ...] -> chip (r, c) holds x[r] (SP rows differ, TP columns replicate)."""
    return ttnn.from_torch(
        x,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None)),
    )


def _host(mesh_device, t):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))


def _bits_equal(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def _cos_sin(sp, rows, seed):
    g = torch.Generator().manual_seed(seed)
    pos = (torch.arange(sp).view(sp, 1) * 4096 + torch.randint(0, 1 << 19, (sp, 1), generator=g)) + torch.arange(rows)
    inv = 1.0 / (160000 ** (torch.arange(0, ROPE, 2).float() / ROPE))
    ang = (pos.float().unsqueeze(-1) * inv).repeat_interleave(2, dim=-1)  # [sp, rows, 64], interleaved pairs
    return ang.cos().view(sp, 1, rows, ROPE), ang.sin().view(sp, 1, rows, ROPE)


def _chain(x, cos, sin, trans):
    """The flag-off sequence (slice nope, slice rope, rotary_embedding_llama, concat)."""
    sh = list(x.shape)
    nope = ttnn.slice(x, [0, 0, 0, 0], sh[:3] + [sh[3] - ROPE])
    rope = ttnn.slice(x, [0, 0, 0, sh[3] - ROPE], sh)
    rope = ttnn.experimental.rotary_embedding_llama(rope, cos, sin, trans, is_decode_mode=False)
    return ttnn.concat([nope, rope], dim=-1)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 4 * 1024 * 1024}], indirect=True)
def test_v41_glue_rope_bit_identical(mesh_device, device_params):
    sp = int(mesh_device.shape[0])
    trans = ttnn.from_torch(
        get_rot_transformation_mat(),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    torch.manual_seed(0)
    for i, (heads, rows, width) in enumerate(SHAPES):
        xh = (torch.randn(sp, heads, rows, width) * torch.exp(torch.randn(sp, heads, rows, 1))).to(torch.bfloat16)
        xh[0, 0, 0, :8] = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.0, -0.0, 3.0, -3.0])  # signed zeros in both regions
        xh[0, 0, 1, -8:] = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.0, -0.0, 3.0, -3.0])
        ch, sh = _cos_sin(sp, rows, seed=i)
        x, cos, sin = _sp_sharded(mesh_device, xh), _sp_sharded(mesh_device, ch), _sp_sharded(mesh_device, sh)
        x0 = _host(mesh_device, x)  # the device copy as uploaded (the upload may canonicalize signed zeros)
        for tag, s in (("rope", sin), ("un-rope", ttnn.neg(sin))):
            ref = _host(mesh_device, _chain(x, cos, s, trans))
            got = _host(mesh_device, _rope_tail(x, cos, s, trans, ROPE, 0))
            same = _bits_equal(ref, got)
            n_diff = int((ref.view(torch.int16) != got.view(torch.int16)).sum()) if ref.shape == got.shape else -1
            logger.info(
                f"[glue rope] {(heads, rows, width)} {tag}: bit-identical {same} ({n_diff} differing of {ref.numel()})"
            )
            assert same, f"{(heads, rows, width)} {tag}: {n_diff} elements differ from the slice / rope / concat chain"
        # _rope_tail returns a new tensor: x (the compressor's pre-RoPE latent, for one) is left as it was
        tp = int(mesh_device.shape[1])
        assert _bits_equal(_host(mesh_device, x), x0), "the input was modified"

    # replay from a trace (the islands capture the attention), new x written into the captured input between replays
    heads, rows, width = SHAPES[0]
    ch, sh = _cos_sin(sp, rows, seed=99)
    cos, sin = _sp_sharded(mesh_device, ch), _sp_sharded(mesh_device, sh)
    x = _sp_sharded(mesh_device, torch.randn(sp, heads, rows, width).to(torch.bfloat16))
    _rope_tail(x, cos, sin, trans, ROPE, 0)  # compile outside the capture
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = _rope_tail(x, cos, sin, trans, ROPE, 0)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    try:
        for rep in range(2):
            xh = torch.randn(sp, heads, rows, width).to(torch.bfloat16)
            host_x = ttnn.from_torch(
                xh,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None)),
            )
            ttnn.copy_host_to_device_tensor(host_x, x)
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            same = _bits_equal(_host(mesh_device, _chain(x, cos, sin, trans)), _host(mesh_device, out))
            logger.info(f"[glue rope] traced replay {rep}: bit-identical {same}")
            assert same, f"traced replay {rep} differs from the eager chain"
    finally:
        ttnn.release_trace(mesh_device, tid)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
def test_v41_glue_oproj_bit_identical(mesh_device):
    sp = int(mesh_device.shape[0])
    groups_local, rows, o_lora = 2, 512, 1024
    gh = torch.randn(sp, groups_local, rows, o_lora).to(torch.bfloat16)
    g = _sp_sharded(mesh_device, gh)  # [1, groups_local, rows, o_lora] per chip, as wo_a's output
    ref = ttnn.concat(
        [ttnn.slice(g, [0, k, 0, 0], [1, k + 1, rows, o_lora]) for k in range(groups_local)],
        dim=-1,
    )
    got = ttnn.experimental.nlp_concat_heads(g, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    same = _bits_equal(_host(mesh_device, ref), _host(mesh_device, got))
    logger.info(f"[glue oproj] nlp_concat_heads vs slice + concat: bit-identical {same}")
    assert same
