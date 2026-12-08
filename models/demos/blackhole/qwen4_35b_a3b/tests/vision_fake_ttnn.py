# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A torch stand-in for the ttnn calls of ``qwen38_flash_next.ttnn.vision.VisionTower`` (CPU, no device, mock cluster only).

It runs the REAL tower code (weight layout, head / MLP padding, interleaved rotary tables, row padding, window boundaries, merger regrouping, the column-sharded fc2 and the host gather) with every op replaced by its documented
semantics in torch (bf16 rounding after each op, as the device's bf16 outputs).  It proves the layout and the wiring, NOT the kernels: kernel numerics are the silicon cell's (V3_DEVICE_TOWER.md).  A replicated tensor holds ONE torch tensor,
a column-sharded one one per die; ``calls`` records every op name, ``windows`` every SDPA window list.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F

from models.demos.blackhole.qwen38_flash_next.ttnn.vision_layout import rotate_interleaved

DIES = 4


class FT:
    def __init__(self, parts, replicated=True):
        self.parts, self.replicated, self.freed = list(parts), replicated, False

    @property
    def shape(self):
        return self.parts[0].shape

    def is_allocated(self):
        return not self.freed


class _Die:
    def __init__(self, t):
        self.t = t


def bf(t):
    return t.to(torch.bfloat16).to(torch.float32)


def make():
    """-> (fake ttnn namespace, mesh stand-in, record)."""
    rec = types.SimpleNamespace(calls=[], windows=[])

    def apply(name, fn, *args):
        rec.calls.append(name)
        sharded = [a for a in args if isinstance(a, FT) and not a.replicated]
        n = len(sharded[0].parts) if sharded else 1
        outs = [
            fn(*[(a.parts[i if not a.replicated else 0] if isinstance(a, FT) else a) for a in args]) for i in range(n)
        ]
        return outs, not sharded

    def one(name, fn, *args):
        outs, rep = apply(name, fn, *args)
        return FT(outs, rep)

    def linear(x, w, bias=None, memory_config=None, dtype=None, compute_kernel_config=None, activation=None):
        def f(x, w, b):
            y = x @ w + b
            y = F.gelu(y, approximate="tanh") if activation == "gelu_tanh" else F.gelu(y) if activation == "gelu" else y
            return bf(y)

        return one("linear", f, x, w, bias)

    def layer_norm(x, epsilon, weight, bias, memory_config=None, compute_kernel_config=None):
        return one(
            "layer_norm",
            lambda x, w, b: bf(F.layer_norm(x, (x.shape[-1],), w.flatten(), b.flatten(), epsilon)),
            x,
            weight,
            bias,
        )

    def add(a, b, memory_config=None):
        return one("add", lambda a, b: bf(a + b), a, b)

    def create_qkv_heads(qkv, num_heads, num_kv_heads, transpose_k_heads=False, memory_config=None):
        def split(i):
            def f(x):
                rows, width = x.shape[-2], x.shape[-1] // 3
                return x[..., i * width : (i + 1) * width].reshape(1, rows, num_heads, -1).transpose(1, 2)

            return one("nlp_create_qkv_heads", f, qkv)

        return split(0), split(1), split(2)

    def rotary(x, cos, sin, trans, is_decode_mode=False, compute_kernel_config=None):
        return one("rotary_embedding_llama", lambda x, c, s, t: bf(rotate_interleaved(x, c, s)), x, cos, sin, trans)

    def sdpa(
        q,
        k,
        v,
        is_causal=False,
        scale=None,
        program_config=None,
        compute_kernel_config=None,
        memory_config=None,
        cu_window_seqlens=None,
    ):
        assert not is_causal and cu_window_seqlens is not None
        bounds = [int(b) for b in cu_window_seqlens.parts[0].flatten()]
        rec.windows.append(bounds)

        def f(q, k, v, _w):
            out = torch.zeros_like(q)
            for a, b in zip(bounds[:-1], bounds[1:]):
                p = torch.softmax((q[..., a:b, :] @ k[..., a:b, :].transpose(-1, -2)) * scale, dim=-1)
                out[..., a:b, :] = p @ v[..., a:b, :]
            return bf(out)

        return one("sdpa", f, q, k, v, cu_window_seqlens)

    def concat_heads(x, memory_config=None):
        return one("nlp_concat_heads", lambda x: x.transpose(1, 2).reshape(1, 1, x.shape[2], -1), x)

    def to_layout(x, layout, **_):
        return one("to_layout", lambda x: x.clone(), x)

    def reshape(x, shape):
        return one("reshape", lambda x: x.reshape(*shape), x)

    def clone(x, memory_config=None):
        return one("clone", lambda x: x.clone(), x)

    def deallocate(x):
        x.freed = True

    def from_torch(host, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None):
        host = host.to(torch.int32) if dtype == "int32" else bf(host.to(torch.float32))
        rec.calls.append("from_torch")
        if mesh_mapper == "shard":
            return FT(torch.chunk(host, DIES, dim=3), replicated=False)
        return FT([host.clone()])

    def get_device_tensors(x):
        return [_Die(p) for p in (x.parts if not x.replicated else x.parts * DIES)]

    def create_mesh_mapper(mesh, cfg):
        return "shard" if any(isinstance(p, tuple) for p in cfg) else "rep"

    ttnn = types.SimpleNamespace(
        linear=linear,
        layer_norm=layer_norm,
        add=add,
        to_layout=to_layout,
        reshape=reshape,
        clone=clone,
        deallocate=deallocate,
        from_torch=from_torch,
        to_torch=lambda d: d.t.clone(),
        get_device_tensors=get_device_tensors,
        create_mesh_mapper=create_mesh_mapper,
        synchronize_device=lambda mesh: rec.calls.append("synchronize"),
        MeshMapperConfig=lambda placements, shape: placements,
        MeshShape=lambda *s: s,
        PlacementReplicate=lambda: "rep",
        PlacementShard=lambda d: ("shard", d),
        SDPAProgramConfig=lambda **kw: types.SimpleNamespace(**kw),
        bfloat16="bf16",
        int32="int32",
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="rm",
        experimental=types.SimpleNamespace(
            nlp_create_qkv_heads=create_qkv_heads, rotary_embedding_llama=rotary, nlp_concat_heads=concat_heads
        ),
        transformer=types.SimpleNamespace(scaled_dot_product_attention=sdpa),
    )
    mesh = types.SimpleNamespace(
        shape=(1, DIES), compute_with_storage_grid_size=lambda: types.SimpleNamespace(x=13, y=10)
    )
    return ttnn, mesh, rec
