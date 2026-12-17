# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The column prefill profile's resumed bucket row (``Qwen36Model.from_pretrained(prefill_profile="column")``).

A request's tail ``[P, P + n)`` runs as one bucket of ``Tb >= n`` rows resumed from a prefix state: the GDN layers
through ``TPGatedDeltaNet.forward_prefill_group`` from a bound init state (``gdn_resume``; the row's final state lands
in the group scratch), full attention as a paged prefill chunk at the tail's start ``P``. The bucket's inputs are
persistent device buffers (allocated before any trace capture) that host staging overwrites per request, so a captured
bucket replays for any tail that fits it. Image rows are spliced over the token embeddings.

Users: ``tests/test_prefill_column.py`` (logits vs HF) and the tt-d-gen PUP prefill runtime
(``tt/runners/runtime.py``: per-layer-group traces with the publish inside, system-turn snapshots).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

import ttnn

#: Conv history rows the resumed row carries (GDN conv kernel 4 - 1).
N_HIST = 3


def gdn_masks_torch(Tb: int, n: int, n_hist: int = N_HIST):
    """(bg [1, Tb, 1] 1 for t < n, conv_sel [1, n_hist, Tb] one-hot of rows n - n_hist .. n - 1)."""
    assert n_hist <= n <= Tb, (n_hist, n, Tb)
    bg = torch.zeros(1, Tb, 1)
    bg[:, :n, :] = 1.0
    conv_sel = torch.zeros(1, n_hist, Tb)
    for j in range(n_hist):
        conv_sel[0, j, n - n_hist + j] = 1.0
    return bg, conv_sel


def _up(mesh, t, dtype, layout, mapper=None, mc=None):
    kw = {} if mc is None else {"memory_config": mc}
    mapper = mapper if mapper is not None else ttnn.ReplicateTensorToMesh(mesh)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, mesh_mapper=mapper, **kw)


def gdn_zero_state(mesh, dn_list) -> dict:
    """{id(dn): {"rec": [1, Nv, Dk, Dv] fp32 TILE, "hist": [1, K-1, C] bf16 RM}} of zeros: a GDN init / snapshot."""
    return {
        id(dn): {
            "rec": _up(mesh, torch.zeros(1, dn.Nv, dn.Dk, dn.Dv), ttnn.float32, ttnn.TILE_LAYOUT),
            "hist": _up(
                mesh,
                torch.zeros(1, dn.K - 1, dn.qkv_dim_tp, dtype=torch.bfloat16),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
        }
        for dn in dn_list
    }


def copy_gdn_state(src: dict, dst: dict) -> None:
    """Device copy of one ``gdn_zero_state``-shaped state into another (e.g. a snapshot into the bound init)."""
    for key, d in dst.items():
        ttnn.copy(src[key]["rec"], d["rec"])
        ttnn.copy(src[key]["hist"], d["hist"])


@dataclass
class BucketInputs:
    """Persistent inputs of one bucket of ``Tb`` rows."""

    Tb: int
    tok: object  # [1, Tb] uint32 RM
    csi: object  # [1] int32 RM: the tail's start P
    full_pt: object  # [1, page table blocks] int32 RM
    chunk_pt: object  # [1, Tb / block] int32 RM
    cos: object  # [1, 1, Tb, rd] bf16
    sin: object
    bg: object  # [1, Tb, 1] fp32: 1 for the real rows
    qkv: object  # the same in bf16
    conv_sel: object  # [1, K-1, Tb] bf16: one-hot of the last K-1 real rows
    vis_rm: object  # [1, 1, Tb, dim] bf16 RM, hidden dim sharded over the column
    vmask: object  # [1, 1, Tb, 1] bf16: 1 at image rows
    host_keys: dict = field(default_factory=dict)  # what the staged buffers hold now (stage skips unchanged ones)


def alloc_bucket(model, mesh, Tb: int, *, pt_blocks: int, block: int, cls=BucketInputs, **extra):
    """A bucket's buffers (``cls``: ``BucketInputs`` or a subclass, ``extra`` its own fields)."""
    rm, tile, a = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, model.args
    cos, sin = model._rope_tp_cos_sin_torch(0, Tb)
    bg, conv_sel = gdn_masks_torch(Tb, Tb)
    shard = ttnn.ShardTensor2dMesh(mesh, dims=(None, -1), mesh_shape=a.cluster_shape)
    return cls(
        Tb=Tb,
        tok=_up(mesh, torch.zeros(1, Tb, dtype=torch.int32), ttnn.uint32, rm),
        csi=_up(mesh, torch.zeros(1, dtype=torch.int32), ttnn.int32, rm),
        full_pt=_up(mesh, torch.zeros(1, pt_blocks, dtype=torch.int32), ttnn.int32, rm),
        chunk_pt=_up(mesh, torch.zeros(1, Tb // block, dtype=torch.int32), ttnn.int32, rm),
        cos=_up(mesh, cos, ttnn.bfloat16, tile),
        sin=_up(mesh, sin, ttnn.bfloat16, tile),
        bg=_up(mesh, bg, ttnn.float32, tile),
        qkv=_up(mesh, bg, ttnn.bfloat16, tile),
        conv_sel=_up(mesh, conv_sel, ttnn.bfloat16, tile),
        vis_rm=_up(
            mesh, torch.zeros(1, 1, Tb, a.dim, dtype=torch.bfloat16), ttnn.bfloat16, rm, shard, ttnn.DRAM_MEMORY_CONFIG
        ),
        vmask=_up(mesh, torch.zeros(1, 1, Tb, 1, dtype=torch.bfloat16), ttnn.bfloat16, tile),
        **extra,
    )


def stage(model, mesh, b: BucketInputs, tail_ids, *, P: int, n: int, page_tables, pt_key=None, vis=None) -> list:
    """Host -> device copies of one tail ``[P, P + n)`` on bucket b (rope rows from the model's request rope, built by
    the caller). ``page_tables()`` -> (full [1, pt_blocks], chunk [1, Tb / block]) int32, called only when ``pt_key``
    (default ``(P, n)``) changed. ``vis``: None or (rows [1, 1, Tb, dim], mask [1, 1, Tb, 1]). Returns the host
    tensors the copies read (keep them until the replay is enqueued)."""
    Tb, rep, keep = b.Tb, ttnn.ReplicateTensorToMesh(mesh), []

    def put(t, dtype, layout, dst, mapper=rep):
        h = ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=mapper)
        keep.append(h)
        ttnn.copy_host_to_device_tensor(h, dst)

    tok = torch.zeros(1, Tb, dtype=torch.int32)
    tok[0, :n] = tail_ids[0, :n].to(torch.int32)
    put(tok, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, b.tok)
    pt_key = (P, n) if pt_key is None else pt_key
    if b.host_keys.get("pt") != pt_key:
        full, chunk = page_tables()
        put(full, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, b.full_pt)
        put(chunk, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, b.chunk_pt)
        put(torch.tensor([P], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, b.csi)
        b.host_keys["pt"] = pt_key
    cos, sin = model._rope_tp_cos_sin_torch(P, Tb)
    put(cos, ttnn.bfloat16, ttnn.TILE_LAYOUT, b.cos)
    put(sin, ttnn.bfloat16, ttnn.TILE_LAYOUT, b.sin)
    if b.host_keys.get("n") != n:
        bg, conv_sel = gdn_masks_torch(Tb, n)
        put(bg, ttnn.float32, ttnn.TILE_LAYOUT, b.bg)
        put(bg, ttnn.bfloat16, ttnn.TILE_LAYOUT, b.qkv)
        put(conv_sel, ttnn.bfloat16, ttnn.TILE_LAYOUT, b.conv_sel)
        b.host_keys["n"] = n
    if vis is not None:
        rows, mask = vis
        shard = ttnn.ShardTensor2dMesh(mesh, dims=(None, -1), mesh_shape=model.args.cluster_shape)
        put(rows.to(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, b.vis_rm, mapper=shard)
        put(mask.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT, b.vmask)
        b.host_keys["vis"] = True
    elif b.host_keys.get("vis", True):
        put(torch.zeros(1, 1, Tb, 1, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT, b.vmask)
        b.host_keys["vis"] = False
    return keep


def embed(model, b: BucketInputs):
    """The bucket's token embeddings with the image rows spliced in: [1, 1, Tb, dim] DRAM."""
    x = model.embd(b.tok)
    x = ttnn.to_memory_config(ttnn.reshape(x, (1, 1, b.Tb, x.shape[-1])), ttnn.DRAM_MEMORY_CONFIG)
    vis = ttnn.to_layout(b.vis_rm, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.where(b.vmask, vis, x)
    ttnn.deallocate(vis)
    ttnn.deallocate(x)
    return out


def resumed_layers(model, x, b: BucketInputs, layers, *, gdn_scratch, gdn_init, free_input: bool = True):
    """Layers ``layers`` of the resumed row over hidden state x. ``free_input=False`` keeps x (a kept trace output)."""
    resume = dict(
        Tb=b.Tb,
        gdn_masks={"bg": b.bg, "qkv": b.qkv, "conv_sel": b.conv_sel},
        gdn_scratch=gdn_scratch,
        gdn_init=gdn_init,
    )
    for i, li in enumerate(layers):
        xn = model.layers[li].forward(
            x,
            cos=b.cos,
            sin=b.sin,
            mode="prefill",
            page_table=b.full_pt,
            chunk_page_table=b.chunk_pt,
            chunk_start_idx=0,
            chunk_start_idx_tensor=b.csi,
            gdn_resume=resume,
        )
        if i > 0 or free_input:
            ttnn.deallocate(x)
        x = xn
    return x
