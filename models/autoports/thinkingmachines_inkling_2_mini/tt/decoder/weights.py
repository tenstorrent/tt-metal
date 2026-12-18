# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pack checkpoint matrices once per physical layer. Loop visits share these tensors."""

import torch
from safetensors.torch import load_file

import ttnn

from .. import conv, packing
from ..attention.packing import coefficients, relative_bank
from ..controller.packing import controller_weights, residual_params
from ..moe.program import pack
from ..moe.scaled import factor_tile, inner_weights, scaled_artifact
from .prepare import artifact


def put(mesh, data, *, tile=False):
    if isinstance(data, list):
        mapper = ttnn.ShardTensorToMesh(mesh, dim=0)
        data = torch.cat(data)
    else:
        mapper = ttnn.ReplicateTensorToMesh(mesh)
    dtype = {torch.float32: ttnn.float32, torch.bfloat16: ttnn.bfloat16, torch.int32: ttnn.int32}[data.dtype]
    host = ttnn.from_torch(
        data.contiguous(), layout=ttnn.TILE_LAYOUT if tile else ttnn.ROW_MAJOR_LAYOUT, dtype=dtype, mesh_mapper=mapper
    )
    return ttnn.to_device(host, mesh)


def load(mesh, ckpt, index, *, scaled=False, direct=False, paired=False, signs=False):
    w = ckpt.layer(index, experts=None)

    def tile(x):
        return put(mesh, x, tile=True)

    def orient(x, r):
        # The two odd ranks contract against -W, then the first TP step
        # subtracts them. This cancels part of the matrix rounding bias.
        return -x if signs and r % 2 else x

    params = {}
    params["qkv"] = tile([packing.projection(w, r).bfloat16() for r in range(4)])
    params["o"] = tile([orient(packing.output(w, r).bfloat16(), r) for r in range(4)])
    params["coeff"] = put(mesh, [coefficients(w, r) for r in range(4)])
    params["unfolded"] = put(mesh, [coefficients(w, r, fold=False) for r in range(4)])
    params["paired_profiles" if paired else "profiles"] = tile(
        relative_bank(w["attn.rel_logits_proj.proj"], paired=paired)
    )
    for k in ("attn", "mlp"):
        params[k + "_taps"] = put(mesh, conv.pack(w[k + "_sconv.weight"]))
    queries = ckpt.tensor(f"attn_res.attn_queries.{index-1}").reshape(-1, 2304) if index else torch.zeros(1, 2304)
    gammas = [w[f"{s}_input_norm.weight"] for s in "qkv"] if len(queries) == 3 else [w["attn_norm.weight"]]
    params["front"] = put(mesh, torch.stack([v for pair in zip(queries, gammas) for v in pair]))
    params["post"] = put(
        mesh, torch.stack((ckpt.tensor(f"attn_res.mlp_queries.{index}").view(2304), w["mlp_norm.weight"]))
    )
    if 6 <= index < 18:
        params["message"] = put(mesh, residual_params(ckpt, index, w))
        params["controllers"] = tile(controller_weights(w))
    else:
        params["controllers"] = params["qkv"]
    path = scaled_artifact(ckpt, index) if scaled else artifact(ckpt, index)
    if path is not None and path.is_file():
        params["router"] = tile(packing.column_tiles(w["mlp.gate.weight"]).bfloat16())
        params["bias"] = tile(w["mlp.gate.bias"].float().view(4, 1, 32).expand(4, 32, 32).contiguous())
        experts = load_file(path)
        if scaled:
            factors = experts["factors"]
            if factors.shape != (32, 32) or factors.dtype != torch.float32:
                raise ValueError(f"Malformed expert factors at {path}")
            params["factors"] = tile(factors.clone())
        for name, count in (("w13", 128 * 9 * 144), ("w2", 128 * 72 * 9)):
            x = experts[name]
            if x.shape != (4 * count, 1024) or x.dtype != torch.bfloat16:
                raise ValueError(f"Malformed expert cache {path}")
            # Give the mesh uploader owned storage. A file-backed mapping can block in the PCIe driver.
            mapper = ttnn.ShardTensorToMesh(mesh, dim=0)
            if signs and name == "w2":
                # The mapped tiles are shared with the ordinary plan.
                x = x.clone()
                x.view(4, count, 1024)[1::2].neg_()
            if direct:
                # The expert streams use physical 2048-byte pages. Each
                # cached row already has exactly the four faces in order.
                host = ttnn.from_torch(x.clone(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
            else:
                width = 2304 if name == "w13" else 288
                columns = x.view(-1, 2, 2, 16, 16).transpose(2, 3).contiguous().view(-1, width, 32)
                host = ttnn.from_torch(columns, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
            params[name] = ttnn.to_device(host, mesh)
        return params
    if scaled:
        inner, factors = inner_weights(ckpt, index)
        w.update(inner)
        params["factors"] = tile(factor_tile(factors))
    else:
        for name in ("mlp.experts.w13_weight", "mlp.experts.w2_weight"):
            w[name] = ckpt.tensor(f"layers.{index}.{name}", dtype=torch.bfloat16)
    parts = [pack(w, r) for r in range(4)]
    params["router"] = tile(parts[0][0])
    params["bias"] = tile(parts[0][1])
    params["w13"] = tile([p[2] for p in parts])
    params["w2"] = tile([orient(p[3], r) for r, p in enumerate(parts)])
    return params
