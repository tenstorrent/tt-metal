# SPDX-License-Identifier: Apache-2.0
"""Contiguous streams ordered by bank, selected expert, worker, output tile, K tile."""

import subprocess
from functools import cache
from pathlib import Path

import torch

import ttnn

from ...reference import fp32
from ..dense import BF16, stream

GROUP = 64
BFP = ttnn.bfloat8_b


def pack_group(w, readers):
    # [expert, out, in] -> [expert, bank, reader, sequence, 32]
    return w.reshape(len(w), 8, readers, -1, 32, w.size(-1)).transpose(-1, -2).reshape(len(w), 8, readers, -1, 32)


def dense(mesh, readers, *projs, dtype=BF16):
    layouts = []
    for matrices in zip(*projs):
        cols = [pack_group(w.unsqueeze(0), readers)[0] for w in matrices]
        layouts.append(torch.cat(cols, 2).reshape(8, -1, 32).transpose(0, 1).reshape(-1, 256))
    return stream.as_stream_tensor(mesh, layouts, len(layouts[0]), dtype, None)


@cache
def native():
    if fp32.NATIVE is None:
        fp32.LOCAL.mkdir(exist_ok=True)
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(fp32.HERE / "native.cpp"),
                "-o",
                str(fp32.LOCAL / "native.so"),
            ],
            check=True,
        )
    return fp32.native_helpers()


def pack_input_groups(w, readers):
    # Keep individual hardware tiles [out, in]. An E2M1 block of 32
    # input channels splits into two 16-value BFP8_B face rows without
    # introducing values from a different E8M0 group into either one.
    cols = w.shape[-1] // 32
    rows = w.reshape(len(w), 8, readers, -1, 32, cols, 32)
    return rows.transpose(-3, -2).reshape(len(w), 8, readers, -1, 32)


def experts(mesh, index, raw, cache, *, input_groups=False):
    pack = pack_input_groups if input_groups else pack_group
    version = "v2" if input_groups else "v1"
    results = [[], []]
    for wi, readers in enumerate((4, 3)):
        for start in range(0, 512, GROUP):
            path = None if cache is None else str(cache / f"moe_{version}_{index}_{wi}_{start}")
            layouts = None
            if not stream.stream_cache_exists(path, BFP):
                key = lambda i: f"experts.{i}.w{wi+1}.weight"
                packed = torch.cat([raw(key(i)) for i in range(start, start + GROUP)])
                scales = torch.cat([raw(key(i) + "_scale") for i in range(start, start + GROUP)])
                weights = fp32.unpack(packed, scales, native()).view(GROUP, -1, 4096 if wi else 768)
                layouts = []
                for shard in weights.chunk(4, dim=2 if wi else 1):
                    wt = pack(shard, readers)
                    layouts.append(wt.permute(0, 2, 3, 1, 4).reshape(-1, 256))
            results[wi].append(stream.as_stream_tensor(mesh, layouts, GROUP * 96 * 32, BFP, path))
        print("loaded layer", index, "expert matrix", wi + 1, flush=True)
    return results


def split_experts(mesh, index, raw, cache):
    from ...encoding.pack import GROUP as SPLIT_GROUP
    from ...encoding.pack import SHAPE, cached_group

    assert GROUP == SPLIT_GROUP
    result = [[], []]
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh.shape, dims=(None, 1))
    for wi in (0, 1):
        for start in range(0, 512, GROUP):
            # A cache hit skips all conversion. Preserve the exact row-major
            # 896-byte pages of the split planes on each of the four chips.
            key = f"split_v1_{index}_{wi}_{start}"
            prefix = Path(cache) / f"{key}_tp4" if cache else None
            pages = None
            if (
                prefix is None
                or not Path(
                    f"{prefix}_dtype_{ttnn.uint32.name}_layout_{ttnn.ROW_MAJOR_LAYOUT.name}.tensorbin"
                ).is_file()
            ):
                # Reuse a physical CPU dump if present. On first use avoid
                # persisting a second full set of raw files.
                source = cache if cache and (Path(cache) / f"{key}.bin").is_file() else None
                pages = cached_group(source, index, raw, wi, start)
            tensor = ttnn.as_tensor(
                pages,
                cache_file_name=str(prefix) if prefix else None,
                cache_dump_mode=ttnn.DumpTensorMode.LOCAL,
                device=mesh,
                mesh_mapper=mapper,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            assert tuple(tensor.shape)[-2:] == SHAPE[-2:] and tensor.dtype == ttnn.uint32
            result[wi].append(tensor)
        print("loaded split layer", index, "expert matrix", wi + 1, flush=True)
    return result
