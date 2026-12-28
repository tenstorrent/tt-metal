# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The last pipeline rank's output check for a leg that has no golden: every KV row it wrote is finite.

A perf-only leg (no KV chunk table, no golden) still has to gate something: at least that the model's output is
finite. The last rank's output is its KV cache. Its LAST cache layer (the deepest MTP level, else the last trunk
layer) is computed from every earlier layer at that position through the residual stream, so a NaN or Inf produced
anywhere upstream, on any rank, reaches that layer's row at the same position; reading only that layer over every
written row keeps the read to one layer (about 21 MB per chip per 1M-token slot in scaled FP8).

The rows are read on device with ``read_padded_kv_cache`` one chunk at a time, as the GLM-5.4 loop handoff reads them,
decoded on the host (``MlaKvCache.unpack_host``: scaled FP8 rows widen latent x scale, so a non-finite scale shows),
and counted. Rows never written are zero (the cache is zero-filled), so a slot's extent may be rounded up to a chunk.
"""

import os
import time

import torch

import ttnn
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache, MlaKvCacheFormat

ENV = "PREFILL_CHECK_OUTPUT_FINITE"
VERDICT = "OUTPUT_FINITE_CHECK"  # the log line run_multirank_pcc.sh gates a perf-only leg on


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _scalar(mesh_device, value: int) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _decode(kv: MlaKvCache, rows: torch.Tensor) -> torch.Tensor:
    """Host rows as ``read_padded_kv_cache`` returns them (FP8 storage comes back as its bytes) -> logical values."""
    if kv.format == MlaKvCacheFormat.SCALED_FP8:
        rows = rows.contiguous().view(torch.uint8).view(torch.float8_e4m3fn)
    return kv.unpack_host(rows)


def count_nonfinite_rows(
    kv: MlaKvCache,
    mesh_device,
    *,
    layer: int,
    num_layers: int,
    slot_extents: dict[int, int],
    chunk_size: int,
    sp_axis: int,
    tp_axis: int,
    host_rows: tuple[int, int] | None = None,
    valid_tokens_only: bool = False,
) -> tuple[int, int]:
    """(non-finite rows, rows read) of cache ``layer`` (of ``num_layers`` per slot) over positions
    [0, extent) of each slot in ``slot_extents``, read chunk by chunk. A row is non-finite if any of its logical
    values is NaN or Inf. The cache must be row-major (scaled FP8 or BF16), SP-striped on ``sp_axis`` and TP-deduped
    on ``tp_axis``, as the GLM caches are. By default check every stored row including padding.
    A partial accuracy request checks only its valid token rows on this host."""
    if kv.format == MlaKvCacheFormat.BFP8_TILE:
        raise ValueError("the output check reads row-major caches (scaled FP8 or BF16), not the BFP8 tile cache")
    if not 0 <= layer < num_layers:
        raise ValueError(f"cache layer {layer} outside the {num_layers} layers per slot")
    bad = total = 0
    for slot, extent in sorted(slot_extents.items()):
        slot_t = _scalar(mesh_device, slot)
        for start in range(0, extent, chunk_size):
            start_t = _scalar(mesh_device, start)
            rows = ttnn.experimental.deepseek_prefill.read_padded_kv_cache(
                kv.storage,
                slot_t,
                start_t,
                first_layer=layer,
                num_read_layers=1,
                num_layers=num_layers,
                chunk_size_global=chunk_size,
                cluster_axis=sp_axis,
                tp_axis=tp_axis,
            )
            chips = ttnn.get_device_tensors(rows)
            first, stop = 0, len(chips)
            if host_rows is not None:
                cols = int(mesh_device.shape[1])
                first, stop = host_rows[0] * cols, host_rows[1] * cols
            for chip in range(first, stop):
                device_rows = chips[chip]
                values = _decode(kv, ttnn.to_torch(device_rows)).reshape(-1, kv.geometry.logical_width)
                if valid_tokens_only:
                    if (sp_axis, tp_axis) != (0, 1) or len(chips) * len(values) != chunk_size:
                        raise ValueError("valid row check needs the SP-major, TP-deduplicated mesh")
                    values = values[: max(0, extent - start - chip * len(values))]
                bad += int((~torch.isfinite(values.float())).any(dim=-1).sum())
                total += values.shape[0]
            ttnn.deallocate(rows)
            ttnn.deallocate(start_t)
        ttnn.deallocate(slot_t)
    return bad, total


def check_output_finite(rank: int, kv: MlaKvCache, mesh_device, **kwargs) -> None:
    """Log the verdict line and raise on any non-finite row (``count_nonfinite_rows`` arguments)."""
    t0 = time.perf_counter()
    bad, total = count_nonfinite_rows(kv, mesh_device, **kwargs)
    elapsed = time.perf_counter() - t0
    slots = kwargs["slot_extents"]
    # A short prompt can end before the second host's first SP row.
    empty_shard = (
        kwargs.get("valid_tokens_only")
        and kwargs.get("host_rows")
        and kwargs["host_rows"][0] > 0
        and any(slots.values())
    )
    ok = bad == 0 and (total > 0 or empty_shard)
    # print, not the logger: the CI gate reads this line from the rank log whatever LOGURU_LEVEL a leg sets.
    print(
        f"[pp rank {rank}] {VERDICT} {'ok' if ok else 'FAIL'} nonfinite_rows={bad} rows={total} "
        f"cache_layer={kwargs['layer']} slots={dict(sorted(slots.items()))} elapsed_s={elapsed:.1f}",
        flush=True,
    )
    if not ok:
        raise RuntimeError(
            f"output check: {bad} of {total} rows of cache layer {kwargs['layer']} are not finite"
            if total
            else "output check read no rows: no chunk was served"
        )


def save_glm54_snapshot(
    path: str,
    kv: MlaKvCache,
    mesh_device,
    *,
    slot_lengths: dict[int, int],
    chunk_size: int,
    num_layers: int,
    trunk_layers: int,
    host_rows: tuple[int, int] | None = None,
) -> None:
    """The final trunk layer and each physical MTP level of every slot, at sampled valid positions: the first and
    last 64, and every 64th between.

    Read whole aligned chunks. The TP-deduplicated row-major cache linearizes its mesh as SP * tp + TP,
    so concatenating chip shards in mesh order yields token order with the runner's SP=0, TP=1 axes. A host of a
    split stage keeps the positions of its own ``host_rows``. Together the hosts' files cover the sample.
    """
    if not slot_lengths or min(slot_lengths.values()) <= 0 or not 0 < trunk_layers <= num_layers:
        raise ValueError("snapshot requires a nonempty prompt and trunk")
    slots = {}
    for slot_id, length in sorted(slot_lengths.items()):
        ends = {*range(min(64, length)), *range(max(0, length - 64), length)}
        positions, samples = [], []
        slot = _scalar(mesh_device, slot_id)
        for start in range(0, length, chunk_size):
            offset = _scalar(mesh_device, start)
            rows = ttnn.experimental.deepseek_prefill.read_padded_kv_cache(
                kv.storage,
                slot,
                offset,
                first_layer=trunk_layers - 1,
                num_read_layers=1 + num_layers - trunk_layers,
                num_layers=num_layers,
                chunk_size_global=chunk_size,
                cluster_axis=0,
                tp_axis=1,
            )
            try:
                chips = ttnn.get_device_tensors(rows)
                first, stop = 0, len(chips)
                if host_rows is not None:
                    first, stop = (row * int(mesh_device.shape[1]) for row in host_rows)
                values = torch.cat(
                    [
                        _decode(kv, ttnn.to_torch(t)).reshape(
                            1 + num_layers - trunk_layers, -1, kv.geometry.logical_width
                        )
                        for t in chips[first:stop]
                    ],
                    dim=1,
                )
                if values.shape[1] * len(chips) != chunk_size * (stop - first):
                    raise ValueError("snapshot needs the TP-deduplicated cache")
                base = start + first * (chunk_size // len(chips))
                here = [p for p in range(base, min(base + values.shape[1], length)) if p in ends or p % 64 == 0]
                positions += here
                samples.append(values[:, [p - base for p in here]])
            finally:
                ttnn.deallocate(rows)
        snapshot = torch.cat(samples, dim=1).float()
        if not torch.isfinite(snapshot).all():
            raise ValueError("non-finite trunk or MTP KV in GLM-5.4 snapshot")
        slots[slot_id] = {"length": length, "positions": positions, "trunk": snapshot[0], "mtp": snapshot[1:]}
    with open(path, "xb") as file:
        torch.save(slots, file)
