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
) -> tuple[int, int]:
    """(non-finite rows, rows read) of cache ``layer`` (of ``num_layers`` per slot) over positions
    [0, extent) of each slot in ``slot_extents``, read chunk by chunk. A row is non-finite if any of its logical
    values is NaN or Inf. The cache must be row-major (scaled FP8 or BF16), SP-striped on ``sp_axis`` and TP-deduped
    on ``tp_axis``, as the GLM caches are."""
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
            for device_rows in ttnn.get_device_tensors(rows):
                values = _decode(kv, ttnn.to_torch(device_rows)).reshape(-1, kv.geometry.logical_width)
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
    ok = bad == 0 and total > 0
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


def observe_glm54_token(model) -> None:
    """Retain the selected argmax in a stable output buffer across capture and replay."""

    def capture(ids):
        if model.observed_token is None:
            model.observed_token = ttnn.empty_like(ids)
        ttnn.copy(ids, model.observed_token)

    model.observed_token = None
    model.mtp_token_sink = capture


def _striped_interval(storage, mesh, plane: int, start: int, end: int, chunk: int, sp_axis: int) -> torch.Tensor:
    """Read only the complete chunks covering [start,end), in natural order, on this rank."""
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host

    stripes = mesh.shape[0] * mesh.shape[1]
    if not 0 <= start < end <= storage.shape[2] * stripes or chunk % stripes:
        raise ValueError(f"bad physical cache range [{start},{end})")
    rows = chunk // stripes
    blocks = []
    for i in range(start // chunk, (end - 1) // chunk + 1):
        if storage.layout == ttnn.ROW_MAJOR_LAYOUT:
            # A generic row-major slice can materialize the entire ND-sharded cache in L1.
            # The plane already includes the request slot. Treat the planes as one slab.
            slot_t, start_t = _scalar(mesh, 0), _scalar(mesh, i * chunk)
            try:
                sliced = ttnn.experimental.deepseek_prefill.read_padded_kv_cache(
                    storage,
                    slot_t,
                    start_t,
                    first_layer=plane,
                    num_read_layers=1,
                    num_layers=storage.shape[0],
                    chunk_size_global=chunk,
                    cluster_axis=sp_axis,
                    tp_axis=1 - sp_axis,
                )
            finally:
                ttnn.deallocate(slot_t)
                ttnn.deallocate(start_t)
        else:
            # The BFP8_B index cache is tiled. Bounds span only complete tiles.
            sliced = ttnn.slice(
                storage,
                [plane, 0, i * rows, 0],
                [plane + 1, 1, (i + 1) * rows, storage.shape[-1]],
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        try:
            host = striped_cache_to_host(sliced, mesh, sp_axis)[0]
            blocks.append(host[max(start - i * chunk, 0) : min(end - i * chunk, chunk)])
        finally:
            ttnn.deallocate(sliced)
    return blocks[0] if len(blocks) == 1 else torch.cat(blocks)


def _window_rows(cache, layer: int, slot: int, start: int, end: int) -> torch.Tensor:
    """Stored pass-2 rows of positions [start, end), the last ones a loop layer keeps for the next chunk."""
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host

    layout = cache.layout
    if not 0 <= start < end or end - start > layout.window:
        raise ValueError(f"the window keeps {layout.window} positions, not [{start},{end})")
    owner, base = layout.entry(slot, layer)
    rows = striped_cache_to_host(cache.saved_kv, cache.saved_kv.device(), cache.sp_axis)
    rows = rows.reshape(layout.chips, layout.saved_rows, -1)
    return rows[owner, base + torch.arange(start, end) % layout.window]


def read_glm54_cache(
    kv_caches,
    window_cache,
    mesh,
    config,
    *,
    slot: int,
    slots: int,
    chunk: int,
    sp_axis: int,
    name: str,
    start: int,
    end: int,
    mtp_levels: int = 1,
) -> torch.Tensor:
    """Read the K=1 physical history. ``window_cache``: the transformer's pass-2 rows, kept outside ``kv_caches``."""
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import rotate_index_keys

    label, kind = name.split(".")
    trunk = config.num_hidden_layers
    layer = trunk if label == "mtp" else int(label.removeprefix("L"))
    kv = kv_caches.kvpe
    index = kv_caches.index
    n_kv = trunk + mtp_levels
    n_index = config.indexer_types[:trunk].count("full") + int(mtp_levels > 0)
    if (
        not 0 <= slot < slots
        or kv.storage.shape[0] != slots * n_kv
        or index is None
        or index.shape[0] != slots * n_index
    ):
        raise ValueError("GLM-5.4 slot or physical layer count mismatch")
    if kv.format != MlaKvCacheFormat.SCALED_FP8 or index.dtype != ttnn.bfloat8_b:
        raise ValueError("expected scaled FP8 KVPE and BFP8_B index storage")
    if kind == "index":
        plane = slot * n_index + config.indexer_types[:layer].count("full")
        raw = _striped_interval(index, mesh, plane, start, end, chunk, sp_axis)
        return rotate_index_keys(config, raw.float()).double()
    if kind == "kv":
        raw = _striped_interval(kv.storage, mesh, slot * n_kv + layer, start, end, chunk, sp_axis)
        return _decode(kv, raw).double()
    if kind != "window" or not config.loop_first_layer <= layer <= config.loop_last_layer:
        raise ValueError(f"unexpected field {name}")
    return _decode(kv, _window_rows(window_cache, layer - config.loop_first_layer, slot, start, end)).double()


def check_glm54(rank, runtime, kv_caches, mesh, config, extents: dict, sp_axis: int) -> None:
    """Post-retirement SC1 check. No migration table or device-derived input to the golden."""
    import json
    from functools import partial
    from pathlib import Path

    from models.demos.common.prefill.long_context_accuracy import fp64_golden as registry
    from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.golden import open_reference
    from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.score import score
    from models.demos.deepseek_v3_d_p.tt.mla.utils import global_to_local_token_id, rotated_row_of_position

    cfg = runtime.config
    golden_id = os.environ["PREFILL_GLM54_GOLDEN_ID"]
    ids = registry.open_golden(golden_id).token_ids()
    if (
        rank != 0
        or config.model_type != "glm_loop_text"
        or tuple(mesh.shape) != (8, 4)
        or (cfg.mtp_levels, cfg.mtp_ack_levels, cfg.chunk_size) != (1, 4, 5120)
        or extents != {0: len(ids)}
        or runtime.model.num_layer_passes != 106
    ):
        raise ValueError(f"invalid release verdict context rank={rank} extents={extents}")
    source = json.loads((Path(cfg.weight_cache_path) / "source.json").read_text())
    ref = open_reference(golden_id, config, source, ids)
    model = runtime.model
    if model.observed_token is None:
        raise RuntimeError("missing final MTP argmax")
    last = len(ids) - 1
    row = rotated_row_of_position(
        last // cfg.chunk_size * cfg.chunk_size, model.sp_factor, cfg.chunk_size // model.sp_factor, last
    )
    chip, local = global_to_local_token_id(row, model.sp_factor, cfg.chunk_size, is_balanced=model.is_balanced)
    devices = ttnn.get_device_tensors(model.observed_token)
    tokens = [
        ttnn.to_torch(devices[chip * model.tp_factor + t if sp_axis == 0 else t * model.sp_factor + chip]).flatten()
        for t in range(model.tp_factor)
    ]
    token = int(tokens[0][local % ttnn.TILE_SIZE if tokens[0].numel() > 1 else 0])
    if not all(torch.equal(tokens[0], t) for t in tokens):
        raise RuntimeError("TP replicas disagree on the MTP argmax")
    read = partial(
        read_glm54_cache,
        kv_caches,
        model.sliding_window_cache,
        mesh,
        config,
        slot=0,
        slots=cfg.cache_num_users,
        chunk=cfg.chunk_size,
        sp_axis=sp_axis,
    )
    report = score(ref, config, lambda name, start, end: read(name=name, start=start, end=end), token)
    report.update(rank=rank, slot=0, identity=ref.identity, trace=cfg.use_trace)
    directory = Path(os.environ["PREFILL_GLM54_REPORT_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    registry.publish(lambda path: path.write_text(json.dumps(report, indent=1)), directory / "rank0.json")
    if report["failures"]:
        raise RuntimeError(f"GLM-5.4 cache accuracy: {report['failures'][:8]}")
    print(f"[pp rank 0] GLM54_GOLDEN_OK {golden_id} rows={ref.rows} token={token}", flush=True)
