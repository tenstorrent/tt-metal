# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC


import faulthandler
import os
import resource
import signal
import sys
import threading
from pathlib import Path

from loguru import logger

import ttnn


def raise_nproc_limit(tag: str = "prefill") -> None:
    """Raise RLIMIT_NPROC's soft limit to the hard limit for this process and its children.

    tt-metal JIT-compiles device kernels in parallel and each target spawns its own chain of short-lived
    processes (g++, cc1plus/lto1, as, ld); at the per-user default on the galaxy hosts (counted across
    every process the user owns) clone3 fails mid-build with "posix_spawn: Operation not permitted" /
    "Resource temporarily unavailable". Call it first thing in any harness that builds a model.
    """
    soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
    if soft != resource.RLIM_INFINITY and (hard == resource.RLIM_INFINITY or soft < hard):
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (hard, hard))
            logger.info(f"[{tag}] raised RLIMIT_NPROC soft {soft} -> {hard}")
        except (ValueError, OSError) as e:
            logger.warning(f"[{tag}] could not raise RLIMIT_NPROC (soft={soft}): {e}")


# run_multirank_pcc.sh's rank-crash watchdog keys on this line. Only an exception that escapes a thread prints it:
# a handled one (logger.exception, a retry path) or an "Exception ignored in" at shutdown never does.
UNCAUGHT_EXCEPTION_MARKER = "PREFILL_UNCAUGHT_EXCEPTION"


def install_crash_diagnostics() -> None:
    """SIGUSR1 prints every thread's Python stack to stderr and keeps running (run_multirank_pcc.sh's stall
    watchdog sends it to a hung run), and an exception that escapes any thread prints
    UNCAUGHT_EXCEPTION_MARKER after its traceback. Call it first thing in main()."""
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    prev_sys_hook, prev_thread_hook = sys.excepthook, threading.excepthook

    def _mark(exc_type):
        if not issubclass(exc_type, KeyboardInterrupt):
            print(f"{UNCAUGHT_EXCEPTION_MARKER}: {exc_type.__name__}", file=sys.stderr, flush=True)

    def _sys_hook(exc_type, exc, tb):
        prev_sys_hook(exc_type, exc, tb)
        _mark(exc_type)

    def _thread_hook(hook_args):
        prev_thread_hook(hook_args)
        if hook_args.exc_type is not SystemExit:
            _mark(hook_args.exc_type)

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook


def _create_fabric_router_config(max_payload_size):
    config = ttnn._ttnn.fabric.FabricRouterConfig()
    config.max_packet_payload_size_bytes = max_payload_size
    return config


def open_mesh_device(
    mesh_shape: tuple, max_payload_size: int, l1_small_size: int = 0, trace_region_size: int = 0, sp_axis: int = 0
) -> ttnn.MeshDevice:
    assert sp_axis in (0, 1), f"sp_axis must be 0 or 1, got {sp_axis}"
    sp = mesh_shape[sp_axis]
    fabric_mode = os.environ.get("PREFILL_FABRIC_MODE", "").strip().lower()
    fabric_mode_map = {
        "1d": ttnn.FabricConfig.FABRIC_1D,
        "2d": ttnn.FabricConfig.FABRIC_2D,
        "1d_ring": ttnn.FabricConfig.FABRIC_1D_RING,
        "2d_torus_x": ttnn.FabricConfig.FABRIC_2D_TORUS_X,
        "2d_torus_y": ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
        "2d_torus_xy": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    }
    if fabric_mode in fabric_mode_map:
        fabric_config = fabric_mode_map[fabric_mode]
    elif fabric_mode:
        raise ValueError(f"PREFILL_FABRIC_MODE must be one of {sorted(fabric_mode_map)}, got {fabric_mode!r}")
    elif os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        # A torus mode needs a descriptor declaring RING on each wrapped axis; a LINE one hangs at bring-up. So the
        # descriptor decides: the control plane wraps exactly its RING axes (8x4 [RING, RING]: torus XY; a 4x4 tray
        # half [LINE, RING]: torus X), whichever axis SP is on. tt-run always sets the descriptor.
        fabric_config = ttnn.FabricConfig.MGD_DEFAULT
    else:
        # No descriptor: the system default. SP on axis 1 is the 4x4 tray-half stage: wrap X only.
        fabric_config = ttnn.FabricConfig.FABRIC_2D_TORUS_XY if sp_axis == 0 else ttnn.FabricConfig.FABRIC_2D_TORUS_X
    logger.info(
        f"Fabric config: {fabric_config} (sp={sp} on axis {sp_axis}, PREFILL_FABRIC_MODE={fabric_mode or 'unset'})"
    )

    fabric_router_config = _create_fabric_router_config(
        max_payload_size=max_payload_size,
    )

    ttnn.set_fabric_config(
        fabric_config,
        ttnn.FabricReliabilityMode.RELAXED_INIT,
        None,
        ttnn.FabricTensixConfig.DISABLED,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT,
        fabric_router_config,
    )
    mesh_device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(*mesh_shape), l1_small_size=l1_small_size, trace_region_size=trace_region_size
    )
    logger.info(f"Fabric opened: {ttnn.get_fabric_config(mesh_device)}")
    return mesh_device


H2D_PAGE_ALIGNMENT_BYTES = 64

_H2D_ID_BYTES = 4


def h2d_row_len(chunk_size: int, sp_factor: int) -> int:
    assert chunk_size % sp_factor == 0, f"chunk_size={chunk_size} must be divisible by sp_factor={sp_factor}"
    return chunk_size // sp_factor


TILE_HEIGHT = 32

MTP_PAD_TOKEN_ID = 0xFFFFFFFF

MTP_TOKEN_ALIGN = TILE_HEIGHT


def num_mtp_tokens(mtp_levels: int) -> int:
    assert mtp_levels >= 0, f"mtp_levels must be non-negative, got {mtp_levels}"
    if not mtp_levels:
        return 0
    return -(-mtp_levels // MTP_TOKEN_ALIGN) * MTP_TOKEN_ALIGN


def mtp_union_rows(chunk_size: int, sp_factor: int, mtp_levels: int) -> int:
    rows = h2d_row_len(chunk_size, sp_factor) + num_mtp_tokens(mtp_levels)
    assert rows % TILE_HEIGHT == 0, (
        f"union embedding is {rows} rows, not a whole number of {TILE_HEIGHT}-row tiles; "
        f"chunk_size/sp_factor = {chunk_size // sp_factor} must itself be tile-aligned"
    )
    return rows


# The SP-axis knob: the mesh axis that carries SP (TP takes the other). The runner reads it with the manifest's stage
# layout as the default; tests read it through stage_sp_axis.
SP_AXIS_ENV = "PREFILL_SP_AXIS"


def default_sp_axis(mesh_shape: tuple) -> int:
    """The axis tests put SP on for a stage of ``mesh_shape`` when ``$PREFILL_SP_AXIS`` is unset: axis 1 on a 4x4
    tray half (its only ring), else axis 0. The runner does not use it: the manifest sets the stage's axis."""
    return 1 if tuple(mesh_shape) == (4, 4) else 0


def stage_sp_axis(mesh_shape: tuple) -> int:
    """The axis SP runs on for a stage of ``mesh_shape``: ``$PREFILL_SP_AXIS`` when set, else ``default_sp_axis``."""
    value = os.environ.get(SP_AXIS_ENV, "").strip()
    axis = int(value) if value else default_sp_axis(mesh_shape)
    assert axis in (0, 1), f"{SP_AXIS_ENV} must be 0 or 1, got {value!r}"
    return axis


def stage_mesh_shape(sp_factor: int, tp_factor: int, sp_axis: int = 0) -> tuple:
    """The (axis 0, axis 1) mesh shape for SP on ``sp_axis`` and TP on the other axis."""
    assert sp_axis in (0, 1), f"sp_axis must be 0 or 1, got {sp_axis}"
    shape = [tp_factor, tp_factor]
    shape[sp_axis] = sp_factor
    return tuple(shape)


def axis_mapper_config(sp_placement, tp_placement, sp_axis: int = 0) -> ttnn.MeshMapperConfig:
    """A mapper config with ``sp_placement`` on mesh axis ``sp_axis`` and ``tp_placement`` on the other."""
    placements = [tp_placement, tp_placement]
    placements[sp_axis] = sp_placement
    return ttnn.MeshMapperConfig(placements=placements)


def make_token_spec(mesh_shape: tuple, row_len: int, sp_axis: int = 0) -> ttnn.TensorSpec:
    # Dim 0 is one row per SP chip, whichever mesh axis SP is on.
    return ttnn.TensorSpec(
        shape=ttnn.Shape([mesh_shape[sp_axis], 1, row_len]),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )


def make_h2d_spec(
    mesh_shape: tuple, chunk_size: int, mtp_levels: int = 0, sp_axis: int = 0, forward_chunks: int = 1
) -> ttnn.TensorSpec:
    """One forward's H2D row per SP chip. ``chunk_size`` is the forward's tokens (forward_chunks chunks); with MTP the
    row ends in one num_mtp_tokens(mtp_levels) lookahead block per chunk, after every chunk's ids."""
    sp_factor = mesh_shape[sp_axis]
    if mtp_levels and forward_chunks > 1:
        row = h2d_row_len(chunk_size, sp_factor) + forward_chunks * num_mtp_tokens(mtp_levels)
        return make_token_spec(mesh_shape, row, sp_axis)
    if mtp_levels:
        return make_token_spec(mesh_shape, mtp_union_rows(chunk_size, sp_factor, mtp_levels), sp_axis)
    return make_token_spec(mesh_shape, h2d_row_len(chunk_size, sp_factor), sp_axis)


def build_h2d_service(
    mesh_device: ttnn.MeshDevice,
    *,
    global_spec: ttnn.TensorSpec,
    mapper_config: ttnn.MeshMapperConfig,
    worker_cores: ttnn.CoreRange,
    metadata_size_bytes: int,
) -> ttnn.H2DStreamService:
    row_len = int(global_spec.shape[-1])
    per_chip_bytes = row_len * _H2D_ID_BYTES
    assert per_chip_bytes % H2D_PAGE_ALIGNMENT_BYTES == 0, (
        f"per-chip page is {per_chip_bytes}B for a {row_len}-id row, not a multiple of "
        f"{H2D_PAGE_ALIGNMENT_BYTES}B; the socket rejects a non-PCIe-aligned page size outright"
    )
    mapper = ttnn.create_mesh_mapper(mesh_device, mapper_config)
    service = ttnn.H2DStreamService(
        mesh_device=mesh_device,
        global_spec=global_spec,
        fifo_size_bytes=8 * per_chip_bytes,
        max_socket_page_size_bytes=per_chip_bytes,
        mapper=mapper,
        worker_cores=worker_cores,
        metadata_size_bytes=metadata_size_bytes,
    )
    logger.info(
        f"[h2d] H2DStreamService built: global_shape=({int(global_spec.shape[0])},1,{row_len}) "
        f"uint32 ROW_MAJOR DRAM, per_chip_bytes={per_chip_bytes}, worker_cores={worker_cores}"
    )
    return service


def activation_global_spec(rows: int, hidden_size: int, planes: int = 1) -> ttnn.TensorSpec:
    return ttnn.TensorSpec(
        shape=ttnn.Shape([1, planes, rows, hidden_size]),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )


def mtp_id_segment_specs(
    mesh_shape: tuple, chunk_size: int, mtp_levels: int, sp_axis: int = 0, forward_chunks: int = 1
) -> list:
    """Global specs of the D2D segments that carry a chunk's MTP ids next to the activation: the chunk ids,
    then the lookahead ids. The same per-chip split the first rank cuts its H2D row into, so the first
    rank forwards those two tensors as-is and the last rank gathers the union from them. ``chunk_size`` is the
    forward's tokens; a packed forward's lookahead segment holds one block per chunk. Empty when MTP is off."""
    if not mtp_levels:
        return []
    return [
        make_token_spec(mesh_shape, h2d_row_len(chunk_size, mesh_shape[sp_axis]), sp_axis),
        make_token_spec(mesh_shape, forward_chunks * num_mtp_tokens(mtp_levels), sp_axis),
    ]


def d2d_activation_width(hidden_size: int, *, dflash: bool = False) -> int:
    return hidden_size * (2 if dflash else 1)


def boundary_tail_global_spec(per_chip_spec, mesh_shape) -> ttnn.TensorSpec:
    """Global D2D spec of a boundary tail (a runtime's tail_spec: per-chip shape, dtype, layout) whose every chip
    sends its own per-chip tensor: rows (dim 2) stacked over SP and the last dim over TP (TAIL_MAPPER_CONFIG)."""
    (_, _, rows, width), dtype, layout = per_chip_spec
    sp, tp = mesh_shape
    return ttnn.TensorSpec(
        shape=ttnn.Shape([1, 1, sp * rows, tp * width]),
        dtype=dtype,
        layout=layout,
        buffer_type=ttnn.BufferType.DRAM,
    )


def export_d2d_pipeline_descriptor(receivers, rank: int, service_id: str, master_rank: int):
    """Collective: the master writes every rank's D2D receivers to one file for the engine.

    `receivers` lists this rank's receivers, one per pipeline stage it receives into. Returns the
    file on the master (it removes the file when dropped) and None elsewhere.
    """
    descriptor = ttnn.D2DStreamService.export_pipeline_descriptor(service_id, receivers, root=master_rank)
    if descriptor is not None:
        logger.info(f"[pp rank {rank}] [d2d] pipeline descriptor service_id={service_id!r} -> {descriptor.path}")
    return descriptor


def resolve_trace_dir(path) -> Path:
    path = Path(path)
    if (path / "metadata.json").exists():
        return path
    subs = [d for d in sorted(path.iterdir()) if d.is_dir() and (d / "metadata.json").exists()]
    if len(subs) != 1:
        raise FileNotFoundError(f"no metadata.json in {path} or a unique subdir (found {len(subs)} candidates)")
    return subs[0]


def load_trace_golden_span(trace_dir) -> tuple:
    import json

    with open(Path(trace_dir) / "metadata.json") as f:
        md = json.load(f)
    rows = md.get("capture_rows")
    if rows is not None:
        return int(rows[0]), int(rows[1])
    return 0, int(md.get("n_prompt_tokens") or len(md["token_ids"]))


def load_trace_token_ids(trace_dir, total_len=None) -> list:
    import json

    with open(Path(trace_dir) / "metadata.json") as f:
        md = json.load(f)
    tids = list(md["token_ids"])
    return tids[:total_len] if total_len is not None else tids


def _snap_counts_to_starts(counts, valid_starts, num_layers):
    valid = sorted(valid_starts)
    boundaries, s = [], 0
    for c in counts[:-1]:
        s += c
        boundaries.append(s)
    snapped, prev = [], 0
    for b in boundaries:
        cand = min(
            (v for v in valid if prev < v < num_layers and v not in snapped),
            key=lambda v: (abs(v - b), v),
            default=None,
        )
        if cand is None:
            raise ValueError(f"cannot place {len(counts)} pipeline ranks on valid layer boundaries {valid}")
        snapped.append(cand)
        prev = cand
    out, prev = [], 0
    for b in [*snapped, num_layers]:
        out.append(b - prev)
        prev = b
    return out


def compute_layer_split(
    num_layers: int, num_ranks: int, valid_starts=None, tail_levels: int = 0
) -> list[tuple[int, int]]:
    override = os.environ.get("PREFILL_PP_LAYER_COUNTS")
    if override:
        counts = [int(x) for x in override.split(",")]
        if len(counts) != num_ranks or sum(counts) != num_layers:
            raise ValueError(
                f"PREFILL_PP_LAYER_COUNTS={override!r} must list {num_ranks} counts summing to "
                f"{num_layers} (got {len(counts)} counts summing to {sum(counts)})"
            )
    else:
        base, rem = divmod(num_layers + tail_levels, num_ranks)
        counts = [base + (1 if r >= num_ranks - rem else 0) for r in range(num_ranks)]
        counts[-1] -= tail_levels
        if counts[-1] < 1:
            raise ValueError(
                f"{tail_levels} tail levels (MTP heads or the DFlash drafter) leave the last of {num_ranks} "
                f"ranks {counts[-1]} trunk layers out of {num_layers}: the tail would hold no trunk stage. "
                f"Use fewer ranks, or set "
                f"PREFILL_PP_LAYER_COUNTS (TRUNK counts, summing to {num_layers})."
            )
        if valid_starts is not None:
            counts = _snap_counts_to_starts(counts, valid_starts, num_layers)

    ranges = []
    start = 0
    for count in counts:
        ranges.append((start, count))
        start += count

    if valid_starts is not None:
        for first_idx, _ in ranges:
            if first_idx not in valid_starts:
                near = sorted(b for b in valid_starts if abs(b - first_idx) <= 4)
                raise ValueError(
                    f"pipeline rank starts at layer {first_idx}, not a valid boundary for this model "
                    f"(nearest valid: {near}). Set PREFILL_PP_LAYER_COUNTS so every cumulative boundary "
                    f"is a valid start."
                )
    return ranges
