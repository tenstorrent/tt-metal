# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reload pipeline: a whole pipeline's stages run one after another on one mesh, each stage's boundary state
dumped to disk and reloaded by the next stage.

The model's layers are split into stages as the runner splits them (``compute_layer_split`` snapped to the
adapter's ``layer_split_boundaries``). Stage by stage, the driver builds the stage's runtime and KV caches, runs
every forward of the pass through it, dumps what the stage hands on after each forward, and tears the stage down
before the next one is built. The next stage reads its inputs back from those dumps instead of a D2D socket. A
stage holds its KV caches for every forward of the pass, so a chunk sees the KV of the chunks before it, as on a
resident pipeline.

**Boundary dump contract.** One folder per (pass, boundary, forward):
``<root>/pass_<p:02d>/boundary_<b:03d>/forward_<f:04d>/``. The boundary ``b`` is the global index of the first
layer after the cut; the last stage's dump (the last layer's hidden state) is boundary ``num_layers``. A folder
holds:

* ``chunks.json``: the forward's chunks ``[[slot_id, actual_start, actual_end], ...]`` in pack order, the mesh shape,
  and one entry per tensor (file, per-chip shape, dtype, layout) for the activation and every tail;
* ``activation.tensorbin``: the stage's packed activation (``prefill_forward``'s return);
* ``tail_<i>_<name>.tensorbin``: the stage's boundary tails (``outbound_tail_tensors``) in its ``outbound_tails``
  order, which is the next stage's ``inbound_tails`` order.

Every tensor is stored chip by chip: its per-chip host shards, re-wrapped as a fully sharded host tensor
(``ttnn.from_host_shards``) and written with ``ttnn.dump_tensor``. Bytes are stored as they sit on each chip, so
the round trip is bit-exact (bf16 TILE activations, uint32 ROW_MAJOR indices, fp8 ROW_MAJOR KV records), whatever
the tensor's topology label says. Tensorbins refuse fp8_e4m3, so an fp8 tensor is stored as each chip's raw bytes
(uint8, ``"stored_as": "uint8 bytes"`` in chunks.json, bit for bit) and rebuilt as fp8 on reload, which ttnn can
do bit for bit only for tensors without fp8 subnormal or 0xFF bytes (the dump refuses the others, and so does the
reload). Labels are ignored because a
tail made from a replicated placeholder keeps its replicated label while its chips hold different rows, and
``dump_tensor`` would refuse such a tensor or keep one copy of each replica group. On reload, chip ``i`` (row-major mesh coordinate) gets shard ``i`` back.

The driver takes the stage runtime through a small factory (``StageBuilder``); ``AdapterStageBuilder`` builds it
the way the runner does (``adapter.build_runtime`` + ``allocate_kv_cache`` + ``compile``). The runtime interface
used is ``TtPrefillRuntime``'s with boundary tails as a list (``inbound_tails`` / ``outbound_tails``,
``prefill_forward(..., tails=)``, ``outbound_tail_tensors``).

The last stage is built as a non-last rank (``is_last_rank=False``, no kv-only last layer), so it returns the last
layer's hidden state (``hidden_rows`` picks a token's row); the final norm, LM head and soft cap run on the host
(``reference.mistral_large_4.ffn.ml4_final_logits``).
"""

from __future__ import annotations

import dataclasses
import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence

import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.common.prefill.runners.runner_utils import compute_layer_split

DUMP_FORMAT_VERSION = 1
CHUNKS_FILE = "chunks.json"
ACTIVATION_FILE = "activation.tensorbin"


# ----------------------------------------------------------------------------------------------------------------
# Boundary dump (I0)
# ----------------------------------------------------------------------------------------------------------------


def boundary_dir(root: Path, pass_idx: int, boundary: int, forward: int) -> Path:
    """The folder of one forward's dump at the cut before global layer ``boundary`` in pass ``pass_idx``."""
    return Path(root) / f"pass_{pass_idx:02d}" / f"boundary_{boundary:03d}" / f"forward_{forward:04d}"


def tail_file(index: int, name: str) -> str:
    return f"tail_{index}_{name}.tensorbin"


@dataclass
class BoundaryRecord:
    """What crosses one stage boundary for one forward: the chunks, the packed activation and the tails
    ``[(name, tensor)]`` in the sending stage's outbound order."""

    chunks: list
    activation: ttnn.Tensor
    tails: list


def per_chip_shards(tensor: ttnn.Tensor) -> list:
    """The tensor's per-chip host shards in row-major mesh-coordinate order (a device tensor is read back first)."""
    host = tensor if tensor.storage_type() == ttnn.StorageType.HOST else tensor.cpu()
    return list(ttnn.get_device_tensors(host))


def _spec(tensor: ttnn.Tensor) -> dict:
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "layout": str(tensor.layout)}


def _fp8_chip_bytes(shards: list, mesh_shape: tuple, mesh_device) -> list:
    """Each chip's raw bytes of an fp8_e4m3 tensor as uint8 torch tensors. ttnn reads fp8 to torch only through a
    mesh composer (single-device to_torch refuses it), so the shards are re-wrapped one per chip and concatenated."""
    host = ttnn.from_host_shards(shards, ttnn.MeshShape(*mesh_shape))
    whole = ttnn.to_torch(host, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    assert whole.dtype == torch.float8_e4m3fn, whole.dtype
    return [c.contiguous().view(torch.uint8) for c in whole.chunk(len(shards), dim=0)]


# fp8_e4m3 bytes ttnn's host float32 -> fp8 conversion does not give back: the subnormals (exponent 0, mantissa not 0),
# which it flushes to zero, and the negative NaN 0xFF, which it writes as 0x7F.
FP8_HOST_UNREPRESENTABLE = frozenset([*range(0x01, 0x08), *range(0x81, 0x88), 0xFF])


def _check_fp8_rebuildable(chip_bytes: list) -> None:
    """Refuse fp8_e4m3 bytes the reload cannot rebuild (FP8_HOST_UNREPRESENTABLE). Run at the dump, so a sweep stops
    in the stage that produced the tensor, and again at the reload."""
    bad = torch.zeros(256, dtype=torch.bool)
    bad[list(FP8_HOST_UNREPRESENTABLE)] = True
    for chip, b in enumerate(chip_bytes):
        n = int(bad[b.flatten().long()].sum())
        if n:
            raise NotImplementedError(
                f"chip {chip}: {n} bytes are fp8 subnormals or 0xFF, which ttnn cannot rebuild as fp8_e4m3 from the "
                "host bit for bit (no raw-byte host constructor or uint8 -> fp8_e4m3 ROW_MAJOR byte copy yet)"
            )


def _fp8_from_chip_bytes(chip_bytes: list) -> list:
    """Host fp8_e4m3 shards holding ``chip_bytes``. ttnn builds an fp8 tensor on the host only from float32 values
    (from_torch; tensorbins, from_buffer, RM copy and bitcast take no fp8 bytes), and that conversion is exact for
    every byte but FP8_HOST_UNREPRESENTABLE. A tensor holding one of those is refused, not altered: a scaled-FP8 KV
    record packs fp32 scales and bf16 RoPE bytes into its fp8 row, so it may hold any byte."""
    _check_fp8_rebuildable(chip_bytes)
    return [
        ttnn.from_torch(b.view(torch.float8_e4m3fn).float(), dtype=ttnn.fp8_e4m3, layout=ttnn.ROW_MAJOR_LAYOUT)
        for b in chip_bytes
    ]


def _dump_per_chip(path: Path, tensor: ttnn.Tensor, mesh_shape: tuple) -> dict:
    shards = per_chip_shards(tensor)
    num_chips = mesh_shape[0] * mesh_shape[1]
    if len(shards) != num_chips:
        raise ValueError(f"{path.name}: {len(shards)} chip shards for a {mesh_shape} mesh ({num_chips} chips)")
    entry = {"file": path.name, **_spec(shards[0])}
    if shards[0].dtype == ttnn.fp8_e4m3:
        # tensorbins refuse fp8_e4m3 ("cannot be serialized to flatbuffer"): keep its bytes as uint8
        if shards[0].layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError(f"{path.name}: fp8_e4m3 is dumped as ROW_MAJOR bytes, got {shards[0].layout}")
        chip_bytes = _fp8_chip_bytes(shards, mesh_shape, tensor.device())
        _check_fp8_rebuildable(chip_bytes)
        shards = [ttnn.from_torch(b, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT) for b in chip_bytes]
        entry["stored_as"] = "uint8 bytes"
    ttnn.dump_tensor(path, ttnn.from_host_shards(shards, ttnn.MeshShape(*mesh_shape)))
    return entry


def write_boundary(
    directory: Path, chunks: Sequence[PrefillChunk], activation: ttnn.Tensor, tails: Sequence, mesh_shape: tuple
) -> None:
    """Dump one forward's boundary state into ``directory`` (created; must not hold a dump already).

    ``tails`` is ``[(name, tensor)]`` in the sending stage's outbound_tails order."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {
        "format": DUMP_FORMAT_VERSION,
        "mesh_shape": list(mesh_shape),
        "chunks": [[c.slot_id, c.actual_start, c.actual_end] for c in chunks],
        "activation": _dump_per_chip(directory / ACTIVATION_FILE, activation, mesh_shape),
        "tails": [
            {"name": name, **_dump_per_chip(directory / tail_file(i, name), t, mesh_shape)}
            for i, (name, t) in enumerate(tails)
        ],
    }
    # The manifest last: a folder without chunks.json is an interrupted dump.
    (directory / CHUNKS_FILE).write_text(json.dumps(manifest, indent=1))


def _load_checked(path: Path, entry: dict, mesh_shape: tuple, mesh_device) -> ttnn.Tensor:
    host = ttnn.load_tensor(path)
    shards = per_chip_shards(host)
    if entry.get("stored_as") == "uint8 bytes":
        shards = _fp8_from_chip_bytes([ttnn.to_torch(s) for s in shards])
        host = ttnn.from_host_shards(shards, ttnn.MeshShape(*mesh_shape))
    spec = _spec(shards[0])
    if len(shards) != mesh_shape[0] * mesh_shape[1] or spec != {k: entry[k] for k in spec}:
        raise ValueError(f"{path}: holds {len(shards)} shards of {spec}, chunks.json says {entry}")
    if mesh_device is None:
        return host
    return ttnn.to_device(host, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def read_boundary(directory: Path, mesh_device=None, expect_tails: Optional[Sequence[str]] = None) -> BoundaryRecord:
    """Load one forward's boundary dump: onto ``mesh_device`` (its shape must be the dump's), or as host tensors
    when None. ``expect_tails``: the receiving stage's inbound_tails, checked against the dump's tail names."""
    directory = Path(directory)
    manifest = json.loads((directory / CHUNKS_FILE).read_text())
    if manifest["format"] != DUMP_FORMAT_VERSION:
        raise ValueError(f"{directory}: dump format {manifest['format']}, this reader reads {DUMP_FORMAT_VERSION}")
    mesh_shape = tuple(manifest["mesh_shape"])
    if mesh_device is not None and tuple(mesh_device.shape) != mesh_shape:
        raise ValueError(f"{directory}: dumped from a {mesh_shape} mesh, loading onto {tuple(mesh_device.shape)}")
    names = [t["name"] for t in manifest["tails"]]
    if expect_tails is not None and list(expect_tails) != names:
        raise ValueError(f"{directory}: holds tails {names}, the receiving stage takes {list(expect_tails)}")
    return BoundaryRecord(
        chunks=[PrefillChunk(*c) for c in manifest["chunks"]],
        activation=_load_checked(
            directory / manifest["activation"]["file"], manifest["activation"], mesh_shape, mesh_device
        ),
        tails=[
            (t["name"], _load_checked(directory / t["file"], t, mesh_shape, mesh_device)) for t in manifest["tails"]
        ],
    )


class DiskBoundaries:
    """Boundaries as dumps under ``root`` (write_boundary / read_boundary): they outlive the process, so a Mode R run
    can dump a stage's results and reload them in another process (a sweep resumed across processes, one process a
    stage). That consumer is blocked: the scaled-FP8 KV record crossing every ML4 cut from layer 36 holds bytes ttnn
    cannot rebuild on the host (subnormals, 0xFF), which the dump refuses, until tt_metal_tracker-5nmd.2.22 (rebuild
    an fp8 tensor from raw bytes) lands. In one process, HostBoundaries hands over the same records exactly."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def write(self, key: tuple, chunks, activation, tails: list, mesh_shape: tuple) -> None:
        write_boundary(boundary_dir(self.root, *key), chunks, activation, tails, mesh_shape)

    def read(self, key: tuple, mesh_device=None, expect_tails=None) -> BoundaryRecord:
        return read_boundary(boundary_dir(self.root, *key), mesh_device, expect_tails)


class HostBoundaries:
    """Boundaries kept in host memory as per-chip host shards (read back from the device, copied back onto the
    next stage's mesh): no serialization and no dtype conversion, so every fp8 byte crosses unchanged. For a run
    whose stages live in one process."""

    def __init__(self) -> None:
        self._held: dict = {}

    def write(self, key: tuple, chunks, activation, tails: list, mesh_shape: tuple) -> None:
        if key in self._held:
            raise FileExistsError(f"boundary {key} exists")

        def host(t):
            shards = per_chip_shards(t)
            if len(shards) != mesh_shape[0] * mesh_shape[1]:
                raise ValueError(f"{len(shards)} chip shards for a {mesh_shape} mesh")
            return ttnn.from_host_shards(shards, ttnn.MeshShape(*mesh_shape))

        self._held[key] = (
            tuple(mesh_shape),
            BoundaryRecord(list(chunks), host(activation), [(n, host(t)) for n, t in tails]),
        )

    def read(self, key: tuple, mesh_device=None, expect_tails=None) -> BoundaryRecord:
        mesh_shape, record = self._held[key]
        names = [n for n, _ in record.tails]
        if expect_tails is not None and list(expect_tails) != names:
            raise ValueError(f"boundary {key}: holds tails {names}, the receiving stage takes {list(expect_tails)}")
        if mesh_device is None:
            return record
        if tuple(mesh_device.shape) != mesh_shape:
            raise ValueError(f"boundary {key}: from a {mesh_shape} mesh, loading onto {tuple(mesh_device.shape)}")

        def dev(t):
            return ttnn.to_device(t, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        return BoundaryRecord(list(record.chunks), dev(record.activation), [(n, dev(t)) for n, t in record.tails])


# ----------------------------------------------------------------------------------------------------------------
# Driver (I2)
# ----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StageSpec:
    """One stage of the reload plan: layers [first_layer, first_layer + num_layers)."""

    index: int
    first_layer: int
    num_layers: int

    @property
    def end(self) -> int:
        return self.first_layer + self.num_layers

    @property
    def is_first(self) -> bool:
        return self.first_layer == 0


def stage_plan(num_layers: int, num_stages: int, valid_starts=None) -> list:
    """The runner's split of ``num_layers`` into ``num_stages`` (PREFILL_PP_LAYER_COUNTS honoured, starts snapped
    onto ``valid_starts``, the adapter's layer_split_boundaries)."""
    split = compute_layer_split(num_layers, num_stages, valid_starts)
    return [StageSpec(i, first, n) for i, (first, n) in enumerate(split)]


class StageRuntime(Protocol):
    """The part of TtPrefillRuntime the driver uses."""

    inbound_tails: list
    outbound_tails: list
    outbound_tail_tensors: list

    def make_forward_input(self, chunk_tokens: list, starts: list):
        ...

    def prefill_forward(self, input_tensor, kv_caches, chunks: list, *, tails: list):
        ...


@dataclass
class BuiltStage:
    """A built stage: the only holder of its runtime and KV caches. The driver reaches them through it, so a
    teardown that clears it leaves nothing on the device referenced."""

    spec: StageSpec
    runtime: object
    kv_caches: object


class StageBuilder(Protocol):
    """Builds and tears down one stage's runtime and KV caches on the mesh."""

    mesh_device: object  # where reloaded boundaries go; None keeps them on the host (host tests)
    mesh_shape: tuple
    chunk_size: int

    def build(self, stage: StageSpec) -> BuiltStage:
        ...  # compiled and ready to run

    def release_forward_outputs(self, built: BuiltStage, activation, tails: list) -> None:
        ...  # after they are handed over

    def teardown(self, built: BuiltStage) -> None:
        ...  # releases and clears built


class ReloadPipeline:
    """Runs a pass of forwards through ``stages`` one stage at a time, every boundary through ``boundaries``
    (DiskBoundaries or HostBoundaries), keyed (pass, boundary layer, forward). ``forwards``: one list of PrefillChunk per forward, as the runtime packs them (forward_chunks
    each); ``tokens``: slot id -> that slot's token ids (natural order), read for the first stage's input.

    The boundaries are the pass's record: boundary ``s.end`` of each stage, the last one the final hidden state."""

    def __init__(
        self,
        builder: StageBuilder,
        stages: Sequence[StageSpec],
        boundaries,
        *,
        log: Callable[[str], None] = logger.info,
    ) -> None:
        if [s.first_layer for s in stages[1:]] != [s.end for s in stages[:-1]] or not stages or stages[0].first_layer:
            raise ValueError(f"stages {stages} are not a contiguous split starting at layer 0")
        self.builder = builder
        self.stages = list(stages)
        self.boundaries = boundaries
        self.log = log

    @property
    def final_boundary(self) -> int:
        return self.stages[-1].end

    def run_pass(self, pass_idx: int, forwards: Sequence[Sequence[PrefillChunk]], tokens: dict) -> None:
        for stage in self.stages:
            self.run_stage(pass_idx, stage, forwards, tokens)

    def run_stage(self, pass_idx: int, stage: StageSpec, forwards, tokens: dict) -> None:
        t0 = time.monotonic()
        self.log(f"[reload] pass {pass_idx} stage {stage.index} layers [{stage.first_layer}, {stage.end}): build")
        built = self.builder.build(stage)
        t1 = time.monotonic()
        try:
            for f, chunks in enumerate(forwards):
                self._run_forward(built, pass_idx, f, list(chunks), tokens)
        finally:
            t2 = time.monotonic()
            self.builder.teardown(built)
        t3 = time.monotonic()
        self.log(
            f"[reload] pass {pass_idx} stage {stage.index}: build {t1 - t0:.1f} s, run {t2 - t1:.1f} s, "
            f"teardown {t3 - t2:.1f} s"
        )

    def _run_forward(self, built: BuiltStage, pass_idx: int, f: int, chunks: list, tokens: dict) -> None:
        """One forward of a built stage; every device tensor it touches is local, so none outlives the call."""
        stage = built.spec
        if stage.is_first:
            x = built.runtime.make_forward_input(
                chunk_tokens(chunks, tokens, self.builder.chunk_size), [c.actual_start for c in chunks]
            )
            tails = []
        else:
            record = self.boundaries.read(
                (pass_idx, stage.first_layer, f), self.builder.mesh_device, expect_tails=built.runtime.inbound_tails
            )
            if record.chunks != chunks:
                raise ValueError(f"stage {stage.index} forward {f}: boundary chunks {record.chunks} != {chunks}")
            x, tails = record.activation, [t for _, t in record.tails]
            del record
        out = built.runtime.prefill_forward(x, built.kv_caches, chunks, tails=tails)
        if out is None:
            raise RuntimeError(f"stage {stage.index} returned no activation (built as a last rank?)")
        sent = list(built.runtime.outbound_tail_tensors)
        self.boundaries.write(
            (pass_idx, stage.end, f),
            chunks,
            out,
            list(zip(built.runtime.outbound_tails, sent, strict=True)),
            self.builder.mesh_shape,
        )
        self.log(f"[reload] pass {pass_idx} stage {stage.index} forward {f}: boundary {stage.end} written")
        self.builder.release_forward_outputs(built, out, sent)

    def final_hidden(self, pass_idx: int, forward: int) -> BoundaryRecord:
        """The last layer's hidden state of one forward, as host tensors."""
        return self.boundaries.read((pass_idx, self.final_boundary, forward))


def chunk_tokens(chunks: Sequence[PrefillChunk], tokens: dict, chunk_size: int) -> list:
    """Each chunk's natural-order tokens, zero-padded to ``chunk_size`` (an empty chunk is all zeros)."""
    return [
        ([] if c.is_empty else list(tokens[c.slot_id][c.actual_start : c.actual_end]))
        + [0] * (chunk_size - (c.actual_end - c.actual_start))
        for c in chunks
    ]


# ----------------------------------------------------------------------------------------------------------------
# Host tail: the final hidden state's rows and logits
# ----------------------------------------------------------------------------------------------------------------


def hidden_rows(
    activation: ttnn.Tensor,
    chunks: Sequence[PrefillChunk],
    chunk_size: int,
    mesh_shape: tuple,
    sp_axis: int,
    positions: Sequence[tuple],
) -> torch.Tensor:
    """Rows of a packed activation ``[1, 1, forward_chunks * chunk_size / sp, hidden / tp]`` per chip, for the
    requested ``(chunk_index, global position)`` pairs: ``[len(positions), hidden]`` float32.

    Chip (s, t) (SP position s, TP position t) holds, per chunk k in pack order, the rows of chunk k that
    rotated_chunk_positions(actual_start_k) gives SP chip s, and hidden columns [t * hidden / tp, (t+1) * hidden / tp).
    """
    shards = per_chip_shards(activation)
    sp, tp = mesh_shape[sp_axis], mesh_shape[1 - sp_axis]
    chunk_local = chunk_size // sp

    def chip(s: int, t: int) -> torch.Tensor:
        coord = [0, 0]
        coord[sp_axis], coord[1 - sp_axis] = s, t
        return ttnn.to_torch(shards[coord[0] * mesh_shape[1] + coord[1]]).float().reshape(-1, shards[0].shape[-1])

    rows = []
    for k, position in positions:
        start = chunks[k].actual_start
        if not start <= position < chunks[k].actual_end:
            raise ValueError(f"position {position} is not a real token of chunk {k} {chunks[k]}")
        placed = rotated_chunk_positions(start, sp, chunk_local)
        s, r = next((s, row.index(position)) for s, row in enumerate(placed) if position in row)
        rows.append(torch.cat([chip(s, t)[k * chunk_local + r] for t in range(tp)]))
    return torch.stack(rows)


# ----------------------------------------------------------------------------------------------------------------
# The stage builder the runner's way, and the DRAM view a stage leaves behind
# ----------------------------------------------------------------------------------------------------------------


def dram_view(mesh_device) -> dict:
    """The mesh's DRAM allocator state per bank (lock-step over the chips): total, allocated, free and the largest
    free block, in bytes."""
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    return {
        "num_banks": view.num_banks,
        "total_per_bank": view.total_bytes_per_bank,
        "allocated_per_bank": view.total_bytes_allocated_per_bank,
        "free_per_bank": view.total_bytes_free_per_bank,
        "largest_free_per_bank": view.largest_contiguous_bytes_free_per_bank,
    }


class AdapterStageBuilder:
    """Builds a stage as the runner builds a rank (adapter.build_runtime, allocate_kv_cache, compile, capture when
    traced) from ``params`` with the stage's layer range, always as a non-last rank so the last stage returns its
    hidden state. Tears it down as the runner does (release_trace, which also releases the captures) and clears the
    BuiltStage, the only holder of the runtime and caches. ``dram_log(what, view)`` gets the DRAM view before every
    build, after its runtime, after its KV caches (the difference is what the caches hold a bank), after the build
    and after every teardown: a teardown that does not return to the stage's pre-build view leaks (beyond the
    per-build residue test_stage_teardown_returns_dram bounds). A test builder overrides ``construct_runtime`` and
    ``allocate_kv_caches`` only, so it runs this build, release and teardown."""

    def __init__(self, adapter, mesh_device, hf_config, params, *, dram_log: Optional[Callable] = None) -> None:
        self.adapter = adapter
        self.mesh_device = mesh_device
        self.mesh_shape = tuple(mesh_device.shape)
        self.hf_config = hf_config
        self.params = params
        self.chunk_size = params.chunk_size
        self.dram_log = dram_log

    def stage_params(self, stage: StageSpec):
        return dataclasses.replace(
            self.params,
            num_layers=stage.num_layers,
            first_layer_idx=stage.first_layer,
            is_first_rank=stage.is_first,
            is_last_rank=False,
            kv_only_last_layer=False,
        )

    def construct_runtime(self, params):
        """The stage's runtime, not compiled."""
        return self.adapter.build_runtime(mesh_device=self.mesh_device, hf_config=self.hf_config, params=params)

    def allocate_kv_caches(self, params, runtime):
        """The stage's KV caches."""
        return self.adapter.allocate_kv_cache(mesh_device=self.mesh_device, hf_config=self.hf_config, params=params)

    def build(self, stage: StageSpec) -> BuiltStage:
        self._log_dram(f"stage {stage.index} before build")
        params = self.stage_params(stage)
        runtime = self.construct_runtime(params)
        self._log_dram(f"stage {stage.index} runtime")
        built = BuiltStage(stage, runtime, self.allocate_kv_caches(params, runtime))
        del runtime
        self._log_dram(f"stage {stage.index} kv caches")
        built.runtime.compile(built.kv_caches)
        if params.use_trace:
            built.runtime.capture_trace(built.kv_caches)
        self._log_dram(f"stage {stage.index} built")
        return built

    def release_forward_outputs(self, built: BuiltStage, activation, tails: list) -> None:
        # An eager forward's outputs are the caller's once sent; a traced one's are the runtime's persistent buffers.
        if self.params.use_trace:
            return
        for t in [activation, *tails]:
            ttnn.deallocate(t)

    def teardown(self, built: BuiltStage) -> None:
        built.runtime.release_trace()
        ttnn.synchronize_device(self.mesh_device)
        built.runtime = built.kv_caches = None
        gc.collect()
        self._log_dram(f"stage {built.spec.index} torn down")

    def _log_dram(self, what: str) -> None:
        if self.dram_log is not None:
            self.dram_log(what, dram_view(self.mesh_device))
