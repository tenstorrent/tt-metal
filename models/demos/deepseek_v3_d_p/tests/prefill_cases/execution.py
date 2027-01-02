# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run equivalent prefill schedules against independent user slots on the same mesh."""

from collections.abc import Callable, Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import partial

import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens, rotated_chunk_positions
from models.demos.common.prefill.prefill_chunk import PrefillChunk, pad_chunks
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from tt_py_test_utils_common.utils_for_testing import comp_pcc


@dataclass(frozen=True)
class StreamBar:
    """One stream's bars against the trace: PCC at least ``pcc`` and NRMSE at most ``nrmse`` (``None``: PCC only)."""

    pcc: float
    nrmse: float | None = None


@dataclass(frozen=True)
class LayerReplay:
    """One resident block. Supply natural-order host activations and the remaining (args, kwargs).
    Readers return named host tensors.

    A limit is a stream bar, a (similarity, minimum) pair, or None for an exact match.
    Read persistent cache rows at the end. Read overwritten state in the write callback.
    """

    forward: Callable
    rows: Callable
    sp_axis: int
    inputs: Callable
    read_output: Callable
    reference: dict[str, torch.Tensor]
    limits: dict[str, StreamBar | tuple[Callable, float] | None]
    read_cache: Callable | None = None
    read_write: Callable | None = None
    slot: int = 0
    serial_control: tuple[int, StreamBar] | None = None


@dataclass(frozen=True)
class TraceSequence:
    """Run the same logical batches at each (mode, slot offset), in order.

    Sample all outputs by default. An empty sample set advances histories without a host read.
    Windows map logical slots to the live state ranges to compare after the sequence.
    """

    batches: list[list[PrefillChunk]]
    passes: tuple[tuple[str, int], ...]
    samples: tuple[int, ...] | None = None
    windows: dict[int, tuple[int, int]] | None = None


@dataclass(frozen=True)
class TraceSchedule:
    """Compare independent slots, or match every packed prefix against the full MoE loop."""

    sequences: Iterable[TraceSequence] = ()
    completion_layers: tuple[int, ...] = ()
    dispatch_from: int | None = None
    trace_alignment: int = 1
    wire_words: tuple[torch.Tensor, ...] = ()
    resources: dict | None = None
    state_fields: int | None = None
    full_loop_batches: list[list[PrefillChunk]] | None = None


@contextmanager
def compiled_stage(adapter, mesh, hf_config, params, release):
    """Build the same stage for every replay. Traces must close before their backing storage."""
    args = dict(mesh_device=mesh, hf_config=hf_config, params=params)
    rt = adapter.build_runtime(**args)
    state = None
    with ExitStack() as stack:
        stack.callback(lambda: release(rt, state))
        stack.callback(rt.release_trace)
        state = adapter.allocate_kv_cache(**args)
        rt.compile(state)
        yield rt, state, stack


def record_replays(rt, *, full_only=False):
    """Record the actual controller and prefix width in serving order, including fallbacks."""
    width = rt.config.forward_chunks
    partials = set() if full_only else set(range(1, width))
    if partials:
        assert type(rt.model).packed_trace_skips_empty_positions
        assert rt.capture_new_programs == dict.fromkeys(range(1, width + 1), 0)
    calls = []

    def record(replay, key, *args, **kwargs):
        calls.append(key)
        return replay(*args, **kwargs)

    def watch(path, full, by_count):
        assert set(by_count) == partials, (path, by_count)
        for count, controller in {width: full, **by_count}.items():
            controller.replay = partial(record, controller.replay, (path, count))

    watch("gather", rt._controller, rt._controllers_by_real_count)
    if rt._dispatch_captures is not None:
        assert rt.dispatch_capture_new_programs == dict.fromkeys(partials | {width}, 0)
        watch("dispatch", *rt._dispatch_captures)
    return calls


def expected_replays(forwards, *, dispatch_from=None, alignment=1, full_only=False):
    """The deepest live lane selects the trace. Unaligned restarts use the eager path."""
    calls = []
    for chunks in forwards:
        starts = [c.actual_start for c in chunks if not c.is_empty]
        if any(start % alignment for start in starts):
            continue
        path = "dispatch" if dispatch_from is not None and max(starts) >= dispatch_from else "gather"
        calls.append((path, len(chunks) if full_only else len(starts)))
    return calls


def paired_forwards(rows, chunk, width, *, state_from=0):
    """Expand repeated lanes, rotated starts, padded tails and the offset to the control slots."""
    ends = {}
    for slots, start, tail, offset, probe in rows:
        batch = []
        for lane, slot in enumerate(slots):
            base = start[slot] if isinstance(start, dict) else start
            pos = base + slots[:lane].count(slot) * chunk
            ends[slot] = pos + (tail if lane == len(slots) - 1 else chunk)
            batch.append(PrefillChunk(slot, pos, ends[slot]))
        windows = {s: (state_from if ends[s] > state_from else 0, ends[s]) for s in (ends if width > 1 else slots)}
        passes = (("eager" if probe else "trace", offset), ("trace", 0))
        yield TraceSequence([pad_chunks(batch, width)], passes, None if probe else (), windows)


def offset_slots(batch, delta):
    return [c if c.is_empty else replace(c, slot_id=c.slot_id + delta) for c in batch]


def read_shards(tensor):
    """Stack each device's local storage in mesh order, preserving its dtype."""
    return torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)])


def rows_to_mesh(mesh, rows, sp_axis):
    """Upload [tokens, (streams,) hidden] as BF16, sharding tokens over SP and hidden over TP."""
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device

    streams = rows.reshape(len(rows), -1, rows.shape[-1]).transpose(0, 1).unsqueeze(0)
    # Convert on the host. Uploading FP32 adds two device programs after trace capture.
    tiles = streams.to(dtype=torch.bfloat16, memory_format=torch.contiguous_format)
    return chunk_to_device(mesh, tiles, (2, 3) if sp_axis == 0 else (3, 2))


def trace_tokens(rt, tokens_for, pad_row=None):
    """Prepare each batch once. Every control and replay uploads the same rows to a fresh address."""
    size = rt.config.chunk_size

    def inputs(i, chunks):
        rows = []
        for c in chunks:
            ids = [] if c.is_empty else tokens_for(i, c)
            assert len(ids) == (0 if c.is_empty else c.actual_end - c.actual_start)
            rows.append(pad_row(ids, size) if pad_row else ids + [0] * (size - len(ids)))
        return partial(rt.make_forward_input, rows, [c.actual_start for c in chunks])

    return inputs


def metadata_msg(mesh_device, words):
    """Upload a socket page as replicated uint32 words before trace capture or replay."""
    return ttnn.from_torch(
        torch.tensor(list(words), dtype=torch.int64).reshape(1, 1, 1, len(words)),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def packed_schedule(chunk, width, lengths, groups):
    """Turn the case's ordered user IDs into device forwards with explicit empty tails."""
    starts = [0] * len(lengths)
    forwards = []
    for group in groups:
        chunks = []
        for user in group:
            start = starts[user]
            end = min(start + chunk, lengths[user])
            assert end > start
            chunks.append(PrefillChunk(user, start, end))
            starts[user] = end
        forwards.append(pad_chunks(chunks, width))
    assert starts == lengths
    return lengths, forwards


def token_ids(config, num_users, length):
    """Distinct deterministic in-vocab ids per user, [length] each."""
    return [
        torch.randint(0, config.vocab_size, (length,), generator=torch.Generator().manual_seed(1000 + u))
        for u in range(num_users)
    ]


def chunk_tokens(chunks, streams, user_of, chunk_len, pad_ids=None):
    """Natural-order token IDs per lane, including an optional stream of adversarial padding."""
    pads = iter(pad_ids.tolist()) if pad_ids is not None else None
    tokens = []
    for c in chunks:
        real = [] if c.is_empty else streams[user_of(c.slot_id)][c.actual_start : c.actual_end].tolist()
        missing = chunk_len - len(real)
        tokens.append(real + ([0] * missing if pads is None else [next(pads) for _ in range(missing)]))
    return tokens


def forward_input(runtime, chunks, streams, chunk):
    """Group disjoint reference and replay slots by user for one or two pipeline ranks."""
    tokens = chunk_tokens(chunks, streams, lambda slot: slot % len(streams), chunk)
    return runtime.make_forward_input(tokens, [c.actual_start for c in chunks])


def upload_tokens(mesh_device, chunks, ids_by_slot, chunk, sp_axis, pad_ids):
    """Shard packed token rows on the model's SP axis."""
    sp = mesh_device.shape[sp_axis]
    tokens = chunk_tokens(chunks, ids_by_slot, lambda slot: slot, chunk, pad_ids)
    packed = pack_forward_tokens(tokens, [c.actual_start for c in chunks], sp)
    return ttnn.from_torch(
        torch.tensor(packed, dtype=torch.int64).reshape(sp, 1, len(chunks) * chunk // sp),
        device=mesh_device,
        dtype=ttnn.uint32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(
            mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mesh_shard_dims(0, sp_axis)
        ),
    )


def chunk_real_rows(hidden, k, n, chunk, sp, local):
    """Read lane k in chip order, skipping rotated padding. Each chip holds n lanes back to back."""
    positions = torch.tensor(rotated_chunk_positions(chunk.actual_start, sp, local))
    return hidden.reshape(sp, n, local, -1)[:, k][positions < chunk.actual_end]


def pcc(a, b):
    return float(comp_pcc(a, b)[1])


def interleaved_errors(run, users, chunks, threshold, distinct):
    """Compare isolated sessions with round robin in disjoint slots. Reject identical controls."""
    sequential = {(u, c): run(u, c) for u in range(users) for c in range(chunks)}
    cross = pcc(sequential[0, chunks - 1], sequential[1, chunks - 1])
    assert cross < distinct, f"users 0 and 1 produced the same output (PCC {cross:.6f})"
    failures = []
    for c in range(chunks):
        for u in range(users):
            score = pcc(sequential[u, c], run(users + u, c))
            label = f"user {u} chunk {c} output PCC {score:.6f}"
            logger.info("[interleaved] {}", label)
            if not (score >= threshold):
                failures.append(f"{label} < {threshold}")
    return failures


@contextmanager
def traced_norm_resources(rt, ccl, rows, monkeypatch):
    """Each packed width reuses the same two RMSNorm resources on this model's CCL."""
    get_resources = ccl.get_fused_rmsnorm_resources
    resources_by_rows = {}

    def track_resources(x, *args, **kwargs):
        pair = get_resources(x, *args, **kwargs)
        resources_by_rows.setdefault(x.shape[2], set()).add(id(pair))
        return pair

    with monkeypatch.context() as patch:
        patch.setattr(ccl, "get_fused_rmsnorm_resources", track_resources)
        yield

    live_counts = range(1, rt.config.forward_chunks + 1)
    assert rt.capture_new_programs == dict.fromkeys(live_counts, 0)
    assert set(resources_by_rows) == {live * rows for live in live_counts}
    pair_ids = resources_by_rows[rows]
    assert len(pair_ids) == 2
    assert all(ids == pair_ids for ids in resources_by_rows.values())


@contextmanager
def full_moe_loop(monkeypatch, capacity, active):
    """Isolate loop truncation from the BF16 reduction order of a grouped MoE head."""
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import MoEBlock

    call = MoEBlock.__call__

    def run_all_blocks(self, x, weights, **kwargs):
        # Keep the shorter launch's grouping so only the loop limit changes.
        kwargs["live_chunks"] = capacity
        kwargs["allow_grouping"] = capacity == 4 and active == 2
        return call(self, x, weights, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(MoEBlock, "__call__", run_all_blocks)
        yield
