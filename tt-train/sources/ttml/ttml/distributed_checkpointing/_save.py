# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Save: read each owned shard off its device once, untilize it on the host and write it from its file's own thread.

No tensor is ever gathered, composed or pickled. The main thread issues the device reads (one command-queue batch per
tensor for the coordinates this host owns after replica deduplication); each file's writer thread untilizes the
shards queued for it on the host (ttnn releases the GIL there, so the files' shards convert in parallel) and writes
them. A byte budget bounds the host memory in flight.
"""

from __future__ import annotations

import os
import queue
import secrets
import shutil
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import ttnn

from ._coordinator import (
    Election,
    PlanPart,
    RankRecord,
    ResultPart,
    current_group,
    merge_plan_parts,
    merge_results,
    state_hash,
)
from ._errors import CheckpointError, CheckpointFatalError
from ._index import (
    PARTIAL_MARK,
    REPLACED_MARK,
    FileRecord,
    begin_staging,
    check_json,
    data_file_name,
    finalize_staging,
    staging_dir,
    write_header,
    write_index,
)
from ._planner import SavePlan, create_save_plan
from ._safetensors import create_file, pwrite_all
from ._state_dict import (
    NATIVE,
    LiveTensor,
    check_threads,
    collect_model,
    collect_optimizer,
    filter_trainable_scalars,
    frozen_param_names,
    is_structural_scalar,
    logical_bytes,
    mesh_holding,
    only_trainable,
    rank_record,
    reshard_fsdp_modules,
)
from ._topology import crc31
from ._train_state import capture_train_state


@dataclass
class SaveResult:
    path: str
    bytes_written: int
    files: list[str]
    keys: int
    stats: dict[str, float] = field(default_factory=dict)


class _ByteBudget:
    """Blocks the producer while more than ``limit`` bytes of host buffers are waiting to be written."""

    def __init__(self, limit: int) -> None:
        self.limit = int(limit)
        self.used = 0
        self.cv = threading.Condition()

    def acquire(self, nbytes: int) -> None:
        with self.cv:
            while self.used > 0 and self.used + nbytes > self.limit:
                self.cv.wait()
            self.used += nbytes

    def release(self, nbytes: int) -> None:
        with self.cv:
            self.used -= nbytes
            self.cv.notify_all()


def _writer(
    jobs: queue.SimpleQueue, fds: list[int], crcs: dict, failed: list, stop: threading.Event, budget: _ByteBudget
) -> None:
    """A writer thread: untilizes the shards queued for its files on the host, writes them in queue order and records
    each one's CRC32 per (key, file), until it gets None. Once a write or the readback has failed it only releases the
    budget of what is still queued.

    It owns its files' descriptors ``fds``: after its last write it syncs them, unless the save has failed, and closes
    every one of them, recording the first error. So no descriptor is closed while a write can still go through it,
    whatever interrupts the thread that queued the work."""
    try:
        while (job := jobs.get()) is not None:
            key, file_index, fd, offset, shard, sizes, itemsize, charged = job
            job = None
            try:
                if not stop.is_set():
                    row_major = shard.to(ttnn.ROW_MAJOR_LAYOUT)
                    shard = None
                    data = row_major.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))  # its one shard
                    view = logical_bytes(np.from_dlpack(data), sizes, itemsize)
                    pwrite_all(fd, view, offset)
                    crcs[(key, file_index)] = zlib.crc32(view)
            except BaseException as err:
                failed.append(err)
                stop.set()
            finally:
                # The shard's host buffers go before its budget does: kept until the next shard replaced them, they let
                # the host buffers in flight outgrow max_inflight_bytes.
                shard = row_major = data = view = None
                budget.release(charged)
        if not stop.is_set():
            for fd in fds:
                os.fdatasync(fd)
    except BaseException as err:
        failed.append(err)
        stop.set()
    finally:
        for fd in fds:
            try:
                os.close(fd)
            except OSError as err:
                if not stop.is_set():  # once the save has failed, its error is the one to report
                    failed.append(err)
                    stop.set()


def _end_writers(queues: list[queue.SimpleQueue], writers: list[threading.Thread], stop: threading.Event) -> None:
    """Send every writer its end marker and wait for them all. Interrupted while it waits (a ^C in a join), it tells the
    writers to drop what is still queued and waits once more, for their current writes only; each writer closes its
    own files after its last write, so even if that wait is interrupted too, no descriptor is closed under a write."""
    try:
        for jobs in queues:
            jobs.put(None)
        for writer in writers:
            writer.join()
    except BaseException:
        stop.set()
        for jobs in queues:
            jobs.put(None)  # for a queue the interrupt skipped; a writer stops at its first marker
        for writer in writers:
            writer.join()
        raise


def _write_plan(
    staging: str,
    plan: SavePlan,
    by_key: dict[str, LiveTensor],
    threads: int | None,
    max_inflight_bytes: int,
    stats: dict,
) -> dict[tuple[str, int], int]:
    """Create this process's files in ``staging`` and write every planned chunk into them; returns the CRC32 per
    (key, file). Each file's chunks go through one queue to one writer thread (``threads`` caps the threads, which then
    share the files round-robin), so nothing per chunk outlives its write. Each writer syncs its files to the filesystem
    and closes them after its last write, the first failed write stops the readback of the keys after it, and every
    descriptor opened is closed whatever fails."""
    fds: dict[int, int] = {}
    data_start: dict[int, int] = {}
    budget = _ByteBudget(max_inflight_bytes)
    crcs: dict[tuple[str, int], int] = {}
    failed: list[BaseException] = []
    stop = threading.Event()
    queues: list[queue.SimpleQueue] = []
    writers: list[threading.Thread] = []
    owned: set[int] = set()  # the files whose descriptors a writer has taken over
    t2 = time.perf_counter()
    readback_s = 0.0
    try:
        for fplan in plan.files:
            path = os.path.join(staging, fplan.path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            data_start[fplan.index] = create_file(path, fplan.header, fplan.data_bytes)
            fds[fplan.index] = os.open(path, os.O_RDWR)
        workers = len(plan.files) if threads is None else min(threads, len(plan.files))
        queues = [queue.SimpleQueue() for _ in range(workers)]
        queue_of = {fplan.index: queues[i % workers] for i, fplan in enumerate(plan.files)}
        files_of = [[fplan.index for j, fplan in enumerate(plan.files) if j % workers == i] for i in range(workers)]
        for i, jobs in enumerate(queues):
            writer = threading.Thread(
                target=_writer,
                args=(jobs, [fds[index] for index in files_of[i]], crcs, failed, stop, budget),
                name=f"dcp-writer-{i}",
                daemon=True,
            )
            owned.update(files_of[i])
            try:
                writer.start()
            except BaseException:
                owned.difference_update(files_of[i])
                raise
            writers.append(writer)
        try:
            order = sorted(plan.items, key=lambda k: (-plan.infos[k].local_nbytes * len(plan.items[k]), k))
            for key in order:
                if failed:
                    break
                items = plan.items[key]
                if not items:
                    continue
                info = plan.infos[key]
                live_tensor = by_key[key]
                charged = info.local_nbytes * len(items)
                budget.acquire(charged)
                value = live_tensor.tensor.get_value(NATIVE)
                t_read = time.perf_counter()
                # One read for the owned coordinates; each shard comes back as a single-device host tensor, which its
                # file's writer untilizes.
                shards = value.cpu_shards([ttnn.MeshCoordinate(list(it.chunk.mesh_coord)) for it in items])
                readback_s += time.perf_counter() - t_read
                per_item = charged // len(items)
                for it, shard in zip(items, shards):
                    offset = data_start[it.file] + it.data_offset
                    job = (key, it.file, fds[it.file], offset, shard, it.chunk.box.sizes, info.itemsize, per_item)
                    queue_of[it.file].put(job)
                del shards
        except BaseException:
            stop.set()  # the writers drop what is still queued
            raise
        finally:
            _end_writers(queues, writers, stop)
        if failed:
            raise failed[0]
    finally:
        # Descriptors no writer took over (opened before a failure that came before the writers started) are closed
        # here, quietly: that failure is the error to report.
        for index, fd in fds.items():
            if index not in owned:
                try:
                    os.close(fd)
                except OSError:
                    pass
    stats["readback_s"] = readback_s
    stats["write_s"] = time.perf_counter() - t2
    return crcs


def require_shared_staging(ckpt_dir: str, staging: str, rank: int) -> None:
    """What a rank other than 0 checks before it joins the staging directory rank 0 created: that it sees it. One that
    does not is on a filesystem rank 0 does not share (a path on each host's own disk), and must not make a copy of its
    own, into which it would write every shard before rank 0 found its files missing, and which nothing would remove.

    It first makes the parent: on NFS a lookup of the parent made before rank 0 created it (a ``find_latest`` that saw
    no checkpoint yet) can be cached as "does not exist" for up to a minute, and a mkdir, which the server answers,
    drops that entry. A parent this rank did make is on its own disk, and is removed again."""
    parent = os.path.dirname(ckpt_dir)
    try:
        os.mkdir(parent)
        made_parent = True
    except OSError:  # it exists, as it should; or its own parent is missing, which the check below reports
        made_parent = False
    if not os.path.isdir(staging):
        if made_parent:
            os.rmdir(parent)
        raise CheckpointError(
            f"{staging}, which rank 0 created, does not exist on rank {rank}: the checkpoint directory must be on a "
            f"filesystem every rank shares"
        )


def save(
    ckpt_dir: str | os.PathLike[str],
    *,
    model=None,
    optimizer=None,
    header: dict | None = None,
    scheduler=None,
    dataloader=None,
    rng: bool = True,
    threads: int | None = None,
    max_inflight_bytes: int = 4 << 30,
    overwrite: bool = False,
    trainable_only: bool = False,
    ranks: list[int] | None = None,
) -> SaveResult:
    """Write ``model`` and ``optimizer`` to the directory ``ckpt_dir``.

    With ``trainable_only``, the model's parameters that do not require a gradient are left out: a LoRA run saves its
    adapters (and their optimizer state) instead of rewriting the frozen base it loads from elsewhere. ``load`` restores
    such a checkpoint with ``trainable_only`` too.

    ``header`` is any JSON-encodable dict (the step, the config, ...), returned by ``load``. ``scheduler`` and
    ``dataloader`` are saved through their ``get_state_dict`` (JSON only; ``load`` hands their ``set_state_dict`` the
    state as JSON types, so a tuple comes back as a list) and, with ``rng`` (default), so is the state of every random
    generator training draws from: the ttml generator (an mt19937 in ``AutoContext``), ``ttml.init``'s PCG64, python's,
    numpy's, and torch's when torch is imported; ``load`` restores them with a scheduler or dataloader, or on request.
    ``threads`` caps the writer threads (default: one per device data file); ``max_inflight_bytes`` bounds the host
    buffers waiting to be written. An existing ``ckpt_dir`` is refused unless ``overwrite=True``. FSDP modules are
    resharded first (nothing to do for one already sharded).

    A replicated shard is written once, from one device of its replica group. Save does not check that the replicas
    hold the same values, as ``ttml.checkpointing.save_checkpoint`` does by default (``verify_replicas=True``):
    replicas that drifted apart, say through a gradient that was not all-reduced, load back as that one copy on every
    device. ``ttml.Sharding.from_tensor(t).gather(t, verify_replicas=True)`` checks a tensor when in doubt.

    Under ``tt-run`` with several ranks the call is collective over the ranks of the current context, or over the
    ranks listed in ``ranks`` (the package docstring has the rules): each rank writes the shards of the coordinates it
    holds into its own files in a shared directory, and the group's first rank merges the ranks' parts into one index.
    The ranks' scheduler states must be equal, and so must their optimizers' scalars (steps, learning rates; every
    rank passes an optimizer or none), since the checkpoint stores one copy; their generators are stored per rank, and
    their dataloader states once when equal and per rank otherwise (a data-parallel loader that keeps a seed or a shard
    of its own), keyed by the rank's position in the group. The user header stored is the first rank's. The result
    on each rank lists that rank's files and bytes; ``keys`` counts the whole checkpoint.
    """
    t0 = time.perf_counter()
    stats: dict[str, float] = {}
    group = current_group(ranks)
    # rank, the process's position in the group, keys its state in the checkpoint; world_rank names its files.
    rank, world_rank = group.rank, group.world_rank

    def check():
        # The arguments are checked inside the first phase: a rank called with a bad one (a None directory from a
        # find_latest that saw no checkpoint) then stops every rank instead of leaving them in the first collective.
        if model is None and optimizer is None:
            raise TypeError("save needs a model and/or an optimizer")
        if optimizer is not None and model is None:
            raise TypeError("optimizer state is keyed by the model's parameters; pass model= as well")
        if header is not None and not isinstance(header, dict):
            raise TypeError(f"header must be a dict, not {type(header).__name__}")
        check_threads(threads)
        if int(max_inflight_bytes) <= 0:
            raise ValueError(f"max_inflight_bytes must be positive, got {max_inflight_bytes}")
        resolved = os.fspath(ckpt_dir)
        if not isinstance(resolved, str):
            raise TypeError(f"ckpt_dir must be str or os.PathLike[str], got {type(resolved).__name__}")
        if not resolved or os.path.normpath(resolved) in ("", ".", ".."):
            raise ValueError(f"ckpt_dir must name a checkpoint directory, not {resolved!r}")
        target = os.path.abspath(resolved)
        if os.path.dirname(target) == target:
            raise ValueError(f"ckpt_dir cannot be a filesystem root: {target!r}")
        base = os.path.basename(target)
        if PARTIAL_MARK in base or REPLACED_MARK in base:
            raise ValueError(
                f"checkpoint directory name {base!r} cannot contain reserved markers {PARTIAL_MARK!r} or "
                f"{REPLACED_MARK!r}"
            )
        user_header = check_json("header", header or {})
        train_state = capture_train_state(scheduler=scheduler, dataloader=dataloader, rng=rng, rank=rank)
        # Read off the open mesh, no device work: checked across the ranks once the phase has passed.
        holding = mesh_holding() if group.subset else None
        return target, user_header, train_state, holding

    # In a phase of its own, before any device work: resharding the FSDP modules frees a gathered module's full
    # weights, so a check that fails on one rank alone (a header or dataloader state that is not JSON there) must stop
    # every rank before any rank reshards, or the ranks would go on with different modules gathered and, on a mesh
    # they share, different device allocations.
    ckpt_dir, user_header, train_state, holding = group.phase("checking the arguments", check)
    group.require_whole_meshes(holding)
    group.agree("trainable_only", int(bool(trainable_only)), shown=bool(trainable_only))

    def collect():
        reshard_fsdp_modules(model)
        live_model = collect_model(model)
        live: list[LiveTensor] = list(live_model)
        scalars: dict = {}
        if optimizer is not None:
            state_live, scalars = collect_optimizer(optimizer, live_model)
            live.extend(state_live)
        if trainable_only:
            excluded = frozen_param_names(live_model)
            live = only_trainable(live)
            scalars = filter_trainable_scalars(scalars, excluded)
        record = RankRecord.from_json(rank_record(rank, world_rank))
        hashes = [
            state_hash({k: v for k, v in train_state.items() if k == name}) for name in ("scheduler", "dataloader")
        ]
        part = PlanPart(record, [lt.info for lt in live], *hashes)
        progress = {k: v for k, v in scalars.items() if not is_structural_scalar(k)}
        payload = group.outgoing(part, "this rank's plan part")
        return live, scalars, progress, record, payload

    # Even the local work runs inside a phase: on a multi-rank world a rank that fails here stops every rank instead
    # of leaving the others waiting in the next collective. On a single process the phase just runs it.
    live, scalars, progress, record, part = group.phase("collecting the live tensors", collect)
    name = os.path.basename(ckpt_dir)
    by_key = {lt.key: lt for lt in live}
    stats["collect_s"] = time.perf_counter() - t0
    group.agree("the checkpoint directory", crc31(ckpt_dir), shown=ckpt_dir)
    group.agree("overwrite", int(bool(overwrite)), shown=bool(overwrite))
    # The index holds one copy of the optimizer's scalars, rank 0's; a rank whose optimizer differs (or that has none)
    # would load rank 0's steps and learning rates without a word. A param group's member list is per rank (a rank of
    # a multi-mesh world holds its own parameters) and is merged instead.
    group.agree("whether an optimizer is saved", int(optimizer is not None), shown=optimizer is not None)
    group.agree("the optimizer's scalars (steps, learning rates, ...)", state_hash(progress), shown=progress)
    nonce = group.allgather(secrets.randbits(31))[0]
    staging = staging_dir(ckpt_dir, nonce)
    created_staging = False  # whether the coordinator made the staging directory, and so may remove it

    def check_target() -> None:
        # The coordinator alone creates the staging directory, and only a new one: an existing one is another save's
        # (of the same step, with the same random nonce) or one a dead save left, and writing into it would mix two
        # saves' files. The other ranks join it in the next phase.
        nonlocal created_staging
        if not group.is_coordinator:
            return
        if os.path.exists(ckpt_dir) and not overwrite:
            raise CheckpointError(f"{ckpt_dir} already exists; pass overwrite=True to replace it")
        os.makedirs(os.path.dirname(ckpt_dir), exist_ok=True)
        try:
            os.mkdir(staging)
        except FileExistsError:
            raise CheckpointError(
                f"{staging} already exists: another save of this step drew the same nonce, or a save that died left "
                f"it behind. Nothing was written, and the directory is left as it is; a new save draws a new nonce."
            ) from None
        created_staging = True

    def join_staging() -> None:
        # The other ranks join the directory the coordinator made.
        if not group.is_coordinator:
            require_shared_staging(ckpt_dir, staging, rank)
        begin_staging(ckpt_dir, nonce)  # its data directory

    try:
        group.phase("checking the target directory", check_target)
        group.phase("creating the staging directory", join_staging)
        t1 = time.perf_counter()
        gathered = group.gather(part)

        def merge_parts() -> Any:
            if not group.is_coordinator:
                return None
            parts = [group.incoming(p, PlanPart) for p in gathered]
            if trainable_only and not any(info.role == "param" for part in parts for info in part.infos):
                raise CheckpointError("trainable_only: no parameter of the model requires a gradient")
            return group.outgoing(merge_plan_parts(parts), "the owner election")

        election = group.incoming(group.broadcast(group.phase("merging the plan parts", merge_parts)), Election)
        stats["election_s"] = time.perf_counter() - t1  # the plan parts gathered, merged and the election broadcast

        def write() -> tuple[SavePlan, Any]:
            t_plan = time.perf_counter()
            plan = create_save_plan(
                [lt.info for lt in live],
                file_for_coord=lambda c: data_file_name(world_rank, record.mesh_id, c),
                owner_of=election.owner_of(rank),
            )
            stats["plan_s"] = time.perf_counter() - t_plan
            crcs = _write_plan(staging, plan, by_key, threads, max_inflight_bytes, stats)
            files = [
                FileRecord(f.path, len(f.header) + f.data_bytes, world_rank, record.mesh_id, f.coord)
                for f in plan.files
            ]
            shared_state = dict(train_state)
            generators = shared_state.pop("rng", {})
            own_loader = {}
            if election.dataloader_per_rank and "dataloader" in shared_state:
                own_loader = {str(rank): shared_state.pop("dataloader")}
            # The header and the scheduler state stored are rank 0's (the ranks' schedulers agree, by hash), and so is
            # the dataloader state when the ranks' states agree; when they differ, each rank's own went into own_loader
            # above.
            first = group.is_coordinator
            result = ResultPart(
                record,
                files,
                plan.entries(crcs),
                generators,
                scalars,
                user_header if first else {},
                shared_state if first else {},
                own_loader,
            )
            return plan, group.outgoing(result, "this rank's result part")

        plan, result = group.phase("writing the shards", write)
        t3 = time.perf_counter()
        gathered = group.gather(result)

        def finalize() -> None:
            if not group.is_coordinator:
                return
            results = [group.incoming(p, ResultPart) for p in gathered]
            index, header_json = merge_results(results, election, name, trainable_only=trainable_only)
            write_header(staging, header_json)
            write_index(staging, index)
            finalize_staging(staging, ckpt_dir, overwrite=overwrite)

        group.phase("merging the index and finalizing", finalize)
        stats["finalize_s"] = time.perf_counter() - t3  # the result parts gathered and merged, the directory finalized
    except CheckpointFatalError:
        raise  # the staging directory is left in place; nothing else can be agreed on
    except BaseException:
        if group.is_coordinator and created_staging:  # never another save's directory
            shutil.rmtree(staging, ignore_errors=True)
        raise
    stats["total_s"] = time.perf_counter() - t0
    return SaveResult(ckpt_dir, plan.bytes_written, [f.path for f in plan.files], election.keys, stats)
