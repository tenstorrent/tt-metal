# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A run that trains, saves on some ranks, is restored in another world and resumes, against the run that never
stopped: what ``test_dcp_training_ranks`` (the save), ``test_dcp_training_ranks_restore`` (the restore) and
``test_dcp_cross_world`` (the comparison) share.

The saving pair trains a TP block for ``BEFORE`` steps, saves, and trains ``AFTER`` more steps: the run that never
stopped. The restoring pair loads the checkpoint into a fresh block and trains the same ``AFTER`` steps. Each rank of a
pair writes a record under its position in the group: its pieces of every parameter and optimizer state tensor, with
what places them in the full tensor, at the checkpoint and after the ``AFTER`` steps; the losses; and the optimizer
scalars, learning rate, dataloader position and generators at both points. A record is two files: the pieces in an
``.npz``, everything else in a ``.json``. ``compare_runs`` rebuilds the full tensors from both positions' records, so the
ranks that restore need not hold the coordinates their positions saved.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch
from dcp_oracle import Loader, generator_states, perturb_generators
from dcp_shards import NATIVE, optimizer_state, shard_arrays
from tp_block import fresh_tp, train_step

import ttml
import ttml.distributed_checkpointing as dcp
from ttml.common.schedulers import CosineAnnealingScheduler
from ttml.common.utils import set_seed
from ttml.distributed_checkpointing._state_dict import local_coords

RESUME_DIR = "DCP_RESUME_DIR"  # the environment variable naming the checkpoint's and the records' directory
# Each device of the shared mesh holds a quarter of a 64-wide weight, less than a tile, so the TP block's collectives
# take the composite path, as in every module here that trains on a mesh two processes share: at 128 they take the
# fused path, whose line crosses the two processes, and the pair's training can hang there (#65032).
DIM = 64
BEFORE, AFTER = 2, 3  # the steps trained before the checkpoint, and after it
SAVED, RESTORED = "saved", "restored"  # the records of the run that never stopped, and of the restored one


def checkpoint_dir(root: str) -> str:
    return os.path.join(root, "ckpt", dcp.step_dir_name(BEFORE))


def seeded_pair_model(rank: int):
    """The model, optimizer and dataloader world rank ``rank`` of a saving pair trains, built from seeds alone, so
    another rank can build them again: the generators seeded from the rank (torch's too, which ``set_seed`` leaves
    alone, since checkpoints store it), the weights from seed 11 on both ranks of the shared mesh, as one model's.
    (model, params, opt, loader)"""
    set_seed(100 + rank)
    torch.manual_seed(100 + rank)
    ttml.init.manual_seed(11)
    model, params, opt = fresh_tp(DIM)
    loader = Loader()
    loader.position = 10 * rank
    return model, params, opt, loader


def fresh_model():
    """A model, optimizer and dataloader for a load to restore: weights from seed 12, a dataloader at its start, and
    generators moved on, so none already holds what the load must restore. (model, params, opt, loader)"""
    perturb_generators()
    ttml.init.manual_seed(12)
    model, params, opt = fresh_tp(DIM)
    return model, params, opt, Loader()


def _step(model, opt, sched, loader) -> float:
    """``train_step``, then the scheduler and the dataloader; returns the loss, read from this process's first
    device."""
    loss = train_step(model, opt, DIM)
    (value,) = shard_arrays(loss.get_value(NATIVE), local_coords()[:1]).values()
    sched.step()
    loader.advance()
    return float(value.reshape(-1)[0])


def _snapshot(params, opt, sched, loader) -> dict:
    """This process's pieces of every parameter and optimizer state tensor (keyed ``param:<name>`` and
    ``<state path>:<name>``), each as (global shape, the tensor dim each mesh axis shards or None, {mesh coordinate:
    array}); the optimizer scalars; the learning rate, the dataloader position and the generators (their ``repr``,
    which holds their bytes exactly)."""
    coords = local_coords()
    pieces = {}

    def piece(key, tensor):
        sharding = ttml.Sharding.from_tensor(tensor)
        dims = [sharding.shard_dim(axis) for axis in range(len(ttml.mesh().shape))]
        pieces[key] = (tuple(sharding.global_shape), dims, shard_arrays(tensor.get_value(NATIVE), coords))

    for name, tensor in params.items():
        piece("param:" + name, tensor)
    state, scalars = optimizer_state(opt)
    for key, tensor in state.items():
        piece(key, tensor)
    return {
        "pieces": pieces,
        "scalars": scalars,
        "lrs": sched.get_last_lrs(),
        "loader": loader.position,
        "generators": repr(generator_states()),
    }


def _resume(model, params, opt, sched, loader) -> dict:
    """The snapshot at the checkpoint, the losses of the ``AFTER`` steps after it, and the snapshot after them."""
    start = _snapshot(params, opt, sched, loader)
    losses = [_step(model, opt, sched, loader) for _ in range(AFTER)]
    return {"start": start, "losses": losses, "end": _snapshot(params, opt, sched, loader)}


def _write(root: str, run: str, position: int, record: dict) -> None:
    """``record`` as ``position<position>.npz`` (every piece, by a name of its own) and ``position<position>.json``
    (the rest, with each tensor's layout naming its pieces)."""
    directory = os.path.join(root, "records", run)
    os.makedirs(directory, exist_ok=True)
    arrays, meta = {}, dict(record)
    for when in ("start", "end"):
        snapshot = dict(record[when])
        layouts = {}
        for key, (shape, dims, pieces) in snapshot.pop("pieces").items():
            named = []
            for coord, array in pieces.items():
                name = f"a{len(arrays)}"
                arrays[name] = array
                named.append([list(coord), name])
            layouts[key] = {"shape": list(shape), "dims": dims, "pieces": named}
        meta[when] = {**snapshot, "layouts": layouts}
    np.savez(os.path.join(directory, f"position{position}.npz"), **arrays)
    with open(os.path.join(directory, f"position{position}.json"), "w") as f:
        json.dump(meta, f)


def save_and_train_on(rank: int, ranks: list[int], root: str) -> None:
    """World rank ``rank`` of the saving group ``ranks``: trains ``BEFORE`` steps with generators and a dataloader of
    its own (weights from one seed, as one model's), saves with ``ranks``, trains ``AFTER`` more steps, and writes its
    record of the run that never stopped."""
    model, params, opt, loader = seeded_pair_model(rank)
    sched = CosineAnnealingScheduler(opt, T_max=8)
    for _ in range(BEFORE):
        _step(model, opt, sched, loader)
    dcp.save(
        checkpoint_dir(root),
        model=model,
        optimizer=opt,
        scheduler=sched,
        dataloader=loader,
        header={"step": BEFORE},
        ranks=ranks,
    )
    _write(root, SAVED, ranks.index(rank), {"world_rank": rank, **_resume(model, params, opt, sched, loader)})


def restore_and_resume(rank: int, ranks: list[int], root: str) -> None:
    """World rank ``rank`` of the restoring group ``ranks``: loads the checkpoint into a fresh TP block, with fresh
    generators and dataloader, trains the ``AFTER`` steps, and writes its record."""
    model, params, opt, loader = fresh_model()
    sched = CosineAnnealingScheduler(opt, T_max=8)
    loaded = dcp.load(checkpoint_dir(root), model=model, optimizer=opt, scheduler=sched, dataloader=loader, ranks=ranks)
    record = {"world_rank": rank, "missing": loaded.missing, "unexpected": loaded.unexpected, "header": loaded.header}
    _write(root, RESTORED, ranks.index(rank), {**record, **_resume(model, params, opt, sched, loader)})


def _records(root: str, run: str) -> list[dict]:
    """Both positions' records of ``run``, as ``_write`` was given them (the tensors' pieces keyed by coordinate)."""
    records = []
    for position in (0, 1):
        base = os.path.join(root, "records", run, f"position{position}")
        with open(base + ".json") as f:
            record = json.load(f)
        with np.load(base + ".npz") as arrays:
            for when in ("start", "end"):
                layouts = record[when].pop("layouts")
                record[when]["pieces"] = {
                    key: (
                        tuple(layout["shape"]),
                        layout["dims"],
                        {tuple(coord): arrays[name] for coord, name in layout["pieces"]},
                    )
                    for key, layout in layouts.items()
                }
        records.append(record)
    return records


def _assemble(records: list[dict], when: str) -> dict[str, np.ndarray]:
    """Every full tensor, rebuilt from the pieces both positions hold at ``when``: replicas must agree, and the
    pieces must cover every element."""
    full, placed = {}, {}
    for record in records:
        for key, (shape, dims, pieces) in record[when]["pieces"].items():
            out = full.setdefault(key, np.full(shape, np.nan, np.float32))
            seen = placed.setdefault(key, set())
            for coord, piece in pieces.items():
                where = [slice(None)] * len(shape)
                for axis, index in enumerate(coord):
                    if dims[axis] is not None:
                        size = piece.shape[dims[axis]]
                        where[dims[axis]] = slice(index * size, (index + 1) * size)
                region = tuple((s.start, s.stop) for s in where)
                if region in seen:
                    assert np.array_equal(out[tuple(where)], piece), f"{key}: two replicas differ at {coord}"
                else:
                    seen.add(region)
                    out[tuple(where)] = piece
    for key, array in full.items():
        assert not np.isnan(array).any(), f"{key}: the pieces do not cover the tensor"
    return full


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def compare_runs(root: str) -> list[str]:
    """The problems of the restored run against the run that never stopped. At the checkpoint, every tensor, optimizer
    scalar, learning rate, dataloader position and generator must be the saved one, each position's those of the rank
    that saved it; after the steps, the losses and all of these must be the uninterrupted run's, bit for bit."""
    saved, restored = _records(root, SAVED), _records(root, RESTORED)
    problems = []
    for position, record in enumerate(restored):
        if record["missing"] or record["unexpected"] or record["header"] != {"step": BEFORE}:
            problems.append(
                f"position {position}: missing {record['missing'][:3]}, unexpected {record['unexpected'][:3]}, "
                f"header {record['header']}"
            )
    for when in ("start", "end"):
        expected, actual = _assemble(saved, when), _assemble(restored, when)
        if set(actual) != set(expected):
            problems.append(f"{when}: tensors differ: {sorted(set(actual) ^ set(expected))[:5]}")
        for key in sorted(set(actual) & set(expected)):
            if not np.array_equal(actual[key], expected[key]):
                problems.append(f"{when}: {key} differs (relative L2 {_rel(actual[key], expected[key]):.3e})")
        for position, (r, s) in enumerate(zip(restored, saved)):
            for what in ("scalars", "lrs", "loader", "generators"):
                if r[when][what] != s[when][what]:
                    problems.append(f"{when}: position {position}'s {what} differ from world rank {s['world_rank']}'s")
    for position, (r, s) in enumerate(zip(restored, saved)):
        print(f"position {position}, world rank {r['world_rank']}: losses {r['losses']}, uninterrupted {s['losses']}")
        if r["losses"] != s["losses"]:
            problems.append(f"position {position}'s losses {r['losses']} differ from the uninterrupted {s['losses']}")
    return problems
