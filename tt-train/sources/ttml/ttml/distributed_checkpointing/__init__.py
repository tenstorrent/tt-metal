# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Distributed checkpointing for tt-train: every device writes its own shards, any mesh can load them.

A checkpoint is a directory of one safetensors file per device plus ``index.json``, which records where every chunk
of every tensor lives and how it maps to a layout independent of the parallelism it was saved with. Saving reads
each shard off its device once and writes it from that device's own thread; there is no host-side gather. Loading
intersects each destination shard with the saved chunks and reads only the bytes it needs, so a checkpoint saved on
one mesh shape and parallelism strategy loads onto another.

    import ttml.distributed_checkpointing as dcp
    dcp.save(ckpt_dir, model=model, optimizer=optimizer, scheduler=scheduler, dataloader=loader, header={"step": step})
    result = dcp.load(ckpt_dir, model=model, optimizer=optimizer, scheduler=scheduler, dataloader=loader)

The scheduler, the dataloader and the random generators (the ttml generator, ttml.init's, python, numpy, torch) are
saved beside the header. A load restores the scheduler and dataloader passed, and with them the generators (``rng``
defaults to restoring them whenever any rank passes a scheduler or dataloader); see ``load`` and ``_train_state``.

Under ``tt-run`` with several ranks (a mesh spread over hosts, or one mesh per host) ``save``, ``load``,
``assign_canonical`` and ``assign_canonical_stream`` are collective: every participating rank calls them at the same
point, with the same arguments and options (checked before anything is written or read); for ``save`` and ``load``,
each rank writes and reads only the shards of the coordinates it holds, and rank 0 merges the ranks' parts into one
``index.json`` (``_coordinator``). A failure on any rank makes every rank raise the same error class. When the world
also holds ranks that do not train (the rollout ranks of an asynchronous GRPO run), ``ranks=`` lists the ranks of the
current context that take part, sorted and without repeats (a group of some but not all of them needs a job launched by
mpirun, prterun or tt-run, and an MPI with ``MPI_Comm_create_from_group``): only they call it, every one of them with
the same list, which holds the calling rank, and the others never hear of it. A listed rank must share its mesh with
listed ranks only. The ranks exchange their metadata on a communicator of their own, so other MPI traffic between the
same ranks never mixes with it. Per-rank state (the generators, a dataloader whose state differs between ranks) is
keyed by the rank's position in that group, so a checkpoint resumes on any world ranks. A single process is the group
of one and takes the same path.

Every failure of ``save`` and ``load``, on one process as on many, is a ``CheckpointError`` or one of its subclasses
(``MissingKeyError``, ``IncompleteCheckpointError``, ...). An error from outside this package (an ``OSError`` for a
full disk, a ``TypeError`` for a bad argument) is raised as a ``CheckpointError`` that names the step that failed and
the error, which is its ``__cause__`` on the rank where it was raised. A ``CheckpointFatalError`` means the ranks can no
longer agree: end the job (see its docstring).

Topology labels are trusted. The one fact a label cannot carry, the segment order inside a fused projection, is
declared by the layer that fuses it, each segment by name (``ColumnParallelLinear(fused_segments=(("q", 4096), ...))``);
the checkpoint records the names, and a load into a weight declaring other segments or another order is refused. A
padded vocab weight declares its logical row count; see ``_layouts``.

Exporters read parameters in canonical layout, the arrays a single-device, TP=1 model holds, from a live model
(``canonical_parameters``) or from a checkpoint on the host with no device (``iter_canonical``); importers write such
arrays into a live model of any parallelism (``assign_canonical``). A LoRA run saves and loads only the parameters it
trains, and their optimizer state, with ``trainable_only``:

    dcp.save(ckpt_dir, model=model, optimizer=optimizer, trainable_only=True)
    for name, array in dcp.iter_canonical(ckpt_dir): ...
"""

from ._boxes import Box
from ._canonical import (
    AssignWording,
    CanonicalAssignPlan,
    RankAgreement,
    assign_canonical,
    assign_canonical_stream,
    canonical_parameters,
    inspect_model,
    iter_canonical,
    model_parameter_aliases,
)
from ._errors import (
    CheckpointError,
    CheckpointFatalError,
    CoverageError,
    DtypeMismatchError,
    IncompleteCheckpointError,
    LayoutError,
    LazyParameterError,
    MissingKeyError,
    RoleMismatchError,
    ShapeMismatchError,
    TopologyError,
    UnexpectedKeyError,
    VersionError,
)
from ._index import (
    Entry,
    Index,
    alias_map,
    check_json,
    find_latest,
    is_complete,
    parse_dir_name,
    read_index,
    step_dir_name,
)
from ._index import read_user_header as read_header
from ._layouts import Identity, Pad, Segments, Transform, fused_segments
from ._load import LoadResult, load
from ._planner import TensorInfo
from ._save import SaveResult, save
from ._topology import Label, Placement
from ._train_state import read_train_state

__all__ = [
    "AssignWording",
    "Box",
    "CanonicalAssignPlan",
    "CheckpointError",
    "CheckpointFatalError",
    "CoverageError",
    "DtypeMismatchError",
    "Entry",
    "Identity",
    "IncompleteCheckpointError",
    "Index",
    "Label",
    "LayoutError",
    "LazyParameterError",
    "LoadResult",
    "MissingKeyError",
    "Pad",
    "Placement",
    "RankAgreement",
    "RoleMismatchError",
    "SaveResult",
    "Segments",
    "ShapeMismatchError",
    "TensorInfo",
    "TopologyError",
    "Transform",
    "UnexpectedKeyError",
    "VersionError",
    "alias_map",
    "assign_canonical",
    "assign_canonical_stream",
    "canonical_parameters",
    "check_json",
    "find_latest",
    "fused_segments",
    "inspect_model",
    "is_complete",
    "iter_canonical",
    "load",
    "model_parameter_aliases",
    "parse_dir_name",
    "read_header",
    "read_index",
    "read_train_state",
    "save",
    "step_dir_name",
]
