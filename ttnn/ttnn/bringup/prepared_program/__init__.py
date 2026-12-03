# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""generic_op through a prepared program (ttnn.bringup.prepare_program / run_prepared, prepared_program.hpp).

generic_op(io_tensors, mesh_program_descriptor) re-applies every runtime arg of every core of every chip from the
descriptor on each program-cache hit. A call site that keeps its descriptor object across calls (rebuilding it only
when its structure or the addresses it embeds outside io_tensors change) can call this generic_op instead: the
descriptor is prepared the first time this object is seen, and each call patches only the runtime args holding an
io tensor's address and the CBs an io tensor backs. The contract is prepared_program.hpp's: every per-call tensor a
kernel addresses is in io_tensors, at the same positions; a descriptor object is not mutated after its first call."""

import ttnn

_CAP = 512  # (prepared descriptors kept: a call site that builds a new descriptor every call only cycles this)
_prepared = {}  # id(descriptor) -> (descriptor, prepared): the descriptor kept alive so its id is not reused


def generic_op(io_tensors, mesh_program_descriptor):
    """ttnn.generic_op(io_tensors, mesh_program_descriptor), dispatched as a prepared program."""
    entry = _prepared.get(id(mesh_program_descriptor))
    if entry is None or entry[0] is not mesh_program_descriptor:
        if len(_prepared) >= _CAP:
            _prepared.pop(next(iter(_prepared)))
        entry = (mesh_program_descriptor, ttnn.bringup.prepare_program(mesh_program_descriptor, io_tensors))
        _prepared[id(mesh_program_descriptor)] = entry
    return ttnn.bringup.run_prepared(entry[1], io_tensors)


def clear():
    _prepared.clear()


# (indirect option, pone perf-trace Blocker 1) ---------------------------------------------------------------------
TABLE_WORDS = 64  # the scalar table: uint32 [1, 64] (kernels/pp_scalars.hpp)


def indirect(word: int, shift: int = 0) -> int:
    """The run value of an indirect value slot (prepare_program(..., indirect=[slots], scalar_table=j)): read word
    ``word`` of the scalar table, shifted right by ``shift``; run_prepared's ``affine`` (mul, add) then applies."""
    word, shift = int(word), int(shift)
    if not 0 <= word < TABLE_WORDS:
        raise ValueError(f"indirect: word {word} is outside the {TABLE_WORDS}-word table")
    if not 0 <= shift < 32:
        raise ValueError(f"indirect: shift {shift} is outside [0, 32)")
    return word | (shift << 16)


def constant(value: int) -> tuple:
    """(spec, (mul, add)) of an indirect slot that should read a constant: word 0 times 0, plus ``value``."""
    value = int(value)
    if not 0 <= value <= 0xFFFFFFFF:
        raise ValueError(f"constant: {value} is not a uint32")
    return indirect(0), (0, value)
