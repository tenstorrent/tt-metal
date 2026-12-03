# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Running blocks in series.

A :class:`Chain` is an ordered list of :class:`Step`, run one after another over
a shared :class:`Registers` namespace. That is the whole model. It knows nothing
about the hardware. The data-transfer blocks are turned into steps by
:class:`~.golden.Golden` so a chain is free to be any shape:

    unpack, unpack, math, pack                  a binary op
    unpack, math, pack, unpack, math, pack      two passes
    unpack, math, pack, pack                    one result to two buffers

Steps declare what they read and write, so a chain can be traced stage by stage
and a mistyped register name fails where it is used rather than silently reading
something stale.
"""

from dataclasses import dataclass
from enum import Enum
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
)

import torch


class Reg(Enum):
    """The fixed slots a chain names.

    Members rather than strings, so a mistyped name is an ``AttributeError``
    where it is written instead of a ``KeyError`` on whichever path happens to
    run that step.
    """

    SRC_A = "srcA"
    SRC_B = "srcB"
    SRC_S = "srcS"
    DEST = "dest"
    SEED = "seed"
    OUT = "out"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class In:
    """An input slot: one operand's L1 buffer for one tile of a block.

    The one slot name a chain computes rather than spells, since an operation
    takes as many operands and tiles as its block needs. Tile 0 keeps the plain
    name, so an op that does not accumulate reads ``in0``/``in1`` and its trace
    stays uncluttered.
    """

    operand: int
    tile: int = 0

    def __str__(self) -> str:
        if self.tile == 0:
            return f"in{self.operand}"
        return f"in{self.operand}_t{self.tile}"


#: Anything that names a register slot.
Slot = Union[Reg, In]


class Registers:
    """The named slots a chain passes between steps.

    Holds whatever a step wants to put there: L1 byte buffers, src-register
    tensors, Dest, loop counters. No slot is special.
    """

    def __init__(self, slots: Optional[Mapping[Slot, Any]] = None):
        self._slots: Dict[Slot, Any] = dict(slots or {})

    def __getitem__(self, name: Slot) -> Any:
        if name not in self._slots:
            raise KeyError(
                f"register {str(name)!r} has not been written; "
                f"available: {self.names() or 'none'}"
            )
        return self._slots[name]

    def __setitem__(self, name: Slot, value: Any) -> None:
        self._slots[name] = value

    def __contains__(self, name: Slot) -> bool:
        return name in self._slots

    def get(self, name: Slot, default: Any = None) -> Any:
        return self._slots.get(name, default)

    def slots(self) -> List[Slot]:
        """Every written slot, in name order."""
        return sorted(self._slots, key=str)

    def names(self) -> List[str]:
        """:meth:`slots` as the names a trace or an error message shows."""
        return [str(slot) for slot in self.slots()]

    def __repr__(self) -> str:
        return f"Registers({', '.join(self.names())})"


@dataclass
class Step:
    """One unit of work over the registers.

    Args:
        name: shown in a trace.
        run: does the work, reading and writing `registers`.
        reads / writes: register names, for the trace and for a dry-run check.
    """

    name: str
    run: Callable[[Registers], None]
    reads: Sequence[Slot] = ()
    writes: Sequence[Slot] = ()


@dataclass
class StageRecord:
    """What one step did, when running with ``trace=True``."""

    index: int
    name: str
    writes: Sequence[Slot]
    summary: str
    #: Which block of a blocked run this step belongs to, where there is one.
    #: The index restarts at every block, so without this the records of two
    #: blocks read as one chain that ran its first step twice.
    block: Optional[int] = None

    def __str__(self) -> str:
        wrote = ",".join(str(w) for w in self.writes) or "-"
        where = "    " if self.block is None else f"b{self.block:<3}"
        return f"{where}{self.index:>2}. {self.name:24} -> {wrote:10} {self.summary}"


def summarise(value: Any) -> str:
    """One-line description of a register's contents, for traces."""
    if isinstance(value, torch.Tensor):
        values = value.float()
        finite = values[torch.isfinite(values)]
        rng = f"[{finite.min():.4g}, {finite.max():.4g}]" if finite.numel() else "[]"
        return f"{tuple(value.shape)} {value.dtype} {rng}"
    if isinstance(value, (list, bytes, bytearray)):
        return f"{len(value)} B"
    return repr(value)


class Chain:
    """An ordered list of steps run over shared registers.

    Build one by construction or with :meth:`then`.
    """

    def __init__(self, steps: Iterable[Step] = ()):
        self.steps: List[Step] = list(steps)

    # ---- building -----------------------------------------------------

    def then(self, *steps: Step) -> "Chain":
        """Append steps. Returns self, so calls read left to right."""
        self.steps.extend(steps)
        return self

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self) -> Iterator[Step]:
        return iter(self.steps)

    def __repr__(self) -> str:
        return f"Chain({' -> '.join(s.name for s in self.steps) or 'empty'})"

    # ---- running ------------------------------------------------------

    def run(
        self,
        registers: Optional[Registers] = None,
        *,
        result: Optional[Slot] = None,
        trace: Optional[List[StageRecord]] = None,
        block: Optional[int] = None,
    ) -> Any:
        """Run every step in order.

        Returns the whole :class:`Registers` namespace, or just one slot when
        `result` names it. Pass a list as `trace` to collect a per-step record.
        A caller running one chain per block passes `block` so the records say
        which one they came from.
        """
        regs = registers if registers is not None else Registers()
        for index, step in enumerate(self.steps):
            step.run(regs)
            if trace is not None:
                trace.append(
                    StageRecord(
                        index,
                        step.name,
                        tuple(step.writes),
                        " | ".join(summarise(regs.get(w)) for w in step.writes)
                        or summarise(None),
                        block,
                    )
                )
        return regs[result] if result is not None else regs

    def inputs(self) -> List[Slot]:
        """Slots read before anything in the chain writes them, in read order.

        What the chain has to be handed to run at all. One of the two halves
        every caller that validates a chain is asking about.
        """
        written, inputs = set(), []
        for step in self.steps:
            for name in step.reads:
                if name not in written and name not in inputs:
                    inputs.append(name)
            written.update(step.writes)
        return inputs

    def unread(self, available: Iterable[Slot]) -> List[Slot]:
        """Names in `available` that no step in the chain ever reads.

        The other half, and the quieter one. A missing input fails the moment
        the chain runs. A staged value nothing reads is simply dropped, and the
        result comes out of the rest looking plausible.
        """
        consumed = {name for step in self.steps for name in step.reads}
        return [name for name in available if name not in consumed]

    def dry_run(self, available: Iterable[Slot] = ()) -> List[str]:
        """Both halves at once: what is missing from `available`, what is spare.

        Catches a mistyped or out-of-order register name without running any
        arithmetic. Returns the problems found, empty if the chain is sound.
        Callers that want to raise their own wording use :meth:`inputs` and
        :meth:`unread` directly rather than parsing this.
        """
        available = list(available)
        known = set(available)
        return [
            f"{name} is read before anything writes it"
            for name in self.inputs()
            if name not in known
        ] + [
            f"{name} is staged but nothing reads it" for name in self.unread(available)
        ]
