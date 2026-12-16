# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""P.51 prefill, FIFO glued batches and padded scenario proxies. See requests.md."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    prompt: int
    cached: int = 0

    def __post_init__(self) -> None:
        if type(self.prompt) is not int or self.prompt < 192:
            raise ValueError("need at least one 64-token prefill block before decode")
        if type(self.cached) is not int or not 0 <= self.cached <= self.stop or self.cached % 64:
            raise ValueError("expected a block-aligned cache frontier within prefill")
        if self.cached == 64:
            raise ValueError("short hits below the 128-token replay window are unsupported")

    @property
    def stop(self) -> int:
        return (self.prompt - 128) // 64 * 64

    @property
    def tail(self) -> int:
        return self.prompt - self.stop


@dataclass(frozen=True)
class Segment:
    slot: int
    start: int
    end: int
    cached: int
    allocated: int

    @property
    def write_start(self) -> int:
        """First writable position, clamped to end on pure replay."""
        return min(self.end, max(self.start, self.cached))


@dataclass(frozen=True)
class Chunk:
    rows: int
    segments: tuple[Segment, ...]

    @property
    def useful(self) -> int:
        return sum(s.end - s.write_start for s in self.segments)

    @property
    def replayed(self) -> int:
        return sum(s.write_start - s.start for s in self.segments)

    @property
    def padding(self) -> int:
        return self.rows - self.useful - self.replayed

    def scenario_inputs(self) -> dict[str, int | bool]:
        """Full physical batch at deepest start. Unequal segments use a four-lane timing proxy."""
        lanes = 4 if self.rows == 8192 else 1
        return dict(
            tokens=self.rows // lanes,
            lanes=lanes,
            prefix=max(s.start for s in self.segments),
            replay=self.useful == 0,
            slots=max(lanes, len(self.segments)),
        )


def schedule(requests: tuple[Request, ...], *, packed: bool = True) -> tuple[Chunk, ...]:
    """One slot per input in order, continuing a split before admitting the next slot."""
    if not requests or type(packed) is not bool:
        raise ValueError("expected nonempty requests and boolean packed")
    rows, limit = (8192, 8) if packed else (5120, 1)
    alignment = rows // 32 if packed else rows
    chunks = []
    segments = []
    left = rows
    for slot, request in enumerate(requests):
        start = max(0, request.cached - 128)
        while start < request.stop:
            # GluedChunk.split ends on a KV block. Both engine capacities
            # and every remainder here are already multiples of 64.
            end = min(request.stop, start + left)
            allocated = ((end - start + alignment - 1) // alignment) * alignment
            segments.append(Segment(slot, start, end, request.cached, allocated))
            left -= allocated
            start = end
            if not left or len(segments) == limit:
                chunks.append(Chunk(rows, tuple(segments)))
                segments = []
                left = rows
    if segments:
        chunks.append(Chunk(rows, tuple(segments)))
    return tuple(chunks)


def examples() -> dict[str, tuple[Chunk, ...]]:
    """Illustrative workloads, no assumed production frequencies."""
    return {
        "single_cold": schedule((Request(5002),), packed=False),
        "single_hit": schedule((Request(5002, 4096),), packed=False),
        "mixed": schedule((Request(5002, 4096), Request(2304), Request(136320, 131072), Request(2176, 2048))),
    }
