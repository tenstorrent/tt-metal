# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Optional host timings for one local TP4 process. No text, token IDs or device synchronization."""

from struct import Struct
from time import monotonic_ns
from typing import NamedTuple

_HEADER = b"INKTIME1"
_EVENT = Struct("<QQQIIHBB")


class Event(NamedTuple):
    begin: int
    end: int
    tokens: int  # Cumulative prefill tokens.
    steps: int  # Cumulative decode submissions.
    position: int  # Maximum active position, or exclusive end for prefill.
    active: int
    bucket: int  # Zero for prefill.
    reload: int


class Timeline:
    def __init__(self, path):
        self.stream = path.open("xb", buffering=0)
        self.stream.write(_HEADER)
        self.base = None

    def append(self, start, tokens, steps, position, active, bucket, reload):
        record = _EVENT.pack(start, monotonic_ns(), tokens, steps, position, active, bucket, reload)
        if self.stream.write(record) != len(record):
            raise OSError("Incomplete timing record")

    def decode(self, start, tokens, steps, decoder, reload):
        if reload:
            self.base = int(decoder.initial_positions.max())
        position = self.base + decoder.advanced - int(decoder.device_chain)
        self.append(start, tokens, steps, position, len(decoder.active), decoder.bucket, reload)

    def close(self):
        self.stream.close()


def events(path):
    """Check monotonicity and cumulative counts, including windows of one-token requests."""
    with path.open("rb") as stream:
        if stream.read(len(_HEADER)) != _HEADER:
            raise ValueError("Unrecognized timing file")
        last = Event(0, 0, 0, 0, 0, 0, 0, 0)
        while raw := stream.read(8192 * _EVENT.size):
            if len(raw) % _EVENT.size:
                raise ValueError("Partial timing record")
            for row in _EVENT.iter_unpack(raw):
                current = Event(*row)
                if current.begin < last.end or current.end < current.begin or not current.active:
                    raise ValueError("Invalid or concurrent forward calls")
                if current.bucket:
                    if current.bucket not in (1, 2, 4, 8, 16) or current.active > current.bucket:
                        raise ValueError("Invalid decode bucket")
                    if current.tokens != last.tokens or current.steps != last.steps + 1:
                        raise ValueError("Decode count mismatch")
                elif current.tokens <= last.tokens or current.steps != last.steps:
                    raise ValueError("Prefill count mismatch")
                yield current
                last = current
