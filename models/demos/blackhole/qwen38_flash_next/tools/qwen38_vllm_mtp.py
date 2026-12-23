# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0


class _LaneRun:
    """One request's lane as the driver keeps it.  ``record`` None: the lane was admitted and no pass ran (``pending`` is the
    model's first token, the bootstrap block is queued); else the last pass of the lane."""

    __slots__ = ("position", "pending", "settled", "record", "tokens", "accepted", "argmaxes", "next_tokens")

    def __init__(self, position: int, pending: int | None = None, settled: int = 1) -> None:
        self.position = int(position)  # fresh: the prompt length; after a pass: the device position the pass started at
        self.pending = pending
        self.settled = int(
            settled
        )  # fresh: the tokens the plugin's last step commits (1 after a prefill, more after a chain move)
        self.record = None
        self.tokens: tuple[int, ...] = ()
        self.accepted = 0
        self.argmaxes: tuple[int, ...] = ()
        self.next_tokens: tuple[int, ...] = ()

    @property
    def fresh(self) -> bool:
        return self.record is None

    @property
    def device_rows(self) -> int:
        return self.accepted + 1

    @property
    def next_position(self) -> int:
        return self.position if self.fresh else self.position + self.device_rows
