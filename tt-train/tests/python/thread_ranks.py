# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""In-process multi-rank thread harness for testing DCP collectives without MPI or devices."""

from __future__ import annotations

import threading

from ttml.distributed_checkpointing._coordinator import Group

__all__ = ["FakeTransport", "run_ranks"]


class FakeTransport:
    """An in-process transport: ``size`` threads share a barrier for allgathers and queues for point-to-point."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.values: list[int | None] = [None] * size
        self.barrier = threading.Barrier(size)
        self.boxes: dict[tuple[int, int], list[bytes]] = {(s, d): [] for s in range(size) for d in range(size)}
        self.cv = threading.Condition()
        self.die: set[int] = set()

    def transport(self, rank: int):
        fake = self

        class T:
            def __init__(self):
                self.broken = None
                self.rank = rank
                self.size = fake.size
                self.world_rank = rank

            def allgather_int(self, value):
                if rank in fake.die:
                    raise RuntimeError("MPI_ERR_PROC_FAILED")
                fake.values[rank] = int(value)
                fake.barrier.wait()
                out = list(fake.values)
                fake.barrier.wait()
                return out

            def send_bytes(self, data, dest):
                with fake.cv:
                    fake.boxes[(rank, dest)].append(bytes(data))
                    fake.cv.notify_all()

            def recv_bytes(self, size, source):
                with fake.cv:
                    fake.cv.wait_for(lambda: fake.boxes[(source, rank)] or source in fake.die)
                    if not fake.boxes[(source, rank)]:  # the sender died: what ULFM reports to the receiver
                        raise RuntimeError("MPI_ERR_PROC_FAILED")
                    data = fake.boxes[(source, rank)].pop(0)
                assert len(data) == size
                return data

        return T()


def run_ranks(size: int, body):
    fake = FakeTransport(size)
    results, errors = {}, {}

    def run(rank: int) -> None:
        try:
            results[rank] = body(Group(fake.transport(rank)), fake)
        except BaseException as err:  # noqa: BLE001
            errors[rank] = err

    # Daemon threads: a rank that hangs fails its test without keeping the process from exiting.
    threads = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "a rank hung"
    return results, errors
