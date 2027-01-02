# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""In-process multi-rank thread harness for testing DCP collectives without MPI or devices."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from ttml.distributed_checkpointing._coordinator import Group

__all__ = ["FakeTransport", "FakeWorld", "run_ranks"]


class FakeTransport:
    """An in-process transport: ``size`` threads share a barrier for allgathers and queues for point-to-point."""

    def __init__(self, size: int, timeout: float | None = None) -> None:
        self.size = size
        self.timeout = timeout  # None waits forever; else a wait that outlasts it raises, as a hang would on MPI
        self.values: list[int | None] = [None] * size
        self.barrier = threading.Barrier(size)
        self.boxes: dict[tuple[int, int], list[bytes]] = {(s, d): [] for s in range(size) for d in range(size)}
        self.cv = threading.Condition()
        self.die: set[int] = set()

    def transport(self, rank: int):
        fake = self

        class T:
            def __init__(self):
                self.rank = rank
                self.size = fake.size
                self.world_rank = rank

            def allgather_int(self, value):
                if rank in fake.die:
                    raise RuntimeError("MPI_ERR_PROC_FAILED")
                fake.values[rank] = int(value)
                fake.barrier.wait(fake.timeout)
                out = list(fake.values)
                fake.barrier.wait(fake.timeout)
                return out

            def send_bytes(self, data, dest):
                with fake.cv:
                    fake.boxes[(rank, dest)].append(bytes(data))
                    fake.cv.notify_all()

            def recv_bytes(self, size, source):
                with fake.cv:
                    came = fake.cv.wait_for(lambda: fake.boxes[(source, rank)] or source in fake.die, fake.timeout)
                    if not came:
                        raise RuntimeError(f"recv from {source} timed out")
                    if not fake.boxes[(source, rank)]:  # the sender died: what ULFM reports to the receiver
                        raise RuntimeError("MPI_ERR_PROC_FAILED")
                    data = fake.boxes[(source, rank)].pop(0)
                assert len(data) == size
                return data

        return T()


class FakeWorld:
    """A context of ``size`` ranks as ``_coordinator.current_world()`` gives it to each rank (``view(rank)``): its
    communicators (``duplicate``, ``create_sub_context``) are ``FakeTransport``s made by their members only, as MPI's
    are, so one that needs a rank that never calls breaks after ``timeout`` instead of passing. ``log`` records every
    (context rank, communicator key) made."""

    def __init__(self, size: int, timeout: float) -> None:
        self.size, self.timeout = size, timeout
        self.lock, self.comms, self.log = threading.Lock(), {}, []

    def _join(self, key, members, ctx_rank):
        with self.lock:
            self.log.append((ctx_rank, key))
            fake, made = self.comms.setdefault(
                key, (FakeTransport(len(members), self.timeout), threading.Barrier(len(members)))
            )
        made.wait(self.timeout)  # making a communicator is a collective of its members
        t = fake.transport(members.index(ctx_rank))
        return SimpleNamespace(
            rank=lambda: t.rank,
            size=lambda: t.size,
            all_gather_int=t.allgather_int,
            send=t.send_bytes,
            recv=t.recv_bytes,
        )

    def view(self, ctx_rank: int):
        world = self
        return SimpleNamespace(
            supports_tagged_sub_context=lambda: True,
            duplicate=lambda: world._join(("dup",), tuple(range(world.size)), ctx_rank),
            create_sub_context=lambda members, tag=None: world._join(
                ("sub", tuple(members), tag), tuple(members), ctx_rank
            ),
        )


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
