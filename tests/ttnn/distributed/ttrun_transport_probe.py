# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A rank program for test_ttrun.py (TestRoceTransport): tt-metal ranks exchange data through ttnn's distributed context.

Every rank checks allgather_int, then each pair (0-1, 2-3, ...) sends 1 B .. 16 MiB both ways and checks every byte,
then all ranks meet at a barrier. Prints "[transport r=R] ok" on success; any mismatch raises.
"""

import hashlib

import ttnn


def payload(rank: int, size: int) -> bytes:
    block = hashlib.sha256(f"{rank}:{size}".encode()).digest()
    return (block * (size // len(block) + 1))[:size]


ttnn.init_distributed_context()
rank, size = int(ttnn.distributed_context_get_rank()), int(ttnn.distributed_context_get_size())
assert list(ttnn.distributed_context_allgather_int(rank)) == list(range(size)), "allgather_int"
peer = rank ^ 1
if peer < size:
    for n in (1, 4096, 1 << 20, 16 << 20):
        if rank % 2 == 0:  # the even rank sends first, so the two blocking calls pair up
            ttnn.distributed_context_send_bytes(payload(rank, n), peer, n % 997)
            got = ttnn.distributed_context_recv_bytes(n, peer, n % 997)
        else:
            got = ttnn.distributed_context_recv_bytes(n, peer, n % 997)
            ttnn.distributed_context_send_bytes(payload(rank, n), peer, n % 997)
        assert bytes(got) == payload(peer, n), f"{n} bytes from rank {peer} arrived corrupted"
ttnn.distributed_context_barrier()
print(f"[transport r={rank}] ok", flush=True)
