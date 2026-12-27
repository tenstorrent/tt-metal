# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import ttnn


def repeat_prompt(runtime, state, rank, requests, run_stream, *, label, runs):
    """The caller warmed this prompt. Check buffer addresses and retained memory outside each timed pass."""
    mesh = runtime.mesh_device

    def snapshot():
        ttnn.synchronize_device(mesh)
        slabs = tuple(stage.base_addr for stage in runtime.kv_migration_stages(state))
        assert len(slabs) == 4
        tensors = (runtime._trace_input, runtime.trace_metadata_msg, runtime.trace_output)
        addresses = slabs + tuple(t.buffer_address() for t in tensors if t is not None)
        allocated = tuple(
            ttnn.get_memory_view(mesh, kind).total_bytes_allocated_per_bank
            for kind in (ttnn.BufferType.DRAM, ttnn.BufferType.L1, ttnn.BufferType.L1_SMALL)
        )
        return addresses, allocated

    before = snapshot()
    changed = []
    for i in range(runs):
        run_stream(requests, label=f"{label}-repeat-{i}")
        if snapshot() != before:
            changed.append(i)
    # Finish the same transfers on both ranks before either rank can fail.
    counts = ttnn.distributed_context_allgather_int(len(changed))
    assert not any(counts), (label, counts, rank, changed)
    addresses, allocated = before
    print(
        f"Flash stable rank={rank} case={label} runs={runs} addresses={len(addresses)} "
        f"dram={allocated[0]} l1={allocated[1]} l1_small={allocated[2]}"
    )
