# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import asyncio
import threading

import ttnn

SHAPE = ttnn.Shape((1, 1, 32, 32))  # one bfloat16 tile: 2048 B


def _allocate(device, memory_config):
    return ttnn.allocate_tensor_on_device(SHAPE, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config)


def _usage(device, owner, buffer_type):
    for entry in ttnn.experimental_get_memory_usage_by_owner(device):
        if entry.owner == owner and entry.buffer_type == buffer_type:
            return entry
    return None


def test_memory_usage_is_attributed_to_the_innermost_owner(device):
    l1_input = _allocate(device, ttnn.L1_MEMORY_CONFIG)
    # Compile outside any owner so the program cache's buffers are not attributed below.
    ttnn.neg(l1_input)
    unowned_before = _usage(device, "", ttnn.BufferType.L1)

    with ttnn.experimental_memory_owner("model_a"):
        a_l1 = _allocate(device, ttnn.L1_MEMORY_CONFIG)
        a_dram = _allocate(device, ttnn.DRAM_MEMORY_CONFIG)
        with ttnn.experimental_memory_owner("model_b"):
            b_l1 = [_allocate(device, ttnn.L1_MEMORY_CONFIG) for _ in range(3)]
        # Outputs of ops run inside the scope belong to the owner as well.
        a_out = ttnn.neg(l1_input)
        assert ttnn.experimental_current_memory_owner() == "model_a"
    assert ttnn.experimental_current_memory_owner() == ""
    unowned = _allocate(device, ttnn.L1_MEMORY_CONFIG)

    # A one-page interleaved buffer reserves one page in every bank.
    tile_bytes = 2048
    a = _usage(device, "model_a", ttnn.BufferType.L1)
    assert (a.num_buffers, a.total_bytes, a.bytes_per_bank) == (2, 2 * 2048, 2 * tile_bytes)
    a_dram_usage = _usage(device, "model_a", ttnn.BufferType.DRAM)
    assert (a_dram_usage.num_buffers, a_dram_usage.total_bytes) == (1, 2048)
    b = _usage(device, "model_b", ttnn.BufferType.L1)
    assert (b.num_buffers, b.total_bytes, b.bytes_per_bank) == (3, 3 * 2048, 3 * tile_bytes)
    assert _usage(device, "model_b", ttnn.BufferType.DRAM) is None
    unowned_after = _usage(device, "", ttnn.BufferType.L1)
    assert unowned_after.num_buffers == unowned_before.num_buffers + 1

    # Freed buffers stop counting.
    for tensor in b_l1:
        tensor.deallocate()
    assert _usage(device, "model_b", ttnn.BufferType.L1) is None
    a_out.deallocate()
    assert _usage(device, "model_a", ttnn.BufferType.L1).num_buffers == 1

    for tensor in (a_l1, a_dram, unowned, l1_input):
        tensor.deallocate()


def test_memory_usage_counts_what_the_allocator_reserves_per_bank(device):
    """The allocator rounds a buffer's per-bank size up to the DRAM alignment, so a small L1 buffer takes more."""
    l1_alignment = ttnn.get_l1_alignment(device)
    dram_alignment = ttnn.get_dram_alignment(device)
    # One row-major page of l1_alignment bytes: one page in one bank, reserved in every bank.
    shape = ttnn.Shape((1, 1, 1, l1_alignment))
    with ttnn.experimental_memory_owner("small_buffer"):
        tensor = ttnn.allocate_tensor_on_device(shape, ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.L1_MEMORY_CONFIG)

    entry = _usage(device, "small_buffer", ttnn.BufferType.L1)
    assert (entry.num_buffers, entry.total_bytes) == (1, l1_alignment)
    reserved_per_bank = -(-l1_alignment // dram_alignment) * dram_alignment
    assert entry.bytes_per_bank == reserved_per_bank

    tensor.deallocate()
    assert _usage(device, "small_buffer", ttnn.BufferType.L1) is None


def test_memory_owner_is_per_thread(device):
    ready = threading.Event()
    release = threading.Event()
    results = {}

    def allocate_without_owner():
        ready.wait()
        results["owner"] = ttnn.experimental_current_memory_owner()
        results["tensor"] = _allocate(device, ttnn.L1_MEMORY_CONFIG)
        release.set()

    worker = threading.Thread(target=allocate_without_owner)
    worker.start()
    with ttnn.experimental_memory_owner("model_a"):
        ready.set()
        release.wait()
    worker.join()

    assert results["owner"] == ""
    assert _usage(device, "model_a", ttnn.BufferType.L1) is None
    results["tensor"].deallocate()


def test_memory_owner_scopes_that_interleave_raise():
    """Two asyncio tasks on one thread that await inside their scopes interleave them: both exits raise."""
    seen_by_a = []

    async def task_a(a_entered, b_entered, a_done):
        try:
            with ttnn.experimental_memory_owner("model_a"):
                a_entered.set()
                await b_entered.wait()
                # model_b's scope opened after this one, so the thread's owner is now model_b.
                seen_by_a.append(ttnn.experimental_current_memory_owner())
        except RuntimeError as error:
            return str(error)
        finally:
            a_done.set()
        return None

    async def task_b(a_entered, b_entered, a_done):
        await a_entered.wait()
        try:
            with ttnn.experimental_memory_owner("model_b"):
                b_entered.set()
                await a_done.wait()
        except RuntimeError as error:
            return str(error)
        return None

    async def main():
        events = (asyncio.Event(), asyncio.Event(), asyncio.Event())
        return await asyncio.gather(task_a(*events), task_b(*events))

    a_error, b_error = asyncio.run(main())
    assert seen_by_a == ["model_b"]
    # model_a's exit finds model_b's scope still open: it closes both and says so.
    assert a_error and "(owner 'model_b') was still open" in a_error
    # model_b's exit then finds its scope already closed.
    assert b_error and "is not open on this thread" in b_error
    assert ttnn.experimental_current_memory_owner() == ""

    # Scopes that close in order still work afterwards.
    with ttnn.experimental_memory_owner("model_a"):
        with ttnn.experimental_memory_owner("model_b"):
            assert ttnn.experimental_current_memory_owner() == "model_b"
        assert ttnn.experimental_current_memory_owner() == "model_a"
    assert ttnn.experimental_current_memory_owner() == ""


def test_memory_owner_scope_from_another_thread_raises():
    """Popping a scope on another thread raises, even while that thread has a scope of its own open.

    Each scope opens on a new thread, so ids counted per thread would both be 1 and the pop would close the
    other thread's own scope instead of raising.
    """
    a_opened = threading.Event()
    b_done = threading.Event()
    results = {}

    def thread_a():
        results["a_scope"] = ttnn._ttnn.device.push_memory_owner("model_a")
        a_opened.set()
        b_done.wait()
        results["a_owner"] = ttnn.experimental_current_memory_owner()
        ttnn._ttnn.device.pop_memory_owner(results["a_scope"])

    def thread_b():
        try:
            a_opened.wait()
            b_scope = ttnn._ttnn.device.push_memory_owner("model_b")
            try:
                ttnn._ttnn.device.pop_memory_owner(results["a_scope"])
            except RuntimeError as error:
                results["error"] = str(error)
            results["b_owner"] = ttnn.experimental_current_memory_owner()
            ttnn._ttnn.device.pop_memory_owner(b_scope)
        finally:
            b_done.set()

    workers = [threading.Thread(target=thread_a), threading.Thread(target=thread_b)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert "error" in results and "is not open on this thread" in results["error"]
    # Neither thread's own scope was closed by the other's pop.
    assert results["b_owner"] == "model_b"
    assert results["a_owner"] == "model_a"
