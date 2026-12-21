# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""eltwise_chain joining a DEST window the kernel acquired: DestWindow::Join and DestWindow::JoinAndPack.

The kernel (ttnn/cpp/ttnn/kernel_lib/tests/eltwise/chain/dest_join.cpp) fills DEST slots 0..n-1 itself, or lets a
Join chain fill them, and a joined chain then computes on tile k in slot k. A chain that used block-relative slots
would read and pack slot 0 (or slots 0..block-1) for every block, so a wrong mapping shows up as repeated or permuted
tiles against the torch reference. The shapes cover single tiles, partial blocks, a full half-sync bf16 window
(8 tiles), a full-sync window (16 tiles) and a 32-bit DEST (4 tiles).

The compile-failure cases check the joined-chain static_asserts, in the style of test_chain_oob.py.
The Metal 2.0 matmul, bias-preload and combine-partials cases are in quasar/test_chain_dest_join_quasar.py.
"""

import re

import pytest
import torch
import ttnn

import tests.ttnn.unit_tests.kernel_lib.chain_test_lib as lib

KERNEL = "ttnn/cpp/ttnn/kernel_lib/tests/eltwise/chain/dest_join.cpp"

# (Ht, Wt, block, fp32_dest_acc_en, dst_full_sync_en): Ht * Wt must fit the DEST window of the config.
SHAPES = [
    pytest.param(1, 1, 1, False, False, id="1x1"),
    pytest.param(2, 4, 1, False, False, id="2x4-block1"),
    pytest.param(2, 4, 3, False, False, id="2x4-block3"),
    pytest.param(1, 4, 2, True, False, id="1x4-block2-fp32"),
    pytest.param(4, 4, 4, False, True, id="4x4-block4-fullsync"),
]

MODES = {
    0: ("copy-joinandpack-exp", lambda a, b: torch.exp(a)),
    1: ("copy-join-exp-rawpack", lambda a, b: torch.exp(a)),
    2: ("copy-joinandpack-destreuse-mul", lambda a, b: a * b),
    3: ("join-copy-rawadd-joinandpack-exp", lambda a, b: torch.exp(a + b)),
}


def run(device, mode, Ht, Wt, block, fp32_dest_acc_en, dst_full_sync_en, seed):
    n = Ht * Wt
    dt = ttnn.bfloat16
    core_grid = lib.single_core_grid()
    shape = [1, 1, 32, 32 * n]
    torch_a, tt_a = lib.make_input(shape, dt, device, seed=seed)
    torch_b, tt_b = lib.make_input(shape, dt, device, seed=seed + 1)
    tt_out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    program = ttnn.ProgramDescriptor(
        kernels=[
            lib.build_reader_kernel([tt_a, tt_b], n, core_grid),
            lib.build_writer_1out_kernel(tt_out, n, core_grid),
            lib.build_compute_kernel(
                KERNEL,
                [mode, Ht, Wt, block],
                core_grid,
                fp32_dest_acc_en=fp32_dest_acc_en,
                dst_full_sync_en=dst_full_sync_en,
            ),
        ],
        semaphores=[],
        cbs=[
            lib.cb_descriptor(0, dt, n, core_grid),
            lib.cb_descriptor(1, dt, n, core_grid),
            lib.cb_descriptor(16, dt, n, core_grid),
        ],
    )
    output = ttnn.generic_op([tt_a, tt_b, tt_out], program)
    return torch_a.to(torch.float32), torch_b.to(torch.float32), ttnn.to_torch(output).to(torch.float32)


@pytest.mark.parametrize("Ht, Wt, block, fp32_dest_acc_en, dst_full_sync_en", SHAPES)
@pytest.mark.parametrize("mode", list(MODES), ids=[name for name, _ in MODES.values()])
def test_dest_join(device, mode, Ht, Wt, block, fp32_dest_acc_en, dst_full_sync_en):
    name, reference = MODES[mode]
    a, b, out = run(
        device, mode, Ht, Wt, block, fp32_dest_acc_en, dst_full_sync_en, seed=4100 + 10 * mode + Ht * Wt + block
    )
    lib.assert_close(reference(a, b), out, f"{name} {Ht}x{Wt} block={block}")


COMPILE_FAILURES = [
    pytest.param(10, "DestWindow::Join cannot contain a PackTile", id="join-with-pack"),
    pytest.param(11, "DestWindow::JoinAndPack requires at least one PackTile", id="joinandpack-without-pack"),
    pytest.param(12, "DestWindow::Join/JoinAndPack requires lane width 1", id="lane-width-2"),
    pytest.param(13, "DestWindow::Join/JoinAndPack cannot be combined with DEST accumulation", id="dest-accumulation"),
    pytest.param(14, "DestWindow::Join/JoinAndPack does not support a PerOuter output", id="per-outer-output"),
    pytest.param(15, "DestWindow::Join/JoinAndPack cannot be combined with L1 accumulation", id="l1-accumulation"),
]


@pytest.mark.parametrize("mode, message", COMPILE_FAILURES)
def test_dest_join_rejected(device, expect_error, mode, message):
    with expect_error(Exception, re.escape(message)):
        run(device, mode, 1, 2, 1, False, False, seed=4200 + mode)
