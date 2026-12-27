# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Rotating Flag multicast timing fixture; profile with scripts/run_safe_pytest.sh --profile.

Each case runs WARMUP + INVOCATIONS identical generic ops. Input is staged before the measured loop,
the loop has no DRAM traffic or extra barriers, and results are checked after the last invocation.
Divide each op's kernel duration by turns * sends_per_turn for the per-send helper time.
"""

import pytest
import torch
import ttnn
from loguru import logger

from tests.ttnn.unit_tests.kernel_lib.mcast_test_utils import KERNEL_DIR, core_set, inspect_mcast_ct, make_cb

KERNEL = f"{KERNEL_DIR}/mcast_rotating_flag_perf.cpp"
WARMUP = 2
INVOCATIONS = 20
SENDS = 192

# (span, BF16 tiles, sends per turn, equal addresses, CallerManaged, signal only)
CASES = {
    "line4x1": (4, 1, 1, True, False, False),
    "line8x4": (8, 4, 1, True, False, False),
    "line12x12_six": (12, 12, 6, True, False, False),
    # Proxy for grids narrower than 12 columns (e.g. an 11x10 p150b); not the DiDT geometry.
    "line11x12_six_proxy": (11, 12, 6, True, False, False),
    "loopback8x1": (8, 1, 1, False, False, False),
    "lifetime_payload": (8, 1, 1, True, True, False),
    "lifetime_signal": (8, 1, 1, True, True, True),
}


def _expected(payload, span, turns, equal, control):
    if control:
        return payload
    source = 0 if equal else (turns - 1) % span
    return payload[source : source + 1].expand_as(payload)


@pytest.mark.parametrize("case", list(CASES))
def test_rotating_flag_perf(device, case):
    run_rotating_flag_case(device, case, verify=False, invocations=WARMUP + INVOCATIONS)


# Untimed: every receive checks that send's stamp, so a dropped payload cannot pass on forwarded data.
@pytest.mark.parametrize("case", [c for c, v in CASES.items() if v[3] and not v[4] and not v[5]])
def test_rotating_flag_payload_delivery(device, case):
    run_rotating_flag_case(device, case, verify=True, invocations=1)


def run_rotating_flag_case(device, case, verify, invocations):
    span, tiles, sends_per_turn, equal, caller_managed, control = CASES[case]
    grid = device.compute_with_storage_grid_size()
    if span > grid.x:
        pytest.skip("requires a wider worker grid")
    turns = SENDS // sends_per_turn
    cores = [(x, 0) for x in range(span)]
    line = core_set(cores)

    payload = torch.stack([torch.full((32, 32 * tiles), float(i + 1)) for i in range(span)]).to(torch.bfloat16)
    payload = payload.reshape(span, 1, 32, 32 * tiles)
    input_tensor = ttnn.from_torch(payload, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape([span, 1, 32, 32 * tiles]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )

    mcast = ttnn.Mcast(
        device,
        ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True, data_ready=ttnn.McastDataReady.Flag),
        line,
        span,
        ttnn.McastRotatingSenderConfig(line),
    )
    ct = [turns, sends_per_turn, tiles, int(equal), int(caller_managed), int(control), int(verify)]
    ct += list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    ct += list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    rt = ttnn.RuntimeArgs()
    for rank, (x, y) in enumerate(cores):
        rt[x][y] = [input_tensor.buffer_address(), output_tensor.buffer_address(), rank]
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=line,
        compile_time_args=ct,
        runtime_args=rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    descriptor = ttnn.ProgramDescriptor(cbs=[make_cb(i, line, pages=tiles) for i in (0, 1)])
    mcast.attach(descriptor, "mcast", [kernel], 0)
    metadata = inspect_mcast_ct(kernel)
    assert metadata["span"] == span and not metadata["flags"] & 2, metadata
    descriptor.kernels = [kernel]

    for _ in range(invocations):
        output = ttnn.generic_op([input_tensor, output_tensor], descriptor)
    ttnn.synchronize_device(device)
    result = ttnn.to_torch(output).reshape(span, 1, 32, 32 * tiles)
    assert torch.equal(result, _expected(payload, span, turns, equal, control))
    logger.info(f"{case}: span={span} tiles={tiles} sends={turns * sends_per_turn} PASS")
