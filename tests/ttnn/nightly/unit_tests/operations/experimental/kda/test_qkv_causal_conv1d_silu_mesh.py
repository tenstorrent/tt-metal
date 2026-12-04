# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QKV causal convolution rebinds SP predecessor histories from actual_start on real mesh coordinates.

Keep mesh tests separate from the ordinary tests' module-scoped device fixture.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import (
    encode_tail,
    make_actual_start,
    qkv_device_inputs,
    qkv_reference,
)
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate
from tests.ttnn.nightly.unit_tests.operations.experimental.kda.recurrent_chunk_scan_test_utils import to_device
from tests.ttnn.nightly.unit_tests.operations.experimental.kda.sequence_parallel_test_utils import (
    assert_immutable,
    device_shards,
    sp_rank,
)

pytestmark = run_for_blackhole()


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(
    ("widths", "page_channels", "channel_chunk_size"),
    [
        pytest.param((32, 32, 32), None, 96, id="token-paged"),
        # 3-tile blocks over 2-tile pages: the predecessor read starts and ends inside a page.
        pytest.param((128, 128, 128), 64, 96, id="channel-paged-64"),
        pytest.param((64, 64, 128), 32, 128, id="channel-paged-32"),
    ],
)
def test_sp_convolution_rebinds_histories(mesh_device, axis, widths, page_channels, channel_chunk_size):
    previous = []
    cache_entries = None
    for actual_start_value in (0, 32, 64, 96, 32):
        (host, history, taps), (input_tt, history_tt, taps_tt) = qkv_device_inputs(
            mesh_device,
            widths=widths,
            sequence=64,
            history_rows=3,
            seed=2011 + actual_start_value,
            page_channels=page_channels,
        )
        predecessor = history + 2
        predecessor_tt = to_device(
            encode_tail(predecessor, page_channels), mesh_device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        # Match the BF16 payload used by the native operation exactly.
        predecessor = predecessor.bfloat16()
        actual_start = make_actual_start(mesh_device, actual_start_value)
        owned = [input_tt, history_tt, *taps_tt, predecessor_tt, actual_start]
        before = [device_shards(t) for t in owned]
        outputs = ttnn.experimental.kda.qkv_causal_conv1d_silu(
            input_tt,
            history_tt,
            *taps_tt,
            *widths,
            program_config=ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=channel_chunk_size),
            actual_start=actual_start,
            sequence_parallel_axis=axis,
            predecessor_carry=predecessor_tt,
            page_channels=page_channels,
        )
        ttnn.synchronize_device(mesh_device)
        if cache_entries is None:
            cache_entries = mesh_device.num_program_cache_entries()
        else:
            assert mesh_device.num_program_cache_entries() == cache_entries
        for shard, got in enumerate(zip(*[device_shards(t) for t in outputs], strict=True)):
            rank = sp_rank(shard, mesh_device, axis)
            first_rank = actual_start_value // 64 % tuple(mesh_device.shape)[axis]
            if rank == first_rank and actual_start_value % 64:
                expected = tuple(
                    torch.cat(parts, dim=1)
                    for parts in zip(
                        qkv_reference(host[:, :32], history, taps, widths),
                        qkv_reference(host[:, 32:], predecessor, taps, widths),
                        strict=True,
                    )
                )
            else:
                expected = qkv_reference(host, history if rank == first_rank else predecessor, taps, widths)
            for golden, actual in zip(expected, got, strict=True):
                assert_accurate(
                    golden, actual, name=f"SP convolution rank={rank}", nrmse_threshold=0.009, pcc_threshold=0.999
                )
        assert_immutable(owned, before)
        current = [*owned, *outputs]
        if previous:
            for old, new in zip(previous, current, strict=True):
                assert all(
                    a.buffer_address() != b.buffer_address()
                    for a, b in zip(ttnn.get_device_tensors(old), ttnn.get_device_tensors(new), strict=True)
                ), "fresh cache bindings must use different addresses on every device"
            for tensor in previous:
                ttnn.deallocate(tensor)
        previous = current
    for tensor in previous:
        ttnn.deallocate(tensor)
