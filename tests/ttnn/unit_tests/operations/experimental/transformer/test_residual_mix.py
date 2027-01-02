# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the three-stream residual op across cache hits, BF16 ties and replay."""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.measure.trace import TracedStep
from tt_py_test_utils_common.utility_functions import run_for_blackhole


@run_for_blackhole()
@pytest.mark.parametrize("device_params", [{"trace_region_size": 16 << 20}], indirect=True)
def test_residual_mix(device, device_params, expect_error):
    gen = torch.Generator().manual_seed(17)

    def sample(rows, n):
        x = torch.randn(1, n, rows, width, generator=gen).bfloat16()
        return x, ttnn.from_torch(
            x,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def check(y, expected):
        assert y.dtype == ttnn.bfloat16
        torch.testing.assert_close(ttnn.to_torch(y), expected, rtol=0, atol=0)

    mix = ttnn.experimental.residual_mix
    for rows, width in ((32, 96), (640, 1408), (2560, 1408)):
        # The second call changes both tensor addresses and scalars on a program-cache hit.
        for variant in range(2):
            f = torch.sigmoid(torch.randn(3, generator=gen)).bfloat16().tolist()
            r = (1.0 - 0.5 * torch.sigmoid(torch.randn(3, generator=gen))).tolist()
            w = (2.0 * torch.sigmoid(torch.randn(3, generator=gen))).tolist()
            host, h = sample(rows, 3)
            update, u = sample(rows, 1)
            streams = host.float().chunk(3, dim=1)
            want_read = sum(a * s for a, s in zip(f, streams)).bfloat16()
            want_write = torch.cat([a * s + b * update.float() for a, b, s in zip(r, w, streams)], dim=1).bfloat16()

            want_fused = sum(a * s.float() for a, s in zip(f, want_write.chunk(3, dim=1))).bfloat16()

            def step():
                read = mix(h, f, memory_config=ttnn.L1_MEMORY_CONFIG)[0]
                written, fused = mix(h, r, second_coefficients=w, update=u, read_coefficients=f)
                # The last writer feeds the next read from L1. A packed update also arrives in L1.
                local = mix(h, r, second_coefficients=w, update=read, memory_config=ttnn.L1_MEMORY_CONFIG)[0]
                return read, written, mix(local, f)[0], fused

            local = [a * s + b * want_read.float() for a, b, s in zip(r, w, streams)]
            want_next = sum(a * s.bfloat16().float() for a, s in zip(f, local)).bfloat16()

            if not variant and rows == 32:
                with expect_error(RuntimeError, "second_coefficients required"):
                    mix(h, f, update=u)
                with expect_error(RuntimeError, "read_coefficients requires"):
                    mix(h, r, second_coefficients=w, read_coefficients=f)
                with expect_error(RuntimeError, "expected unpadded"):
                    mix(u, f)

            result, updated, next_read, fused = step()
            assert fused.memory_config() == ttnn.L1_MEMORY_CONFIG
            check(fused, want_fused)
            # Same operands and placement, but no extra read on this program.
            written = mix(h, r, second_coefficients=w, update=u)[0]
            check(written, want_write)
            check(mix(written, f)[0], want_fused)
            ttnn.deallocate(written)
            ttnn.deallocate(fused)
            check(next_read, want_next)
            ttnn.deallocate(next_read)
            check(result, want_read)
            check(updated, want_write)
            ttnn.deallocate(result)
            ttnn.deallocate(updated)
            if rows != 2560:
                # Distinct coefficients on the same tensor, including a hit
                # on the cached two-output program with runtime coefficients.
                for factors in (f[::-1], r):
                    a, b = mix(h, f, second_coefficients=factors, memory_config=ttnn.L1_MEMORY_CONFIG)
                    assert a.buffer_address() != b.buffer_address()
                    assert a.memory_config() == b.memory_config() == ttnn.L1_MEMORY_CONFIG
                    check(a, want_read)
                    check(b, sum(v * s for v, s in zip(factors, streams)).bfloat16())
                    ttnn.deallocate(a)
                    ttnn.deallocate(b)
            if not variant:
                programs = device.num_program_cache_entries()
            else:
                assert device.num_program_cache_entries() == programs
                with TracedStep(device, step, compile_runs=0) as trace:
                    trace.capture()
                    for _ in range(10):
                        trace.replay(sync=False)
                    ttnn.synchronize_device(device)
                    check(trace.output[0], want_read)
                    check(trace.output[1], want_write)
                    check(trace.output[2], want_next)
                    check(trace.output[3], want_fused)
