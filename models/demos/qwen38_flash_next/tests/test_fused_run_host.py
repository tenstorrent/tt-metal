# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only check of tt/fused/program.py run: each launch keeps its own buffer addresses although the kernel
descriptors are cached and shared between launches."""

from types import SimpleNamespace

from models.demos.qwen38_flash_next.tt.fused import program as fp


def test_a_later_launch_does_not_change_an_earlier_launchs_addresses(monkeypatch):
    grid = SimpleNamespace(x=13, y=10)
    cores = fp.core_ranges(fp.split_work(64, grid), grid)
    reader = fp.reader_kernel("reader.cpp", cores, [], [], common_runtime_args=[0, 0])  # cached, shared
    launched = []
    monkeypatch.setattr(fp.ttnn, "generic_op", lambda io, descriptor: launched.append(descriptor))
    fp.run(["in", "out"], [reader], [], common_args=[(reader, [0x1000, 7])])
    fp.run(["in", "out"], [reader], [], common_args=[(reader, [0x2000, 7])])
    assert [list(d.kernels[0].common_runtime_args) for d in launched] == [[0x1000, 7], [0x2000, 7]]


def test_the_cache_key_tells_devices_apart():
    """A cached descriptor depends on the device's grid and architecture (fp.device_key, in every fused program's
    cache key), so another grid or architecture never reuses it."""

    def tensor(arch, x, y):
        device = SimpleNamespace(arch=lambda: arch, compute_with_storage_grid_size=lambda: SimpleNamespace(x=x, y=y))
        return SimpleNamespace(device=lambda: device)

    keys = {
        fp.device_key(tensor(a, x, y))
        for a, x, y in [("BLACKHOLE", 13, 10), ("BLACKHOLE", 12, 10), ("WORMHOLE_B0", 13, 10)]
    }
    assert len(keys) == 3
    assert fp.device_key(tensor("BLACKHOLE", 13, 10)) == fp.device_key(tensor("BLACKHOLE", 13, 10))
