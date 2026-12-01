# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Probe: does writing a DRAM page through another NoC port of its bank land at the same address?"""

from pathlib import Path

import pytest
import importlib as _importlib_t

torch = _importlib_t.import_module("torch")  # experiment bench, not ttnn package code
import ttnn

HERE = Path(__file__).parent
N = 8 * 3 * 4


@pytest.mark.parametrize("risc", ["writer_noc1", "reader_noc0"])
@pytest.mark.parametrize("reroute", [0, 1])
def test_port(device, risc, reroute):
    t = ttnn.from_torch(
        torch.zeros(N, 16, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    cb = ttnn.CBDescriptor(
        total_size=N * 64,
        core_ranges=core,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
    )
    cfg = ttnn.WriterConfigDescriptor() if risc == "writer_noc1" else ttnn.ReaderConfigDescriptor()
    k = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "probe/port_write.cpp"),
        core_ranges=core,
        compile_time_args=[0, N, reroute] + list(ttnn.TensorAccessorArgs(t).get_compile_time_args()),
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=[t.buffer_address()],
        config=cfg,
    )
    out = ttnn.generic_op([t, t], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))
    ttnn.synchronize_device(device)
    r = ttnn.to_torch(t).reshape(N, 16).tolist()
    print("PROBE_RAW", r[:2], ttnn.to_torch(out).reshape(N, 16)[:1].tolist())
    bad = 0
    for i in range(N):
        row = r[i]
        ok = (row[0] & 0xFFFFFFFF) == 0xC0FFEE00 and row[1] == i
        bad += not ok
        if i < 24 or (not ok and bad < 30):
            print(
                f"PROBE {risc} rr={reroute} page {i} bank {i%8} port {(i//8)%3}: ok={ok} acc=({row[2]},{row[3]}) "
                f"new=({row[4]},{row[5]}) noc={row[6]} addr={row[7] & 0xffffffff:#x} raw0={row[0] & 0xffffffff:#x} raw1={row[1]}"
            )
    badports = sorted(
        {(i % 8, (i // 8) % 3) for i in range(N) if not ((r[i][0] & 0xFFFFFFFF) == 0xC0FFEE00 and r[i][1] == i)}
    )
    print(f"PROBE_SUMMARY {risc} reroute={reroute} bad={bad}/{N} bad(bank,port)={badports}")
    assert bad == 0


@pytest.mark.parametrize("risc", ["writer_noc1", "reader_noc0"])
def test_read_port(device, risc):
    src_h = torch.arange(N * 16, dtype=torch.int32).reshape(N, 16) + 7
    src = ttnn.from_torch(
        src_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    dst = ttnn.from_torch(
        torch.zeros(N, 16, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    cb = ttnn.CBDescriptor(
        total_size=N * 64,
        core_ranges=core,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
    )
    cfg = ttnn.WriterConfigDescriptor() if risc == "writer_noc1" else ttnn.ReaderConfigDescriptor()
    k = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "probe/port_read.cpp"),
        core_ranges=core,
        compile_time_args=[0, N, 1]
        + list(ttnn.TensorAccessorArgs(src).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args()),
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=[src.buffer_address(), dst.buffer_address()],
        config=cfg,
    )
    ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))
    ttnn.synchronize_device(device)
    r = ttnn.to_torch(dst).reshape(N, 16).tolist()
    e = src_h.tolist()
    badports = sorted({(i % 8, (i // 8) % 3) for i in range(N) if r[i] != e[i]})
    print(
        f"PROBE_READ_SUMMARY {risc} bad(bank,port)={badports} sample_bad={[r[i][:2] for i in range(N) if r[i] != e[i]][:3]}"
    )
    assert not badports


@pytest.mark.parametrize("cm", [1, 2])
@pytest.mark.parametrize("is_read", [0, 1])
@pytest.mark.parametrize("risc", ["writer_noc1", "reader_noc0"])
def test_phys_port(device, risc, is_read, cm):
    src_h = torch.arange(N * 16, dtype=torch.int32).reshape(N, 16) + 7
    src = ttnn.from_torch(
        src_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    dst = ttnn.from_torch(
        torch.zeros(N, 16, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    cb = ttnn.CBDescriptor(
        total_size=N * 64,
        core_ranges=core,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
    )
    cfg = ttnn.WriterConfigDescriptor() if risc == "writer_noc1" else ttnn.ReaderConfigDescriptor()
    k = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "probe/port_phys.cpp"),
        core_ranges=core,
        compile_time_args=[0, N, cm, is_read]
        + list(ttnn.TensorAccessorArgs(src).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args()),
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=[src.buffer_address(), dst.buffer_address()],
        config=cfg,
    )
    ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))
    ttnn.synchronize_device(device)
    r = ttnn.to_torch(dst).reshape(N, 16).tolist()
    e = src_h.tolist()
    badports = sorted({(i % 8, (i // 8) % 3) for i in range(N) if r[i] != e[i]})
    print(f"PROBE_PHYS_SUMMARY {risc} read={is_read} cm={cm} nbad={len(badports)} bad(bank,port)={badports}")
    assert not badports
