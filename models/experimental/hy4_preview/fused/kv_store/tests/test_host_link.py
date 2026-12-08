# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``kv_host`` on the device: bytes between pinned host memory and a chip's DRAM, moved by the chip.

    test_host_bytes     one chip: random host bytes pulled into DRAM and read back, then pushed to another part of
                        the region and compared on the host
    test_host_rate      one chip: GB/s of a pull and of a push for several lane counts; the PCIe side alone
    test_host_galaxy    all 32 chips at once: bytes on every chip, then the rates

Needs free 1 GiB huge pages (``/sys/kernel/mm/hugepages/hugepages-1048576kB``): without an IOMMU that translates
the driver pins only physically contiguous memory.

Mock Galaxy (HY4_MOCK=1): the programs are compiled, nothing runs."""

import os
import time

import numpy as np
import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.kv_store import host_link as hl
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
GIB = 1 << 30
MIB = 1 << 20
one_chip = pytest.mark.parametrize("device_params, mesh_device", [({}, (1, 1))], indirect=True, ids=["1x1"])
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device", [(dict(pb.device_params()), (8, 4))], indirect=True, ids=["8x4"]
)


def chips(mesh_device):
    rows, cols = tuple(mesh_device.shape)
    return [(r, c) for r in range(rows) for c in range(cols)]


def timed(mesh_device, launch, repeats: int = 3):
    """Seconds of one launch to the device's end, the best of ``repeats`` (the first call compiles: not timed)."""
    launch()
    ttnn.synchronize_device(mesh_device)
    best = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        launch()
        ttnn.synchronize_device(mesh_device)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


class _NoRegion:
    """The mock has no driver to pin with: addresses of nothing, for compiling."""

    size = GIB

    def noc_addr(self, coord):
        return (0, 0)


def region_or_mock(mesh_device, nbytes: int = GIB):
    if MOCK:
        return _NoRegion()
    logger.info(f"HY4_HOSTLINK pinning {hl.host_pinned.pinning_parameters(mesh_device)}")
    return hl.host_pinned.HostPinnedRegion(mesh_device, nbytes, 30)


def check_bytes(mesh_device, region, nbytes: int, coords, lanes: int, tag: str):
    """Pull ``nbytes`` of random host bytes into each chip's DRAM and compare; push them to a second part of the
    region, one chip after another, and compare."""
    host = region.numpy()
    rng = np.random.default_rng(1234)
    host[:nbytes] = rng.integers(0, 256, nbytes, dtype=np.uint8)
    tensor = hl.dram_tensor(mesh_device, nbytes)
    link = hl.HostLink(mesh_device, region, tensor, lanes=lanes, coords=coords)
    assert link.host_bytes() == nbytes
    link.pull()
    ttnn.synchronize_device(mesh_device)
    expect = host[:nbytes].reshape(hl.BANKS, -1)
    bad = 0
    for index, coord in enumerate(coords):
        got = hl.bank_streams(tensor, index)
        differ = int((got != expect).sum())
        bad += differ
        if differ:
            first = np.argwhere(got != expect)[0]
            logger.error(
                f"HY4_HOSTLINK {tag} pull chip {coord}: {differ} bytes differ, first at bank {first[0]} byte {first[1]}"
            )
    logger.info(f"HY4_HOSTLINK {tag} pull bytes: {len(coords)} chips x {nbytes} B, {bad} differ")
    assert bad == 0
    # push: every chip writes what it holds to host bytes [nbytes, 2 nbytes); one chip at a time, checked and cleared
    pushed_bad = 0
    for coord in coords:
        host[nbytes : 2 * nbytes] = 0
        one = hl.HostLink(mesh_device, region, tensor, lanes=lanes, coords=[coord], host_base={coord: nbytes})
        one.push()
        ttnn.synchronize_device(mesh_device)
        time.sleep(0.05)  # the writes to the host are posted
        differ = int((host[nbytes : 2 * nbytes] != host[:nbytes]).sum())
        pushed_bad += differ
        if differ:
            logger.error(f"HY4_HOSTLINK {tag} push chip {coord}: {differ} bytes differ")
    logger.info(f"HY4_HOSTLINK {tag} push bytes: {len(coords)} chips x {nbytes} B, {pushed_bad} differ")
    assert pushed_bad == 0
    ttnn.deallocate(tensor)


@one_chip
def test_host_bytes(mesh_device):
    region = region_or_mock(mesh_device)
    if MOCK:
        tensor = hl.dram_tensor(mesh_device, 64 * MIB)
        link = hl.HostLink(mesh_device, region, tensor, lanes=8)
        link.compile(True), link.compile(False)
        return
    for lanes in (8, 16):
        check_bytes(mesh_device, region, 64 * MIB, chips(mesh_device), lanes, f"1x1 lanes {lanes}")
    region.release()


def rates(mesh_device, region, coords, tag: str, nbytes: int, lane_counts, modes):
    tensor = hl.dram_tensor(mesh_device, nbytes)
    out = []
    for lanes in lane_counts:
        for name, pull, mode, depth in modes:
            link = hl.HostLink(mesh_device, region, tensor, lanes=lanes, coords=coords, depth=depth, mode=mode)
            if not pull and len(coords) > 1:
                # every chip pushes to its own part of the region: a small part, many passes
                part = (
                    region.size
                    // len(coords)
                    // (hl.PACKET * hl.BANKS * link.per_bank)
                    * (hl.PACKET * hl.BANKS * link.per_bank)
                )
                lane_bytes = part // (hl.BANKS * link.per_bank)
                passes = max(1, link.lane_bytes // lane_bytes)
                link = hl.HostLink(
                    mesh_device,
                    region,
                    tensor,
                    lanes=lanes,
                    coords=coords,
                    depth=depth,
                    mode=mode,
                    lane_bytes=lane_bytes,
                    passes=passes,
                    host_base={c: i * part for i, c in enumerate(coords)},
                )
            seconds = timed(mesh_device, link.pull if pull else link.push)
            moved = link.moved()
            rate = moved / seconds / 1e9
            logger.info(
                f"HY4_HOSTLINK {tag} {name} lanes {lanes} depth {depth}: {moved / MIB:.0f} MiB a chip in "
                f"{seconds * 1e3:.1f} ms = {rate:.2f} GB/s a chip, {rate * len(coords):.1f} GB/s over {len(coords)} chips"
            )
            out.append((name, lanes, depth, rate))
    ttnn.deallocate(tensor)
    return out


MODES = [
    ("pull", True, 0, 2),
    ("pull depth 4", True, 0, 4),
    ("pull, PCIe side alone", True, hl.MODE_NO_DRAM, 2),
    ("pull, DRAM side alone", True, hl.MODE_NO_HOST, 2),
    ("push", False, 0, 2),
    ("push, PCIe side alone", False, hl.MODE_NO_DRAM, 2),
]


@one_chip
def test_host_rate(mesh_device):
    region = region_or_mock(mesh_device)
    if MOCK:
        return
    rates(mesh_device, region, chips(mesh_device), "1x1", 512 * MIB, (1, 2, 4, 8, 16, 32), MODES)
    region.release()


@galaxy
def test_host_galaxy(mesh_device):
    region = region_or_mock(mesh_device)
    coords = chips(mesh_device)
    if MOCK:
        tensor = hl.dram_tensor(mesh_device, 64 * MIB)
        link = hl.HostLink(mesh_device, region, tensor, lanes=8, coords=coords)
        link.compile(True), link.compile(False)
        return
    check_bytes(mesh_device, region, 16 * MIB, coords, 8, "8x4")
    rates(mesh_device, region, coords, "8x4", 512 * MIB, (4, 8, 16), MODES)
    # each chip alone: the chips' links differ (28 of this Galaxy's 32 are one lane wide)
    tensor = hl.dram_tensor(mesh_device, 512 * MIB)
    for coord in coords:
        link = hl.HostLink(mesh_device, region, tensor, lanes=8, coords=[coord])
        seconds = timed(mesh_device, link.pull, repeats=2)
        logger.info(f"HY4_HOSTLINK 8x4 alone chip {coord} pull lanes 8: {link.moved() / seconds / 1e9:.2f} GB/s")
    ttnn.deallocate(tensor)
    region.release()
