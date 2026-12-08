# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``kv_park`` on the device: frames of a frame-major latent pool and of a slot-major key store parked in pinned
host memory and pulled back, moved by the chips.

    test_park_bytes     one chip, raw twins filled from the host, two host regions: frames pushed (the host frames
                        compared with the host mirror, the others untouched), chosen host bytes pulled, the parked
                        frames pulled into OTHER device frames; after every pull both tensors are read back whole
    test_park_rate      one chip: ms and GB/s of a push and a pull of 1, 12 and 64 frames x 99 slots; lanes; each
                        side alone
    test_park_galaxy    all 32 chips at once, each with its own region: bytes on every chip (small kinds), then the
                        rates with the real kinds
    test_fork_with_regions
                        all 32 chips, one region a chip pinned: os.fork() (the child leaves at once) and a
                        subprocess, then 12 frames pushed and pulled into other frames: the fork returns, the free
                        1 GiB huge pages do not change across it (the regions are MADV_DONTFORK: a child gets no copy
                        of them), the bytes are equal on every chip (board check B1; rule L5 of the KV tiers)
    test_park_disk_galaxy
                        all 32 chips: 12 frames pushed, spilled to disk (kv_store/disk.py DiskFrames in
                        HY4_KV_DISK_DIR, default /mnt/data/zni/hy4/kv_disk), the host frames zeroed, loaded into other
                        host frames, pulled into other pool frames: both tensors byte-equal to the mirror on every
                        chip (small kinds); then 12 frames of the real kinds (5.7 GB) spilled and loaded, timed, the
                        host bytes equal (board check B2)

Needs free 1 GiB huge pages: two for the first test, one a chip for the others.

Mock Galaxy (HY4_MOCK=1): the programs are compiled, nothing runs."""

import dataclasses
import os
import time

import numpy as np
import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.kv_store import device as dv
from models.experimental.hy4_preview.fused.kv_store import frames as fr
from models.experimental.hy4_preview.fused.kv_store import park as kp
from models.experimental.hy4_preview.fused.kv_store.tests.test_kv_copy import Mirror, compare
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
one_chip = pytest.mark.parametrize("device_params, mesh_device", [({}, (1, 1))], indirect=True, ids=["1x1"])
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device", [(dict(pb.device_params()), (8, 4))], indirect=True, ids=["8x4"]
)


def chips(mesh_device):
    rows, cols = tuple(mesh_device.shape)
    return [(r, c) for r in range(rows) for c in range(cols)]


def host_frames(mesh_device, kinds, regions, coords=None):
    if MOCK:
        return kp._NoHost(kp.frame_bytes(kinds), regions)
    return kp.HostFrames(mesh_device, kp.frame_bytes(kinds), regions, coords=coords)


def valid(kind, shard: np.ndarray) -> np.ndarray:
    """The tensor's bytes of a shard as it lies in DRAM (latent rows: 656 of each 704 B page)."""
    if kind.row_stride:
        return shard.reshape(fr.SHARD_ROWS, kind.row_stride)[:, : kind.width]
    return shard.reshape(4, kind.shard_bytes // 4)


def mirror_shard(m: Mirror, number: int, layer: int, bank: int) -> np.ndarray:
    rows = m.frame(number, layer).numpy()
    per = rows.shape[0] // fr.BANKS
    return rows[bank * per : (bank + 1) * per]


class Scenario:
    """A latent pool and a key store of ``frames`` pool frames as raw twins, with the host tier beside them."""

    def __init__(self, mesh_device, kinds, frames, cap, regions, coords=None, seed=50):
        self.mesh_device, self.kinds, self.frames = mesh_device, kinds, frames
        latent, index = kinds
        self.key_store = fr.Store(index, frames // cap, cap)
        self.geometry = [fr.Geometry.pool(latent), self.key_store.geometry]
        self.mirrors = [
            Mirror(mesh_device, self.geometry[0], frames, seed=seed),
            Mirror(mesh_device, self.geometry[1], frames // cap, seed=seed + 1),
        ]
        self.host = host_frames(mesh_device, kinds, regions, coords)
        self.coords = chips(mesh_device) if coords is None else coords

    def numbers(self, frame: int) -> tuple[int, int]:
        return frame, self.key_store.number(frame)

    def park(self, **config):
        return kp.KvPark(
            self.mesh_device, [(m.tensor, g) for m, g in zip(self.mirrors, self.geometry)], self.host, **config
        )

    def plan(self, pairs):
        return [(*self.numbers(f), h) for f, h in pairs]

    def expect_host(self, pairs, what):
        """Host frame h of every chip holds device frame f of the mirror."""
        for coord in self.coords:
            for f, h in pairs:
                view = self.host.view(coord, h)
                for k, (kind, m) in enumerate(zip(self.kinds, self.mirrors)):
                    number = self.numbers(f)[k]
                    for layer in range(kind.layers):
                        for bank in range(fr.BANKS):
                            got = valid(kind, kp.shard_view(view, self.kinds, k, bank, layer))
                            want = mirror_shard(m, number, layer, bank)
                            assert np.array_equal(
                                got, want
                            ), f"{what}: chip {coord}, host frame {h} (device frame {f}), {kind.name} layer {layer} bank {bank} differs"

    def host_to_mirror(self, coord, pairs):
        """What a pull of ``pairs`` (device frame, host frame) writes, applied to the mirror from ``coord``'s host
        frames (every chip must hold the same host bytes)."""
        for f, h in pairs:
            view = self.host.view(coord, h)
            for k, (kind, m) in enumerate(zip(self.kinds, self.mirrors)):
                number = self.numbers(f)[k]
                for layer in range(kind.layers):
                    for bank in range(fr.BANKS):
                        mirror_shard(m, number, layer, bank)[...] = valid(
                            kind, kp.shard_view(view, self.kinds, k, bank, layer)
                        )

    def release(self):
        if not MOCK:
            self.host.release()


def bytes_scenario(mesh_device, kinds, configs, frames=8, cap=4, regions=2, coords=None):
    sc = Scenario(mesh_device, kinds, frames, cap, regions, coords)
    per = sc.host.per_region
    far = per + 8 if regions > 1 else per - 4  # a host frame of the second region when there is one
    rng = np.random.default_rng(77)
    try:
        if not MOCK:
            compare(mesh_device, sc.mirrors, "before any launch")
        for config in configs:
            park = sc.park(**config)
            if MOCK:
                park.compile()
                continue
            # 1. three pool frames out, to host frames out of order (one in the far region)
            out = [(5, 3), (2, far), (7, 0)]
            park.set_plan(sc.plan(out))
            for coord in sc.coords:
                for h in (1, 2, 4, far - 1, far + 1):
                    sc.host.view(coord, h)[:] = 0
            park.push()
            ttnn.synchronize_device(mesh_device)
            sc.expect_host(out, f"{config} push")
            for coord in sc.coords:
                for h in (1, 2, 4, far - 1, far + 1):
                    assert not sc.host.view(coord, h).any(), f"{config} push: chip {coord} host frame {h} was written"
            compare(mesh_device, sc.mirrors, f"{config} after the push (the device side must be unchanged)")
            # 2. chosen host bytes in: the same on every chip
            fresh = [(1, far + 2), (6, 4)]
            for _, h in fresh:
                data = rng.integers(0, 256, sc.host.frame_bytes, dtype=np.uint8)
                for coord in sc.coords:
                    sc.host.view(coord, h)[:] = data
            park.set_plan(sc.plan(fresh))
            park.pull()
            ttnn.synchronize_device(mesh_device)
            sc.host_to_mirror(sc.coords[0], fresh)
            compare(mesh_device, sc.mirrors, f"{config} pull of chosen bytes")
            # 3. the parked frames back, into other pool frames: frame 0 becomes what 5 was, ...
            back = [(0, 3), (3, far), (4, 0)]
            park.set_plan(sc.plan(back))
            park.pull()
            ttnn.synchronize_device(mesh_device)
            for (dst, _), (src, _) in zip(back, out):
                for k, (kind, m) in enumerate(zip(kinds, sc.mirrors)):
                    for layer in range(kind.layers):
                        m.frame(sc.numbers(dst)[k], layer).copy_(m.frame(sc.numbers(src)[k], layer))
            compare(mesh_device, sc.mirrors, f"{config} parked frames pulled into other frames")
            # 4. the empty plan moves nothing
            park.set_plan([])
            park.pull()
            park.push()
            ttnn.synchronize_device(mesh_device)
            compare(mesh_device, sc.mirrors, f"{config} empty plan")
            logger.info(
                f"HY4_PARK bytes {config} on {len(sc.coords)} chip(s): 3 frames pushed to host frames {[h for _, h in out]} "
                f"({kp.frame_bytes(kinds) / 1e6:.1f} MB a frame and chip, {regions} region(s) a chip), host frames equal to the mirror "
                f"and their neighbours untouched; 2 frames of chosen host bytes and the 3 parked frames pulled into "
                f"other pool frames: both tensors of every chip byte-equal to the host mirror after every launch"
            )
    finally:
        sc.release()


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


def rate_scenario(mesh_device, counts, configs, coords=None, tag="one chip"):
    kinds = (fr.LATENT, fr.INDEX)
    frames = max(counts)
    coords = chips(mesh_device) if coords is None else coords
    store = fr.Store(fr.INDEX, 1, frames)
    geometry = [fr.Geometry.pool(fr.LATENT), store.geometry]
    tensors = [dv.allocate(mesh_device, geometry[0], frames), dv.allocate(mesh_device, geometry[1], 1)]
    host = host_frames(mesh_device, kinds, 1, coords)
    assert host.frames >= frames
    try:
        for config in configs:
            park = kp.KvPark(mesh_device, list(zip(tensors, geometry)), host, coords=coords, **config)
            if MOCK:
                park.compile()
                continue
            for n in counts:
                park.set_plan([(f, store.number(f), f) for f in range(n)])
                moved = park.bytes_per_chip()
                push = timed(mesh_device, park.push)
                pull = timed(mesh_device, park.pull)
                logger.info(
                    f"HY4_PARK rate {tag} {config} frames {n} ({moved / 1e6:.1f} MB a chip, {n * fr.FRAME_TOKENS} tokens): "
                    f"push {push * 1e3:.2f} ms {moved / push / 1e9:.2f} GB/s a chip, "
                    f"pull {pull * 1e3:.2f} ms {moved / pull / 1e9:.2f} GB/s a chip, "
                    f"{len(coords)} chip(s) at once: {len(coords) * moved / pull / 1e9:.1f} GB/s pulled in all"
                )
    finally:
        if not MOCK:
            host.release()


@one_chip
def test_park_bytes(mesh_device):
    bytes_scenario(mesh_device, (fr.LATENT, fr.INDEX), [dict(lanes=1), dict(lanes=3, depth=3, capacity=5)])


@one_chip
def test_park_rate(mesh_device):
    rate_scenario(
        mesh_device,
        [1, 12, 64],
        [
            dict(lanes=1),
            dict(lanes=2),
            dict(lanes=4),
            dict(lanes=1, mode=kp.MODE_NO_DRAM),
            dict(lanes=1, mode=kp.MODE_NO_HOST),
        ],
    )


@galaxy
def test_park_galaxy(mesh_device):
    small = (dataclasses.replace(fr.LATENT, layers=5), dataclasses.replace(fr.INDEX, layers=2))
    bytes_scenario(mesh_device, small, [dict(lanes=1)], frames=8, cap=4, regions=1)
    rate_scenario(mesh_device, [1, 12, 64], [dict(lanes=1), dict(lanes=4)], tag="32 chips at once")
    if not MOCK:
        for coord in [(0, 0), (1, 1), (6, 2)]:
            rate_scenario(mesh_device, [12], [dict(lanes=1), dict(lanes=4)], coords=[coord], tag=f"chip {coord} alone")


@one_chip
def test_park_regions(mesh_device):
    """How many 1 GiB regions one chip takes (each is one pin and one outbound PCIe window), and a frame parked in
    the last one."""
    if MOCK:
        pytest.skip("needs the driver")
    small = (dataclasses.replace(fr.LATENT, layers=5), dataclasses.replace(fr.INDEX, layers=2))
    free = int(open("/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages").read())
    most = 0
    for regions in (4, 8, 12, 14, 15, 16):
        if regions > free:
            logger.info(f"HY4_PARK regions: {regions} not tried, {free} huge pages free")
            break
        try:
            sc = Scenario(mesh_device, small, 8, 4, regions)
        except RuntimeError as e:
            logger.info(f"HY4_PARK regions: {regions} regions on one chip REFUSED: {str(e).splitlines()[0][:300]}")
            break
        try:
            park = sc.park(lanes=1)
            last = sc.host.frames - 1
            out = [(5, last), (2, (regions - 1) * sc.host.per_region), (7, 0)]
            park.set_plan(sc.plan(out))
            park.push()
            ttnn.synchronize_device(mesh_device)
            sc.expect_host(out, f"{regions} regions")
            most = regions
            logger.info(
                f"HY4_PARK regions: {regions} regions of 1 GiB pinned for one chip, frames parked in the first and "
                f"the last region byte-equal ({sc.host.frames} host frames of {sc.host.frame_bytes} B)"
            )
        finally:
            sc.release()
    assert most >= 4


def free_huge_pages() -> int:
    return int(open(fr.HUGE_PAGES_1G + "/free_hugepages").read())


def wait_ticket(disk, ticket, what):
    """Polls the disk tier until ``ticket`` ends; its error fails the test."""
    while True:
        got = [err for t, err in disk.poll() if t == ticket]
        if got:
            assert got[0] is None, f"{what}: {got[0]}"
            return
        time.sleep(0.001)


def mirror_moved(sc, back, out):
    """The mirror after a pull of ``back`` whose host frames hold, in order, what a push of ``out`` read."""
    for (dst, _), (src, _) in zip(back, out):
        for k, (kind, m) in enumerate(zip(sc.kinds, sc.mirrors)):
            for layer in range(kind.layers):
                m.frame(sc.numbers(dst)[k], layer).copy_(m.frame(sc.numbers(src)[k], layer))


@galaxy
def test_fork_with_regions(mesh_device):
    small = (dataclasses.replace(fr.LATENT, layers=5), dataclasses.replace(fr.INDEX, layers=2))
    sc = Scenario(mesh_device, small, 24, 4, 1)
    try:
        park = sc.park(lanes=1)
        if MOCK:
            park.compile()
            return
        import subprocess

        compare(mesh_device, sc.mirrors, "before any launch")
        before = free_huge_pages()
        # the child is held on a pipe while the free pages are read: pages copied for it at the fork (a region
        # without MADV_DONTFORK) are out of the pool only while it lives
        hold_r, hold_w = os.pipe()
        pid = os.fork()
        if pid == 0:  # (the child touches nothing: no destructor of the device may run in it)
            os.close(hold_w)
            os.read(hold_r, 1)
            os._exit(0)
        os.close(hold_r)
        try:
            during = free_huge_pages()
        finally:
            os.write(hold_w, b"x")
            os.close(hold_w)
            _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
        assert during == before, f"free 1 GiB huge pages: {before} before the fork, {during} while the child lives"
        assert subprocess.run(["true"]).returncode == 0
        after = free_huge_pages()
        assert after == before, f"free 1 GiB huge pages: {before} before the fork, {after} after it"
        out = [(f, f) for f in range(12)]
        back = [(12 + f, f) for f in range(12)]
        park.set_plan(sc.plan(out))
        park.push()
        ttnn.synchronize_device(mesh_device)
        sc.expect_host(out, "push after the fork")
        park.set_plan(sc.plan(back))
        park.pull()
        ttnn.synchronize_device(mesh_device)
        mirror_moved(sc, back, out)
        compare(mesh_device, sc.mirrors, "after the fork: pushed and pulled into other pool frames")
        logger.info(
            f"HY4_PARK fork: os.fork() and subprocess.run with {sc.host.count} region of 1 GiB pinned a chip on "
            f"{len(sc.coords)} chips returned; free 1 GiB huge pages {before} before, while the child lived and after; "
            f"12 frames pushed and pulled into other frames afterwards, both tensors byte-equal to the mirror on every chip"
        )
    finally:
        sc.release()


@galaxy
def test_park_disk_galaxy(mesh_device):
    from models.experimental.hy4_preview.fused.kv_store import disk as kd

    where = os.environ.get("HY4_KV_DISK_DIR", "/mnt/data/zni/hy4/kv_disk")
    model = {
        "checkpoint": "test_park_disk_galaxy",
        "layers": 0,
        "draft_steps": None,
        "rope_pairing": "",
        "latent_scale": "",
    }
    small = (dataclasses.replace(fr.LATENT, layers=5), dataclasses.replace(fr.INDEX, layers=2))
    sc = Scenario(mesh_device, small, 24, 4, 1)
    try:
        park = sc.park(lanes=1)
        if MOCK:
            park.compile()
            return
        compare(mesh_device, sc.mirrors, "before any launch")
        # 1. bytes: pool frames 0 .. 11 -> host frames 0 .. 11 -> disk frames 0 .. 11 -> host frames 20 .. 31 ->
        # pool frames 12 .. 23
        out = [(f, f) for f in range(12)]
        park.set_plan(sc.plan(out))
        park.push()
        ttnn.synchronize_device(mesh_device)
        sc.expect_host(out, "push before the spill")
        kd.precheck(where, 12, -(-sc.host.frame_bytes // kd.ALIGN) * kd.ALIGN * len(sc.coords))
        disk = kd.DiskFrames(sc.host, where, 12, kd.kv_stamp(model, small, sc.host.coords, sc.host.frame_bytes))
        try:
            assert disk.mode == "direct", disk.mode
            wait_ticket(disk, disk.start("spill", [(h, h) for _, h in out]), "spill")
            for coord in sc.coords:
                for _, h in out:
                    sc.host.view(coord, h)[:] = 0
            wait_ticket(disk, disk.start("load", [(d, 20 + d) for d in range(12)]), "load")
        finally:
            disk.close()
        back = [(12 + f, 20 + f) for f in range(12)]
        park.set_plan(sc.plan(back))
        park.pull()
        ttnn.synchronize_device(mesh_device)
        mirror_moved(sc, back, out)
        compare(mesh_device, sc.mirrors, "pushed, spilled, zeroed, loaded into other host frames, pulled")
    finally:
        sc.release()
    # 2. the real kinds: 12 frames of 14.8 MB a chip (5.7 GB over 32 chips) spilled and loaded, timed. The host
    # frames 0 .. 11 are written with random bytes (no push: the pool's DRAM may read as zeros, which the targets
    # 30 .. 41 hold after the pin), so that a spill or load that moved nothing cannot compare equal
    kinds = (fr.LATENT, fr.INDEX)
    host = host_frames(mesh_device, kinds, 1)
    try:
        rng = np.random.default_rng(68943)
        want = {}
        for c in host.coords:
            for h in range(12):
                v = host.view(c, h)
                v[:] = np.frombuffer(rng.bytes(v.nbytes), dtype=np.uint8)  # (a view of uint8, no copy)
                want[(c, h)] = v.copy()
                assert v.any() and not host.view(c, 30 + h).any(), f"chip {c}: host frame {h} or {30 + h}"
        disk = kd.DiskFrames(host, where, 12, kd.kv_stamp(model, kinds, host.coords, host.frame_bytes))
        try:
            assert disk.mode == "direct", disk.mode
            times = {}
            for kind, pairs in (("spill", [(h, h) for h in range(12)]), ("load", [(d, 30 + d) for d in range(12)])):
                t0 = time.perf_counter()
                wait_ticket(disk, disk.start(kind, pairs), kind)
                times[kind] = time.perf_counter() - t0
            stats = disk.stats()
        finally:
            disk.close()
        for c in host.coords:
            for h in range(12):
                assert np.array_equal(host.view(c, 30 + h), want[(c, h)]), f"chip {c}: host frame {30 + h} != {h}"
        gb = 12 * len(host.coords) * host.frame_bytes / 1e9
        logger.info(
            f"HY4_PARK disk: 12 frames ({gb:.2f} GB over {len(host.coords)} chips) spilled in {times['spill']:.3f} s "
            f"({gb / times['spill']:.2f} GB/s), loaded in {times['load']:.3f} s ({gb / times['load']:.2f} GB/s), mode "
            f"{stats['mode']}, bytes equal; the small kinds' 12 frames byte-equal through push, spill, load and pull"
        )
        assert times["spill"] < 1.2 and times["load"] < 1.1, times
    finally:
        host.release()
