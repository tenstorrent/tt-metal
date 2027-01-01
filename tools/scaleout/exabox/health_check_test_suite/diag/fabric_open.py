#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The end open: one mesh open with fabric, one small CCL on each mesh axis, then the close, of this box's own chips
after the end reset. The open is the one serving runs: set_fabric_config(FABRIC_1D, STRICT_INIT, router payload 8192),
open_mesh_device(MeshShape(4, 8), l1_small_size=16384), auto discovery. 32 chips open as 4x8, any other count as 1xN.
The CCL is all_gather_async (Linear, 2 links) on axis 1 (rows of 8), then axis 0 (columns of 4): every chip holds one
tile of its own index and must read back every index of its row or column.
--dbi-wall-s S > 0: on the same mesh, for S s, seeded bit patterns are written to every chip's DRAM and read back.
--noc-wall-s S > 0: the same patterns are moved DRAM -> L1 -> DRAM on every chip and read back, then, for S s more,
galaxy/noc_walk.py runs its kernel on every Tensix core of every chip (each core writes a partner core's L1 and a DRAM
bank over NOC0 and NOC1, six pattern families) and the cores compare.
A wrong read is a '<chip> ... NUMERIC FAIL' line naming the chip by BDF, tray and ASIC; a wall's own error is a
NUMERIC WARN line (the open's verdict stands). Exit 0 opened, gathered and closed, 1 anything failed: the last line
reads 'MESH 4x8 <stage>: <ErrorType>: <first error line>'."""
import argparse
import sys
import time
from pathlib import Path

PATTERNS = (0x0000, 0x5555, 0xAAAA, 0x3F80)  # bf16 bit patterns: zero, alternating bits, 1.0 (none is a NaN)
TILE = (1024, 1024)  # one pattern tensor per chip: 2 MB


def pattern_words(torch, seed: int) -> list:
    """The bf16 bit patterns of one pass as TILE-shaped int16 tensors: the fixed ones, then seeded random words whose exponent is
    neither 0 nor all ones, so no value is a NaN or a denormal that a copy may change."""
    g = torch.Generator().manual_seed(seed)
    words = [torch.full(TILE, p, dtype=torch.int32).to(torch.int16) for p in PATTERNS]
    rnd = torch.randint(0, 1 << 16, TILE, generator=g, dtype=torch.int32)
    exponent = 0x40 + rnd % 0x30
    words.append(((rnd & 0x807F) | (exponent << 7)).to(torch.int16))
    return words


def wrong_chips(torch, want, got_per_chip: list) -> dict[int, int]:
    """chip index -> how many 16-bit words differ from *want*, for the chips that differ."""
    wrong = {}
    for i, got in enumerate(got_per_chip):
        n = int((got.contiguous().view(torch.int16) != want).sum())
        if n:
            wrong[i] = n
    return wrong


def chip_bdfs(ttnn) -> dict[int, str]:
    """Metal device id -> PCI address."""
    sys.path.append(str(Path(__file__).resolve().parent.parent / "galaxy"))
    from numeric_check import cluster_bdfs

    return cluster_bdfs(ttnn)


def chip_label(ttnn, device_id, r: int, c: int) -> str:
    """'<BDF> (UBBn/Un)' when the chip's PCI address reads, else 'device id D'; with its mesh position."""
    where = f"mesh r{r} c{c}"
    try:
        from diag.galaxy import format_bdf

        return f"{format_bdf(chip_bdfs(ttnn)[int(device_id)])}, {where}"
    except Exception:  # noqa: BLE001 - a label must never fail the check
        return f"device id {device_id}, {where}"


def say(s: str) -> None:
    print(f"{time.strftime('%F %T')} end open {s}", flush=True)


def wall(name: str, secs: float, ttnn, torch, m, R: int, C: int, via_l1: bool) -> None:
    """Write seeded patterns to every chip's DRAM (via L1 too when *via_l1*) and read them back, for *secs* s; a chip
    reading wrong prints a NUMERIC FAIL line. The wall's own error is a NUMERIC WARN line, never the open's."""
    ids = list(m.get_device_ids())
    t0, passes, bad = time.time(), 0, {}
    try:
        while time.time() - t0 < secs:
            for want in pattern_words(torch, passes):
                full = want.view(torch.bfloat16).reshape(1, 1, *TILE).expand(R, C, *TILE).contiguous()
                x = ttnn.from_torch(
                    full,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=m,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(m, mesh_shape=(R, C), dims=(0, 1)),
                )
                if via_l1:
                    y = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
                    ttnn.deallocate(x)
                    x = ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(y)
                got = [ttnn.to_torch(d).to(torch.bfloat16) for d in ttnn.get_device_tensors(x)]
                ttnn.deallocate(x)
                for i, n in wrong_chips(torch, want, got).items():
                    bad[i] = bad.get(i, 0) + n
            passes += 1
    except Exception as e:  # noqa: BLE001
        print(f"NUMERIC WARN {name} wall stopped: {type(e).__name__}: {str(e)[:300]}", flush=True)
    for i, n in sorted(bad.items()):
        print(f"{chip_label(ttnn, ids[i], *divmod(i, C))}: NUMERIC FAIL {name}: {n} words read wrong", flush=True)
    say(f"{name}: {passes} passes in {time.time() - t0:.0f} s, {len(bad)} chips read wrong")


def noc_walk_lines(ttnn, torch, m, secs: float) -> list:
    """galaxy/noc_walk.py's finding lines on the open mesh. Any error is a NUMERIC WARN line, never the open's."""
    try:
        bdfs = chip_bdfs(ttnn)
        import noc_walk
        from diag.galaxy import format_bdf, parse_bdf_physical

        chips = {}
        for i, did in enumerate(m.get_device_ids()):
            bdf = bdfs.get(int(did))
            chips[i] = dict(
                pci=bdf,
                tray=(parse_bdf_physical(bdf) or (None,))[0],
                dev=int(did),
                name=format_bdf(bdf) if bdf else f"device id {did}",
            )
        nb = int(m.dram_grid_size().x * m.dram_grid_size().y)
        r = noc_walk.noc_check(ttnn, torch, m, chips, secs, nb=nb, beat=lambda s: None)
        return noc_walk.nocwalk_lines(r, chips)
    except Exception as e:  # noqa: BLE001
        return [f"NUMERIC WARN NOC data check not checked: {type(e).__name__}: {str(e)[:300]}"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dbi-wall-s", type=float, default=0, help="DRAM pattern wall cap in s; 0 off")
    ap.add_argument("--noc-wall-s", type=float, default=0, help="DRAM -> L1 -> DRAM pattern wall cap in s; 0 off")
    a = ap.parse_args(argv)
    import ttnn

    t0, stage, R, C, m = time.time(), "open", 0, 0, None
    try:
        n = ttnn.get_num_devices()
        R, C = (4, 8) if n == 32 else (1, n)
        kw = {}
        if hasattr(ttnn, "FabricReliabilityMode"):
            kw["reliability_mode"] = ttnn.FabricReliabilityMode.STRICT_INIT
        else:
            say("WARNING: this ttnn has no FabricReliabilityMode: the fabric opens in its default reliability mode")
        if hasattr(ttnn, "FabricRouterConfig"):
            kw["router_config"] = ttnn.FabricRouterConfig()
            kw["router_config"].max_packet_payload_size_bytes = 8192
        else:
            say("WARNING: this ttnn has no FabricRouterConfig: the fabric payload stays at its default, not 8192")
        stage = "set_fabric_config"
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D, **kw)
        stage = f"open_mesh_device {R}x{C}"
        m = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(R, C), l1_small_size=16384)
        import torch

        ids = list(m.get_device_ids())
        g = m.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        sems = lambda k: [ttnn.create_global_semaphore(m, cores, 0) for _ in range(k)]  # noqa: E731
        full = torch.arange(R * C, dtype=torch.float32).reshape(R, C, 1, 1).expand(R, C, 32, 32).contiguous()
        x = ttnn.from_torch(
            full.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=m,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(m, mesh_shape=(R, C), dims=(0, 1)),
        )
        for ax, dim, size in ((1, 3, C), (0, 2, R)):
            if size < 2:
                continue
            stage = f"all_gather_async axis {ax}"
            out = ttnn.experimental.all_gather_async(
                x,
                persistent_output_buffer=None,
                dim=dim,
                multi_device_global_semaphore=sems(2),
                barrier_semaphore=sems(1)[0],
                num_links=2,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=ttnn.Topology.Linear,
                cluster_axis=ax,
            )
            ttnn.synchronize_device(m)
            stage = f"all_gather_async axis {ax} data"
            bad = []
            for i, d in enumerate(ttnn.get_device_tensors(out)):
                r, c = divmod(i, C)
                v = ttnn.to_torch(d).float()
                want = [r * C + j for j in range(C)] if ax == 1 else [j * C + c for j in range(R)]
                for oy, ox in ((0, 0), (31, 31), (0, 31), (31, 0), (15, 17)):  # five points of each gathered tile
                    got = [
                        v[0, 0, oy + (j * 32) * (ax == 0), ox + (j * 32) * (ax == 1)].item() for j in range(len(want))
                    ]
                    if got != want:
                        bad.append(f"{chip_label(ttnn, ids[i], r, c)}: got {got} want {want} (tile element {oy},{ox})")
                        break
            ttnn.deallocate(out)
            if bad:
                raise RuntimeError(f"{len(bad)} of {n} chips read wrong data: {bad[0]}")
        ttnn.deallocate(x)
        for name, secs, via_l1 in (("DRAM", a.dbi_wall_s, False), ("NOC", a.noc_wall_s, True)):
            if secs > 0:
                stage = f"{name} wall"
                wall(name, secs, ttnn, torch, m, R, C, via_l1)
        if a.noc_wall_s > 0:
            stage = "NOC walk"
            for ln in noc_walk_lines(ttnn, torch, m, a.noc_wall_s):
                print(ln, flush=True)
        stage = "close_mesh_device"
        ttnn.close_mesh_device(m)
        m = None
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    except Exception as e:  # noqa: BLE001
        first = next((ln.strip() for ln in str(e).splitlines() if ln.strip()), "")
        print(f"MESH {R}x{C} {stage}: {type(e).__name__}: {first[:700]}", flush=True)
        try:  # leave the mesh and the fabric closed, not to the interpreter's exit
            if m is not None:
                ttnn.close_mesh_device(m)
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        except Exception:  # noqa: BLE001
            pass
        return 1
    say(f"opened {R}x{C}, gathered and closed in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
