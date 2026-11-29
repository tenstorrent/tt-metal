# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Rung R0 of goal50/short/NOTES.md: does a replay of the prefill stack's trace write over DRAM that was allocated
after its capture? ONE stack (the trunk's, trace mode, 6 layers, as test_prefill_pass_time builds it), nothing new on
the device: after the capture, plain DRAM tensors with a host-written pattern are allocated where the capture's
temporaries were (the place the second stack's 837 MB a chip took on 2026-11-27, log g50t_pair1024_L6), the trace is
replayed as that job replayed it (23 fill passes, 3 full passes and 3 passes of 1,024 tokens behind 94,208), and the
tensors are read back. No program reads the dummies; the only programs that run are the stack's own trace.

    HY4_DM_LAYERS=6 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest <this file> -x          (the last test: board only)

The first tests are the rung's host logic on the CPU (model/work_area.py): the stack does not build on the mock and
the rung puts no new kernel on the device, so they are its "mock before board".
Env: HY4_WA_MB (837: dummy MB a chip, decimal), HY4_WA_TENSOR_MIB (16), HY4_WA_READ_S (900: seconds the read-back of
all chips may take; fewer chips are read if the measured rate says it would not fit), HY4_WA_CHIPS (chips read before
the replays, "0,13,31"). Lines start with HY4_SHORT.
"""

import os
import time

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.model import work_area as WA

WA_MB = int(os.environ.get("HY4_WA_MB", "837"))
TENSOR_MIB = int(os.environ.get("HY4_WA_TENSOR_MIB", "16"))
READ_S = float(os.environ.get("HY4_WA_READ_S", "900"))
CONTROL_CHIPS = [int(v) for v in os.environ.get("HY4_WA_CHIPS", "0,13,31").split(",") if v]


# ---------------------------------------------------------------------------------------------------- CPU: host logic
def test_host_free_blocks_and_inside():
    taken = [(0, 100), (300, 50), (100, 100), (1000, 24)]
    blocks = WA.free_blocks(taken, 2048)
    assert blocks == [(200, 300), (350, 1000), (1024, 2048)]
    assert WA.free_blocks([(0, 2048)], 2048) == []
    assert WA.free_blocks([], 64) == [(0, 64)]
    # later allocations: one wholly in a block, one straddling a block's end, one outside every block
    assert WA.inside([(400, 100), (990, 20), (0, 100), (2000, 48)], blocks) == [
        (400, 100, 100),
        (990, 20, 10),
        (2000, 48, 48),
    ]
    assert WA.inside([(0, 200)], blocks) == []


def test_host_footprint_is_lowest_first():
    blocks = [(200, 300), (350, 1000), (1024, 2048)]
    assert WA.footprint(blocks, 50) == [(200, 250)]
    assert WA.footprint(blocks, 100) == [(200, 300)]
    assert WA.footprint(blocks, 400) == [(200, 300), (350, 650)]
    assert WA.footprint(blocks, 10**6) == blocks
    assert WA.footprint(blocks, 0) == []


def test_host_pattern():
    a, b = WA.pattern(0, 4 * WA.PAGE_WORDS), WA.pattern(1, 4 * WA.PAGE_WORDS)
    assert a.dtype == torch.int32 and a.numel() == 4 * WA.PAGE_WORDS
    assert int((a == 0).sum()) == 0 and int((a == -1).sum()) == 0 and int((a <= 0).sum()) == 0
    assert int((a[1:] == a[:-1]).sum()) == 0, "neighbouring words are equal"
    assert int((a == b).sum()) == 0, "two tensors agree at an offset"
    assert torch.equal(a, WA.pattern(0, 4 * WA.PAGE_WORDS))


def test_host_changed_pages_and_addresses():
    words = 16 * WA.PAGE_WORDS
    ref = WA.pattern(3, words)
    assert WA.changed(ref, ref.clone())["words"] == 0
    got = ref.clone()
    got[5] = 0  # page 0
    got[9 * WA.PAGE_WORDS : 11 * WA.PAGE_WORDS] = 7  # pages 9, 10 whole
    got[15 * WA.PAGE_WORDS + 1023] ^= 1  # the last word of the last page
    c = WA.changed(ref, got.view(1, 1, 16, WA.PAGE_WORDS))
    assert c["words"] == 1 + 2 * WA.PAGE_WORDS + 1 and c["pages"].tolist() == [0, 9, 10, 15] and c["total_pages"] == 16
    # bytes read back as uint8 compare the same
    assert WA.changed(ref, got.view(torch.uint8))["pages"].tolist() == [0, 9, 10, 15]
    assert WA.runs([3, 1, 2, 7, 9, 8]) == [(1, 3), (7, 9)]
    # 8 banks: page p is row p // 8 of bank p % 8
    r = WA.bank_ranges(1 << 20, [0, 9, 10, 15, 17], 8)
    assert r == {
        0: [((1 << 20), (1 << 20) + 4096)],
        1: [((1 << 20) + 4096, (1 << 20) + 3 * 4096)],  # pages 9 and 17: rows 1, 2 of bank 1
        2: [((1 << 20) + 4096, (1 << 20) + 2 * 4096)],
        7: [((1 << 20) + 4096, (1 << 20) + 2 * 4096)],
    }
    assert WA.merge([(10, 20), (0, 5), (20, 30), (4, 6)]) == [(0, 6), (10, 30)]
    assert WA.overlap([(0, 6), (10, 30)], [(5, 12), (25, 100)]) == 1 + 2 + 5


def test_host_later_buffers_against_a_capture():
    # a capture that had [0, 100) and [200, 1000) of a bank free before it and held 150 bytes at its peak: lowest
    # first that is [0, 100) and [200, 250)
    blocks = [(0, 100), (200, 1000)]
    later = [(40, 20), (240, 20), (400, 100), (1000, 50)]  # (the last one: where something else was freed since)
    got = WA.later_in(blocks, 150, later)
    assert got["free"] == [(40, 20, 20), (240, 20, 20), (400, 100, 100)]
    assert got["used"] == [(40, 20, 20), (240, 20, 10)]
    assert WA.later_in(blocks, 0, later)["used"] == []  # (a capture with no temporaries: nothing can lie in them)
    assert WA.brief(got["used"], 8) == {
        "buffers": 2,
        "mb": round(30 * 8 / (1 << 20), 3),
        "first": [[40, 160], [240, 160]],
    }
    assert WA.brief([], 8) == {"buffers": 0, "mb": 0.0, "first": []}


# ---------------------------------------------------------------------------------------------------- the board
def _galaxy():
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import TRACE_REGION
    from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
    from models.experimental.hy4_preview.tt import prefill_bridge as pb

    return pytest.mark.parametrize(
        "device_params, mesh_device",
        [(dict(pb.device_params(), trace_region_size=TRACE_REGION), TD.MESH)],
        indirect=True,
        ids=["8x4"],
    )


def _chip_words(ttnn, tensor, chip) -> torch.Tensor:
    """One chip's part of a uint32 tensor as int32 words (flat)."""
    value = ttnn.to_torch(ttnn.get_device_tensors(tensor)[chip]).contiguous()
    if value.dtype in (torch.int64, torch.uint64):  # (a wide host type for uint32: the low words)
        value = value.to(torch.int32)
    return value.view(torch.int32).flatten()


@_galaxy()
@pytest.mark.timeout(0)
def test_dummies_in_the_capture_work_area(mesh_device):
    import ttnn
    from models.experimental.hy4_preview.fused.kv_store.dram_peak import DramPeak
    from models.experimental.hy4_preview.fused.model import reserve as RS
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import trace_region
    from models.experimental.hy4_preview.fused.model.program import is_mock
    from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
    from models.experimental.hy4_preview.fused.model.tests import test_prefill_pass_time as PT
    from models.experimental.hy4_preview.tt import prefill_bridge as pb

    if is_mock():
        pytest.skip("the prefill stack does not build on the mock; the host logic is the CPU tests of this file")
    mesh, n = mesh_device, TD.LAYERS
    say = lambda text: logger.info(f"HY4_SHORT R0 {text}")
    say(
        "mock before board: this rung has no mock form (the stack does not build on the mock, no new kernel goes on "
        "the device); its host logic is the four CPU tests of this file (test_host_*), run in this job before this test"
    )
    chips = mesh.get_num_devices()
    banks = RS.dram_view(mesh)["banks"]
    bank_bytes = int(ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).total_bytes_per_bank)
    rows = (TENSOR_MIB << 20) // WA.PAGE_BYTES  # pages of a dummy tensor a chip
    assert rows % banks == 0, (rows, banks)
    per_bank = rows // banks * WA.PAGE_BYTES
    count = max(1, round(WA_MB * 1e6 / (TENSOR_MIB << 20)))
    top, chunk = 94208, pb.CHUNK
    assert PT.MAX_SEQ >= top + 2 * chunk, PT.MAX_SEQ
    ids3000 = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    ids = (ids3000 * ((top + 2 * chunk) // len(ids3000) + 1))[: top + 2 * chunk]

    def make(k):
        host = WA.pattern(k, rows * WA.PAGE_WORDS).view(1, 1, rows, WA.PAGE_WORDS)
        return ttnn.from_torch(
            host,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def taken():
        return [(a, size) for (_, a), size in RS.buffers(mesh, "DRAM").items()]

    bridge = pb.PrefillBridge(mesh, num_layers=n, num_users=1, max_seq_len=PT.MAX_SEQ, use_trace=True, layout=PT.LAYOUT)
    dummies, guard = [], None
    try:
        d = [pb.dram(mesh)["allocated_gb"]]
        bridge.build()
        d.append(pb.dram(mesh)["allocated_gb"])
        # the guard: a patterned tensor allocated BEFORE the capture (no temporary of the capture can lie in it)
        guard = make(10_000)
        ttnn.synchronize_device(mesh)
        guard_at = int(guard.buffer_address())
        before = taken()
        blocks = WA.free_blocks(before, bank_bytes)
        with DramPeak(mesh) as peak:
            bridge.runtime.capture_trace(bridge.kv_caches)
            ttnn.synchronize_device(mesh)
        d.append(pb.dram(mesh)["allocated_gb"])
        peak_per_bank = int(peak.mb * (1 << 20)) // banks
        foot = WA.footprint(blocks, peak_per_bank)
        kept = WA.inside([b for b in taken() if b not in before], blocks)
        say(
            f"[{n} layers, {PT.LAYOUT}, chunk {chunk}, {PT.MAX_SEQ} positions, no shared layer] {chips} chips, {banks} DRAM banks "
            f"of {WA.mb(bank_bytes)} MiB; DRAM a chip GB: start {d[0]:.3f}, built {d[1]:.3f}, captured {d[2]:.3f}; the guard "
            f"(allocated before the capture) at {guard_at}; free at the capture: {len(blocks)} blocks a bank, "
            f"{WA.mb(sum(hi - lo for lo, hi in blocks) * banks)} MiB a chip, the lowest at {blocks[0][0]}; the capture's "
            f"temporaries at least {peak.mb} MB a chip ({peak.samples} samples): lowest-first that is "
            f"{[(lo, hi) for lo, hi in foot][:4]} inside a bank; buffers the capture left allocated in the free blocks: "
            f"{len(kept)} ({WA.mb(sum(g for _, _, g in kept) * banks)} MiB a chip); trace region {trace_region(mesh)}"
        )
        # the dummies: what a second stack's build was on 11-27, as plain patterned tensors
        t0 = time.perf_counter()
        for k in range(count):
            dummies.append(make(k))
        ttnn.synchronize_device(mesh)
        t_write = time.perf_counter() - t0
        d.append(pb.dram(mesh)["allocated_gb"])
        at = [int(t.buffer_address()) for t in dummies]
        placed = WA.inside([(a, per_bank) for a in at], blocks)
        in_foot = WA.overlap(WA.merge([(a, a + per_bank) for a in at]), foot)
        assert len(placed) == count and all(
            g == per_bank for _, _, g in placed
        ), "a dummy is not in the DRAM that was free"
        say(
            f"dummies: {count} tensors of {TENSOR_MIB} MiB a chip (+ {1e3 * (d[3] - d[2]):.0f} MB a chip; 11-27's second "
            f"stack: + 837), host-written in {t_write:.1f} s; addresses inside a bank {min(at)} .. {max(at) + per_bank}; all "
            f"{count} lie in the DRAM that was free at the capture; {WA.mb(in_foot * banks)} of {WA.mb(count * per_bank * banks)} "
            f"MiB a chip lie where a lowest-first allocator put the capture's {peak.mb} MB"
        )

        def read(which, label):
            """Compare the dummies of the chips ``which`` with the pattern. Returns {chip: {"words", "pages", per
            tensor the changed page indices}} and the seconds a chip took."""
            out, t0 = {}, time.perf_counter()
            for c in which:
                words, pages, per_tensor = 0, 0, {}
                for k, t in enumerate(dummies):
                    got = WA.changed(WA.pattern(k, rows * WA.PAGE_WORDS), _chip_words(ttnn, t, c))
                    if got["words"]:
                        words += got["words"]
                        pages += int(got["pages"].numel())
                        per_tensor[k] = got["pages"]
                out[c] = {"words": words, "pages": pages, "tensors": per_tensor}
            dt = (time.perf_counter() - t0) / max(1, len(which))
            few = len(which) <= 6
            shown = list(which) if few else str(len(which)) + " chips"
            words_by = {c: v["words"] for c, v in out.items()} if few else sorted(set(v["words"] for v in out.values()))
            say(
                f"read {label}: chips {shown}, {dt:.1f} s a chip ({count * TENSOR_MIB / dt:.0f} MiB/s); changed words a "
                f"chip: {words_by}"
            )
            return out, dt

        def read_guard(label):
            bad = {}
            for c in CONTROL_CHIPS:
                got = WA.changed(WA.pattern(10_000, rows * WA.PAGE_WORDS), _chip_words(ttnn, guard, c))
                if got["words"]:
                    bad[c] = (got["words"], int(got["pages"].numel()))
            verdict = "unchanged" if not bad else f"CHANGED (words, pages) {bad}"
            say(f"guard {label}: chips {CONTROL_CHIPS}: {verdict}")
            return bad

        control, rate_s = read(CONTROL_CHIPS, "before any replay (control)")
        assert all(
            v["words"] == 0 for v in control.values()
        ), f"the pattern does not read back before any replay: {control}"
        assert not read_guard("before any replay")

        run = PT.Pass(bridge, chunk)
        t0 = time.perf_counter()
        first = run(ids, 0, chunk)
        after_one, _ = read([CONTROL_CHIPS[0]], "after ONE replay, [0, 4096)")
        passes = [first]
        for start in range(chunk, top, chunk):
            passes.append(run(ids, start, start + chunk))
        for new in (chunk, 1024):
            for _ in range(3):
                passes.append(run(ids, top, top + new))
        ttnn.synchronize_device(mesh)
        say(
            f"{len(passes)} replays of the trace (23 fill passes of [0, {top}), 3 x [{top}, {top + chunk}), 3 x [{top}, "
            f"{top + 1024})): replay ms first / min / last {1e3 * passes[0]['replay']:.1f} / "
            f"{1e3 * min(p['replay'] for p in passes):.1f} / {1e3 * passes[-1]['replay']:.1f}"
        )
        # every chip, if the measured rate lets it fit; else the control chips and as many others as fit, spread
        want = list(range(chips))
        if rate_s * chips > READ_S:
            fit = max(len(CONTROL_CHIPS), int(READ_S / rate_s))
            spread = [round(i * (chips - 1) / max(1, fit - 1)) for i in range(fit)]
            want = sorted(set(CONTROL_CHIPS) | set(spread))[: max(fit, len(CONTROL_CHIPS))]
            say(
                f"read-back of all {chips} chips would take {rate_s * chips:.0f} s (> {READ_S:.0f}): reading chips {want}"
            )
        after, _ = read(want, f"after {len(passes)} replays")
        guard_bad = read_guard(f"after {len(passes)} replays")

        hit = {c: v for c, v in after.items() if v["words"]}
        total_pages = count * rows
        if not hit:
            say(
                f"RESULT: NO page of the dummies changed on any of the {len(want)} chips read ({total_pages} pages a chip)"
            )
        else:
            ref_chip = min(hit)
            same = [
                c
                for c, v in hit.items()
                if set(v["tensors"]) == set(hit[ref_chip]["tensors"])
                and all(torch.equal(v["tensors"][k], hit[ref_chip]["tensors"][k]) for k in v["tensors"])
            ]
            pages = sorted(v["pages"] for v in hit.values())
            say(
                f"RESULT: dummy pages CHANGED on {len(hit)} of the {len(want)} chips read (chips {sorted(hit)}); changed "
                f"pages a chip min / median / max {pages[0]} / {pages[len(pages) // 2]} / {pages[-1]} of {total_pages} "
                f"({100 * pages[len(pages) // 2] / total_pages:.1f} %), changed words a chip "
                f"{min(v['words'] for v in hit.values())} .. {max(v['words'] for v in hit.values())}; the same pages as "
                f"chip {ref_chip} on {len(same)} of {len(hit)} chips; after ONE replay chip {CONTROL_CHIPS[0]} had "
                f"{after_one[CONTROL_CHIPS[0]]['pages']} changed pages"
            )
            v = hit[ref_chip]
            ranges = {}
            for k, idx in v["tensors"].items():
                for bank, rs in WA.bank_ranges(at[k], idx.tolist(), banks).items():
                    ranges.setdefault(bank, []).extend(rs)
            for bank in sorted(ranges):
                m = WA.merge(ranges[bank])
                size = sum(hi - lo for lo, hi in m)
                largest = sorted(m, key=lambda r: r[0] - r[1])[:4]
                say(
                    f"chip {ref_chip} bank {bank}: {WA.mb(size)} MiB changed in {len(m)} ranges, {m[0][0]} .. {m[-1][1]} "
                    f"(the dummies: {min(at)} .. {max(at) + per_bank}); inside the lowest-first footprint of the "
                    f"capture's peak: {WA.mb(WA.overlap(m, foot))} MiB; the largest ranges: {largest}"
                )
            k0 = min(v["tensors"])
            p0 = int(v["tensors"][k0][0])
            got = _chip_words(ttnn, dummies[k0], ref_chip)[p0 * WA.PAGE_WORDS : p0 * WA.PAGE_WORDS + 8]
            want8 = WA.pattern(k0, rows * WA.PAGE_WORDS)[p0 * WA.PAGE_WORDS : p0 * WA.PAGE_WORDS + 8]
            hexes = lambda ws: [format(int(x) & 0xFFFFFFFF, "08x") for x in ws]
            touched = sorted(v["tensors"])
            say(
                f"chip {ref_chip} dummy {k0} page {p0}, first 8 words: read {hexes(got)}, written {hexes(want8)}; tensors "
                f"with a changed page: {len(touched)} of {count} ({touched[:12]}{' ..' if len(touched) > 12 else ''})"
            )
        guard_verdict = "unchanged" if not guard_bad else f"CHANGED {guard_bad}"
        say(
            f"guard (allocated before the capture): {guard_verdict}; DRAM a chip "
            f"{pb.dram(mesh)}; trace region {trace_region(mesh)}; the whole test's passes took {time.perf_counter() - t0:.0f} s "
            f"with the read-backs"
        )
    finally:
        for t in dummies + ([guard] if guard is not None else []):
            try:
                ttnn.deallocate(t)
            except Exception as e:  # noqa: BLE001  (a clean-up must not hide the test's own error)
                logger.warning(f"HY4_SHORT R0 deallocate: {e!r}")
        bridge.close()
