# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""An iHC site's data fetched by ANOTHER program than the one whose site reads them (kernels/site_fetch.cpp).

fused/ihc_site reads a site's data (the constants page, the norm's weight, fn^T: 212,992 B a site core at 16
cores) from the DRAM table at the start of the program that runs the site: 15 to 16 us of the 35 us the MLP
program's site takes, on the pass's critical path. Its chain (IhcSite.set_chain) takes that off the attention's
site: the MLP program's site reader fetches the next attention site into a range of the arena when its own work is
done, and P1 reads it there. The MLP program's own site cannot get the same from the arena: its data would have to
wait on the site cores across P2, where those cores' arena copies are P2's (merge cores: 94 KB free; reduce cores:
12 KB).

What this module uses instead is the site cores' PROGRAM-BUFFER space. A program's own circular buffers are laid
out from the start of a core's allocatable L1, core range by core range (tt_metal/impl/program/
program_allocation_support.cpp allocate_dfb: a buffer starts at the largest end of the buffers before it that share
a core with it), and nothing clears them between programs. On the root's site cores P2's own buffers end at 69,120 B
(merge cores), 24,576 B (reduce cores) or 0, while the MLP program's reach 783,744 B there: so the L1 where the MLP
program lays its site's three data buffers is touched by nothing in P2 on those cores. A fetch that rides in P2
writes the data there; the MLP program then declares the three buffers at the same place as program buffers and
its site runs in fused/ihc_site's resident form (IhcSite.program(resident=True): the buffers are presented as they
are, nothing is read). No tensor, no arena range, no L1 that anything else could have.

    cb_ends(program)            where the program-allocated buffers end on each core (the host's rule)
    SiteFetch.append_riding     the fetch inside another program's per-chip descriptor (P2 on the root): a scratch
                                buffer, a pad and a placeholder that put "the site's data" at a given offset of
                                the site cores' buffer space, and the kernel on the cores named: each fetches its
                                own data and relays those of a site core whose processors are both taken
    SiteFetch.append_relay      a fetch to an L1 ADDRESS on the site cores, by cores that are not site cores (the
                                next attention site into the chain's arena range, inside the MLP program: what
                                the MLP site reader's tail did before the site became resident)
    SiteFetch.own_descriptor    the fetch as a program of its own on the site cores (tests; a step's first MLP)
    SiteFetch.append_pad        the padded kernel of append_riding without a job (a P2 whose MLP site needs no fetch:
                                the group that sets P2's entry in the root's launch ring stays)
    place_tail                  the two buffers of a site program's tail (IhcSite.program(terms="resident")) as one
                                program buffer at the fn^T pages of "the site's data at an offset": what a P1 whose
                                site computes the MLP site's terms declares
"""

from __future__ import annotations

from pathlib import Path

import ttnn

KERNEL = str(Path(__file__).parent / "kernels" / "site_fetch.cpp")
KERNEL_PAD = str(Path(__file__).parent / "kernels" / "site_fetch_pad.cpp")  # (the same text, for the padded cores)
PAGE = 4096
SELF = 0xFFFFFFFF
NO_CB = 0xFFFFFFFF
DEAD_SEM = 3  # + the site's sem_base: the relay cores' semaphore of the site cores' hand-over counts (0..2: the site's)
CYCLES_PER_US = 1350


def cb_ends(prog) -> dict:
    """{(x, y): where the program-allocated circular buffers end on the core, bytes above the start of its
    allocatable L1} for a ProgramDescriptor, tensor-backed buffers aside: a buffer starts at the largest end of the
    cores it is on."""
    end = {}
    for cb in prog.cbs:
        backed = cb.has_buffer() if callable(cb.has_buffer) else cb.has_buffer
        if backed:
            continue
        cores = [(c.x, c.y) for c in ttnn.corerange_to_cores(cb.core_ranges)]
        at = max((end.get(c, 0) for c in cores), default=0)
        for c in cores:
            end[c] = at + cb.total_size
    return end


def core_set(cores):
    out = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*cores[0]), ttnn.CoreCoord(*cores[0]))])
    for c in cores[1:]:
        out = out.merge(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))]))
    return out


def free_cb(prog, cores, count=1, start=28) -> list:
    """``count`` circular-buffer indices from ``start`` on that no buffer of the program has on any of ``cores``."""
    cores = {tuple(c) for c in cores}
    used = set()
    for cb in prog.cbs:
        if cores & {(c.x, c.y) for c in ttnn.corerange_to_cores(cb.core_ranges)}:
            used |= {int(f.buffer_index) for f in cb.format_descriptors}
    out = [i for i in range(start, 64) if i not in used][:count]
    assert len(out) == count, f"no {count} free buffer indices on {sorted(cores)}"
    return out


def place_tail(desc, site, offset) -> None:
    """``desc`` (a per-chip program, complete: nothing may be added to the site cores' buffers after this) has a
    site program with terms="resident" (fused/ihc_site op.py: its tail's input and output buffers, cb_base + 11 and
    + 12, named over a tensor range): the two become ONE program buffer with both indices, placed where the fn^T
    pages of a site's data lie when those data start at ``offset`` of the site cores' program-buffer space (a pad
    from where the cores' own buffers end). The constants page and the norm's weight before them are not declared:
    this program does not touch them."""
    cores = [(c.x, c.y) for c in site.cores]
    ids = (site.cb_base + 11, site.cb_base + 12)
    by_id = {int(cb.format_descriptors[0].buffer_index): cb for cb in desc.cbs}
    w_bytes = 4 * site.px * PAGE
    assert all(i in by_id and by_id[i].total_size == w_bytes for i in ids), "no tail buffers in this program"
    formats = [by_id[i].format_descriptors[0] for i in ids]
    desc.cbs = [cb for cb in desc.cbs if int(cb.format_descriptors[0].buffer_index) not in ids]
    end = cb_ends(desc)
    top = max(end.get(c, 0) for c in cores)
    start = offset + (1 + site.py) * PAGE
    assert top <= start and (start - top) % 16 == 0, (
        f"the site cores' buffers of this program end at {top} B: the next site's fn^T pages cannot be at {start} B"
    )
    cbs = []
    if start > top:
        pad_id = [i for i in free_cb(desc, cores, 3) if i not in ids][0]
        cbs.append(plain_cb(pad_id, cores, start - top))
    cbs.append(ttnn.CBDescriptor(total_size=w_bytes, core_ranges=site.grid, format_descriptors=formats))
    desc.cbs = list(desc.cbs) + cbs


def plain_cb(index, cores, nbytes, page=None):
    """A program-allocated buffer of ``nbytes`` on ``cores`` (one page unless ``page`` is given)."""
    assert nbytes > 0 and nbytes % 16 == 0, nbytes
    fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=page or nbytes)
    return ttnn.CBDescriptor(total_size=nbytes, core_ranges=core_set(sorted(cores)), format_descriptors=[fmt])


class SiteFetch:
    """The fetch of sites of ``table`` (IhcSite.site_table with gammas: the paged table) for ``site``'s cores.
    chunk: pages a relay moves at a time (its scratch is two chunks)."""

    def __init__(self, mesh_device, site, table, chunk=4):
        assert table.gamma is not None and not getattr(table, "stream", False), "the paged table with the norms' weights"
        assert site.sfpu_proj, "fn^T as fp32 pages (the SFPU projection)"
        self.mesh, self.site, self.table, self.chunk = mesh_device, site, table, int(chunk)
        self.K, self.py, self.w_pages = site.K, site.py, 4 * site.px
        self.pages = 1 + self.py + self.w_pages
        self.run_bytes = self.pages * PAGE
        assert self.run_bytes == site.chain_bytes()
        self.cores = [(c.x, c.y) for c in site.cores]
        self.ct = (
            list(ttnn.TensorAccessorArgs(table.w).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(table.const).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(table.gamma).get_compile_time_args())
        )

    # ------------------------------------------------------------------------------------------ pieces
    def job(self, index, k, dst, relay=False, aligned=True):
        """Site ``index``'s data of site core ``k`` to ``dst`` (an address, or an offset from the kernel's base
        buffer) on that core; relay: another core fetches and writes them on. aligned=False: the caller has
        checked the destination's alignment against the scratch itself."""
        table, site = self.table, self.site
        assert 0 <= index < table.sites and 0 <= k < self.K, (index, k)
        fn_pages = 4 * site.C // 32  # fn^T pages of one site
        g_pages = site.C // 4 // 32  # the norm weight's pages of one site
        copies = getattr(table, "const_copies", 1)
        target = SELF
        if relay:
            noc = site.noc[k]
            target = noc.x | (noc.y << 16)
        assert dst % 64 == 0 or not aligned, dst
        return [
            target,
            int(dst),
            index * copies + (k if copies > 1 else 0),
            index * g_pages + k * self.py,
            index * fn_pages + k * self.w_pages,
        ]

    def kernel(
        self, jobs, hold_us=0.0, scratch_cb=None, base_cb=None, stamps=None, check=None, done=None, pad=0, after=None
    ):
        """The kernel on the cores of ``jobs`` {(x, y): [job, ...]} (the first data-movement processor, NoC 0).
        scratch_cb: the index of a buffer of two chunks on those cores (needed with a relay job). base_cb: the index
        of a buffer on those cores whose address every job's destination is an offset from (None: the destinations
        are addresses). stamps: an L1 address of 4 words on those cores (measurement). check: a ProgramDescriptor
        whose kernels must leave that processor free on those cores. after: (semaphore id, {(x, y): the six
        arguments of kernels/site_fetch.cpp HY4_SITE_FETCH_AFTER}) (append_relay(after=))."""
        cores = sorted(jobs)
        if check is not None:
            for kernel in check.kernels:
                cfg = kernel.config
                taken = isinstance(cfg, ttnn.WriterConfigDescriptor) or (
                    isinstance(cfg, ttnn.DataMovementConfigDescriptor)
                    and cfg.processor == ttnn.DataMovementProcessor.RISCV_0
                )
                if taken:
                    on = {(c.x, c.y) for c in ttnn.corerange_to_cores(kernel.core_ranges)} & set(cores)
                    assert not on, f"{Path(str(kernel.kernel_source)).name} has the first processor of {sorted(on)}"
        rt = ttnn.RuntimeArgs()
        table = self.table
        for core in cores:
            mine = jobs[core]
            assert scratch_cb is not None or all(j[0] == SELF for j in mine), "a relay job needs the scratch"
            rt[core[0]][core[1]] = [
                int(hold_us * CYCLES_PER_US),
                table.w.buffer_address(),
                table.const.buffer_address(),
                table.gamma.buffer_address(),
                self.py,
                self.w_pages,
                NO_CB if scratch_cb is None else int(scratch_cb),
                self.chunk,
                NO_CB if base_cb is None else int(base_cb),
                len(mine),
            ] + [v for j in mine for v in j] + ([int(v) for v in after[1][core]] if after else [])
        return ttnn.KernelDescriptor(
            kernel_source=KERNEL_PAD if pad else KERNEL,
            core_ranges=core_set(cores),
            compile_time_args=self.ct,
            runtime_args=rt,
            defines=([("HY4_SITE_FETCH_STAMPS", f"{int(stamps)}u")] if stamps else [])
            # (done: a semaphore id of the site cores: every relay job adds 0x10000 to it on its site core when the
            # job's last write has landed: fused/ihc_site HY4_IHC_TERMS == 2 waits for it)
            + ([("HY4_SITE_FETCH_DONE", f"{int(done)}u")] if done is not None else [])
            + ([("HY4_SITE_FETCH_AFTER", f"{int(after[0])}u")] if after else [])
            # (the number of jobs is the number of runtime arguments: two programs that differ in it must not be one
            # entry of the generic op's program cache, which does not look at runtime arguments)
            + ([("HY4_SITE_FETCH_AFTER_JOBS", str(max(len(j) for j in jobs.values())))] if after else [])
            + ([("HY4_SITE_FETCH_PAD", str(int(pad)))] if pad else []),
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )

    def io(self):
        t = self.table
        return [t.w, t.const, t.gamma]

    # ------------------------------------------------------------------------------------------ forms
    def append_riding(self, desc, index, offset, fetchers, hold_us=0.0, stamps=None):
        """The fetch of site ``index`` inside the per-chip program ``desc`` (the chip that has the site cores), its
        data at ``offset`` of the site cores' program-buffer space: what a later program's three resident buffers,
        declared at that offset, hold when it starts.

        fetchers: {a site core with a free first processor: the site cores whose data it fetches} (itself: straight
        to its place; another: through its scratch). Appended, in this order: a scratch of two chunks on the fetchers
        that relay, a pad over all site cores from where their buffers (and the scratch) end up to ``offset``, the
        placeholder of the site's bytes over all site cores, the kernel. Returns the io tensors to add."""
        site_cores = self.cores
        fetchers = {tuple(c): [tuple(t) for t in ts] for c, ts in fetchers.items()}
        assert sorted(t for ts in fetchers.values() for t in ts) == sorted(site_cores), "every site core once"
        relays = sorted(c for c, ts in fetchers.items() if any(t != c for t in ts))
        cbs = []
        end = cb_ends(desc)
        ids = free_cb(desc, site_cores, 3)
        scratch_cb = None
        if relays:
            scratch_cb = ids[0]
            at = max(end.get(c, 0) for c in relays)
            cbs.append(plain_cb(scratch_cb, relays, 2 * self.chunk * PAGE, PAGE))
            for c in relays:
                end[c] = at + 2 * self.chunk * PAGE
        top = max(end.get(c, 0) for c in site_cores)
        assert top <= offset and (offset - top) % 16 == 0, (
            f"the site cores' buffers of this program end at {top} B: the site's data cannot be at {offset} B"
        )
        if offset > top:
            cbs.append(plain_cb(ids[1], site_cores, offset - top))
        cbs.append(plain_cb(ids[2], site_cores, self.run_bytes, PAGE))
        jobs = {
            c: [self.job(index, site_cores.index(t), 0, relay=t != c) for t in sorted(ts, key=lambda t: t != c)]
            for c, ts in fetchers.items()
        }
        # (HY4_SITE_PAD_P2, bytes: the riding fetch's text padded on the fetchers that carry NO other kernel in this
        # program: that kernel group is then the fetch alone, one variant, of a size this line fixes: the size of
        # P2's entry in the root's launch ring. The fetchers with other kernels run the unpadded text.)
        import os

        pad = int(os.environ.get("HY4_SITE_PAD_P2", "0"))
        busy = {(c.x, c.y) for k in desc.kernels for c in ttnn.corerange_to_cores(k.core_ranges)}
        alone = {c: j for c, j in jobs.items() if c not in busy}
        if pad and alone and len(alone) < len(jobs):
            rest = {c: j for c, j in jobs.items() if c not in alone}
            kernels = [
                self.kernel(alone, hold_us, scratch_cb, ids[2], stamps, check=desc, pad=pad),
                self.kernel(rest, hold_us, scratch_cb, ids[2], stamps, check=desc),
            ]
        else:
            kernels = [self.kernel(jobs, hold_us, scratch_cb, ids[2], stamps, check=desc, pad=pad if alone else 0)]
        desc.cbs = list(desc.cbs) + cbs
        desc.kernels = list(desc.kernels) + kernels
        return self.io()

    def append_relay(self, desc, index, address, relays, hold_us=0.0, stamps=None, done=None, after=None):
        """The fetch of site ``index`` to the L1 address ``address`` of every site core, by ``relays`` (cores of the
        chip that are not site cores and have a free first processor in ``desc``; the site cores are dealt out to
        them in order). Appended: their scratch, the kernel. Returns the io tensors to add.

        after (kernels/site_fetch.cpp HY4_SITE_FETCH_AFTER): dict(index, offset, sem, root, status, limit): behind
        those jobs every relay also brings site ``after["index"]``'s data of its site cores to ``offset`` of the
        site cores' program-buffer space (the place of this program's own resident site), once each of those site
        cores has counted itself in the relay's semaphore ``sem`` (dead_semaphore declares it; the site program is
        built with IhcSite.program(dead=): its x is handed over, its resident data are dead); a wait of ``limit``
        polls that runs out leaves a code in the word at ``status`` of core ``root`` (NoC x | y << 16) and the
        place as it was."""
        relays = [tuple(c) for c in relays]
        assert not set(relays) & set(self.cores) and address % 64 == 0
        ids = free_cb(desc, relays, 2)
        scratch_cb = ids[0]
        per = -(-self.K // len(relays))
        mine = {c: range(i * per, min(self.K, (i + 1) * per)) for i, c in enumerate(relays)}
        mine = {c: ks for c, ks in mine.items() if len(ks)}
        jobs = {c: [self.job(index, k, address, relay=True) for k in ks] for c, ks in mine.items()}
        cbs, after_args = [], None
        # (HY4_SITE_AFTER_WAIT=all: every relay job waits for the site's hand-over, not only the second set)
        import os

        wait_all = os.environ.get("HY4_SITE_AFTER_WAIT", "second") == "all"
        if after is not None:
            # the scratch at one offset x of every relay's program-buffer space, a multiple of 64 B away from the
            # place (a NoC write takes its data at the destination's offset within the word)
            end = cb_ends(desc)
            x = max(end.get(c, 0) for c in mine)
            lead = (after["offset"] - x) % 64
            assert lead % 16 == 0, (after["offset"], x)
            if lead:
                cbs.append(plain_cb(ids[1], sorted(mine), lead))
                x += lead
            after_args = (
                after["sem"],
                {
                    c: [len(jobs[c]), x, after["limit"], after["root"], after["status"], 0 if wait_all else len(jobs[c])]
                    for c in mine
                },
            )
            for c, ks in mine.items():
                if after["index"] is None:  # (no second set: the wait alone, with HY4_SITE_AFTER_WAIT=all)
                    continue
                jobs[c] = jobs[c] + [
                    self.job(after["index"], k, after["offset"], relay=True, aligned=False) for k in ks
                ]
        cbs.append(plain_cb(scratch_cb, sorted(jobs), 2 * self.chunk * PAGE, PAGE))
        kernel = self.kernel(jobs, hold_us, scratch_cb, None, stamps, check=desc, done=done, after=after_args)
        desc.cbs = list(desc.cbs) + cbs
        desc.kernels = list(desc.kernels) + [kernel]
        return self.io()

    def relay_of(self, relays) -> list:
        """The relay core (x, y) of every site core, as append_relay deals them out."""
        relays = [tuple(c) for c in relays]
        per = -(-self.K // len(relays))
        return [relays[k // per] for k in range(self.K)]

    def dead_semaphore(self, desc, relays, sem) -> None:
        """Declare the program semaphore ``sem`` on the relay cores that have site cores (the word the site
        cores' writers count their hand-over in: fused/ihc_site HY4_IHC_DEAD). Every program whose site is built
        with dead= needs it, with or without after-jobs: the count must have a word to land in."""
        cores = sorted(set(self.relay_of(relays)))
        for s in desc.semaphores:
            if int(s.id) == int(sem):
                on = {(c.x, c.y) for c in ttnn.corerange_to_cores(s.core_ranges)} & set(cores)
                assert not on, f"semaphore {sem} is taken on {sorted(on)}"
        desc.semaphores = list(desc.semaphores) + [
            ttnn.SemaphoreDescriptor(int(sem), ttnn.CoreType.WORKER, core_set(cores), 0)
        ]

    def append_pad(self, desc, cores, hold_us=0.0, stamps=None):
        """append_riding's padded kernel alone, without a job, on those of ``cores`` (site cores) that carry no
        kernel in ``desc`` (HY4_SITE_PAD_P2: the same binary as the padded fetch's, so P2's entry in the root's
        launch ring is what it is with the fetch). Nothing if there is no pad or no such core."""
        import os

        pad = int(os.environ.get("HY4_SITE_PAD_P2", "0"))
        busy = {(c.x, c.y) for k in desc.kernels for c in ttnn.corerange_to_cores(k.core_ranges)}
        alone = {tuple(c): [] for c in cores if tuple(c) not in busy}
        if not pad or not alone:
            return []
        desc.kernels = list(desc.kernels) + [self.kernel(alone, hold_us, None, None, stamps, check=desc, pad=pad)]
        return self.io()

    def own_descriptor(self, index, offset, hold_us=0.0, stamps=None):
        """The fetch of site ``index`` as a program of its own on the site cores: (io, ProgramDescriptor). Every site
        core fetches its own data to ``offset`` of its program-buffer space."""
        desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        io = self.append_riding(desc, index, offset, {c: [c] for c in self.cores}, hold_us, stamps)
        return io, desc
