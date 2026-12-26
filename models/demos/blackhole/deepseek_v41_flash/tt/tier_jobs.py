# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Persist-worker jobs of the write-through (DSV41_TIER_WORKER=1; ``BlockIndex.tier_flush_async`` builds them on the model thread, ``tier_worker.PersistWorker`` runs them).

``BlockJob``: one landed split read of up to ``async_blocks`` blocks of one mesh row -> ``TierStore.demote_block`` for each (from the job's own host bytes), then the halo records the tier lacks are
handed back to the index (one halo job per record: ``BlockIndex.tier_halo_defer``), the others finish. ``HaloJob``: one halo record. A block stays pinned (``tpin`` / halo pins) until its last record
landed (``BlockIndex.tier_item_done``) or the job was aborted (``tier_requeue``). Everything here runs on the worker thread: only ``@_locked`` index methods and the (locked) tier store are touched.
"""

import time

from models.demos.blackhole.deepseek_v41_flash.tt import tier_io as TIO


class BlockJob:
    def __init__(self, ix, tier, items, dup, need, ar, gen, hwant=None):
        self.hwant = hwant  # (TierDemand, kind): a halo record read in the same ids upload / events as the blocks
        self.ix, self.tier, self.items, self.dup, self.need, self.ar, self.gen = (
            ix,
            tier,
            items,
            set(dup),
            need,
            ar,
            gen,
        )
        self.name = f"blocks{len(items)}"
        self.finished = set()
        self.t_enq = time.perf_counter()

    def wait(self, timeout):
        return True if self.ar is None else self.ar.wait(timeout)

    def commit(self):
        ix, tier, c_ = self.ix, self.tier, self.ix.counters
        t0 = time.perf_counter()
        blocks = self.ar.blocks() if self.ar is not None else []
        jio = TIO.JobIO(blocks={d.digest: b for d, b in zip(self.need, blocks)})
        n = 0
        for d in self.items:
            ok = False
            if (
                ix.tier_gen != self.gen
            ):  # (a wipe since the read was enqueued: nothing is written, the pins are given back)
                c_["tier_flush_wiped"] += 1
                self._finish(d, False)
                continue
            try:
                ok = d.digest in self.dup or tier.demote_block(
                    jio, d.digest, parent=d.parent, idx=d.idx, tip=d.tip, b_zone=d.b_zone
                )
            except (
                Exception
            ):  # noqa: BLE001 - a failed read-back is a block the tier lacks (a miss later), never an error here
                ok = False
            if not ok:
                c_["tier_demote_fail"] += 1
                self._finish(d, False)
                continue
            n += 1
            kinds = [
                k for k, slot in (("a", d.loc.halo_a), ("b", d.loc.halo_b)) if slot >= 0 and not tier.has(k, d.digest)
            ]
            if kinds:
                self.finished.add(d.digest)  # (the halo wants own the pin now)
                ix.tier_halo_defer(d, kinds)
            else:
                self._finish(d, True)
        c_["tier_demoted"] += n
        if self.hwant is not None:
            self._commit_halo()
        c_["tier_us_blocks"] = c_.get("tier_us_blocks", 0) + int(1e6 * (time.perf_counter() - t0))
        c_["tier_worker_jobs"] += 1
        if ix.tier_gen != self.gen:
            tier.wipe()
            c_["tier_flush_wiped"] += 1

    def _commit_halo(self):
        d, kind = self.hwant
        ix, c_ = self.ix, self.ix.counters
        self.hwant = None
        ok = False
        if ix.tier_gen == self.gen:
            try:
                ok = self.tier.demote_halo(
                    TIO.JobIO(halos={(kind, d.digest): self.ar.halo()}), kind, d.digest, b_zone=d.b_zone
                )
            except Exception:  # noqa: BLE001
                ok = False
            c_["tier_demote_halos" if ok else "tier_demote_fail"] += 1
        c_["tier_worker_halo_jobs"] += 1
        ix.tier_halo_landed(d, kind)

    def _finish(self, d, ok):
        self.finished.add(d.digest)
        self.ix.tier_item_done(d, ok)

    def abort(self, why):
        if self.ar is not None:
            self.ar.abort(why)
        self.ix.counters["tier_worker_aborted"] += 1
        if self.hwant is not None:  # (given up: the block finishes without that record)
            d, kind = self.hwant
            self.hwant = None
            self.ix.tier_halo_landed(d, kind)
        self.ix.tier_requeue([d for d in self.items if d.digest not in self.finished])


class HaloJob:
    def __init__(self, ix, tier, d, kind, ar, gen):
        self.ix, self.tier, self.d, self.kind, self.ar, self.gen = ix, tier, d, kind, ar, gen
        self.name = f"halo-{kind}"
        self.t_enq = time.perf_counter()

    def wait(self, timeout):
        return self.ar.wait(timeout)

    def commit(self):
        ix, tier, d, c_ = self.ix, self.tier, self.d, self.ix.counters
        t0 = time.perf_counter()
        ok = False
        if ix.tier_gen != self.gen:
            ix.tier_halo_landed(d, self.kind)
            return
        try:
            ok = tier.demote_halo(
                TIO.JobIO(halos={(self.kind, d.digest): self.ar.halo()}), self.kind, d.digest, b_zone=d.b_zone
            )
        except Exception:  # noqa: BLE001
            ok = False
        c_["tier_demote_halos" if ok else "tier_demote_fail"] += 1
        c_["tier_us_halos"] = c_.get("tier_us_halos", 0) + int(1e6 * (time.perf_counter() - t0))
        c_["tier_worker_halo_jobs"] += 1
        ix.tier_halo_landed(d, self.kind)
        if ix.tier_gen != self.gen:
            tier.wipe()
            c_["tier_flush_wiped"] += 1

    def abort(self, why):
        self.ar.abort(why)
        self.ix.counters["tier_worker_aborted"] += 1
        self.ix.tier_halo_landed(
            self.d, self.kind
        )  # (the record is given up: the block finishes without it; a later queue entry may bring it)
