# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DSV41_RFP2_APC_HALO (rf-pstep2, default off): the APC halo record's window rows by the owner-only send.

An APC halo record (tt/p_apc.PoneApc.commit, park_record) asks P's window carry [s - 128, s) of every layer of a part through
pone_wire.halo_rows: store_api.select_carry where the layer's ring holds the rows (a chunk end), else halo_tap.rows -> the window cache's
carry(s) from the pin (the tip tap) -> attention._ring_carry_fixed. Both read the same way: the 192-row ring tilized, all-gathered over
TP then SP (~6 MB into every chip), untilized, reshaped (+ a zero block for the pin path) and the 128 rows picked by an embedding: 5-6
programs and ~140-215 us a layer, 8.6 ms a 5120 cold final with a record (ROOFLINE_P '@ ?', subdev-data a2_b8v1 [M]).

Here the rows move from their owner chips only (snapshot_send.SnapshotSend, P.65's dynamic program, the one P's served snapshots use): s is
a 512-block end, so [s - 128, s) is exactly 4 whole 32-row ring blocks; block b (positions s - 128 + 32 b) goes to rows [32 b, 32 b + 32)
of this layer's batch of a persistent scratch (P's served-slab geometry, which the send's packets need), in natural order, then one page
copy into the [1, 1, 128, 512] bf16 ROW_MAJOR rows the record takes. Data movement only: the bytes are the ring's, as select_carry's
embedding picks them (owner chip's copy; a block every chip holds: each chip's own copy, the same bytes).

Race rules (store_api.snapshot_n_carry, g3d): an owner chip never waits for its receivers, so a batch is written at most once between
two P chunks (a chunk's CCLs are the barrier that keeps every receiver's page copy ahead of the next write); a second ask of a layer in
the same epoch takes the stock path. The scratch is this module's own (never the final carries' snap_scratch).
"""

from __future__ import annotations

import os

WINDOW = 128
BROWS = 32


def mode() -> str:
    """'0' off; '1' one send a layer; '2' one multi-layer send for the asked layers (snapshot_send_ml.SnapshotSendML; '1' where the
    layers' block codes differ); 'check' / 'check2' = '1' / '2' with the stock path too at every ask, compared bit for bit on the host,
    the stock rows kept"""
    m = os.environ.get("DSV41_RFP2_APC_HALO", "0")
    return m if m in ("1", "2", "check", "check2") else "0"


def is_check(m: str) -> bool:
    return m.startswith("check")


def blocks_of(ring, at: int, ring_rows: int):
    """the send's 4 blocks [(kind, ring row)] for positions [at - 128, at) of ``ring`` (WindowRing bookkeeping: own[j] the chip-linear
    owner of block j, None = every chip); None when ``at`` is not 32-aligned, < 128, or the ring does not hold the rows
    """
    at = int(at)
    if at < WINDOW or at % BROWS or not ring.holds(at - WINDOW, at):
        return None
    out = []
    nb = len(ring.own)
    for b in range(WINDOW // BROWS):
        p = at - WINDOW + BROWS * b
        o = ring.own[(p // BROWS) % nb]
        out.append(("local" if o is None else int(o), p % ring_rows))
    return out


def source_ring(wc, at: int, path: str):
    """the WindowRing whose rows the stock path would read for the halo [at - 128, at) of window cache ``wc``, or None (the stock path
    stays: a masked layer, a pending / kept-tail carry, keep none with another writer, a ring that does not hold the rows).
    ``path``: 'select' (pone_wire's select_carry branch: wc.ring holds the rows) or 'tap' (halo_tap.rows -> wc.carry(at)).
    """
    at = int(at)
    ring = getattr(wc, "ring", None)
    if ring is None or at < WINDOW:
        return None
    if getattr(wc, "carry_masked", lambda a: False)(at):
        return None
    if path == "select":
        return ring if ring.holds(at - WINDOW, at) else None
    # (TtWindowCache.carry(at) branch order: pending carry, kept tail, then _ring_carry(at) -> _carry_ring(at))
    pend = getattr(wc, "_pending", None)
    if pend is not None and pend[0] == at:
        return None
    tail = getattr(wc, "_tail", None)
    if tail is not None and tail[0] == at:
        return None
    src = wc._carry_ring(at)
    if not src.holds(at - WINDOW, at):
        return None
    if getattr(wc, "keep", None) == "none" and src.writer is not wc:
        return None
    return src


class HaloSend:
    """the owner-only halo rows of one wire (one P model): the scratch [layers, 1, 128, 512] (served-slab geometry, 5.2 MB a chip at 40
    layers), allocated at boot before rel7's captures."""

    def __init__(self, md, layer_ids):
        from models.demos.deepseek_v41_flash_d_p.tt.served import alloc_served

        self.md = md
        self.k = {int(x): j for j, x in enumerate(layer_ids)}
        self.scratch = alloc_served(md, 512, WINDOW, BROWS, len(self.k), dedup=False)
        self.epoch = None
        self.used = set()
        self.stats = dict(rfp2_halo_send=0, rfp2_halo_stock=0, rfp2_halo_reuse=0, rfp2_halo_same=0, rfp2_halo_diff=0)
        self._ml = None
        if mode() in ("2", "check2"):  # (its global semaphores and table at boot, before rel7's captures)
            self._ml_send()

    def _out(self):
        import ttnn

        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, WINDOW, 512]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.md, ttnn.DRAM_MEMORY_CONFIG
        )

    def try_rows(self, wc, layer: int, at: int, path: str, epoch):
        """layer's halo rows [at - 128, at) by the send -> a new [1, 1, 128, 512] tensor (the caller frees it), or None (stock path)"""
        from models.demos.deepseek_v41_flash_d_p.tt.attention import RING
        from models.demos.deepseek_v41_flash_d_p.tt.page_copy import on as pos_dynamic
        from models.demos.deepseek_v41_flash_d_p.tt.page_copy import page_copy

        if epoch != self.epoch:
            self.epoch, self.used = epoch, set()
        k = self.k.get(int(layer))
        send = getattr(getattr(wc, "tables", None), "snapshot_send", lambda: None)()
        if k is None or send is None or not pos_dynamic():
            self.stats["rfp2_halo_stock"] += 1
            return None
        if k in self.used:
            self.stats["rfp2_halo_reuse"] += 1
            return None
        ring = source_ring(wc, at, path)
        blocks = None if ring is None else blocks_of(ring, at, RING)
        if blocks is None:
            self.stats["rfp2_halo_stock"] += 1
            return None
        self.used.add(k)
        page0 = k * WINDOW
        send(ring.t, self.scratch, page0, blocks)
        out = self._out()
        page_copy(self.scratch, out, page0, 0, WINDOW)
        self.stats["rfp2_halo_send"] += 1
        return out

    def batch(self, wins: dict, layers, at: int, epoch, select) -> dict:
        """mode 2: {layer: rows} of the asked layers the send can serve, by ONE multi-layer send when every served layer has the same
        block pattern (else per layer, try_rows); ``select(wc)`` -> True where pone_wire takes its select_carry branch. Layers left
        out take the per-layer path / the stock path in the caller."""
        from models.demos.deepseek_v41_flash_d_p.tt.attention import RING
        from models.demos.deepseek_v41_flash_d_p.tt.page_copy import on as pos_dynamic
        from models.demos.deepseek_v41_flash_d_p.tt.page_copy import page_copy

        if epoch != self.epoch:
            self.epoch, self.used = epoch, set()
        if not pos_dynamic():
            return {}
        cand = []
        for L in layers:
            wc = wins[int(L)]
            k = self.k.get(int(L))
            if (
                k is None
                or k in self.used
                or getattr(getattr(wc, "tables", None), "snapshot_send", lambda: None)() is None
            ):
                continue
            ring = source_ring(wc, at, "select" if select(wc) else "tap")
            blocks = None if ring is None else blocks_of(ring, at, RING)
            if blocks is not None:
                cand.append((int(L), k, ring, blocks))
        if len(cand) < 2:
            return {}
        pat = cand[0][3]
        cand = [x for x in cand if x[3] == pat]
        if len(cand) < 2:
            return {}
        ml = self._ml_send()
        ml([x[2].t for x in cand], self.scratch, [x[1] * WINDOW for x in cand], pat)
        out = {}
        for L, k, _, _ in cand:
            self.used.add(k)
            o = self._out()
            page_copy(self.scratch, o, k * WINDOW, 0, WINDOW)
            out[L] = o
        self.stats["rfp2_halo_ml"] = self.stats.get("rfp2_halo_ml", 0) + 1
        self.stats["rfp2_halo_send"] += len(out)
        return out

    def _ml_send(self):
        if self._ml is None:
            from models.demos.deepseek_v41_flash_d_p.tt.snapshot_send_ml import SnapshotSendML

            self._ml = SnapshotSendML(self.md, len(self.k))
        return self._ml

    def warm(self, wc):
        """build the send into the scratch's geometry and the scratch -> rows page copy before rel7's captures (junk rows, freed)"""
        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt.page_copy import page_copy

        send = getattr(getattr(wc, "tables", None), "snapshot_send", lambda: None)()
        if send is None or getattr(wc, "ring", None) is None:
            return False
        send(wc.ring.t, self.scratch, 0, [("local", 0), ("local", 32), ("local", 64), ("local", 96)])
        out = self._out()
        page_copy(self.scratch, out, 0, 0, WINDOW)
        ttnn.deallocate(out)
        if mode() in (
            "2",
            "check2",
        ):  # (the multi-layer program: its semaphores + table at boot, built before rel7's captures)
            self._ml_send()(
                [wc.ring.t, wc.ring.t],
                self.scratch,
                [0, WINDOW],
                [("local", 0), ("local", 32), ("local", 64), ("local", 96)],
            )
        self.epoch, self.used = None, set()
        return True

    def check(self, layer, at, rows, ref):
        """every chip's rows of both paths, bit for bit (host)"""
        import torch

        import ttnn

        a = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(rows)]
        b = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(ref)]
        same = len(a) == len(b) and all(
            x.shape == y.shape and bool(torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16)))
            for x, y in zip(a, b)
        )
        key = "rfp2_halo_same" if same else "rfp2_halo_diff"
        self.stats[key] += 1
        if not same and self.stats[key] <= 16:
            bad = [i for i, (x, y) in enumerate(zip(a, b)) if not torch.equal(x.view(torch.int16), y.view(torch.int16))]
            print(f"RFP2 halo check DIFF layer {layer} at {at} chips {bad[:8]}", flush=True)
        n = self.stats["rfp2_halo_same"] + self.stats["rfp2_halo_diff"]
        if n % 200 == 1:
            print(
                f"RFP2 halo check same {self.stats['rfp2_halo_same']} diff {self.stats['rfp2_halo_diff']}", flush=True
            )
        return same
