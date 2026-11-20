# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The static checks of fused/moe/audit.py over the chip program's option sets, on the mock Galaxy (nothing runs):

    HY4_MOCK=1 run_in_ktree.sh mlpt_audit_mock <this file>

Per option set the program is compiled, then: one producer and one consumer per circular buffer and core
(cb_audit), and for every union size from 0 to the largest (with no plain slot, with the program's, and with every
slot plain; released or not) each compute kernel is fed what it waits for (feed_audit; router_feed_audit).
Log lines start with HY4_MLPT."""

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.moe import audit
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import MOCK, RoutedExperts

E = 256
BASE = dict(router=True, num_experts=E, n_plain=1, plain_id0=E, plain_terms=2, router_candidates=True, mode="rect", down_per_bank=4)
OPTIONS = {
    "base": {},
    "p02": dict(fidelity="p02"),
    "launch": dict(stream_rt=True, bias_rt=True),
    "mask": dict(row_mask=True),
    "root": dict(gate_up_per_bank=4),  # (the MLP program's root chip)
    "given": dict(router=False, n_plain=0),
    "fcw": dict(fin_count="write"),
    "relay": dict(fin_count="relay"),
    "relay_given": dict(fin_count="relay", router=False, n_plain=0),
    "hifi4": dict(router_mm="hifi4"),
    "plain4": dict(router_mm="hifi4_plain"),
    "prefetch": dict(router_prefetch=144),
    "rows": dict(router_rows=True),
    "cut2": dict(router_mm="hifi4_plain", router_prefetch=144, router_rows=True, router_cut2=True),
    "router": dict(router_mm="hifi4_plain", router_prefetch=144, router_rows=True),
    "router_launch": dict(router_mm="hifi4_plain", router_prefetch=144, router_rows=True, stream_rt=True, bias_rt=True, row_mask=True),
}


@pytest.mark.parametrize("name", list(OPTIONS))
def test_audit(device, name):
    if not MOCK:
        pytest.skip("the mock's static checks")
    kwargs = dict(BASE, **OPTIONS[name])
    op = RoutedExperts(device, L.tp_share(32), **kwargs)
    w_gu = L.to_device_stream(device, torch.zeros(64, 256))
    w_dn = L.to_device_stream(device, torch.zeros(64, 256))
    if op.router:
        op.set_router(torch.eye(E, L.HIDDEN), torch.zeros(E))
    op(w_gu, w_dn)  # compiles
    desc, _ = op.descriptor(w_gu, w_dn)
    rows = audit.cb_audit(desc)
    feeds = 0
    for U in range(op.max_slots + 1):
        for n_plain in sorted({0, min(U, op.n_plain), U}):
            for released in (True, False):
                feeds += len(audit.feed_audit(op, U, n_plain, released))
    if op.router:
        for arrived in (True, False):
            feeds += len(audit.router_feed_audit(op, arrived))
    one = audit.feed_audit(op, 1, 1)
    logger.info(
        f"HY4_MLPT audit {name}: {len(desc.kernels)} kernels, {len(rows)} (core, buffer) rows, each with one producer and "
        f"one consumer; {feeds} feed rows over unions of 0..{op.max_slots}, all fed as consumed; the union of the plain "
        f"slot alone (U = 1): {[r for r in one if r[3] or r[4]]}"
    )
