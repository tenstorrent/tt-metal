# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The static checks of fused/moe/audit.py over the chip program's option sets, on the mock Galaxy (nothing runs):

    TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_galaxy.yaml> pytest <this file>

Per option set the program is compiled, then: one producer and one consumer per circular buffer and core
(cb_audit), and for every union size from 0 to the largest (with no plain slot, with the program's, and with every
slot plain; released or not) each compute kernel is fed what it waits for (feed_audit; router_feed_audit).
Log lines start with HY4_MLPT."""

import os

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.moe import audit
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import MOCK, RoutedExperts

E = 256
BASE = dict(
    router=True,
    num_experts=E,
    n_plain=1,
    plain_id0=E,
    plain_terms=2,
    router_candidates=True,
    mode="rect",
    down_per_bank=4,
)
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
    "router_launch": dict(
        router_mm="hifi4_plain", router_prefetch=144, router_rows=True, stream_rt=True, bias_rt=True, row_mask=True
    ),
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


def test_fidelity_handover(device):
    """Mock only: what differs between the custom_mm and the p02 build of the same option set, kernel by kernel and
    circular buffer by circular buffer: the hand-over the relay copies and counts (a slot's P activation tiles, their
    format and addresses, the units per slot) must not depend on the expert matmuls' fidelity."""
    if not MOCK:
        pytest.skip("the mock's static checks")
    from pathlib import Path

    import ttnn

    opts = dict(
        BASE,
        row_mask=True,
        fin_count="relay",
        router_mm="hifi4_plain",
        router_prefetch=144,
        router_rows=True,
        router_cut2=True,
    )
    built = {}
    for fid in ("custom_mm", "p02"):
        os.environ[
            "HY4_MOE_ALLOW_MASK_CUT2"
        ] = "1"  # (the set that stalls, built on the mock only: it is what is compared)
        try:
            op = RoutedExperts(device, L.tp_share(32), fidelity=fid, **opts)
        finally:
            os.environ.pop("HY4_MOE_ALLOW_MASK_CUT2", None)
        w_gu = L.to_device_stream(device, torch.zeros(64, 256))
        w_dn = L.to_device_stream(device, torch.zeros(64, 256))
        op.set_router(torch.eye(E, L.HIDDEN), torch.zeros(E))
        desc, _ = op.descriptor(w_gu, w_dn)
        base = {
            "sync": op.sync.buffer_address(),
            "rowbuf": op.rowbuf.buffer_address(),
            "rows": op.rows.buffer_address(),
        }
        for name in ("x", "out", "meta", "status", "scores", "bias", "picks", "cand"):
            base[name] = getattr(op, name).buffer_address()
        kernels = {}
        for k in desc.kernels:
            cores = sorted((c.x, c.y) for c in ttnn.corerange_to_cores(k.core_ranges))
            # (addresses of this instance's own tensors as names, so that two instances can be compared)
            sub = lambda v: next((n for n, a in base.items() if int(v) == a), int(v))
            defs = sorted((d[0], next((n for n, a in base.items() if d[1] == f"{a}u"), d[1])) for d in k.defines)
            kernels.setdefault(Path(str(k.kernel_source)).name, []).append(
                (cores, [sub(v) for v in k.compile_time_args], defs)
            )
        cbs = sorted(
            (
                f.buffer_index,
                cb.total_size,
                f.page_size,
                tuple(sorted((c.x, c.y) for c in ttnn.corerange_to_cores(cb.core_ranges))),
            )
            for cb in desc.cbs
            for f in cb.format_descriptors
        )
        built[fid] = (
            kernels,
            cbs,
            dict(NF=op.NF, P=op.share.P, S=op.share.S, max_slots=op.max_slots, relay=op._relay_defines()),
        )
    (ka, ca, pa), (kb, cb_, pb) = built["custom_mm"], built["p02"]
    only_a, only_b = sorted(set(ka) - set(kb)), sorted(set(kb) - set(ka))
    differ = sorted(n for n in set(ka) & set(kb) if ka[n] != kb[n])
    logger.info(
        f"HY4_MLPT fidelity hand-over: kernels only in the custom_mm build {only_a}, only in the p02 build {only_b}; kernels "
        f"in both whose cores, compile-time arguments or defines differ: {differ}; circular buffers (id, bytes, page, "
        f"cores; the formats are set by the same calls) equal: {ca == cb_}; relay constants {pa} / {pb}"
    )
    assert only_a == ["down_compute.cpp", "gate_up_compute.cpp"] and only_b == [
        "down_compute_hifi.cpp",
        "gate_up_compute_hifi.cpp",
    ]
    assert not differ and ca == cb_ and pa == pb
    for a, b in (("gate_up_compute.cpp", "gate_up_compute_hifi.cpp"), ("down_compute.cpp", "down_compute_hifi.cpp")):
        (cores_a, ct_a, _), (cores_b, ct_b, _) = ka[a][0], kb[b][0]
        assert cores_a == cores_b and ct_a == ct_b, (a, ct_a, ct_b)
    logger.info(
        "HY4_MLPT fidelity hand-over: the two matmul kernels of each build run on the same cores with the same compile-time arguments"
    )


def test_layout(device):
    """Mock only: the L1 address ranges of every tensor of the chip program, for the option set that stalls (row_mask
    with router_cut2) next to the same set without the mask and without cut2: what the mask word becomes the
    neighbour of, and what moves."""
    if not MOCK:
        pytest.skip("the mock: a listing")
    import os

    import ttnn

    router = dict(router_mm="hifi4_plain", router_prefetch=144, router_rows=True)
    sets = {
        "relay + router + cut2 (passes, mlpt_b2a)": dict(router, router_cut2=True, fin_count="relay"),
        "mask + relay + router (passes, mlpt_scores_all)": dict(router, fin_count="relay", row_mask=True),
        "mask + relay + router + cut2 (stalls)": dict(router, router_cut2=True, fin_count="relay", row_mask=True),
    }
    os.environ["HY4_MOE_ALLOW_MASK_CUT2"] = "1"  # (built, never run: this is the mock)
    try:
        view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
        logger.info(f"HY4_LAYOUT L1 per core: {view.total_bytes_per_bank} B")
        for label, opts in sets.items():
            before = ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_allocated_per_bank
            op = RoutedExperts(device, L.tp_share(32), **dict(BASE, **opts))
            names = ["sync", "rowbuf", "x", "out", "meta", "status", "scores", "bias", "picks", "cand"] + (
                ["rows"] if op.row_mask else []
            )
            size = lambda t: t.volume() * {ttnn.bfloat16: 2, ttnn.uint16: 2}.get(t.dtype, 4)
            rows = []
            for n in names:
                t = getattr(op, n)
                per_core = (
                    size(t) // (op.placement.grid[0] * op.placement.grid[1]) if n in ("sync", "rowbuf") else size(t)
                )
                rows.append((t.buffer_address(), t.buffer_address() + per_core, n))
            rows.sort()
            after = ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_allocated_per_bank
            gaps = [(rows[i + 1][0] - rows[i][1], rows[i][2], rows[i + 1][2]) for i in range(len(rows) - 1)]
            logger.info(
                f"HY4_LAYOUT {label}: tensors (address, end, name; hub tensors live on the hub core, sync and rowbuf on every "
                f"core) {[(hex(a), hex(b), n) for a, b, n in rows]}; gaps between neighbours {gaps}; L1 address space taken "
                f"{after - before} B; lowest tensor address {rows[0][0]:#x} = {rows[0][0]}"
            )
            w_gu = L.to_device_stream(device, torch.zeros(64, 256))
            w_dn = L.to_device_stream(device, torch.zeros(64, 256))
            op.set_router(torch.eye(E, L.HIDDEN), torch.zeros(E))
            desc, _ = op.descriptor(w_gu, w_dn)
            per = {}
            for cb in desc.cbs:
                for c in ttnn.corerange_to_cores(cb.core_ranges):
                    per[(c.x, c.y)] = per.get((c.x, c.y), 0) + cb.total_size
            roles = {
                "router": op.r_cores[0],
                "hub": op.hub,
                "finisher": op.fin[0],
                "gate|up": op.all_g[0],
                "down": op.all_d[0],
            }
            logger.info(
                f"HY4_LAYOUT {label}: circular buffers per core role, B: { {k: per[(c.x, c.y)] for k, c in roles.items()} }"
            )
            for n in names:
                ttnn.deallocate(getattr(op, n))
    finally:
        os.environ.pop("HY4_MOE_ALLOW_MASK_CUT2", None)
