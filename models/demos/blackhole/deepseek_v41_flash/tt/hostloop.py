# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-loop levers on the chain between the end of the drafter (trace B2) and the next verify's first trace part, where the device idles.
Each is bit-exact (same values on the device, same tokens) and default off.

    DSV41_HOSTLOOP_PREWAIT=1   the page growth and page-table upload of the next verify (for the widest block any k can take) run before the
                               host waits for B2 (decode_forward), so the round's own _ensure finds the pages there
    DSV41_HOSTLOOP_TABLE=1     the host page table is kept between uploads; a user's row is rebuilt only when its page list changed
    DSV41_HOSTLOOP_FILL=1      the drafts go into the verify block with one indexed copy per draft count instead of one per row
    DSV41_HOSTLOOP_PARSE=1     the drafter's read-back (drafts | confidences of every mesh row) is unpacked with numpy views instead of torch ops
    DSV41_HOSTLOOP_PREFEED=1   the next block's ctrl is written before the host waits for B2 (every k the lazy offer can choose, the drafts
                               copied on the device from B2's pack), and part 0 is enqueued right after the k choice (DESIGN 6.3 a)
    DSV41_HOSTLOOP_KLAG=1      (with PREFEED) k chosen at decode_forward entry from the last confidences already read: one block, part 0
                               enqueued before the wait; changes the k sequence (DESIGN 6.3 b)
    DSV41_HOSTLOOP_VPRE=1      the verify block's rows (tokens, positions, force, spec2 counts) are written with one indexed copy each instead
                               of one torch op per row, the lazy valid counts trimmed inline, and the drafts go in as with FILL
    DSV41_HOSTLOOP_PREFEED_KS=last|all   feed only the k chosen last round (default; another choice takes the stock path) or every k
    DSV41_HOSTLOOP_PREFEED_CHECK=N       every N-th fed round, read the device's block back and compare it with the host's (log line)
    DSV41_HOSTLOOP_SWITCH_SET=a,b        the switch file below drives only these flags (the others keep their env value)
    DSV41_HOSTLOOP_SWITCH_M=f            the switch file of the model's flags only (the plugin reads DSV41_HOSTLOOP_SWITCH alone)
    DSV41_HOSTLOOP_SWITCH=f    a file whose first byte switches all of them at run time ('1' on, else off; re-read at most every 0.5 s; the
                               env values while it is missing): an in-boot served A/B on one server
"""

import os
import time

_ENV = {
    k: os.environ.get(f"DSV41_HOSTLOOP_{k}", "0") == "1"
    for k in ("PREWAIT", "TABLE", "FILL", "PARSE", "VPRE", "PREFEED", "KLAG")
}
_SW = {"t": -1.0, "v": None}


def switch_file():
    return os.environ.get("DSV41_HOSTLOOP_SWITCH_M") or os.environ.get("DSV41_HOSTLOOP_SWITCH")


def on(name):
    sw = switch_file()
    sset = os.environ.get("DSV41_HOSTLOOP_SWITCH_SET")
    if sset and name not in sset.split(","):
        sw = None
    if sw and name != "KLAG":  # (KLAG changes the k sequence: env only, never switched on by the A/B file)
        t = time.monotonic()
        if t - _SW["t"] > 0.5:
            _SW["t"] = t
            try:
                with open(sw, "rb") as f:
                    _SW["v"] = f.read(1) == b"1"
            except OSError:
                _SW["v"] = None
        if _SW["v"] is not None:
            return _SW["v"]
    return _ENV[name]


def fill_block(X, rows, spec_drafts, nv_eff, n):
    """``lazy_draft.fill_block`` with one indexed copy per distinct draft count (all rows share it in a steady batch): the same values land in
    the same cells. ``rows`` [(logical i, user p, pos, runner_row)]."""
    groups = {}
    for i, p, _pos, r in rows:
        m = min(int(nv_eff[i]), n - 1)
        if m > 0:
            g = groups.setdefault(m, ([], []))
            g[0].append(r)
            g[1].append(p)
    import torch

    for m, (rr, pp) in groups.items():
        X[torch.tensor(rr), 1 : 1 + m] = spec_drafts[torch.tensor(pp), :m].long()


def parse_tail(hs, rows, U, B, block):
    """``SpecRunner.finish_tail``'s unpack with numpy: per mesh row the pack is [drafts | confidences], each [block, U] block-index-major.
    -> (drafts [B, block] int64, confidences [B, block] float32 = q / 65535, or None without the confidence half). Same values as the torch
    path: integer reshuffles, and the confidences go through the same torch float32 conversion and division. None when a read-back is not an
    integer tensor (the caller then runs the torch path)."""
    import numpy as np
    import torch

    parts = [h.to_torch() for h in hs]
    if any(p.dtype not in (torch.int32, torch.int64, torch.int16, torch.uint8) for p in parts):
        return None
    v = np.concatenate([p.numpy().reshape(1, -1) for p in parts])
    n = block * U
    d = torch.from_numpy(v[:, :n].reshape(rows, block, U).transpose(0, 2, 1).reshape(B, block).astype(np.int64))
    conf = None
    if v.shape[1] - n == n:
        conf = (
            torch.from_numpy(
                np.ascontiguousarray(v[:, n:].reshape(rows, block, U).transpose(0, 2, 1).reshape(B, block))
            ).float()
            / 65535.0
        )
    return d, conf


def prewait_ensure(gen, tokens, start_pos):
    """The pages the next verify's ``_round`` will ensure, for the widest block (the plugin's 1 + K columns), before ``_resolve_tail`` waits for
    the drafter. Positions as ``_spec_verify`` builds ``base`` for the live rows; the round's own ``_ensure`` still runs (parked rows, a bucket
    runner) and finds the pages there. A row the verify would reject (not live) leaves everything to the verify."""
    import torch

    W = int(start_pos.shape[0])
    sp = start_pos.reshape(W, -1)[:, 0].tolist()
    m = gen.m
    full = torch.zeros(m.B, dtype=torch.long)
    live, phys = gen.slots.live, gen.slots.phys
    for i, pos in enumerate(sp):
        if pos < 0:
            continue
        p = phys[i]
        if p not in live:
            return False
        full[p] = int(pos)
    n = int(tokens.shape[1])
    m.pool.ensure(full + n, lookahead=n + 16)
    return True


def prefeed_params(rows_src, rows_dst, m, U_src, U_dst):
    """Per target user of one mesh row, what the device-side draft copy of the prefeed (DESIGN 7) needs: [U_dst, 2] int32 = (index of the
    user in the drafter's pack row, drafts to copy); m = 0 leaves the row's token columns as uploaded. ``rows_src`` / ``rows_dst``: the
    local user of each live user in the previous round's runner / this round's runner (same order), ``m``: its valid drafts.
    """
    import torch

    p = torch.zeros(U_dst, 2, dtype=torch.int32)
    for s_, d_, k_ in zip(rows_src, rows_dst, m):
        if not (0 <= int(s_) < U_src and 0 <= int(d_) < U_dst):
            raise ValueError(f"prefeed row ({s_}, {d_}) outside the runners ({U_src}, {U_dst})")
        p[int(d_)] = torch.tensor([int(s_), int(k_)], dtype=torch.int32)
    return p


def prefeed_ref(ctrl, pack, params, n, U_src, block=5):
    """Torch reference of the device-side draft copy of ONE mesh row: ``ctrl`` [U_dst * n, cols] int32 (as uploaded before the drafter
    ended: column 0 = the plugin's tokens, clamped, placeholders in the draft columns), ``pack`` [1, >= block * U_src] int32 = the drafter's
    read-back row (draft j of user u at j * U_src + u), ``params`` [U_dst, 2] (prefeed_params). -> the ctrl the host path uploads today:
    ctrl[u * n + j, 0] = pack[(j - 1) * U_src + src(u)] for 1 <= j <= min(m(u), n - 1)."""
    out = ctrl.clone()
    for u in range(params.shape[0]):
        src, m = int(params[u, 0]), int(params[u, 1])
        for j in range(1, min(m, n - 1) + 1):
            out[u * n + j, 0] = pack[0, (j - 1) * U_src + src]
    return out


def prefeed_ok(ctrl, pack, params, U_dst, n, U_src, block=5):
    """True where ``prefeed_copy`` takes the operands: 4-byte ROW_MAJOR interleaved tensors, ctrl / params one row per page with
    ctrl >= U_dst * n rows, the pack one page holding >= block * U_src elements."""
    import ttnn

    def rm(t):
        return (
            t is not None
            and t.layout == ttnn.ROW_MAJOR_LAYOUT
            and not t.memory_config().is_sharded()
            and t.dtype in (ttnn.int32, ttnn.uint32)
            and int(t.buffer_page_size()) % 4 == 0
        )

    return (
        rm(ctrl)
        and rm(pack)
        and rm(params)
        and int(ctrl.shape[0]) >= U_dst * n
        and int(ctrl.buffer_page_size()) == 4 * int(ctrl.shape[-1])
        and int(params.shape[0]) >= U_dst
        and int(params.buffer_page_size()) == 4 * int(params.shape[-1])
        and int(pack.buffer_page_size()) // 4 >= block * U_src
    )


def prefeed_copy(ctrl, pack, params, U_dst, n, U_src):
    """DSV41_HOSTLOOP_PREFEED's device program (draft_kernels/prefeed.cpp), every device of the mesh on its own shards: the drafts of
    ``pack`` into column 0 of ``ctrl`` as ``params`` says (prefeed_ref). In place, nothing allocated; enqueue behind the drafter on CQ 0.
    """
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as DF

    slot = lambda t: -(-int(t.buffer_aligned_page_size()) // 64) * 64  # noqa: E731
    cslot, pslot, kslot = slot(ctrl), slot(params), slot(pack)
    core_set = DF._crs([(0, 0)])
    ct = [0, int(U_dst), int(n), int(U_src), cslot, pslot, kslot]
    io = [ctrl, pack, params]
    for t in io:
        ct += DF._acc(t)
    kern = DF._kernel(
        f"{DF.KDIR}/prefeed.cpp",
        core_set,
        ct,
        ttnn.RuntimeArgs(),
        ttnn.ReaderConfigDescriptor(),
        [t.buffer_address() for t in io],
    )
    cbs = [DF._cb(core_set, 0, 1, kslot + U_dst * pslot + U_dst * n * cslot, ttnn.uint32)]
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
    prog.custom_program_hash = DF._hash(0xD17, tuple(ct))
    ttnn.generic_op(io, prog)
    return ctrl
