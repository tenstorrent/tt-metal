# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_DEV_LOOK=1: the lane rounds' prompt lookup (vllm_batched.py _lookup) on the device, so a lane round queued
from the inputs the previous round wrote on the device (DFLASH_LANE_EARLY) has its lookup drafts without waiting for
the host. Design, budgets and run order: devlook_design.md.

Device state (shared by every lane runner, indexed by the drafter cache index p = vllm_batched _phys[slot], so a slot
remap moves nothing):
  hist[p]: [HMAX / HP, HP] INT32 (row-major pages of HP tokens): the request's tokens by position;
  state: [1, NPHYS x 16] INT32, 64 B per p: [lema prompt, lema output, dema (Q16), lskip, prompt length, rounds, ...].
Per lane (users U):
  map: [1, U] INT32: lane row j -> p (-1: no lookup: a dead row, or a request the host keeps no history for);
  res: [1, U x 16] INT32: row j's result of the round's lookup (fused_decode/kernels/devlook.cpp DL_KIND 0):
       [flag, 7 tokens (-1: none), anchor position, p, distance, match length, key matches seen, positions scanned];
       the tail's draft program (tail_fuse.cpp TAIL_DEVLOOK) takes the tokens as the lookup drafts and the flag as the
       row's d_tok entry u < U, which the host reads with the round's drafts (decode_flag);
  patch: [U, PW] INT32: host corrections applied (and cleared) by the round's start program: row j = [flags (1: state
       words, 2: tokens), first position, count, lema0, lema1, dema, lskip, prompt length, 0 x 8, tokens ...].
A round: unpack -> devlook start (patch, anchor into hist, lookup -> res) -> draft ... -> acceptance -> devlook end
(the accepted tokens and the next anchor into hist; the gate EMAs).
"""

import os

import torch

import ttnn

DEV_LOOK = os.environ.get("DFLASH_DEV_LOOK", "0") == "1"
HP = 1024  # tokens per history page (4 KB)
PW = int(os.environ.get("DFLASH_DEV_LOOK_PW", "512"))  # patch words per lane row (16 header + PW - 16 tokens)
# backward scan limit (positions before the anchor; 0: the whole history). The host has none: a key whose 7 latest
# earlier occurrences lie further back than this finds fewer candidates on the device (devlook_design.md)
SCAN = int(os.environ.get("DFLASH_DEV_LOOK_SCAN", "16384"))
# the host lookup's parameters (vllm_batched.py reads the same variables with the same defaults)
LOOKUP_N = int(os.environ.get("DFLASH_LOOKUP_N", "4"))
LOOKUP_MIN = int(os.environ.get("DFLASH_LOOKUP_MIN", "8"))
LOOKUP_BACK = 64
LOOKUP_SURE = int(os.environ.get("DFLASH_LOOKUP_SURE", "16"))
LOOKUP_EXPLORE = int(os.environ.get("DFLASH_LOOKUP_EXPLORE", "8"))
LOOKUP_GATE = float(os.environ.get("DFLASH_LOOKUP_GATE", "1.0"))
Q16 = 1 << 16
FLAG_BASE = 1 << 23
C_NONE, C_SHORT, C_GATE, C_TAKE0, C_TAKE1 = 0, 1, 2, 3, 4
DIST_REP = (128, 512, 1536, 3072, 6144, 12288, 32768, 100000)  # a distance inside each vllm_batched DIST_EDGES bucket
ST_WORDS = 16


def q16(x):
    return int(round(float(x) * Q16))


def decode_flag(v):
    """A d_tok entry u < U of a DEV_LOOK lane round -> (code, distance bucket, match length), or None (no flag)."""
    v = int(v)
    if v < FLAG_BASE or v >= 2 * FLAG_BASE:
        return None
    v -= FLAG_BASE
    return (v >> 10) & 7, (v >> 7) & 7, v & 127


def _rm(mesh, t):
    return ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def _write(mesh, dst, t):
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)),
        dst,
    )  # fmt: skip


class DevLookShared:
    """The per-request device state: nphys histories of hmax positions and the gate state words."""

    def __init__(self, mesh, nphys, hmax):
        self.mesh, self.nphys = mesh, nphys
        self.hmax = -(-int(hmax) // HP) * HP
        self.hist = [_rm(mesh, torch.zeros(self.hmax // HP, HP, dtype=torch.int32)) for _ in range(nphys)]
        st = torch.zeros(1, nphys * ST_WORDS, dtype=torch.int32)
        for p in range(nphys):  # (the host's initial EMAs: lema 4, dema 3)
            st[0, p * ST_WORDS : p * ST_WORDS + 3] = torch.tensor([q16(4.0), q16(4.0), q16(3.0)])
        self.state = _rm(mesh, st)

    def write_hist(self, p, toks):
        """History p := toks (positions 0 .. len - 1; the rest zero). One host write of the whole buffer."""
        t = torch.zeros(self.hmax, dtype=torch.int32)
        n = min(len(toks), self.hmax)
        if n:
            t[:n] = torch.tensor(toks[:n], dtype=torch.int32)
        _write(self.mesh, self.hist[p], t.reshape(self.hmax // HP, HP))

    def read_state(self):
        """(tests) [nphys, 16] INT32 of device 0."""
        return ttnn.to_torch(ttnn.get_device_tensors(self.state)[0]).reshape(self.nphys, ST_WORDS)

    def read_hist(self, p, n):
        """(tests) the first n positions of history p (device 0)."""
        return ttnn.to_torch(ttnn.get_device_tensors(self.hist[p])[0]).reshape(-1)[:n]


def lane_enable(r, shared):
    """Give lane runner r (BatchedDFlashRunner, one lane; 8-row blocks with TAIL_FUSE, or the unfused DFLASH_SAMPLE
    round with blocks of <= 8 rows) its map / res / patch tensors."""
    lane, U = r.lane, r.users
    lane.dl = shared
    lane.dl_map = _rm(r.mesh, torch.full((1, U), -1, dtype=torch.int32))
    lane.dl_res = _rm(r.mesh, torch.full((1, U * 16), -1, dtype=torch.int32))
    lane.dl_patch = _rm(r.mesh, torch.zeros(U, PW, dtype=torch.int32))


def _cores(U):
    cs = [ttnn.CoreCoord(j % 8, j // 8) for j in range(U)]
    rng = [ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(min(8, U - 8 * y) - 1, y)) for y in range(-(-U // 8))]
    return cs, ttnn.CoreRangeSet(rng)


def program(kind, U, B, n_i, n_u, shared, rt, ref, kcap=False, lookt=False):
    """The devlook.cpp program (DL_KIND kind) on U cores (core j: lane row j). rt: runtime args after j and before the
    history addresses: [in_i, in_u, map, res, patch, state, d_tok, v_tok, kcap] (0 where unused); ref: a DRAM
    interleaved tensor (the accessor's compile-time args: every tensor is DRAM interleaved)."""
    from ..fused_decode.boundary import KERNEL_DIR

    cs, crs = _cores(U)
    gate_q16 = q16(LOOKUP_GATE)
    ct = [U, B, U * B, n_i, n_u, shared.nphys, HP, PW, LOOKUP_N, LOOKUP_MIN, LOOKUP_BACK, LOOKUP_SURE, LOOKUP_EXPLORE,
          gate_q16, SCAN, shared.hmax]  # fmt: skip
    ct += ttnn.TensorAccessorArgs(ref).get_compile_time_args()
    hist_a = [t.buffer_address() for t in shared.hist]
    args = ttnn.RuntimeArgs()
    for j, c in enumerate(cs):
        args[c.x][c.y] = [j] + list(rt) + hist_a
    defines = [("DL_KIND", str(kind))] + ([("DL_KCAP", "1")] if kcap else []) + ([("DL_LOOKT", "1")] if lookt else [])
    k = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "devlook.cpp"), core_ranges=crs, compile_time_args=ct, runtime_args=args,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        defines=defines,
    )  # fmt: skip
    if kind == 0:  # (6 granules, the patch header / tokens / stage, anchor + stage, the suffix, a ring of 3 pages)
        scratch = 6 * 64 + 64 + PW * 4 + (PW + 32) * 4 + 64 + 64 + 2 * 64 + 256 + 3 * HP * 4 + 128
    else:
        scratch = 6 * 64 + 2 * B * 64 + 16 * 4 + 64 + (16 + 32) * 4 + 128
    cb = ttnn.CBDescriptor(total_size=scratch, core_ranges=crs,
                           format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)])  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])


def start(r):
    """The round's lookup (after the input unpack): patch, anchor, lookup -> lane.dl_res. On the unfused round
    (DFLASH_SAMPLE: no tail fusion) the start program also writes the lane's look tile (DL_LOOKT: row i U + j = res[j][i]
    for i >= 1, the flag for i = 0), which the draft merge, the LEV sampler and the host's d_tok read as before."""
    lane, sh = r.lane, r.lane.dl
    lookt = not getattr(lane, "tail_ok", False)
    rt = [r.in_i.buffer_address(), r.in_u.buffer_address(), lane.dl_map.buffer_address(), lane.dl_res.buffer_address(),
          lane.dl_patch.buffer_address(), sh.state.buffer_address(), r.look.buffer_address() if lookt else 0, 0, 0]  # fmt: skip
    pd = program(0, r.users, r.block, r.in_i.shape[-1], r.in_u.shape[-1], sh, rt, r.in_i, lookt=lookt)
    io = [r.in_i, r.in_u, lane.dl_map, lane.dl_patch, sh.state] + sh.hist + ([r.look] if lookt else []) + [lane.dl_res]
    ttnn.generic_op(io, pd)


def end(r, d_tok, v_tok, kcap):
    """After the acceptance: history appends and the gate EMAs. kcap: the lane's KV caps (as the tail's acceptance
    used them) or None."""
    lane, sh = r.lane, r.lane.dl
    rt = [0, 0, lane.dl_map.buffer_address(), lane.dl_res.buffer_address(), 0, sh.state.buffer_address(),
          d_tok.buffer_address(), v_tok.buffer_address(), kcap.buffer_address() if kcap is not None else 0]  # fmt: skip
    pd = program(1, r.users, r.block, r.in_i.shape[-1], r.in_u.shape[-1], sh, rt, r.in_i, kcap=kcap is not None)
    io = [lane.dl_map, lane.dl_res, d_tok, v_tok] + ([kcap] if kcap is not None else []) + sh.hist + [sh.state]
    ttnn.generic_op(io, pd)


# -- host side (vllm_batched.py) ---------------------------------------------------------------------------------------
class DevLookHost:
    """The host's view of the device state, so host-path lane rounds can correct it and the host's lookup bookkeeping
    follows the device's choices.

    sh[p]: the tokens history p holds as far as the host knows (None: unknown), from the writes it made (patches, full
    writes) and the rounds it collected (anchor + accepted tokens), applied in launch order; ok[p]: positions < ok[p]
    are checked equal to the request's host history; hobj[p]: the host history list the device history was built for
    (a new request at the slot: a new list); st_stale: histories whose gate state the host changed (batch-1 / two-user
    rounds, admission) and must upload."""

    def __init__(self, shared):
        self.s = shared
        n = shared.nphys
        self.sh = [[] for _ in range(n)]
        self.ok = [0] * n
        self.hobj = [None] * n
        self.last = [0] * n  # the launch seq of the latest device write the shadow follows
        self.st_stale = set(range(n))
        self.map_up = {}  # lane users -> map last uploaded
        self.seq = 0
        self.stats = dict(rounds=0, early=0, patch=0, patch_tok=0, full=0, full_tok=0, st=0, take=0, gate=0, short=0,
                          none=0, trunc=0, ooo=0)  # fmt: skip

    def touch(self, p, p0):
        """The host rewrote its history from position p0 (vllm_batched _hist_set)."""
        if self.ok[p] > p0:
            self.ok[p] = p0

    def _verify(self, p, h, pos):
        a = self.ok[p]
        if a < pos:
            sh = self.sh[p]
            b = min(pos, len(sh))
            if a < b:
                if sh[a:b] == h[a:b]:
                    a = b
                else:
                    while a < b and sh[a] == h[a]:
                        a += 1
            self.ok[p] = a
        return min(a, pos)

    def prepare(self, o, r, lane_slots, rows):
        """A host-path lane round: lane_slots[j] = slot of lane row j (None: dead); rows: {slot: (anchor, position)}.
        Uploads the map and the patch rows (history tokens the device lacks, gate state the host changed); returns
        {slot: lowest history position the round writes} (for a drop) and the launch seq."""
        U, mesh = r.users, r.mesh
        self.seq += 1
        seq = self.seq
        m = [-1] * U
        lo = {}
        patch = None
        for j, u in enumerate(lane_slots):
            if u is None:
                continue
            h = o._hist[u]
            if h is None:
                continue
            tok, pos = int(rows[u][0]), int(rows[u][1])
            if len(h) != pos + 1 or int(h[pos]) != tok or pos >= self.s.hmax:
                continue  # (the host's _lookup returns None here too: no lookup this round)
            p = o._phys[u]
            if self.hobj[p] is not h:  # (a new request at this history: nothing on the device is its)
                self.hobj[p], self.ok[p] = h, 0
                self.st_stale.add(p)
            a = self._verify(p, h, pos)
            flags, n = 0, pos - a
            if n > PW - 16:  # (too many for a patch row: the whole history from the host now)
                self.s.write_hist(p, h[: pos + 1])
                self.sh[p] = list(h[: pos + 1])
                self.ok[p] = pos + 1
                self.stats["full"] += 1
                self.stats["full_tok"] += pos + 1
                n = 0
            if n > 0 or p in self.st_stale:
                if patch is None:
                    patch = torch.zeros(U, PW, dtype=torch.int32)
                if n > 0:
                    flags |= 2
                    patch[j, 1], patch[j, 2] = a, n
                    patch[j, 16 : 16 + n] = torch.tensor(h[a:pos], dtype=torch.int32)
                    sh = self.sh[p]
                    del sh[a:]
                    sh.extend(int(x) for x in h[a:pos])
                    self.ok[p] = pos
                    self.stats["patch"] += 1
                    self.stats["patch_tok"] += n
                if p in self.st_stale:
                    flags |= 1
                    lm = o._lema[u]
                    patch[j, 3:8] = torch.tensor([q16(lm[0]), q16(lm[1]), q16(o._dema[u]), int(o._lskip[u]),
                                                  int(o._plen[u])], dtype=torch.int32)  # fmt: skip
                    self.st_stale.discard(p)
                    self.stats["st"] += 1
                patch[j, 0] = flags
            # (the start program writes the anchor)
            sh = self.sh[p]
            if len(sh) < pos:
                sh.extend([None] * (pos - len(sh)))
            del sh[pos:]
            sh.append(tok)
            self.ok[p] = min(self.ok[p], pos)
            self.last[p] = seq
            m[j] = p
            lo[u] = pos
        if self.map_up.get(U) != m:
            _write(mesh, r.lane.dl_map, torch.tensor([m], dtype=torch.int32))
            self.map_up[U] = m
        if patch is not None:
            _write(mesh, r.lane.dl_patch, patch)
        self.stats["rounds"] += 1
        return lo, seq

    def early(self, ahead):
        """An early lane round after `ahead` (same lane, rows and map): {slot: lowest position it may write} (its
        anchor follows ahead's: at or past ahead's anchor position), seq."""
        self.seq += 1
        self.stats["early"] += 1
        rows = ahead.get("rows") or {}
        return {u: int(rows[u][1]) for u in (ahead.get("dl_lo") or {}) if u in rows}, self.seq

    def collect(self, o, pending, out, dr, col, U, B, kcap_on):
        """A DEV_LOOK lane round's results: the shadows follow its writes; returns {slot: 1 + source} of the rows that
        verified lookup tokens; the host's lskip / lookup stats follow the device's choices."""
        looks = {}
        if pending.get("dl_seen"):
            return pending.get("dl_looks") or {}
        pending["dl_seen"] = True
        seq = pending.get("dl_seq", 0)
        kc_ = pending.get("kcap")
        st = self.stats
        lkd = getattr(o, "_lkd", None)
        if lkd is None:
            lkd = o._lkd = {}
        for u, p_ in out.items():
            f = decode_flag(dr[col[u]])
            if f is None:
                continue
            code, db, bm = f
            if code >= C_TAKE0:
                src = code - C_TAKE0
                looks[u] = 1 + src
                o._lskip[u] = 0
                lkd[u] = (DIST_REP[db], bm, src)
                st["take"] += 1
            elif code == C_GATE:
                o._lskip[u] += 1
                st["gate"] += 1
            elif code == C_SHORT:
                st["short"] += 1
            else:
                st["none"] += 1
        for u, lo in (pending.get("dl_lo") or {}).items():  # (the rows the round's map gave a history)
            p_ = out.get(u)
            p = o._phys[u]
            if p_ is None or self.last[p] > seq:  # (a later launch's writes are in the shadow already)
                self._trunc(p, lo)
                st["ooo"] += 1
                continue
            pos, tok = int(p_.anchor_position), int(p_.anchor_token)
            k = p_.accepted()
            kc = min(k, int(kc_[col[u]]) - pos) if (kcap_on and kc_ is not None) else k
            sh = self.sh[p]
            if len(sh) < pos:
                sh.extend([None] * (pos - len(sh)))
            del sh[pos:]
            sh.append(tok)
            if kc >= 0:
                sh.extend(max(0, int(x)) for x in p_.posterior[: kc + 1])
            self.ok[p] = min(self.ok[p], pos)
            self.last[p] = seq
        pending["dl_looks"] = looks
        return looks

    def _trunc(self, p, lo):
        lo = max(0, int(lo))
        del self.sh[p][lo:]
        self.ok[p] = min(self.ok[p], lo)
        self.stats["trunc"] += 1

    def dropped(self, o, pending):
        """A DEV_LOOK lane round never collected: its rows' histories are unknown from the lowest position it wrote."""
        if pending.get("dl_seen"):
            return
        pending["dl_seen"] = True
        for u, lo in (pending.get("dl_lo") or {}).items():
            p = o._phys[u]
            self._trunc(p, lo)
            self.last[p] = max(self.last[p], pending.get("dl_seq", 0))
