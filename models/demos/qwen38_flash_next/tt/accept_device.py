# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A greedy verify step's accept on device: from the pass's input ids, its picks and the MTP head's drafts, every
tensor the step's commit and the next MTP chain read, without a host round trip (DEFERRED_LOOP plan S2).

Today the host reads the picks and the drafts, accepts (SpeculativeBatch.advance), then writes the GDN slot selection
(gdn_slots.GdnSlotSelection.write: a packed row + its unpack trace), the chain's select (MtpChain.write_select), the
chain's position state (Qwen38FlashNextModel.write_chain_state) and the chain's first tokens (feed_token_ids) before it
can enqueue the chain: the device waits ~6.5 ms per step [M, WHERE_TIME_GOES.md]. Here one op sequence (a trace per
verify width, replayed right after the MTP trace) makes the same values on device:

  kept[c]   = 1 + leading matches of picks[t, c] == input[t + 1, c] over the drafts user c took (t < d_c), as
              SpeculativeBatch.advance (greedy: a draft is accepted when it is the target's pick);
  sel[c]    = kept[c] - 1 for an active user, 0 for a held one (gdn_slots.selection_after_commit) -> the four selection
              tensors (the kernels' uint32 sel row, the conv window's one-hot, the PLE's and the QSA block sum's sel);
  the chain select one-hot of chain_source_rows(kept), the chain state rows (state_rows of each depth's position
  start + kept + d - 2 and takes: active and limit - kept >= d, chain_activity), and the chain's first tokens
  (drafts[kept - 1]).

Inputs per chip besides the three id rows: the step's first state row (set 0's, decode_pack_device.state_rows) with
three more column groups the host fills (accept_state): the row's users' draft counts (-1: the user takes no input),
their limits (tokens left - 1 before the step) and the chip's own column (one-hot). Every op is exact: ids compared in
fp32 (below 2^24), 0 / 1 and small-integer algebra through fp32 matmuls with fp32 accumulation, positions added
elementwise in fp32.

accept(ops, ...) runs on a backend: TorchOps (the host emulation the tests compare with the host formulas) or TtnnOps
(device ops only once prepared: a trace captures it)."""

from dataclasses import dataclass

import torch

from models.demos.qwen38_flash_next.tt.decode_pack_device import FLAGS_AT, POS, STATE_WIDTH, TAKES, state_rows_values

# Column groups of set 0's state row (decode_pack_device.state_rows uses POS, TAKES and FLAGS_AT ..; the pack
# builder reads nothing else, so these ride along unread by it).
DRAFTS_AT, LIMITS_AT, OWN_AT = 8, 16, 24
MAX_COLS = LIMITS_AT - DRAFTS_AT  # users per mesh row the groups hold


def accept_state(state0, drafts, limits):
    """Host: set 0's state rows fp32 [rows, cols, STATE_WIDTH] (state_rows) -> a copy with the accept columns: drafts
    int [rows, cols] (the drafts each user's step verifies, -1 for a user that takes no input), limits int [rows, cols]
    (each user's tokens left - 1 before the step: the most drafts its next step may take after keeping 1), the chip's
    own column one-hot. Every column a non-negative integer (the device gets them as integers, state_row_ints): the
    drafts column holds drafts + 1 (0: no input), the limits are clamped at 0 (a finished user's -1 takes no depth
    either way)."""
    rows, cols = state0.shape[:2]
    assert cols <= MAX_COLS, f"{cols} users per mesh row, the accept columns hold {MAX_COLS}"
    out = state0.clone()
    drafts = torch.as_tensor(drafts, dtype=torch.long)
    limits = torch.as_tensor(limits, dtype=torch.long)
    assert int(limits.abs().max()) < 1 << 24 and int(drafts.min()) >= -1
    out[..., DRAFTS_AT : DRAFTS_AT + cols] = (drafts + 1).float()[:, None, :].expand(rows, cols, cols)
    out[..., LIMITS_AT : LIMITS_AT + cols] = limits.clamp(min=0).float()[:, None, :].expand(rows, cols, cols)
    out[..., OWN_AT : OWN_AT + cols] = torch.eye(cols)[None].expand(rows, cols, cols)
    return out


@dataclass(frozen=True)
class AcceptLayout:
    """The shapes accept() makes: users per mesh row, drafts per step, the GDN conv taps and prefix slots (the conv
    select's source rows), the sel row's width, the chain state's rows (depths it holds)."""

    cols: int
    k: int
    taps: int
    slots: int
    sel_width: int
    chain_rows: int

    @property
    def n(self):
        return self.k + 1

    @property
    def conv_rows(self):
        return self.taps * self.cols

    @property
    def conv_source(self):
        return (self.taps + self.slots - 1) * self.cols  # gdn_slots.conv_source_rows

    def consts(self):
        """The constant matrices / rows accept() uses (fp32 host tensors, [1, 1, r, w]) by name."""
        cols, k, n = self.cols, self.k, self.n
        kc, nc = k * cols, n * cols
        t_of = torch.arange(nc) // cols  # input index of element t * cols + j
        j_of = torch.arange(nc) % cols  # user of it
        users = torch.arange(cols)
        out = {}
        # d_j -> element t * cols + j (the drafts row repeated over the k compared inputs)
        out["rep_k"] = (j_of[None, :kc] == users[:, None]).float()
        out["t_k"] = t_of[None, :kc].float()  # t of element t * cols + j
        out["t1_k"] = t_of[None, :kc].float() + 1.0
        # prefix sums over t of each user: U[s * cols + j, t * cols + j'] = (j == j' and s <= t)
        s_, t_ = t_of[:kc, None], t_of[None, :kc]
        out["prefix"] = ((j_of[:kc, None] == j_of[None, :kc]) & (s_ <= t_)).float()
        out["sum_t"] = (j_of[:kc, None] == users[None, :]).float()  # [kc, cols]: sum over t per user
        out["rep_n"] = (j_of[None, :nc] == users[:, None]).float()  # [cols, nc]
        out["t_n"] = t_of[None, :nc].float()
        out["sel_pad"] = torch.eye(cols, self.sel_width)  # [cols, sel_width]
        out["ones_col"] = torch.ones(cols, 1)
        # conv select: row j * cols + b picks source row (sel_b + j) * cols + b
        rows_cv = torch.arange(self.conv_rows)
        out["cv_user"] = (users[:, None] == (rows_cv % cols)[None, :]).float()  # [cols, conv_rows]
        out["cv_base"] = ((rows_cv // cols) * cols + rows_cv % cols).float()[None]  # [1, conv_rows]
        out["cv_ones"] = torch.ones(1, self.conv_source)
        out["cv_iota"] = torch.arange(self.conv_source).float()[None].expand(self.conv_rows, -1).contiguous()
        # chain select: row c picks (kept_c - 1) * cols + c of [verify rows; chain residual]
        out["users"] = users.float()[None]
        out["cs_ones"] = torch.ones(1, (k + 2) * cols)
        out["cs_iota"] = torch.arange((k + 2) * cols).float()[None].expand(cols, -1).contiguous()
        # chain state columns: anything at row j -> column POS / TAKES / FLAGS_AT + j
        out["to_pos"] = torch.zeros(cols, STATE_WIDTH)
        out["to_pos"][:, POS] = 1.0
        out["to_takes"] = torch.zeros(cols, STATE_WIDTH)
        out["to_takes"][:, TAKES] = 1.0
        out["to_flags"] = torch.zeros(cols, STATE_WIDTH)
        out["to_flags"][users, FLAGS_AT + users] = 1.0
        e_pos = torch.zeros(STATE_WIDTH)
        e_pos[POS] = 1.0
        out["e_pos"] = e_pos[None]
        # the chain state's rows: row r is depth r + 2 up to k; past it a threshold no limit reaches (a zero row)
        rows = torch.arange(self.chain_rows)
        real = rows + 2 <= k
        thr = torch.where(real, (rows + 2).float() - 0.5, torch.tensor(float(1 << 30)))
        out["depth_thr"] = thr[:, None].expand(self.chain_rows, cols).contiguous()  # [rows, cols]
        depth_pos = torch.zeros(self.chain_rows, STATE_WIDTH)
        depth_pos[:, POS] = torch.where(real, rows.float(), torch.tensor(0.0))  # depth - 2
        out["depth_pos"] = depth_pos
        return {name: t[None, None] if t.dim() == 2 else t for name, t in out.items()}


def accept(ops, ids, picks, drafts, state0, lay):
    """ids / picks / drafts: the pass's input ids, its picks and the head's drafts (ops' id rows, token-major: element
    t * cols + c is user c's input / pick / draft t); state0: set 0's state row with the accept columns (ops fp32
    [1, 1, 1, STATE_WIDTH]) -> {"sel": [1, cols] fp32 (the next pass's prefix slot per user), "sel_row": fp32 [1,
    sel_width], "own_sel": fp32 [1, 1], "conv": fp32 one-hot [conv_rows, conv_source], "chain_select": fp32 one-hot
    [cols, (k + 2) cols], "chain_state": fp32 [chain_rows, STATE_WIDTH], "firsts": fp32 [1, cols] (ids)}, each ops'
    [1, 1, r, w] tensor."""
    cols, k, n = lay.cols, lay.k, lay.n
    c = ops.consts(lay)
    inputs_after = ops.ids(ids, cols, n * cols)  # inputs 1 .. k
    picks_k = ops.ids(picks, 0, k * cols)  # picks 0 .. k - 1
    d = ops.add_s(ops.state(state0, DRAFTS_AT, DRAFTS_AT + cols), -1.0)  # [1, cols]: the column holds drafts + 1
    takes = ops.lt(c["t_k"], ops.matmul(d, c["rep_k"]))  # input t + 1 taken: t < d_j
    match = ops.mul(ops.eq(picks_k, inputs_after), takes)
    leading = ops.eq(ops.matmul(match, c["prefix"]), c["t1_k"])  # every draft up to t accepted
    accepted = ops.matmul(leading, c["sum_t"])  # [1, cols]
    active = ops.gt_s(d, -0.5)
    sel = ops.mul(accepted, active)
    kept = ops.add_s(sel, 1.0)  # 1 for a held user (any valid source row: its chain does not run)
    own = ops.state(state0, OWN_AT, OWN_AT + cols)
    out = {"sel": sel, "sel_row": ops.matmul(sel, c["sel_pad"])}
    out["own_sel"] = ops.matmul(ops.mul(sel, own), c["ones_col"])

    # conv window select: target source row per select row, as a column, broadcast over the source columns
    target = ops.add(ops.mul_s(ops.matmul(sel, c["cv_user"]), float(cols)), c["cv_base"])
    out["conv"] = ops.eq(ops.matmul(ops.transpose(target), c["cv_ones"]), c["cv_iota"])

    # chain select (depth 2 from the verify rows): row c picks (kept_c - 1) * cols + c = sel_c * cols + c
    source = ops.add(ops.mul_s(sel, float(cols)), c["users"])
    out["chain_select"] = ops.eq(ops.matmul(ops.transpose(source), c["cs_ones"]), c["cs_iota"])

    # chain state: depth d's row (d = 2 .. k), then zero rows
    limit_after = ops.sub(ops.state(state0, LIMITS_AT, LIMITS_AT + cols), kept)
    start = ops.mul(ops.state(state0, 0, STATE_WIDTH), c["e_pos"])  # [1, 64]: the own user's start at POS
    kept_own = ops.matmul(ops.mul(kept, own), c["to_pos"])  # [1, 64]: at POS
    # Every row at once, row r = depth r + 2 (rows past depth k: zero), the [1, w] values broadcast over the rows: no
    # concat of per-depth rows (ttnn runs a concat on the row dim of a tile as untilize / concat / tilize of every row,
    # 2 k ops more, and its fp32 untilize has not been shown exact).
    takes = ops.mul(ops.lt(c["depth_thr"], limit_after), active)  # [rows, cols]: limit - kept >= depth, active
    takes_own = ops.mul(takes, own)
    base = ops.add(ops.add(c["depth_pos"], start), kept_own)  # start + kept + depth - 2 at POS
    pos = ops.mul(base, ops.matmul(takes_own, c["to_pos"]))  # 0 where the own user does not take the depth
    row_takes = ops.add(ops.matmul(takes_own, c["to_takes"]), ops.matmul(takes, c["to_flags"]))
    out["chain_state"] = ops.add(pos, row_takes)

    # the chain's first tokens: draft kept - 1 of each user
    pick = ops.eq(ops.matmul(sel, c["rep_n"]), c["t_n"])  # element t * cols + j: t == sel_j
    out["firsts"] = ops.block_sum(ops.mul(ops.ids(drafts, 0, n * cols), pick), n, cols)
    return out


def host_reference(ids, picks, drafts, d, limits, start, lay):
    """The host formulas the device result must equal (per mesh row, every chip of it; tests): ids / picks / drafts
    int [n, cols] (input / pick / draft t of user c), d int [cols] (drafts taken, -1: no input), limits int [cols],
    start int [cols] (each user's position before the step) -> {"sel", "kept", "conv", "chain_select", "chain_takes"
    [depths, cols], "chain_positions" [depths, cols], "firsts"} from gdn_slots / mtp / speculative."""
    from models.demos.qwen38_flash_next.tt.gdn_slots import conv_selection_host, selection_after_commit
    from models.demos.qwen38_flash_next.tt.mtp import chain_activity, chain_select_host, chain_source_rows

    cols, k = lay.cols, lay.k
    active = d >= 0
    kept = torch.ones(cols, dtype=torch.long)
    for j in range(cols):
        for t in range(int(d[j])):
            if int(picks[t, j]) != int(ids[t + 1, j]):
                break
            kept[j] += 1
    sel = selection_after_commit(kept[None], active[None])[0]
    kept_chain = torch.where(active, kept, 1)
    out = {"sel": sel, "kept": kept}
    out["conv"] = conv_selection_host(sel[None], lay.taps, lay.slots)[0, 0, 0]
    source = chain_source_rows(kept_chain[None], cols, k, True)
    out["chain_select"] = chain_select_host(source, cols, k)[0, 0, 0, 0]
    limits_after = limits - kept
    takes = chain_activity(active[None], limits_after[None], k)[:, 0]  # [k - 1, cols]
    base = start + kept
    out["chain_takes"] = takes
    positions = [torch.where(takes[d_ - 2], base + d_ - 2, 0) for d_ in range(2, k + 1)]
    out["chain_positions"] = torch.stack(positions) if positions else torch.zeros(0, cols, dtype=torch.long)
    out["firsts"] = drafts.gather(0, (kept_chain - 1)[None])[0]
    return out


class TorchOps:
    """accept()'s ops on torch fp32 [1, 1, r, w] tensors: the host emulation, op for op."""

    @staticmethod
    def consts(lay):
        return lay.consts()

    @staticmethod
    def ids(t, a, b):
        """t: int [1, N] (one chip's id row) -> fp32 [1, 1, 1, b - a]."""
        return t[..., a:b].reshape(1, 1, 1, b - a).float()

    @staticmethod
    def state(t, a, b):
        return t[..., a:b].clone()

    @staticmethod
    def matmul(a, b):
        out = a @ b
        assert torch.equal(out, out.round()), "a non-integer matmul result (the device's would not be exact)"
        return out

    add = staticmethod(lambda a, b: a + b)
    sub = staticmethod(lambda a, b: a - b)
    mul = staticmethod(lambda a, b: a * b)
    add_s = staticmethod(lambda a, s: a + s)
    mul_s = staticmethod(lambda a, s: a * s)
    eq = staticmethod(lambda a, b: (a == b).float())
    lt = staticmethod(lambda a, b: (a < b).float())
    gt_s = staticmethod(lambda a, s: (a > s).float())
    transpose = staticmethod(lambda t: t.transpose(-2, -1).contiguous())

    @staticmethod
    def rows(parts):
        return torch.cat(parts, dim=-2)

    @staticmethod
    def block_sum(t, n, cols):
        """[1, 1, 1, n * cols] -> [1, 1, 1, cols]: the sum over t of element t * cols + j (one nonzero per j)."""
        return t.reshape(1, 1, n, cols).sum(dim=-2, keepdim=True)


def emulate(ids, picks, drafts, state0, lay):
    """Host: one chip's id rows (int [1, n * cols] each) and state row (fp32 [STATE_WIDTH]) -> accept()'s outputs
    (torch), what the device makes on that chip."""
    return accept(TorchOps, ids, picks, drafts, state0.reshape(1, 1, 1, STATE_WIDTH), lay)


class TtnnOps:
    """accept()'s ops on device: fp32 TILE [1, 1, r, w] per chip, the constants made once (prepare) and replicated
    (the chip-dependent own column rides in the state row), every tensor made goes into owned (free_owned after the
    results are copied out). Device ops only after prepare: a trace captures accept."""

    def __init__(self, mesh, compute_kernel_config):
        import ttnn

        self.ttnn, self.mesh, self.compute = ttnn, mesh, compute_kernel_config
        self.owned = []
        self._consts = {}

    def _own(self, t):
        self.owned.append(t)
        return t

    def _own_new(self, out, source):
        """out made from source: owned unless it is source itself or a view of it (a whole-range slice returns its
        input: freeing it would free the caller's tensor)."""
        if out is not source and out.buffer_address() != source.buffer_address():
            self.owned.append(out)
        return out

    def free_owned(self):
        for t in self.owned:
            self.ttnn.deallocate(t)
        self.owned = []

    def free(self):
        self.free_owned()
        for consts in self._consts.values():
            for t in consts.values():
                self.ttnn.deallocate(t)
        self._consts = {}

    def prepare(self, lay):
        self.consts(lay)

    def consts(self, lay):
        ttnn = self.ttnn
        if lay not in self._consts:
            self._consts[lay] = {
                name: ttnn.from_torch(
                    host,
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                )
                for name, host in lay.consts().items()
            }
        return self._consts[lay]

    def ids(self, t, a, b):
        """t: uint32 ROW_MAJOR [1, N] per chip (an id row) -> fp32 TILE [1, 1, 1, b - a] (exact below 2^24)."""
        ttnn = self.ttnn
        part = self._own_new(ttnn.slice(t, (0, a), (1, b)), t)
        shaped = self._own_new(ttnn.reshape(part, (1, 1, 1, b - a)), part)  # a view, normally
        tiled = self._own_new(ttnn.to_layout(shaped, ttnn.TILE_LAYOUT), shaped)
        return self._own(ttnn.typecast(tiled, ttnn.float32))

    def state(self, t, a, b):
        return self._own_new(self.ttnn.slice(t, (0, 0, 0, a), (1, 1, 1, b)), t)

    def _f32(self, t):
        """Every result fp32, whatever an op returns (a matmul or a comparison may hand back bf16): a binary op on two
        fp32 tensors runs on the SFPU in fp32, exact on integers below 2^24, while one with a bf16 operand runs on the
        FPU, which keeps ~11 significant bits. The chain state's positions (start + kept + d - 2, up to max_seq_len)
        then lost their low bits on the Galaxy (2026-11-27: every chip whose own user ran depth 2 differed; the small
        integers of the other outputs survive either way)."""
        self.owned.append(t)
        if t.dtype != self.ttnn.float32:
            t = self._own(self.ttnn.typecast(t, self.ttnn.float32))
        return t

    def matmul(self, a, b):
        return self._f32(self.ttnn.matmul(a, b, compute_kernel_config=self.compute, dtype=self.ttnn.float32))

    def add(self, a, b):
        return self._f32(self.ttnn.add(a, b, dtype=self.ttnn.float32))

    def sub(self, a, b):
        return self._f32(self.ttnn.subtract(a, b, dtype=self.ttnn.float32))

    def mul(self, a, b):
        return self._f32(self.ttnn.multiply(a, b, dtype=self.ttnn.float32))

    def add_s(self, a, s):
        return self._f32(self.ttnn.add(a, s, dtype=self.ttnn.float32))

    def mul_s(self, a, s):
        return self._f32(self.ttnn.multiply(a, s, dtype=self.ttnn.float32))

    def eq(self, a, b):
        return self._f32(self.ttnn.eq(a, b, dtype=self.ttnn.float32))

    def lt(self, a, b):
        return self._f32(self.ttnn.lt(a, b, dtype=self.ttnn.float32))

    def gt_s(self, a, s):
        return self._f32(self.ttnn.gt(a, s, dtype=self.ttnn.float32))

    def transpose(self, t):
        return self._f32(self.ttnn.transpose(t, -2, -1))

    def rows(self, parts):
        if len(parts) == 1:  # concat of one tensor may return it (a constant here): a copy of our own
            return self._own(self.ttnn.clone(parts[0]))
        return self._own(self.ttnn.concat(parts, dim=-2))

    def block_sum(self, t, n, cols):
        """[1, 1, 1, n * cols] -> [1, 1, 1, cols]: row-major [n, cols], each row t sliced and added (exact: one
        nonzero per column)."""
        ttnn = self.ttnn
        rm = self._own(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT))
        rm = ttnn.reshape(rm, (1, 1, n, cols))
        total = None
        for i in range(n):
            row = self._own(ttnn.slice(rm, (0, 0, i, 0), (1, 1, i + 1, cols)))
            row = self._own(ttnn.to_layout(row, ttnn.TILE_LAYOUT))
            total = row if total is None else self.add(total, row)
        return total


def accept_device(ops, ids, picks, drafts, state_ints, lay):
    """Device: as accept(), from the verify row's set-0 state row as integers (state_row_ints: uint32 ROW_MAJOR [1, 1,
    1, STATE_WIDTH] per chip) -> accept()'s outputs plus "sel_u32" (uint32 ROW_MAJOR [1, 1, 1, sel_width]: the kernels' sel row) and "firsts_u32"
    (uint32 ROW_MAJOR [1, cols]: the chain's first token ids, as _token_ids lays them out). Everything made is in
    ops.owned."""
    ttnn = ops.ttnn
    state = state_rows_values(ops, state_ints)  # the integers, typecast (exact; a float bitcast is not)
    out = accept(ops, ids, picks, drafts, state, lay)
    sel_u32 = ops._own(ttnn.typecast(out["sel_row"], ttnn.uint32))
    out["sel_u32"] = ops._own(ttnn.to_layout(sel_u32, ttnn.ROW_MAJOR_LAYOUT))
    firsts = ops._own(ttnn.to_layout(ops._own(ttnn.typecast(out["firsts"], ttnn.uint32)), ttnn.ROW_MAJOR_LAYOUT))
    out["firsts_u32"] = ttnn.reshape(firsts, (1, lay.cols))  # a view
    return out
