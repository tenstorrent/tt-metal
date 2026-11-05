# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaNet of Qwen3.8-Flash-Next on Blackhole Galaxy: the qwen36 TPGatedDeltaNet with an fp32 g-gate.

Reference: HF Qwen4ExpTextGatedDeltaNet, g = -exp(A_log) * softplus(a + dt_bias), the log decay of the recurrent
state. qwen36 computes softplus(a + dt_bias) as a bf16 SOFTPLUS post-activation, which returns 0 for inputs below
about -8 and is ~75% low between -8 and -4. Flash-Next's a + dt_bias is negative for most tokens, so those tokens
get g = 0 (no decay): the state forgets too slowly and the error grows with the position, in prefill and decode
(layer 0 GDN output against HF over a 1920-token prefill: PCC 0.9994 in the first 128 tokens, 0.9887 in the last).
The standalone ttnn.softplus in fp32 matches torch (relative error < 1e-4 on [-17, 10]); the fused SOFTPLUS
activation flushes to 0 even on fp32 inputs, so the gate is an fp32 add followed by ttnn.softplus. dt_bias is kept
in fp32 from load time, so the add needs no typecast (decode: ~130 us per layer over the fused bf16 op, against
~300 us with both operands typecast per call).

Prefill continues the sequence across calls (chunked prefill): the recurrent and conv state are carried from one
forward_prefill to the next until reset_state.

Kept separate from qwen36 so that Qwen3.8-only changes never touch the validated Qwen3.6 model: the class inherits
TPGatedDeltaNet and, for the duration of its own prefill / decode calls only, replaces the module-level
_softplus_add the qwen36 code calls.

One user per chip (tt/slots.py): mesh row r holds `cols` users. Their decode state is one batch, the recurrent state
[users, ...] and the conv window [1, users, ...] (row u = user u), so a decode step of the row's users is one qwen36
decode call with B = users (forward_decode_row). Prefill runs one user at a time (the qwen36 chunk kernel keeps
B * heads-per-device <= ~32, and Flash-Next has 12 GDN heads per device): the user's rows are copied out of the batch
into B = 1 buffers, prefilled, and written back in place (the batch keeps its device address for a decode trace).
The users of one column are in different mesh rows and may have prompts of different lengths, so a prefill call takes
the number of valid tokens per row (row_valid): past it beta and g are zeroed, which makes the state update the
identity (as qwen36's own valid_len masking does, but per row), and the conv state is taken at that point. A row with
no valid tokens keeps its state unchanged. A decode step does the same for the users that do not take it
(slots.DecodeKeep): their beta and g are zeroed and their conv window is put back, so a paused user's state does not
move.

The recurrent state of a user is a contiguous run of tiles of the batch, so _put_user writes it back in place with one
page copy (update_padded_kv_cache direct_offset) whose offset is a runtime argument: one program for every user, and no
rewrite of the other users' rows.
"""

import os
from contextlib import contextmanager

import torch

import ttnn
from models.demos.blackhole.qwen36.tt.gdn import fused_chunk
from models.demos.blackhole.qwen36.tt.gdn import tp as qwen36_gdn
from models.demos.blackhole.qwen36.tt.gdn.tp import TPGatedDeltaNet
from models.demos.qwen38_flash_next.tt.slots import per_chip


def softplus_add_fp32(a, bias):
    """softplus(a + bias) -> fp32 (a bf16, bias fp32)."""
    return ttnn.softplus(ttnn.add(a, bias, dtype=ttnn.float32), beta=1.0, threshold=20.0)


@contextmanager
def _fp32_g_gate():
    saved = qwen36_gdn._softplus_add
    qwen36_gdn._softplus_add = softplus_add_fp32
    try:
        yield
    finally:
        qwen36_gdn._softplus_add = saved


class Qwen38GatedDeltaNet(TPGatedDeltaNet):
    def __init__(self, mesh, args, tw, tt_ccl):
        super().__init__(mesh, args, tw, tt_ccl)
        dt_bias = self.tw["dt_bias"]
        self.tw["dt_bias"] = ttnn.typecast(dt_bias, ttnn.float32)
        ttnn.deallocate(dt_bias)
        # Chunked prefill: each forward_prefill continues from the recurrent and conv state the previous one left
        # (qwen36's cross-chunk carry); reset_state starts a new sequence from zeros.
        self._stable_state = True
        # One user per chip (init_users): the users that take a decode step. None in the one-user-per-row layout,
        # where every row decodes.
        self._keep = None

    def forward_prefill(self, *args, **kwargs):
        with _fp32_g_gate():
            return super().forward_prefill(*args, **kwargs)

    def forward_prefill_batched(self, *args, **kwargs):
        with _fp32_g_gate():
            return super().forward_prefill_batched(*args, **kwargs)

    def forward_decode(self, *args, **kwargs):
        with _fp32_g_gate():
            return super().forward_decode(*args, **kwargs)

    def _recurrence_decode_fused(self, q, k, v, beta, g):
        beta, g = self._hold_paused(beta, g)
        return super()._recurrence_decode_fused(q, k, v, beta, g)

    # ------------------------------------------------------------------------------------- one user per chip
    def _zeros(self, shape, dtype=ttnn.bfloat16):
        return ttnn.from_torch(
            torch.zeros(*shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def init_users(self, n_users):
        """The decode state of n_users users per mesh row as one batch (zeros, allocated once): recurrent state
        [n_users, Nv, Dk, Dv] and K conv-window taps [1, n_users, qkv_dim_tp]; plus each user's prefill conv carry."""
        self.n_users = n_users
        rec_dtype = ttnn.bfloat16 if os.environ.get("QWEN35_GDN_STATE_BF16") == "1" else ttnn.float32
        self._row_rec = self._zeros((n_users, self.Nv, self.Dk, self.Dv), rec_dtype)
        self._row_conv = [self._zeros((1, n_users, self.qkv_dim_tp)) for _ in range(self.K)]
        self._carries = [self._zeros((1, self.K - 1, self.qkv_dim_tp)) for _ in range(n_users)]
        # qwen36's prefill zeroes tap 0 of the decode window from this (B = 1, one user at a time); without it, it
        # uploads a zero tile on every prefill chunk.
        self._zero_conv0 = self._zeros((1, 1, self.qkv_dim_tp))
        self._keep = None
        self.B = 1
        self.rec_state = self.conv_states = self.conv_carry = None

    def reset_state(self):
        """With users (init_users): every user's state back to zeros, in place (the buffers keep their addresses).
        Without: qwen36's (allocates the B-row state)."""
        if getattr(self, "n_users", None) is None:
            return super().reset_state()
        for buf in self.state_buffers():
            zero = ttnn.zeros_like(buf)
            ttnn.copy(zero, buf)
            ttnn.deallocate(zero)

    def state_buffers(self):
        """Every device tensor of the users' state (a traced decode saves and restores them around its warm-up)."""
        return [self._row_rec, *self._row_conv, *self._carries]

    def forward_decode_row(self, x, keep=None):
        """One decode step of the row's users: x [1, 1, users, dim] (user u's token in row u) -> [1, 1, users, dim].
        keep: slots.DecodeKeep of the step (None: every user takes it). A user that does not keeps its recurrent
        state and conv window (its output is unused)."""
        self.B = self.n_users
        self.rec_state, self.conv_states = self._row_rec, self._row_conv
        held = None
        if keep is not None:
            held = [ttnn.clone(w) for w in self._row_conv]
        self._keep = keep
        try:
            with _paused_users_hold(self):
                return self.forward_decode(x)
        finally:
            self._keep = None
            self.B = 1
            self.rec_state = self.conv_states = None
            if held is not None:
                # Exact select (x * 1 + y * 0) with a [1, users, 1] mask broadcast over the channels.
                for w, old in zip(self._row_conv, held):
                    new_part = ttnn.multiply(w, keep.conv)
                    old_part = ttnn.multiply(old, keep.conv_hold)
                    kept = ttnn.add(new_part, old_part)
                    ttnn.copy(kept, w)
                    for t in (kept, new_part, old_part, old):
                        ttnn.deallocate(t)

    def _hold_paused(self, beta, g):
        """beta, g [users, 1, Nv] of a decode step -> zero for the users that do not take it (the recurrence is then
        the identity for them: no decay, no update)."""
        keep = self._keep
        if keep is None:
            return beta, g
        held = [ttnn.multiply(t, keep.gate) for t in (beta, g)]
        ttnn.deallocate(beta)
        ttnn.deallocate(g)
        return held

    def _take_user(self, user):
        """Point the qwen36 state attributes at B = 1 copies of this user's rows of the batch (and its carry)."""
        rec = ttnn.slice(self._row_rec, (user, 0, 0, 0), (user + 1, self.Nv, self.Dk, self.Dv))
        conv = [ttnn.slice(c, (0, user, 0), (1, user + 1, self.qkv_dim_tp)) for c in self._row_conv]
        self.B = 1
        self.rec_state, self.conv_states, self.conv_carry = rec, conv, self._carries[user]

    def _put_user(self, user):
        """Write the B = 1 state back into the user's rows of the batch, in place (consumes it). The recurrent state
        (the bulk) is a page copy at a runtime offset; the conv window (K rows of one tile row) is rebuilt by
        _write_index."""
        rows = self.Nv * self.Dk  # one user's rows of the [1, 1, users * Nv * Dk, Dv] view
        batch = ttnn.view(self._row_rec, (1, 1, self.n_users * rows, self.Dv))
        src = ttnn.view(self.rec_state, (1, 1, rows, self.Dv))
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            batch, src, 0, 0, 1, user * rows, 0, direct_offset=True
        )
        ttnn.deallocate(self.rec_state)
        for row, c in zip(self._row_conv, self.conv_states):
            self._write_index(row, c, user, dim=1)
        self.rec_state = self.conv_states = self.conv_carry = None

    def restart_rows(self, user, new_rows):
        """A new sequence for this user on the mesh rows new_rows (bool [rows]): zero its state there only."""
        self._take_user(user)
        keep = self._row_values(~torch.as_tensor(new_rows), ttnn.float32)
        for buf in [self.rec_state, self.conv_carry, *self.conv_states]:
            mask = keep if buf.dtype == ttnn.float32 else ttnn.typecast(keep, buf.dtype)
            kept = ttnn.multiply(buf, mask)
            ttnn.copy(kept, buf)
            ttnn.deallocate(kept)
            if mask is not keep:
                ttnn.deallocate(mask)
        ttnn.deallocate(keep)
        self._put_user(user)

    def forward_prefill_rows(self, x, user, row_valid, chunk_size=128):
        """Prefill chunk of this user on every mesh row: x [1, 1, T, dim], row_valid int [rows] (valid tokens of
        the chunk on each row; 0 = the row keeps its state). Returns the GDN output [1, 1, T, dim] (rows past their
        valid tokens: unused)."""
        self._take_user(user)
        T = x.shape[-2]
        valid = torch.as_tensor(row_valid)
        self._row_valid = valid
        mask = self._row_values((torch.arange(T)[None, :] < valid[:, None]).float()[:, :, None], ttnn.float32, T)
        saved = fused_chunk.chunk_gated_delta_rule_fused_adapter

        def masked(q, k, v, beta, g, *args, **kwargs):
            beta = ttnn.multiply(beta, mask)
            g = ttnn.multiply(g, mask)
            return saved(q, k, v, beta, g, *args, **kwargs)

        # capture_state rewrites the decode conv window of every row from the new conv state; a row that only
        # waits (a user decoding before this prefill) must keep its window, which has moved on since its prefill.
        waiting = valid == 0
        windows = [ttnn.clone(w) for w in self.conv_states] if waiting.any() else None
        fused_chunk.chunk_gated_delta_rule_fused_adapter = masked
        try:
            out = self.forward_prefill(x, chunk_size=chunk_size, capture_state=True)
        finally:
            fused_chunk.chunk_gated_delta_rule_fused_adapter = saved
            self._row_valid = None
            ttnn.deallocate(mask)
        if windows is not None:
            wait = self._row_values(waiting.float(), ttnn.bfloat16)
            for w, old in zip(self.conv_states, windows):
                kept = ttnn.where(wait, old, w)
                ttnn.copy(kept, w)
                for t in (kept, old):
                    ttnn.deallocate(t)
            ttnn.deallocate(wait)
        self._put_user(user)
        return out

    def _conv1d_prefill(self, qkv, T, conv_state):
        """qwen36's conv; with per-row valid tokens, the new conv state (the last K - 1 conv inputs) is taken at each
        row's last valid token instead of at T (at 0 valid tokens: the incoming state, i.e. unchanged)."""
        valid = getattr(self, "_row_valid", None)
        if valid is None:
            return super()._conv1d_prefill(qkv, T, conv_state)
        K = self.K
        carry = conv_state
        if carry is None:
            carry = ttnn.zeros(
                (1, K - 1, self.qkv_dim_tp), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh
            )
        xin = ttnn.concat([carry, qkv], dim=1)  # [1, K - 1 + T, C]: input row j is token j - (K - 1)
        if carry is not conv_state:
            ttnn.deallocate(carry)
        sel = torch.zeros(valid.shape[0], K - 1, T + K - 1)
        for r, e in enumerate(valid.tolist()):
            sel[r, torch.arange(K - 1), e + torch.arange(K - 1)] = 1.0  # tokens e - K + 1 .. e - 1
        sel_t = self._row_values(sel, ttnn.bfloat16, None)
        out, at_end = super()._conv1d_prefill(qkv, T, conv_state)
        ttnn.deallocate(at_end)
        new_state = ttnn.matmul(sel_t, xin, compute_kernel_config=_EXACT)
        ttnn.deallocate(sel_t)
        ttnn.deallocate(xin)
        return out, new_state

    def _row_values(self, values, dtype, _=None):
        """values [rows, *shape] -> one value per mesh row (the same on the row's columns), TILE [1, *shape]."""
        values = torch.as_tensor(values)
        cols = self.mesh.shape[1]
        per_device = values[:, None].expand(values.shape[0], cols, *values.shape[1:]).contiguous()
        t = per_chip(self.mesh, per_device, dtype, layout=ttnn.TILE_LAYOUT)  # [1, 1, *shape]
        return ttnn.reshape(t, (1, *values.shape[1:])) if values.dim() > 1 else t


@contextmanager
def _paused_users_hold(gdn):
    """The unfused decode recurrence (a qwen36 module function) with beta and g of paused users zeroed; the fused
    one is Qwen38GatedDeltaNet._recurrence_decode_fused."""
    saved = qwen36_gdn.recurrent_gated_delta_rule_decode_reordered_ttnn

    def held(q, k, v, beta, g, *args, **kwargs):
        beta, g = gdn._hold_paused(beta, g)
        return saved(q, k, v, beta, g, *args, **kwargs)

    qwen36_gdn.recurrent_gated_delta_rule_decode_reordered_ttnn = held
    try:
        yield
    finally:
        qwen36_gdn.recurrent_gated_delta_rule_decode_reordered_ttnn = saved


# One-hot row selection must reproduce the conv inputs exactly.
_EXACT = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)
