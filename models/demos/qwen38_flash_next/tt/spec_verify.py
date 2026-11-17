# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify steps of greedy speculative decoding on the device, one user per chip (tt/speculative.py has the host side:
drafts, acceptance).

A verify step feeds every user k + 1 inputs at its positions p .. p + k (its last emitted token and k drafts) and picks
the greedy token after each. The host then accepts a prefix of the drafts, so each user keeps the state after
`kept` = a + 1 of its inputs and drops the rest. What a dropped input leaves behind:
- GDN: the recurrent state and the conv window of the row's users (per mesh row, users side by side);
- PLE: the conv history of the row's users (device) and each user's n-gram context (host);
- QSA indexer: each chip's running block sum (attention layers);
- the host slot positions.
KV rows, QSA token keys and pooled blocks past a user's kept position are left stale: a later step writes them again
before any query reads them (a decode reads up to its own position; a block is pooled again when its last token
arrives).

ReferenceVerifier runs the k + 1 inputs as k + 1 plain decode steps, keeping a device copy of the state after each,
and commit() selects every user's state after its kept inputs (an exact per-user select on device, x * 1 + y * 0).
It is the semantics a one-pass verify step must reproduce, and its test reference; it is no faster than plain decode.
"""

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.slots import per_chip, per_chip_local

# How a state tensor lays out the users it holds, for the per-user select masks:
ROW_USERS_DIM0 = "row_users_dim0"  # [users, ...] per chip: the users of the chip's mesh row (GDN recurrent state,
# PLE conv history)
ROW_USERS_DIM1 = "row_users_dim1"  # [1, users, ...] per chip: the row's users (GDN conv window taps)
CHIP_USER = "chip_user"  # [1, 1, 1, D] per chip: the chip's own user (QSA running block sum)


def rollback_states(model):
    """Every device tensor a decode step changes that a dropped input must not leave behind: [(name, tensor, layout)].
    The tensors are the model's live buffers (a decode trace reads them in place): commit() writes into them."""
    out = []
    for i, layer in enumerate(model.layers):
        att = layer.attention
        if layer.is_linear:
            out.append((f"layer {i} gdn recurrent", att._row_rec, ROW_USERS_DIM0))
            out += [(f"layer {i} gdn conv {j}", w, ROW_USERS_DIM1) for j, w in enumerate(att._row_conv)]
        else:
            out.append((f"layer {i} qsa block sum", att.indexer._acc, CHIP_USER))
        if layer.ple is not None:
            out.append((f"layer {i} ple history", layer.ple_history, ROW_USERS_DIM0))
    return out


def _mask(mesh, weight, layout, shape, dtype):
    """Per-user select weight w [rows, cols] (0 / 1) as a per-chip mask for a state of this layout and per-chip shape:
    the state's shape with its last two dims (and the user dim of a CHIP_USER state) 1, so the multiply broadcasts
    only over the tile dims."""
    rows, cols = weight.shape
    w = weight.float()
    if layout == CHIP_USER:
        return per_chip(mesh, w.reshape(rows, cols, *([1] * (len(shape) - 2))), dtype, layout=ttnn.TILE_LAYOUT)
    row_users = w[:, None, :].expand(rows, cols, cols)  # chip (r, c): the weights of mesh row r's users
    if layout == ROW_USERS_DIM0:  # [users, *mid, H, W] -> [users, *mid, 1, 1]
        mid = tuple(shape[1:-2])
        local = row_users.reshape(rows, cols, cols, *([1] * len(mid)), 1, 1).expand(rows, cols, cols, *mid, 1, 1)
    else:  # [1, users, W]: the users are the tile rows -> [1, users, 1]
        assert len(shape) == 3 and shape[0] == 1, f"{layout}: per-chip shape {tuple(shape)}"
        local = row_users.reshape(rows, cols, 1, cols, 1)
    return per_chip_local(mesh, local.contiguous(), dtype)


class ReferenceVerifier:
    """Verify steps of k drafts on a slot-users model (Qwen38FlashNextModel(slot_users=True)), eager."""

    def __init__(self, model, k):
        assert model.slots is not None, "speculative decoding runs on the one-user-per-chip layout"
        assert k >= 1, f"k={k}"
        self.model = model
        self.k = k
        self._pending = None

    def _ple_contexts(self):
        return {
            (i, c): state.token_context.clone()
            for i, layer in enumerate(self.model.layers)
            if layer.ple is not None
            for c, state in enumerate(layer.ple_states)
        }

    def verify(self, tokens, active):
        """tokens int [rows, cols, k + 1]: each slot's inputs (its last emitted token, then its drafts); active bool
        [rows, cols]: the slots that take the step -> greedy picks int64 [rows, cols, k + 1] (pick i follows input i).
        The state then holds all k + 1 inputs until commit()."""
        model, k = self.model, self.k
        assert self._pending is None, "verify: commit the previous step first"
        tokens = torch.as_tensor(tokens, dtype=torch.long)
        active = torch.as_tensor(active, dtype=torch.bool)
        assert tuple(tokens.shape) == (model.rows, model.cols, k + 1), f"inputs {tuple(tokens.shape)}, k={k}"
        start = model.slots.position.clone()
        assert not active.any() or int(start[active].max()) + k < model.args.max_seq_len, "verify past max_seq_len"
        snapshots, contexts, picks = [], [], []
        try:
            for t in range(k + 1):
                picks.append(torch.as_tensor(model.decode_slots(tokens[..., t], active, greedy=True)))
                if t < k:  # the state after t + 1 inputs (after all k + 1 it is the live state)
                    snapshots.append({name: ttnn.clone(s) for name, s, _ in rollback_states(model)})
                    contexts.append(self._ple_contexts())
        except Exception:
            for snap in snapshots:
                for s in snap.values():
                    ttnn.deallocate(s)
            raise
        self._pending = (start, active, snapshots, contexts)
        return torch.stack(picks, dim=-1)

    def commit(self, kept):
        """kept int [rows, cols]: inputs each active slot keeps (1 .. k + 1; the host's accept). Every active slot's
        state and position go back to their values after its kept inputs; inactive slots are unchanged."""
        model, k = self.model, self.k
        assert self._pending is not None, "commit without a verify step"
        start, active, snapshots, contexts = self._pending
        self._pending = None
        kept = torch.where(active, torch.as_tensor(kept, dtype=torch.long), k + 1)
        try:
            assert bool(((kept >= 1) & (kept <= k + 1)).all()), f"kept {kept.tolist()} outside 1..{k + 1}"
            if bool((kept <= k).any()):
                self._select_states(snapshots, kept)
                for i, c in contexts[0]:
                    state = model.layers[i].ple_states[c]
                    for r in range(model.rows):
                        if kept[r, c] <= k:
                            state.token_context[r] = contexts[kept[r, c] - 1][(i, c)][r]
        finally:
            for snap in snapshots:
                for s in snap.values():
                    ttnn.deallocate(s)
        model.slots.position[active] = start[active] + kept[active]

    def _select_states(self, snapshots, kept):
        """Each state := the snapshot after the slot's kept inputs (the live state for kept = k + 1), per user."""
        mesh = self.model.mesh
        for name, live, layout in rollback_states(self.model):
            sources = [snap[name] for snap in snapshots] + [live]
            shape = tuple(live.shape)
            out = None
            for j, src in enumerate(sources):
                weight = (kept == j + 1).float()
                if not bool(weight.any()):
                    continue
                mask = _mask(mesh, weight, layout, shape, live.dtype)
                part = ttnn.multiply(src, mask)
                ttnn.deallocate(mask)
                if out is None:
                    out = part
                else:
                    total = ttnn.add(out, part)
                    ttnn.deallocate(out)
                    ttnn.deallocate(part)
                    out = total
            ttnn.copy(out, live)  # in place: a decode trace reads the state there
            ttnn.deallocate(out)
