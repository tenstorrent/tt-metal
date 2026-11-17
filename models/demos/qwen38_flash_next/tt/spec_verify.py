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

Two verify steps, one commit (an exact per-user select on device, x * 1 + y * 0, of every user's state after its kept
inputs):
- OnePassVerifier: one pass of all k + 1 inputs through the layers (VerifyPass, Qwen38FlashNextModel.verify_slots).
  The dense blocks (embedding, hyper-connections, MoE, LM head) take every user's k + 1 rows in one call, rows a mesh
  row's 32-row tiles hold as padding in a plain step; the blocks with per-user state (GDN, attention, PLE) take the
  inputs in order and keep the state after each.
- ReferenceVerifier: the k + 1 inputs as k + 1 plain decode steps. The semantics the one-pass step must reproduce,
  and its test reference; no faster than plain decode.
"""

from dataclasses import dataclass, field

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.slots import per_chip, per_chip_local

# How a state tensor lays out the users it holds, for the per-user select masks:
ROW_USERS_DIM0 = "row_users_dim0"  # [users, ...] per chip: the users of the chip's mesh row (GDN recurrent state,
# PLE conv history)
ROW_USERS_DIM1 = "row_users_dim1"  # [1, users, ...] per chip: the row's users (GDN conv window taps)
CHIP_USER = "chip_user"  # [1, 1, 1, D] per chip: the chip's own user (QSA running block sum)


def mixer_rollback_states(layer):
    """The layer's GDN or attention state a decode step changes: [(name, tensor, layout)] (live buffers)."""
    i, att = layer.layer_idx, layer.attention
    if layer.is_linear:
        return [(f"layer {i} gdn recurrent", att._row_rec, ROW_USERS_DIM0)] + [
            (f"layer {i} gdn conv {j}", w, ROW_USERS_DIM1) for j, w in enumerate(att._row_conv)
        ]
    return [(f"layer {i} qsa block sum", att.indexer._acc, CHIP_USER)]


def ple_rollback_states(layer):
    """The PLE layer's conv history: [(name, tensor, layout)]; [] for the other layers."""
    if layer.ple is None:
        return []
    return [(f"layer {layer.layer_idx} ple history", layer.ple_history, ROW_USERS_DIM0)]


def rollback_states(model):
    """Every device tensor a decode step changes that a dropped input must not leave behind: [(name, tensor, layout)].
    The tensors are the model's live buffers (a decode trace reads them in place): commit() writes into them."""
    return [s for layer in model.layers for s in mixer_rollback_states(layer) + ple_rollback_states(layer)]


def ple_contexts(model):
    """The host n-gram contexts of every PLE layer's users: {(layer index, column): [rows, ngram - 1] copy}."""
    return {
        (layer.layer_idx, c): state.token_context.clone()
        for layer in model.layers
        if layer.ple is not None
        for c, state in enumerate(layer.ple_states)
    }


@dataclass
class VerifyPass:
    """A one-pass verify step through the layers (Qwen38FlashNextModel.verify_slots). The row residual holds every
    user's n = k + 1 inputs token-major: row t * cols + c is user c's input t, so input t of the row's users is one
    slice in the decode layout ([1, 1, cols, W]) and steps[t] is its decode SlotPass (positions p + t: its KV rows,
    RoPE rows, QSA inputs, n-gram embeddings, which users take it). The per-user state blocks run the inputs in order
    and record the state after input t in snapshots[t] (t < k: after all n it is the live state)."""

    steps: list  # n SlotPass("decode")
    ids: torch.Tensor  # int64 [rows, cols * n], token-major
    snapshots: list = field(default_factory=list)  # n - 1 dicts {state name: device copy}
    mode: str = "verify"
    ids_device: object = None

    def __post_init__(self):
        self.snapshots = [{} for _ in range(len(self.steps) - 1)]

    @property
    def n_tokens(self):
        return len(self.steps)

    def token_rows(self, x, t):
        """Input t's rows of a token-major row tensor [1, 1, n * cols, W] -> [1, 1, cols, W]."""
        cols = self.ids.shape[1] // self.n_tokens
        return ttnn.slice(x, (0, 0, t * cols, 0), (1, 1, (t + 1) * cols, x.shape[-1]))

    def record(self, t, states):
        """The state after input t (rollback_states entries): device copies into snapshots[t]; nothing for the last."""
        if t < len(self.snapshots):
            for name, tensor, _ in states:
                self.snapshots[t][name] = ttnn.clone(tensor)

    def free_snapshots(self):
        for snap in self.snapshots:
            for t in snap.values():
                ttnn.deallocate(t)
        self.snapshots = []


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


class _Verifier:
    """Verify steps of k drafts on a slot-users model (Qwen38FlashNextModel(slot_users=True)), eager: verify() runs a
    step, commit() keeps each user's state after its accepted inputs."""

    def __init__(self, model, k):
        assert model.slots is not None, "speculative decoding runs on the one-user-per-chip layout"
        assert k >= 1, f"k={k}"
        self.model = model
        self.k = k
        self._pending = None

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
        picks, snapshots, contexts = self._run(tokens, active)
        self._pending = (start, active, snapshots, contexts)
        return picks

    def _run(self, tokens, active):
        """-> (picks [rows, cols, k + 1], k state snapshots {name: copy}, k host n-gram contexts); positions + k + 1."""
        raise NotImplementedError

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
                select_states(model, snapshots, kept)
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


class OnePassVerifier(_Verifier):
    """Every user's k + 1 inputs in one pass through the layers (Qwen38FlashNextModel.verify_slots)."""

    def _run(self, tokens, active):
        picks, vpass, contexts = self.model.verify_slots(tokens, active)
        return picks, vpass.snapshots, contexts


class ReferenceVerifier(_Verifier):
    """The k + 1 inputs as k + 1 plain decode steps (the semantics; the test reference of OnePassVerifier)."""

    def _run(self, tokens, active):
        model, k = self.model, self.k
        snapshots, contexts, picks = [], [], []
        try:
            for t in range(k + 1):
                picks.append(torch.as_tensor(model.decode_slots(tokens[..., t], active, greedy=True)))
                if t < k:  # the state after t + 1 inputs (after all k + 1 it is the live state)
                    snapshots.append({name: ttnn.clone(s) for name, s, _ in rollback_states(model)})
                    contexts.append(ple_contexts(model))
        except Exception:
            for snap in snapshots:
                for s in snap.values():
                    ttnn.deallocate(s)
            raise
        return torch.stack(picks, dim=-1), snapshots, contexts


def select_states(model, snapshots, kept):
    """Each rollback state := the snapshot after the slot's kept inputs (the live state for kept = k + 1), per user, in
    place."""
    mesh = model.mesh
    for name, live, layout in rollback_states(model):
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
