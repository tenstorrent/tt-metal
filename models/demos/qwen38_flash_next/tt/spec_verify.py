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
from models.demos.qwen38_flash_next.tt.gumbel_coupling import coupled_requests
from models.demos.qwen38_flash_next.tt.slots import SlotDecodeInputs, chip_blocks

# How a state tensor lays out the users it holds, for the per-user select masks:
ROW_USERS_DIM0 = "row_users_dim0"  # [users, ...] per chip: the users of the chip's mesh row (GDN recurrent state,
# PLE conv history)
ROW_USERS_DIM1 = "row_users_dim1"  # [1, users, ...] per chip: the row's users (GDN conv window taps)
CHIP_USER = "chip_user"  # [1, 1, 1, D] per chip: the chip's own user (QSA running block sum)


def mixer_rollback_states(layer):
    """The layer's GDN or attention state a decode step changes: [(name, tensor, layout)] (live buffers). Names start
    with the layer's rollback_name (the MTP head's decoder layer has its own) or "layer <index>"."""
    i, att = getattr(layer, "rollback_name", f"layer {layer.layer_idx}"), layer.attention
    if layer.is_linear:
        return [(f"{i} gdn recurrent", att._row_rec, ROW_USERS_DIM0)] + [
            (f"{i} gdn conv {j}", w, ROW_USERS_DIM1) for j, w in enumerate(att._row_conv)
        ]
    return [(f"{i} qsa block sum", att.indexer._acc, CHIP_USER)]


def verify_recorded_states(layer):
    """What a one-pass verify step snapshots after each input of the layer: mixer_rollback_states, but nothing of a GDN
    layer with the prefix scan (Qwen38GatedDeltaNet.scan_ready), which leaves its recurrent state and conv window
    after input t in prefix slot t (tt/gdn_slots.py), nor the QSA block sum of an attention layer that runs a verify pass
    over all rows (P4: its sums in prefix slots too). commit_device skips a state the snapshots do not hold."""
    if layer.is_linear and layer.attention.scan_ready:
        return []
    if not layer.is_linear and getattr(layer, "attention_scan_ready", False):  # the block sum in prefix slots (P4)
        return []
    return mixer_rollback_states(layer)


def ple_rollback_states(layer):
    """The PLE layer's conv history: [(name, tensor, layout)]; [] for the other layers."""
    if layer.ple is None:
        return []
    return [(f"layer {layer.layer_idx} ple history", layer.ple_history, ROW_USERS_DIM0)]


def rollback_states(model):
    """Every device tensor a decode step changes that a dropped input must not leave behind: [(name, tensor, layout)].
    The tensors are the model's live buffers (a decode trace reads them in place): commit() writes into them."""
    out = [s for layer in model.layers for s in mixer_rollback_states(layer) + ple_rollback_states(layer)]
    mtp = getattr(model, "mtp", None)
    return out + (mixer_rollback_states(mtp.layer) if mtp is not None else [])


def ple_contexts(model):
    """The host n-gram contexts of every PLE layer's users: {(layer index, column): [rows, ngram - 1] copy}."""
    return {
        (layer.layer_idx, c): state.token_context.clone()
        for layer in model.layers
        if layer.ple is not None
        for c, state in enumerate(layer.ple_states)
    }


def restore_contexts(model, contexts, kept, k):
    """Host n-gram contexts: each slot that keeps kept <= k inputs takes its context after them (contexts[kept - 1],
    ple_contexts after each input but the last)."""
    if not contexts:
        return
    for i, c in contexts[0]:
        state = model.layers[i].ple_states[c]
        for r in range(model.rows):
            if kept[r, c] <= k:
                state.token_context[r] = contexts[kept[r, c] - 1][(i, c)][r]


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
    # The attention's inputs as n rows (slot_attention.VerifyAttentionRows, P4), shared by the attention layers that
    # run the whole block over all rows; None when none does.
    attention_rows: object = None
    # The 0 / 1 slot masks of the PLE layers' history select (ple_slots.slot_masks of GdnSlotSelection.ple_sel), made
    # once per pass for every PLE layer (they depend on the selection only); None: each layer makes its own.
    ple_masks: list = None
    # Every input's PLE n-gram embeddings at once ({PLE layer index: bf16 TILE [1, 1, n * users, E]}, token-major;
    # Qwen38FlashNextModel.verify_ngram_rows, chip rows); None: the layers join the steps' ngram.
    ple_rows: dict = None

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


def _mask_shape(layout, shape):
    """The per-chip shape of a state's select mask: the state's shape with the dims the mask broadcasts over set to 1
    (the tile dims, and every dim but the user dim of a row-users state)."""
    if layout == CHIP_USER:
        return (1,) * len(shape)
    if layout == ROW_USERS_DIM0:  # [users, *mid, H, W] -> [users, *mid, 1, 1]
        return (shape[0], *shape[1:-2], 1, 1)
    assert len(shape) == 3 and shape[0] == 1, f"{layout}: per-chip shape {tuple(shape)}"
    return (1, shape[1], 1)  # [1, users, W]: the users are the tile rows


def mask_host(mesh, weight, layout, shape, dtype):
    """A per-user value w [rows, cols] (a select weight, or the kept count) as a host mesh tensor broadcast to the
    state's mask shape (_mask_shape; chip (r, c) gets its users' values), for copy_host_to_device_tensor."""
    rows, cols = weight.shape
    w = weight.float()
    local = _mask_shape(layout, shape)
    if layout == CHIP_USER:  # chip (r, c): its own user
        values = w.reshape(rows, cols, *local)
    else:  # chip (r, c): the weights of mesh row r's users, along the user dim
        row_users = w[:, None, :].expand(rows, cols, cols)
        user_dim = 0 if layout == ROW_USERS_DIM0 else 1
        view = [rows, cols] + [1] * len(local)
        view[2 + user_dim] = cols
        values = row_users.reshape(view).expand(rows, cols, *local)
    return ttnn.from_torch(
        chip_blocks(values.contiguous()),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=(0, 1)),
    )


class CommitMasks:
    """The kept inputs of a commit as fixed device tensors (a traced commit reads them where it was captured): one
    tensor per state group (layout, mask shape, dtype), each user's kept count broadcast to the group's mask shape.
    commit_device derives the 0 / 1 select mask of every source on device (kept == j + 1), so a commit uploads one
    small tensor per group, not one mask per group and source."""

    def __init__(self, model, k):
        self.model, self.k = model, k
        self.groups = {}  # (layout, mask shape, dtype) -> index
        for _, live, layout in rollback_states(model):
            self.groups.setdefault(self.group_key(layout, live), len(self.groups))
        self.inputs = SlotDecodeInputs()  # the kept tensors, one per group

    @staticmethod
    def group_key(layout, live):
        return layout, _mask_shape(layout, tuple(live.shape)), live.dtype

    def write(self, kept):
        """kept int [rows, cols]: inputs each slot keeps (1 .. k + 1)."""
        mesh = self.model.mesh
        for (layout, shape, dtype), g in self.groups.items():
            self.inputs.write(mesh, str(g), mask_host(mesh, kept.float(), layout, shape, dtype))

    def kept(self, layout, live):
        return self.inputs.tensors[str(self.groups[self.group_key(layout, live)])]

    def free(self):
        self.inputs.free()


def commit_device(model, snapshots, masks):
    """Device ops only (a commit trace captures them): each rollback state := sum over sources j of source_j * mask_j
    (sources: the k snapshots, then the live state; mask_j = (kept == j + 1), one per group and source, derived here),
    in place. One mask is 1 per user, so the select is exact."""
    derived = {}

    def mask(layout, live, j):
        key = (CommitMasks.group_key(layout, live), j)
        if key not in derived:
            derived[key] = ttnn.eq(masks.kept(layout, live), float(j + 1), dtype=live.dtype)
        return derived[key]

    try:
        for name, live, layout in rollback_states(model):
            if (
                snapshots and name not in snapshots[0]
            ):  # a state the step did not run (the MTP head on a step without it)
                continue
            sources = [snap[name] for snap in snapshots] + [live]
            out = None
            for j, src in enumerate(sources):
                part = ttnn.multiply(src, mask(layout, live, j))
                if out is None:
                    out = part
                else:
                    total = ttnn.add(out, part)
                    ttnn.deallocate(out)
                    ttnn.deallocate(part)
                    out = total
            ttnn.copy(out, live)  # in place: the traces read the state there
            ttnn.deallocate(out)
    finally:
        for t in derived.values():
            ttnn.deallocate(t)


class _Verifier:
    """Verify steps of k drafts on a slot-users model (Qwen38FlashNextModel(slot_users=True)), eager: verify() runs a
    step, commit() keeps each user's state after its accepted inputs."""

    # Whether the step's GDN layers run the prefix scan when it is switched on (one pass), so commit() writes each
    # user's slot instead of rolling the recurrent state back (tt/gdn_slots.py).
    uses_gdn_slots = False
    # Whether the step's MTP drafts chain to depth k (tt/mtp.py MtpChain; with the head loaded and k >= 2).
    uses_mtp_chain = False

    def __init__(self, model, k):
        assert model.slots is not None, "speculative decoding runs on the one-user-per-chip layout"
        assert k >= 1, f"k={k}"
        self.model = model
        self.k = k
        self._pending = None
        if self.uses_gdn_slots:
            model.prepare_gdn_scan(k)
        self.chain = model.prepare_mtp_chain(k) if self.uses_mtp_chain else None

    def verify(self, tokens, active, sampling=None):
        """tokens int [rows, cols, k + 1]: each slot's inputs (its last emitted token, then its drafts); active bool
        [rows, cols] (the slots that take the step) or [rows, cols, k + 1] (the inputs each slot takes: 0..d for d
        drafts, model.verify_input_activity) -> greedy picks int64 [rows, cols, k + 1] (pick i follows input i). The
        state then holds the inputs taken until commit(). sampling: a tt/spec_sampling.py VerifySampling; when one of
        its requests samples, the step returns its sampled targets instead (sample_verify_targets: accept() of them
        is the point-mass rejection sampling of the drafts); None or all greedy: the greedy step. With the model's
        spec_gumbel (one pass only) a sampled step whose requests the device draw serves is Gumbel-coupled instead
        (tt/gumbel_coupling.py: the picks and the MTP drafts drawn on device with shared noise; the greedy accept)."""
        model, k = self.model, self.k
        assert self._pending is None, "verify: commit the previous step first"
        tokens = torch.as_tensor(tokens, dtype=torch.long)
        assert tuple(tokens.shape) == (model.rows, model.cols, k + 1), f"inputs {tuple(tokens.shape)}, k={k}"
        inputs_taken = model.verify_input_activity(active, k + 1)
        active = inputs_taken[..., 0]
        model.check_verify_positions(inputs_taken)
        start = model.slots.position.clone()
        sample = coupled = None
        if sampling is not None and sampling.active:
            requests = coupled_requests(sampling.requests) if self.couples() else None
            if requests is not None:  # (rows, the sampled users, the positions before the step)
                coupled = (model.coupled_rows(k + 1), requests, start)
            else:
                sample = lambda outputs: sampling.targets(outputs, tokens, inputs_taken)  # noqa: E731
        picks, snapshots, contexts = self._run(tokens, inputs_taken, sample, coupled)
        self._pending = (start, active, snapshots, contexts)
        return picks

    def couples(self):
        """Whether this verifier's sampled steps may be Gumbel-coupled (tt/gumbel_coupling.py): one pass, the model's
        spec_gumbel."""
        return False

    def _run(self, tokens, active, sample=None, coupled=None):
        """active: the inputs each slot takes [rows, cols, k + 1]; sample: None or the sampled step's targets callable
        (model.verify_slots); coupled: None or a coupled step's (CoupledRows, requests, start) -> (picks [rows, cols,
        k + 1], k state snapshots {name: copy}, k host n-gram contexts); the active slots' positions + k + 1."""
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
            if self.uses_gdn_slots:
                model.select_gdn_slots(kept, active)  # every step: the slot of each user's kept state
            if bool((kept <= k).any()):
                select_states(model, snapshots, kept)
                restore_contexts(model, contexts, kept, k)
        finally:
            for snap in snapshots:
                for s in snap.values():
                    ttnn.deallocate(s)
        model.slots.position[active] = start[active] + kept[active]


class OnePassVerifier(_Verifier):
    """Every user's k + 1 inputs in one pass through the layers (Qwen38FlashNextModel.verify_slots). With the MTP head
    loaded, drafts holds its drafts of the last step ([rows, cols, k + 1]: draft j follows pick j)."""

    drafts = None
    uses_gdn_slots = True
    uses_mtp_chain = True

    def chain_drafts(self, first, kept, active, limits, from_verify=True, depth=None):
        """After commit (or after mtp_first_draft, from_verify=False): drafts 1..k of every user, draft 1 = first,
        drafts 2..k chained on the MTP head (Qwen38FlashNextModel.mtp_chain_drafts) -> int64 [rows, cols, k]."""
        return self.model.mtp_chain_drafts(first, kept, active, limits, self.k, from_verify, depth=depth)

    def couples(self):
        return bool(getattr(self.model, "spec_gumbel", False))

    def _run(self, tokens, active, sample=None, coupled=None):
        picks, vpass, contexts, self.drafts = self.model.verify_slots(tokens, active, sample=sample, coupled=coupled)
        self._draft_candidates = getattr(self.model, "verify_draft_candidates", None)
        return picks, vpass.snapshots, contexts

    def draft_candidates(self):
        """The MTP head's candidates of the last step's verify rows (tt/model.py DraftCandidates) when it was a sampled
        step with spec_sampled_drafts, else None (tt/spec_sampling.py SampledDrafts.draw)."""
        return getattr(self, "_draft_candidates", None)


class ReferenceVerifier(_Verifier):
    """The k + 1 inputs as k + 1 plain decode steps (the semantics; the test reference of OnePassVerifier)."""

    def _run(self, tokens, active, sample=None, coupled=None):
        assert sample is None and coupled is None, "the reference verify step is greedy only"
        model, k = self.model, self.k
        snapshots, contexts, picks = [], [], []
        try:
            for t in range(k + 1):
                picks.append(torch.as_tensor(model.decode_slots(tokens[..., t], active[..., t], greedy=True)))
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
    """Eager commit: each rollback state := the snapshot after the slot's kept inputs (the live state for kept = k + 1),
    per user, in place."""
    masks = CommitMasks(model, len(snapshots))
    try:
        masks.write(kept)
        commit_device(model, snapshots, masks)
    finally:
        masks.free()
