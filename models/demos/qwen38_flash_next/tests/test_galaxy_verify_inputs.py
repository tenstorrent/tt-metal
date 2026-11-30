# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The device side of a verify step's packed inputs (tt/slots.py VerifyInputs, S2 of the speculative decoding plan) on
the Galaxy, on the bounded random-weight stack of test_galaxy_slots. Short: one model build, no decode step.

- test_packed_sets_unpack_like_separate_writes: every input set sliced out of the one packed row on device unpacks
  (Qwen38FlashNextModel._unpack_decode) to the same bits as the same set written the old way, as its own position and
  token packs (two SlotDecodeInputs writes per set), for users with different draft counts and one user waiting.
- test_one_set_equals_plain_decode_inputs: k = 0, the verify inputs of a step with one input per user unpack to the
  same bits as decode_inputs of a plain decode step (the n-gram contexts are put back in between, so both look up the
  same embeddings).

Prepared 2026-11-23, NOT run (no Galaxy access in the session that wrote it). The chip-rows case (TEN-150) added
2026-11-29, not run yet either.
"""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _model
from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import K, _grid, _repeating_prompts
from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE
from models.demos.qwen38_flash_next.tt.slots import SlotDecodeInputs, VerifyInputs, packed_host_tensor

VOCAB_LIMIT = 2000  # draft and prompt ids from the first ids of the vocabulary, as test_galaxy_speculative


def _ngram_contexts(model):
    """Copies of every PLE layer's per-user n-gram contexts (host tensors) -> [[tensor per user] per layer]."""
    return [[torch.as_tensor(st.token_context).clone() for st in layer.ple_states] for layer in model._ple_layers()]


def _set_ngram_contexts(model, saved):
    for layer, contexts in zip(model._ple_layers(), saved):
        for st, context in zip(layer.ple_states, contexts):
            st.token_context = context.clone()


def _same_contexts(a, b):
    return all(torch.equal(x, y) for la, lb in zip(a, b) for x, y in zip(la, lb))


def _chip_bits(t):
    """A device tensor -> its bits chip by chip (floats viewed as integers of their width, so -0 / NaN compare as
    bits) [chips, ...]."""
    chips = [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]
    out = []
    for c in chips:
        if c.dtype in (torch.float32, torch.bfloat16):
            c = c.view(torch.int32 if c.dtype == torch.float32 else torch.int16)
        out.append(c)
    return torch.stack(out)


def _unpacked(model, inputs, owned):
    """_unpack_decode's device tensors -> {name: tensor}."""
    ids, rows, cos, sin, qsa, keep, ngram = model._unpack_decode(inputs, owned)
    out = {"ids": ids, "rows": rows, "cos": cos, "sin": sin}
    out.update({f"keep.{name}": getattr(keep, name) for name in ("gate", "conv", "conv_hold", "ple", "ple_hold")})
    if qsa is not None:
        out.update({f"qsa.{name}": t for name, t in qsa.tensors.items()})
    out.update({f"ngram.{i}": t for i, t in ngram.items()})
    return out


def _differ(model, a, b):
    """Two SlotDecodeInputs on device -> the names of the unpacked tensors whose bits differ."""
    owned = []
    try:
        x, y = _unpacked(model, a, owned), _unpacked(model, b, owned)
        assert x.keys() == y.keys(), f"unpacked fields {sorted(x)} vs {sorted(y)}"
        return [name for name in x if not torch.equal(_chip_bits(x[name]), _chip_bits(y[name]))]
    finally:
        for t in owned:
            ttnn.deallocate(t)


def _prefilled(mesh_device, seed):
    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, VOCAB_LIMIT), torch.Generator().manual_seed(seed))
    first = gen.prefill_forward(prompts).argmax(dim=-1)
    return model, gen, cfg, first


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(1800)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
@pytest.mark.parametrize("layout", ["one-row", "row-tokens", "chip-rows"])
def test_packed_sets_unpack_like_separate_writes(mesh_device, layout):
    """layout: one row per chip; the token rows once per mesh row in their own tensor (model.verify_row_tokens); the
    TEN-150 chip rows (model.verify_chip_rows: one per-chip row, each chip its own user's n-gram embeddings gathered
    along the mesh row on device, the borrowed persistent host buffer; written twice, so the second write goes through
    the in-place path)."""
    model, gen, cfg, first = _prefilled(mesh_device, seed=41)
    model.verify_row_tokens = layout != "one-row"
    model.verify_chip_rows = layout == "chip-rows"
    users = first.shape[0]
    g = torch.Generator().manual_seed(43)
    drafts = torch.randint(10, min(cfg.vocab_size, VOCAB_LIMIT), (users, K), generator=g)
    tokens = _grid(model, gen, torch.cat([first[:, None], drafts], dim=1), 0, shape=(K + 1,))
    # User u takes inputs 0..d with d = u mod (K + 1) drafts; the last user waits (takes no input).
    takes = torch.stack([torch.arange(K + 1) <= u % (K + 1) for u in range(users)])
    takes[-1] = False
    activity = _grid(model, gen, takes, False, torch.bool, shape=(K + 1,))

    contexts = _ngram_contexts(model)
    packed = VerifyInputs(K + 1)
    if layout == "chip-rows":  # a first write of other values, then the step's: the in-place write is the one checked
        model.verify_inputs(tokens + 1, activity, packed)
        _set_ngram_contexts(model, contexts)
    model.verify_inputs(tokens, activity, packed)
    if layout == "chip-rows":
        host = packed.chip_host
        print(f"VERIFY_INPUTS chip rows: host tensor borrowed {host.borrowed}, builds {host.builds}")
    after = _ngram_contexts(model)
    # The old path's host packs of the same sets: the same n-gram lookups from the same contexts.
    _set_ngram_contexts(model, contexts)
    ngram, _ = model._verify_ngram(tokens, activity[..., 0])
    assert _same_contexts(_ngram_contexts(model), after), "the n-gram lookup advanced the contexts differently"

    owned, separate = [], []
    try:
        sets = model.verify_device_sets(packed, owned)
        for t, view in enumerate(packed.sets):
            one = SlotDecodeInputs()
            one.tokens, one.positions, one.active, one.width = view.tokens, view.positions, view.active, view.width
            position_row = model.decode_pack().host(model.decode_fields(view.positions, view.active))
            input_ngram = {i: values[:, :, t] for i, values in ngram.items()}
            # The verify sets carry their ids in their token row (verify_token_pack, ids_in_token_pack); with device
            # token feedback the plain token pack has none (they come from token_ids): the same pack as the sets.
            fields = model.token_fields(view.tokens, view.active, ngram=input_ngram, with_ids=True)
            token_row = model.verify_token_pack().host(fields)
            one.ids_in_token_pack = True
            one.write(model.mesh, "packed", packed_host_tensor(model.mesh, position_row))
            one.write(model.mesh, "token_packed", packed_host_tensor(model.mesh, token_row))
            separate.append(one)
        for t, (a, b) in enumerate(zip(sets, separate)):
            differ = _differ(model, a, b)
            print(f"VERIFY_INPUTS set {t}: {len(differ)} fields differ {differ}")
            assert not differ, f"input set {t}: the packed row's slice unpacks differently in {differ}"
    finally:
        for one in separate:
            one.free()
        for t in owned:
            ttnn.deallocate(t)
        packed.free()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(1800)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_one_set_equals_plain_decode_inputs(mesh_device):
    model, gen, _, first = _prefilled(mesh_device, seed=47)
    users = first.shape[0]
    active_users = torch.tensor([u != users - 1 for u in range(users)])  # the last user waits
    active = _grid(model, gen, active_users, False, torch.bool)
    tokens = _grid(model, gen, first, 0)

    contexts = _ngram_contexts(model)
    packed = VerifyInputs(1)
    model.verify_inputs(tokens[..., None], active, packed)
    _set_ngram_contexts(model, contexts)
    plain = model.decode_inputs(tokens, active)
    owned = []
    try:
        (verify_set,) = model.verify_device_sets(packed, owned)
        differ = _differ(model, verify_set, plain)
        print(f"VERIFY_INPUTS k0: {len(differ)} fields differ {differ}")
        assert not differ, f"k = 0 verify inputs differ from plain decode inputs in {differ}"
    finally:
        for t in owned:
            ttnn.deallocate(t)
        plain.free()
        packed.free()
