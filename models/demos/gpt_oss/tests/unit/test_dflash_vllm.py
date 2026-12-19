# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the vllm-tt-plugin DFlash models (tt/dflash/vllm.py, vllm_batched.py): which drafts have a KV
slot (vLLM's block size, not the drafter's), no round when the anchor's block is not allocated, the plain decode for
steps with sampled rows, and slot_remap. ttnn, the generator and the plugin are stubs; the DFlash runner is a fake
that records rounds."""

import importlib
import sys
import types
from dataclasses import dataclass

import pytest
import torch

K = 7
KV_BLOCK = 32  # vLLM's block size here: not the drafter's 64 (dflash/draft.py)
DRAFT_BLOCK = 64
MAX_LEN = 4096
WIDTH = MAX_LEN // KV_BLOCK
PLACEHOLDER = -1


class _Generator:
    """Stub of models.ttt_compat.tt.generator_vllm.GptOssForCausalLM: the plain decode samples 99 for every row."""

    model_capabilities = {}

    def __init__(self, *args, **kwargs):
        self.data_parallel = 1
        self.model_args = [types.SimpleNamespace(max_seq_len=MAX_LEN)]
        self.calls = []

    def decode_forward(self, *args, page_tables_per_layer=None, **kwargs):
        self.calls.append("plain")
        self.plain_inputs = (kwargs["tokens"].clone(), kwargs.get("start_pos"))
        return torch.full((kwargs["tokens"].shape[0],), 99, dtype=torch.int32)

    def release_request(self, slot):
        self.calls.append(("release", slot))

    def _apply_sampling_slot_remap(self, slot_remap):
        self.calls.append("remap")

    def _prepare_decode_sampling_state(self, sampling, **kwargs):
        self.calls.append("sampling")


@dataclass
class _Out:
    draft_token_ids: object = None
    num_valid: object = None
    spec_mode: str = None
    argmax_ids: object = None
    hidden: object = None


def _stub_modules():
    ttnn = types.ModuleType("ttnn")
    ttnn.FabricRouterConfig = types.SimpleNamespace
    ttnn.synchronize_device = lambda *a, **k: None
    ttnn.event_synchronize = lambda *a, **k: None
    gen = types.ModuleType("models.ttt_compat.tt.generator_vllm")
    gen.GptOssForCausalLM = _Generator
    plugin = types.ModuleType("vllm_tt_plugin")
    spec = types.ModuleType("vllm_tt_plugin.spec_decode")
    spec.PLACEHOLDER_TOKEN_ID = PLACEHOLDER
    spec.DraftOutput = lambda draft_token_ids, num_valid: _Out(draft_token_ids=draft_token_ids, num_valid=num_valid)
    spec.VerifyOutput = lambda spec_mode, argmax_ids, hidden: _Out(spec_mode=spec_mode, argmax_ids=argmax_ids)
    spec.SpecPlan = lambda **kw: types.SimpleNamespace(accepted=True, **kw)
    spec.SpecReject = lambda reason, supported_k: types.SimpleNamespace(accepted=False, reason=reason)
    plugin.spec_decode = spec
    return {
        "ttnn": ttnn,
        "models.ttt_compat.tt.generator_vllm": gen,
        "vllm_tt_plugin": plugin,
        "vllm_tt_plugin.spec_decode": spec,
    }


MODS = ("models.demos.gpt_oss.tt.dflash.vllm", "models.demos.gpt_oss.tt.dflash.vllm_batched")
# vllm_batched's settings and mixin modules (vllm_batched_*.py): imported afresh with it, on the stubs
BATCHED_PARTS = tuple(
    f"{MODS[1]}_{p}" for p in ("config", "build", "b1", "rounds", "steps", "lookup", "prefill", "swr")
)


def _reimport_batched():
    """vllm_batched imported again with its parts, so their DFLASH_* settings are read again from the environment."""
    for m in (MODS[1],) + BATCHED_PARTS:
        sys.modules.pop(m, None)
    return importlib.import_module(MODS[1])


@pytest.fixture
def dflash(monkeypatch):
    for name, mod in _stub_modules().items():
        monkeypatch.setitem(sys.modules, name, mod)
    saved = {m: sys.modules.pop(m, None) for m in MODS + BATCHED_PARTS}
    vllm = importlib.import_module(MODS[0])
    batched = importlib.import_module(MODS[1])
    yield vllm, batched
    for m, mod in saved.items():
        sys.modules.pop(m, None)
        if mod is not None:
            sys.modules[m] = mod


def _pt(blocks):
    """A page-table row with `blocks` allocated blocks (ids 1..), the rest the null block 0."""
    row = torch.zeros(WIDTH, dtype=torch.int32)
    row[:blocks] = torch.arange(1, blocks + 1, dtype=torch.int32)
    return row


@pytest.mark.parametrize(
    "blocks, position, expected",
    [
        (2, 10, K),  # positions 10..17 in block 0
        (1, 28, 3),  # 28 in block 0; 29, 30, 31 too; 32 (block 1) is not allocated
        (1, 31, 0),  # the anchor at the block's last position, no draft slot
        (1, 32, -1),  # the anchor's own block is not allocated
        (3, 60, K),  # 60..67 across blocks 1 and 2: both allocated (a drafter block of 64 would read only block 0)
    ],
)
def test_allocated_drafts_uses_vllm_block_size(dflash, blocks, position, expected):
    vllm, _ = dflash
    assert vllm.allocated_drafts(_pt(blocks), KV_BLOCK, position) == expected


class _Runner:
    """Fake DFlashRunner: records rounds; a round's drafts are anchor + 1 .., its argmaxes accept every draft."""

    def __init__(self):
        self.draft = types.SimpleNamespace(block_size=DRAFT_BLOCK, mask_token_id=0)
        self.rounds = []


def _single(dflash, monkeypatch, blocks):
    vllm, _ = dflash
    m = vllm.GptOssDFlashForCausalLM()
    m._dflash = _Runner()
    m._kv_block_size = KV_BLOCK
    m._dflash_pt_width = WIDTH

    def replay(anchor, position, resync):
        m._dflash.rounds.append((anchor, position, resync))
        drafts = [anchor + 1 + i for i in range(K)]
        return vllm.RetainedProposal(anchor, position, drafts, drafts + [anchor + K + 1])

    monkeypatch.setattr(m, "_replay", replay)
    monkeypatch.setattr(m, "_queue_next", lambda: None)
    m._session = 0
    m._page_table = _pt(blocks)
    return m


def _propose(m, anchor, position):
    return m.propose_draft_tokens(K, torch.tensor([[anchor]]), torch.tensor([[position]]), torch.tensor([1]))


def test_single_offers_only_allocated_drafts(dflash, monkeypatch):
    m = _single(dflash, monkeypatch, blocks=1)
    out = _propose(m, 100, 28)
    assert m._dflash.rounds == [(100, 28, True)]
    assert int(out.num_valid[0]) == 3 and out.draft_token_ids[0, :3].tolist() == [101, 102, 103]


def test_single_no_round_without_the_anchor_block(dflash, monkeypatch):
    m = _single(dflash, monkeypatch, blocks=1)
    out = _propose(m, 100, 32)
    assert m._dflash.rounds == [] and int(out.num_valid[0]) == 0
    assert m._session == 0, "the session continues"
    # the next (ordinary) step has the block: one round from its own token answers it
    sampling = types.SimpleNamespace(temperature=[0.0])
    kwargs = dict(tokens=torch.tensor([[100]]), start_pos=torch.tensor([32]), page_table=_pt(2).reshape(1, -1),
                  sampling_params=sampling, reload_inputs=False, reload_sampling_params=False,
                  reset_sampling_state=False)  # fmt: skip
    out = m.decode_forward(**kwargs)
    assert m._dflash.rounds == [(100, 32, True)] and out.tolist() == [101]
    assert "plain" not in m.calls


def test_single_sampled_row_runs_the_plain_decode(dflash, monkeypatch):
    m = _single(dflash, monkeypatch, blocks=2)
    sampling = types.SimpleNamespace(temperature=[0.7])
    out = m.decode_forward(tokens=torch.tensor([[100]]), start_pos=torch.tensor([10]), sampling_params=sampling)
    assert m.calls == ["plain"] and out.tolist() == [99] and m._session is None


def _batched(dflash, rows_allocated=4):
    _, batched = dflash
    m = batched.GptOssBatchedDFlashForCausalLM()
    m._dflash = _Runner()
    m._kv_block_size = KV_BLOCK
    m._dflash_pt_width = WIDTH
    m._pt = torch.stack([_pt(rows_allocated)] * batched.USERS)
    return m, batched


def test_batched_has_no_sampled_ids_capability(dflash, monkeypatch):
    _, batched = dflash
    assert not batched.GptOssBatchedDFlashForCausalLM.model_capabilities.get("spec_ids_are_sampled", False)
    # DFLASH_SAMPLE: the rounds' verify ids are the device's draws
    monkeypatch.setenv("DFLASH_SAMPLE", "1")
    sampled = _reimport_batched()
    assert sampled.GptOssBatchedDFlashForCausalLM.model_capabilities["spec_ids_are_sampled"] is True


def test_batched_sampled_row_runs_the_plain_decode(dflash, monkeypatch):
    m, batched = _batched(dflash)
    monkeypatch.setattr(m, "_round", lambda rows: pytest.fail("no round on a step with a sampled row"))
    p = dflash[0].RetainedProposal(5, 10, list(range(K)), list(range(K + 1)))
    m._props[0] = p
    sampling = types.SimpleNamespace(temperature=[0.0, 0.8])
    out = m.decode_forward(tokens=torch.tensor([[5], [6]]), start_pos=torch.tensor([10, 20]), sampling_params=sampling)
    assert m.calls == ["plain"] and out.tolist() == [99, 99]
    assert m._props[0] is None, "the plain decode moved every row past its proposal"
    # vLLM offers that step's requests no drafts: no round at the proposal either
    out = m.propose_draft_tokens(K, torch.tensor([[7], [8]]), torch.tensor([[11], [21]]), torch.tensor([1, 1]))
    assert int(out.num_valid.sum()) == 0


def test_batched_sample_rounds_answer_a_sampled_row(dflash, monkeypatch):
    """DFLASH_SAMPLE: the rounds draw a temperature row's tokens; a penalty still runs the plain decode."""
    monkeypatch.setenv("DFLASH_SAMPLE", "1")
    vllm, batched = dflash
    batched = _reimport_batched()
    m, _ = _batched((vllm, batched))
    monkeypatch.setattr(
        m,
        "_round",
        lambda rows: {u: vllm.RetainedProposal(t, p, [0] * K, [t + 1] * (K + 1)) for u, (t, p) in rows.items()},
    )
    sampling = types.SimpleNamespace(temperature=[0.0, 0.8], top_k=[1, 32], top_p=[1.0, 0.9], seed=[None, 7])
    step = dict(reload_inputs=False, reload_sampling_params=False, reset_sampling_state=False)
    out = m.decode_forward(tokens=torch.tensor([[5], [6]]), start_pos=torch.tensor([10, 20]), sampling_params=sampling,
                           **step)  # fmt: skip
    assert out.tolist() == [6, 7] and "plain" not in m.calls
    sampling.repetition_penalty = [1.0, 1.1]
    out = m.decode_forward(tokens=torch.tensor([[6], [7]]), start_pos=torch.tensor([11, 21]), sampling_params=sampling,
                           **step)  # fmt: skip
    assert m.calls[-1] == "plain" and out.tolist() == [99, 99]


def test_batched_greedy_step_keeps_the_sampler_current(dflash, monkeypatch):
    m, batched = _batched(dflash)
    vllm = dflash[0]
    monkeypatch.setattr(
        m,
        "_round",
        lambda rows: {u: vllm.RetainedProposal(t, p, [0] * K, [t + 1] * (K + 1)) for u, (t, p) in rows.items()},
    )
    sampling = types.SimpleNamespace(temperature=[0.0, 0.0])
    out = m.decode_forward(tokens=torch.tensor([[5], [6]]), start_pos=torch.tensor([10, 20]), sampling_params=sampling,
                           reload_inputs=False, reload_sampling_params=True, reset_sampling_state=False)  # fmt: skip
    assert out.tolist() == [6, 7]
    assert "sampling" in m.calls and "plain" not in m.calls


def test_batched_slot_remap_must_be_a_permutation(dflash, expect_error):
    m, batched = _batched(dflash)
    m._note_step({"slot_remap": torch.tensor([1, 0, 2])}, 3)
    assert m._phys[:3] == [1, 0, 2]
    with expect_error(RuntimeError, "not a permutation"):
        m._note_step({"slot_remap": torch.tensor([1, 1, 2])}, 3)


def test_batched_allocated_drafts_uses_vllm_block_size(dflash):
    m, _ = _batched(dflash, rows_allocated=1)
    assert m._allocated_drafts(0, 28) == 3  # vLLM block 32; the drafter's 64 would say K
    assert m._allocated_drafts(0, 32) == -1


def test_batched_builds_the_batch_32_model(dflash, monkeypatch):
    """The rounds verify on the batched dense-decode model, which only a batch-32 build has: the class builds it for any
    --max-num-seqs it serves (2 .. the widest lane; one sequence is GptOssDFlashForCausalLM's)."""
    vllm, batched = dflash
    cls = batched.GptOssBatchedDFlashForCausalLM
    monkeypatch.setattr(vllm.GptOssDFlashForCausalLM, "initialize_vllm_model",
                        classmethod(lambda c, hf, mesh, max_batch_size, *a, **k: max_batch_size), raising=False)  # fmt: skip
    for seqs in (2, 8, 16, batched.USERS):
        assert cls.spec_plan(None, seqs, K).accepted, seqs
        assert cls.initialize_vllm_model(None, None, seqs) == batched.USERS, seqs
    for seqs in (1, batched.MAX_USERS + 1, 64):
        assert not cls.spec_plan(None, seqs, K).accepted, seqs


def test_batched_page_table_covers_a_round_at_the_last_position(dflash, expect_error):
    """A round anchored at max_seq_len - 1 runs K positions past it: the target page table has entries (the null block)
    for them, so the KV write reads no entry past the table, and the row offers no draft past max_seq_len."""
    m, batched = _batched(dflash, rows_allocated=WIDTH)
    kv = [[torch.zeros(1, 1, KV_BLOCK, 1)]]
    built = {}

    class _BatchedRunner:
        def __init__(self, owner, model, pt, kv_cache, **kw):
            built["pt"] = pt
            raise RuntimeError("stop after the page table")

    mod = types.ModuleType("models.demos.gpt_oss.tt.dflash.batched")
    mod.BatchedDFlashRunner = _BatchedRunner
    mod.hold_prefill_l1 = None
    m.model = [None]
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, mod.__name__, mod)
        with expect_error(RuntimeError, "stop after"):
            m._build_dflash(kv)
    width = built["pt"].shape[-1]
    assert width * KV_BLOCK >= MAX_LEN + K
    last = MAX_LEN - 1
    assert (last + K) // KV_BLOCK < width
    m._pt = torch.zeros(batched.USERS, width, dtype=torch.int32)
    m._pt[:, :WIDTH] = _pt(WIDTH)
    assert m._allocated_drafts(0, last) == 0  # the anchor's block only: no draft past max_seq_len


def test_single_recapture_writes_to_the_null_block_and_restores_the_context(dflash, monkeypatch):
    """A prompt that compiled new programs re-captures the round trace; the capture's real rounds write the target K / V
    through a null-block page table (not the previous request's blocks) and the prompt's drafter context is rewritten
    after them."""
    m = _single(dflash, monkeypatch, blocks=4)
    events = []
    runner = types.ModuleType("models.demos.gpt_oss.tt.dflash.runner")
    runner.PROMPT_CHUNK = 256
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    monkeypatch.setattr(m, "_upload_verify_page_table", lambda row: events.append(("pt", row.tolist())))
    monkeypatch.setattr(m, "_seed_round_inputs", lambda: events.append(("seed",)))
    m._dflash.capture_traces = lambda: events.append(("capture",))
    m._dflash.draft.add_prompt_context = lambda f, chunk, start: events.append(("context", f, start))
    feats = object()
    m._recapture_round_trace(feats, 64)
    assert events == [("pt", [0] * WIDTH), ("seed",), ("capture",), ("context", feats, 64)]


def test_single_undrafted_verify_without_a_round_runs_the_plain_decode(dflash, monkeypatch):
    """Near max_seq_len the session ends (no round fits); a verify with no drafts then gets column 0's token from the
    plain decode instead of failing the request."""
    m = _single(dflash, monkeypatch, blocks=WIDTH)
    m._session = None
    block = torch.tensor([[100] + [PLACEHOLDER] * K])
    pos = torch.tensor([[MAX_LEN - 3 + i for i in range(K + 1)]])
    sampling = types.SimpleNamespace(temperature=[0.0])
    out = m.decode_forward(tokens=block, start_pos=pos, spec_mode="argmax_ids", num_valid_drafts=torch.tensor([0]),
                           page_table=_pt(WIDTH).reshape(1, -1), sampling_params=sampling)  # fmt: skip
    assert m.calls == ["plain"] and m._dflash.rounds == []
    assert out.argmax_ids[0, 0] == 99 and (out.argmax_ids[0, 1:] == PLACEHOLDER).all()
    tokens, start = m.plain_inputs
    assert tokens.tolist() == [[100]] and start.tolist() == [MAX_LEN - 3]


def test_release_request_releases_the_generator_slot(dflash, monkeypatch):
    """The generator's release_request frees the request's sampling seed slot: both DFlash classes call it."""
    m = _single(dflash, monkeypatch, blocks=2)
    m.release_request(0)
    assert ("release", 0) in m.calls
    b, _ = _batched(dflash)
    b._withheld = [False] * len(b._props)
    b.release_request(3)
    assert ("release", 3) in b.calls and b._props[3] is None


def test_batched_unallocated_anchor_runs_the_plain_decode(dflash, monkeypatch, expect_error):
    """A row without a proposal whose anchor has no KV block gets no bootstrap round (it would write the row into the
    null block): the plain decode answers the step, as column 0 of a verify without drafts."""
    m, batched = _batched(dflash, rows_allocated=1)  # positions 0..31 of every row have a block
    monkeypatch.setattr(m, "_round", lambda rows: pytest.fail("no round for an unallocated anchor"))
    sampling = types.SimpleNamespace(temperature=[0.0, 0.0])
    out = m.decode_forward(tokens=torch.tensor([[5], [6]]), start_pos=torch.tensor([10, 32]), sampling_params=sampling)
    assert m.calls == ["plain"] and out.tolist() == [99, 99]
    blocks = torch.tensor([[5] + [PLACEHOLDER] * K, [6] + [PLACEHOLDER] * K])
    pos = torch.tensor([[10 + i for i in range(K + 1)], [32 + i for i in range(K + 1)]])
    out = m.decode_forward(tokens=blocks, start_pos=pos, spec_mode="argmax_ids", num_valid_drafts=torch.tensor([0, 0]),
                           sampling_params=sampling)  # fmt: skip
    assert out.argmax_ids[:, 0].tolist() == [99, 99] and (out.argmax_ids[:, 1:] == PLACEHOLDER).all()
    assert m.plain_inputs[0].tolist() == [[5], [6]] and m.plain_inputs[1].tolist() == [10, 32]
    m._props[0] = dflash[0].RetainedProposal(5, 10, list(range(K)), list(range(K + 1)))
    blocks[0, 1:] = torch.arange(K)
    with expect_error(RuntimeError, "no KV block"):
        m.decode_forward(tokens=blocks, start_pos=pos, spec_mode="argmax_ids", num_valid_drafts=torch.tensor([K, 0]),
                         sampling_params=sampling)  # fmt: skip
