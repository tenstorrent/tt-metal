# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Row-split prefill (tt/row_split.py): one prompt prefilled on all 8 mesh rows together must give the same logits
and the same decode state as the copied prefill (the prompt on every row, Qwen38FlashNextModel.prefill), which is
validated against HF in test_galaxy_model.py.

Host tests (no device): the step plan, the per-step token / context helpers, the prefill_one_prompt path selection
(split_fits) and the slot-layout rejection of the one-prompt entry points.

test_row_split_matches_copied: random weights (real dims, 64 experts, small n-gram vocabulary), one prompt:
- the copied prefill (right-padded, valid_len) -> last-token logits, then DECODE_STEPS decode steps;
- the row-split prefill of the same prompt -> last-token logits, then the same decode steps;
every logits PCC >= 0.99 (all rows in decode). Stacks / prompts:
- "gdn_ple":   layers 0-2 (GDN, GDN + PLE, GDN), prefill_chunk 128, 1085 tokens -> two steps of 8 x 128; the second
               has 61 real tokens on row 0 and padding elsewhere (GDN scan, conv and PLE halos, carries, masking).
               Runs on the simulator.
- "cycle":     layers 0-3 (with the attention layer), QSA budget 1024 on both paths, prefill_chunk 128, 2109 tokens
               -> a dense step [0, 1024), a sparse step [1024, 2048) and a padded sparse step. Hardware only.

test_row_split_real_weights (opt-in QWEN38_REAL_WEIGHTS=1, hardware only): the checkpoint at HF_MODEL
(QWEN38_N_LAYERS, default 48), real text tiled to each length in QWEN38_SPLIT_ISL (default 1024,4096,8192):
last-token logits PCC >= 0.95 with the same argmax as the copied prefill, then QWEN38_SPLIT_DECODE_STEPS (default 32)
teacher-forced decode steps on every row: median PCC >= 0.95 (the noise between two copied prefills with different
chunk sizes; QWEN38_SPLIT_CONTROL=1 measures it). Prints the TTFT of both
prefills (each run once untimed first, so program compilation is not counted).
"""

import json
import os
import statistics
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK, Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig
from models.demos.qwen38_flash_next.tt.row_split import RowSplitStep, budget_fits_rows, plan_row_split, row_split_fits
from models.demos.qwen38_flash_next.tt.weight_mapping import StateDictCheckpoint

PCC = 0.99
# Real weights, 48 layers: row-split vs copied prefill (see test_row_split_real_weights).
REAL_SPLIT_PCC = 0.95
N_EXPERTS = 64
DECODE_STEPS = int(os.environ.get("QWEN38_DECODE_STEPS", "3"))
ROWS = 8
_SDPA_SKIP = pytest.mark.skipif(ON_SIMULATOR, reason="sparse attention: hardware only")
# Stack -> (layers, QSA budget (None: the model's), prompt length, prefill chunk).
STACKS = {
    "gdn_ple": (3, None, 1085, PREFILL_CHUNK),
    "cycle": (4, 1024, 2109, PREFILL_CHUNK),
}
TEXT = Path(__file__).resolve().parents[2] / "blackhole/qwen36/demo/sample_prompts/input_data_long_4k.json"


# ---------------------------------------------------------------- host


def test_plan_covers_prompt_in_aligned_steps():
    for n in (1, 127, 128, 1000, 1024, 1085, 2048, 2049, 5000, 16384, 100_000):
        for max_chunk, limit in ((128, None), (2048, None), (2048, 2048), (128, 1024)):
            if limit is not None and n > limit and limit % (ROWS * 128):
                continue
            steps = plan_row_split(n, ROWS, max_chunk, dense_limit=limit)
            assert steps[0].start == 0
            for a, b in zip(steps, steps[1:]):
                assert b.start == a.end
            assert steps[-1].end >= n and steps[-1].start < n
            for s in steps:
                assert s.chunk % 128 == 0 and 0 < s.chunk <= max_chunk
                if limit is not None:
                    assert s.end <= limit or s.start >= limit, (n, s)


def test_plan_examples():
    # The real model: budget 2048 -> one dense step of 8 x 256, then sparse steps.
    assert [(s.start, s.chunk) for s in plan_row_split(8192, 8, 2048, 2048)] == [(0, 256), (2048, 768)]
    assert [(s.start, s.chunk) for s in plan_row_split(1000, 8, 2048, 2048)] == [(0, 128)]
    assert [(s.start, s.chunk) for s in plan_row_split(1085, 8, 128)] == [(0, 128), (1024, 128)]
    assert [(s.start, s.chunk) for s in plan_row_split(2109, 8, 128, 1024)] == [(0, 128), (1024, 128), (2048, 128)]
    big = plan_row_split(131072, 8, 2048, 2048)
    assert big[0].chunk == 256 and all(s.chunk == 2048 for s in big[1:-1])


def test_plan_coarse_last_chunk():
    """coarse_last: the prompt's last step takes a chunk on the coarse grid (128 .. 512 per row, then 1024, 1536,
    2048), unless that would end past max_end or cross the QSA budget; the other steps are unchanged."""
    assert [(s.start, s.chunk) for s in plan_row_split(8192, 8, 2048, 2048, coarse_last=True)] == [
        (0, 256),
        (2048, 1024),
    ]
    assert [s.chunk for s in plan_row_split(4148, 8, 2048, 2048, coarse_last=True)] == [256, 384]  # <= 512: as fine
    # 8244 tokens (8K + the chat template): 6196 after the budget -> 775 per row -> 896 fine, 1024 coarse.
    assert [s.chunk for s in plan_row_split(8244, 8, 2048, 2048)] == [256, 896]
    assert [s.chunk for s in plan_row_split(8244, 8, 2048, 2048, coarse_last=True)] == [256, 1024]
    # No room for the coarse chunk before max_end: the fine one.
    assert [s.chunk for s in plan_row_split(8244, 8, 2048, 2048, coarse_last=True, max_end=2048 + 8 * 896)] == [
        256,
        896,
    ]
    # A middle step keeps max_chunk; a dense step (below the budget) is never widened past it.
    long = plan_row_split(40000, 8, 2048, 2048, coarse_last=True)
    assert all(s.chunk == 2048 for s in long[1:-1]) and long[-1].chunk in (128, 256, 384, 512, 1024, 1536, 2048)
    assert [s.chunk for s in plan_row_split(1000, 8, 2048, 2048, coarse_last=True)] == [128]
    grid = {128, 256, 384, 512, 1024, 1536, 2048}
    for n in range(2049, 70000, 333):
        steps = plan_row_split(n, 8, 2048, 2048, coarse_last=True)
        assert steps[-1].chunk in grid and steps[-1].end >= n and steps[-1].start < n, n
        assert [s.chunk for s in steps[:-1]] == [s.chunk for s in plan_row_split(n, 8, 2048, 2048)[:-1]], n
    # row_split_fits is unchanged: a coarse chunk is only taken where it fits.
    for n in range(2049, 20000, 97):
        assert row_split_fits(n, 8, 2048, 16384, dense_limit=2048) == (
            plan_row_split(n, 8, 2048, 2048, coarse_last=True, max_end=16384)[-1].end <= 16384
        ), n


def test_step_tokens_and_context():
    tokens = torch.arange(100, 100 + 300)
    plan = plan_row_split(300, ROWS, 128)
    assert len(plan) == 1 and plan[0].chunk == 128
    step = RowSplitStep(None, plan[0], 300, is_first=True, is_last=True, tokens=tokens)
    ids = step.row_ids(pad_id=0)
    assert ids.shape == (ROWS, 128)
    assert torch.equal(ids[0], tokens[:128]) and torch.equal(ids[1], tokens[128:256])
    assert torch.equal(ids[2, :44], tokens[256:300]) and (ids[2, 44:] == 0).all() and (ids[3:] == 0).all()
    ctx = step.row_context(2, eos=7)
    assert ctx[0].tolist() == [7, 7] and ctx[1].tolist() == tokens[126:128].tolist()
    assert ctx[2].tolist() == tokens[254:256].tolist()
    assert (step.final_context(2, eos=7) == tokens[298:300]).all()
    assert step.last_row == 2 and step.last_valid == 44
    assert [step.valid(r) for r in range(ROWS)] == [128, 128, 44, 0, 0, 0, 0, 0]


def test_split_fits():
    # The real model's budget (2048 = 8 rows x 256) suits the rows; a test budget of 256 on 8 rows does not, for any
    # prompt length (plan_row_split would raise).
    assert budget_fits_rows(2048, 8) and budget_fits_rows(1024, 8) and not budget_fits_rows(256, 8)
    assert row_split_fits(8192, 8, 2048, 16384, dense_limit=2048)
    for n in (200, 2176, 8192):
        assert not row_split_fits(n, 8, 2048, 16384, dense_limit=256)
    assert row_split_fits(8192, 8, 2048, 16384)  # no attention layer: no budget constraint
    # The last step is padded to rows x chunk: 2049 tokens on 8 rows end at 2048 + 8 * 128 = 3072.
    assert row_split_fits(2049, 8, 2048, 3072, dense_limit=2048)
    assert not row_split_fits(2049, 8, 2048, 3071, dense_limit=2048)


class _SelectorModel:
    """The attributes prefill_one_prompt reads, with the two prefill paths recorded instead of run."""

    rows = ROWS
    prefill_chunk = split_chunk = 2048
    split_state_fp32 = True

    def __init__(self, budget, max_seq_len=1 << 17, slots=None):
        from types import SimpleNamespace

        self.args = SimpleNamespace(max_seq_len=max_seq_len)
        self.slots = slots
        self.budget = budget
        self.calls = []

    _require_row_layout = Qwen38FlashNextModel._require_row_layout
    split_fits = Qwen38FlashNextModel.split_fits

    def _qsa_budget(self):
        return self.budget

    def prefill_row_split(self, tokens):
        self.calls.append(("row_split", tokens.numel()))

    def prefill_copied(self, tokens):
        self.calls.append(("copied", tokens.numel()))

    def reset_state(self):
        self.calls.append(("reset_state",))

    def settle_gdn_slots(self):  # no GDN prefix slots (Qwen38FlashNextModel.prepare_gdn_scan never ran)
        pass


def test_prefill_one_prompt_selects_path():
    select = Qwen38FlashNextModel.prefill_one_prompt
    model = _SelectorModel(budget=2048)
    select(model, torch.zeros(4096, dtype=torch.long))
    select(model, torch.zeros(2048, dtype=torch.long))  # up to one prefill chunk: copied
    assert model.calls == [("row_split", 4096), ("copied", 2048)]
    # A budget the rows cannot split at (256 on 8 rows): copied, at every length, instead of an error.
    model = _SelectorModel(budget=256)
    select(model, torch.zeros(4096, dtype=torch.long))
    assert model.calls == [("copied", 4096)]
    # The padded split would end past max_seq_len: copied.
    model = _SelectorModel(budget=2048, max_seq_len=4096)
    select(model, torch.zeros(4095, dtype=torch.long))  # split ends at 2048 + 8 * 256 = 4096: fits
    select(model, torch.zeros(3000, dtype=torch.long))
    assert model.calls == [("row_split", 4095), ("row_split", 3000)]
    model = _SelectorModel(budget=2048, max_seq_len=4000)
    select(model, torch.zeros(3000, dtype=torch.long))  # ends at 2048 + 8 * 128 = 3072
    select(model, torch.zeros(3100, dtype=torch.long))  # ends at 2048 + 8 * 256 = 4096 > 4000
    assert model.calls == [("row_split", 3000), ("copied", 3100)]


def test_bf16_gdn_state_takes_the_copied_prefill():
    """The split's scan needs the fp32 GDN state: with a bf16 one (QWEN35_GDN_STATE_BF16=1) split_fits is False, so
    prefill_one_prompt takes the copied prefill instead of failing inside the split."""
    model = _SelectorModel(budget=2048)
    model.split_state_fp32 = False
    assert not model.split_fits(4096)
    Qwen38FlashNextModel.prefill_one_prompt(model, torch.zeros(4096, dtype=torch.long))
    assert model.calls == [("copied", 4096)]


def test_slot_split_refuses_before_any_state_changes(expect_error):
    """prefill_slot_split of a prompt split_fits refuses (here: bf16 GDN state) raises before it frees a slot or
    resets any state: the other users keep their slots."""
    from models.demos.qwen38_flash_next.tt.slots import SlotTable

    model = _SelectorModel(budget=2048, slots=SlotTable(ROWS, 4))
    model.split_state_fp32 = False
    model._check_tokens = lambda tokens, what: None
    model.slots.start([3])
    model.slots.position[model.slots.chip(3)] = 17
    with expect_error(ValueError, "cannot take the row split"):
        Qwen38FlashNextModel.prefill_slot_split(model, 9, torch.zeros(4096, dtype=torch.long))
    rc = model.slots.chip(3)
    assert model.calls == [] and bool(model.slots.live[rc]) and int(model.slots.position[rc]) == 17
    assert int(model.slots.live.sum()) == 1


def test_slot_split_refuses_while_another_slot_is_live(expect_error):
    """The split overwrites every chip's caches: with a live user in another slot it raises before any state changes
    (that user keeps its slot and position); a live user in the target slot itself is replaced."""
    from models.demos.qwen38_flash_next.tt.slots import SlotTable

    model = _SelectorModel(budget=2048, slots=SlotTable(ROWS, 4))
    model._check_tokens = lambda tokens, what: None
    model.slots.start([3])
    model.slots.position[model.slots.chip(3)] = 17
    with expect_error(ValueError, "hold live users"):
        Qwen38FlashNextModel.prefill_slot_split(model, 9, torch.zeros(4096, dtype=torch.long))
    rc = model.slots.chip(3)
    assert model.calls == [] and bool(model.slots.live[rc]) and int(model.slots.position[rc]) == 17
    assert int(model.slots.live.sum()) == 1


class _SplitLayer:
    """A decoder layer's slot-split hooks, recorded; end_fails: its end_slot_split raises."""

    def __init__(self, log, i, end_fails=False):
        self.log, self.i, self.end_fails = log, i, end_fails

    def begin_slot_split(self, c):
        self.log.append(("begin", self.i, c))

    def end_slot_split(self, c, completed=True):
        self.log.append(("end", self.i, c, completed))
        if self.end_fails:
            raise RuntimeError(f"layer {self.i} cleanup")


def _split_model(log, fail_step=None, end_fails=()):
    """A _SelectorModel that runs prefill_slot_split's body on recorded layers; fail_step: _run_row_split raises."""
    from models.demos.qwen38_flash_next.tt.slots import SlotTable

    model = _SelectorModel(budget=2048, slots=SlotTable(ROWS, 4))
    model._check_tokens = lambda tokens, what: None
    model.layers = [_SplitLayer(log, i, end_fails=i in end_fails) for i in range(3)]
    model.ensure_warm = lambda keys: set(keys)
    model._mark_warm = lambda keys: None
    model._program_count = lambda: None
    model._check_no_new_programs = lambda before, what: None
    model._split_programs = lambda steps, n, c: set()
    model._row_split_plan = lambda n: [object()]
    model._end_slot_split = Qwen38FlashNextModel._end_slot_split
    model._warm_shapes = set()
    model.trace_split = False

    def run(tokens, steps, tracer=None):
        log.append(("run",))
        if fail_step is not None:
            raise ValueError(f"step {fail_step} failed")
        return "logits"

    model._run_row_split = run
    return model


def test_failed_slot_split_frees_the_slot_and_keeps_its_error(expect_error):
    """A split step that fails: every layer still gets end_slot_split(completed=False), even when one of them fails
    in it, the slot is freed, and the step's own error is the one raised."""
    log = []
    model = _split_model(log, fail_step=2, end_fails={0})
    with expect_error(ValueError, "step 2 failed"):
        Qwen38FlashNextModel.prefill_slot_split(model, 9, torch.zeros(4096, dtype=torch.long))
    c = model.slots.chip(9)[1]
    assert log == [
        *[("begin", i, c) for i in range(3)],
        ("run",),
        *[("end", i, c, False) for i in range(3)],
    ]
    assert int(model.slots.live.sum()) == 0


def test_completed_slot_split_keeps_the_slot():
    log = []
    model = _split_model(log)
    assert Qwen38FlashNextModel.prefill_slot_split(model, 9, torch.zeros(4096, dtype=torch.long)) == "logits"
    rc = model.slots.chip(9)
    assert log[-3:] == [("end", i, rc[1], True) for i in range(3)]
    assert bool(model.slots.live[rc]) and int(model.slots.position[rc]) == 4096


def test_slot_split_end_failure_frees_the_slot(expect_error):
    """A layer that fails to take the completed state: the other layers still finish, the slot is freed."""
    log = []
    model = _split_model(log, end_fails={1})
    with expect_error(RuntimeError, "layer 1 cleanup"):
        Qwen38FlashNextModel.prefill_slot_split(model, 9, torch.zeros(4096, dtype=torch.long))
    assert [e[1] for e in log if e[0] == "end"] == [0, 1, 2]
    assert int(model.slots.live.sum()) == 0


def test_layer_end_slot_split_after_a_failed_step(monkeypatch):
    """Qwen38FlashNextDecoderLayer.end_slot_split(completed=False) before the PLE conv history exists: the GDN state
    goes back, the PLE host state is reset, nothing is moved into the slot (no _put_history), and the split's device
    buffers (the PLE halo carry) stay for the next split, which zeroes them in place."""
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer

    freed, calls = [], []
    monkeypatch.setattr(ttnn, "deallocate", lambda t: freed.append(t))
    ple_state = SimpleNamespace(
        conv_history=None, reset=lambda eos, release_device=True: calls.append(("reset", eos, release_device))
    )
    slot_state = SimpleNamespace(conv_history="slot history", token_context="slot context")
    layer = SimpleNamespace(
        is_linear=True,
        attention=SimpleNamespace(end_split_user=lambda c: calls.append(("gdn", c))),
        ple=object(),
        ngram=SimpleNamespace(cfg=SimpleNamespace(eos_token_id=7)),
        ple_state=ple_state,
        ple_states=[slot_state] * 4,
        _ple_carry="carry",
        _put_history=lambda c: calls.append(("put", c)),
    )
    Qwen38FlashNextDecoderLayer.end_slot_split(layer, 2, completed=False)
    assert calls == [("gdn", 2), ("reset", 7, False)]
    assert freed == [] and layer._ple_carry == "carry"
    assert slot_state.conv_history == "slot history" and slot_state.token_context == "slot context"


@pytest.mark.parametrize("n", [100, 4096])
def test_one_prompt_prefills_reject_slot_layout(n, expect_error):
    """Every one-prompt entry point rejects the slot layout before any state changes, short prompts included."""
    model = _SelectorModel(budget=2048, slots=object())
    with expect_error(ValueError, "one-user-per-row"):
        Qwen38FlashNextModel.prefill_one_prompt(model, torch.zeros(n, dtype=torch.long))
    for entry in (Qwen38FlashNextModel.prefill_copied, Qwen38FlashNextModel.prefill_row_split):
        with expect_error(ValueError, "one-user-per-row"):
            entry(model, torch.zeros(n, dtype=torch.long))
    assert model.calls == []


# ---------------------------------------------------------------- device


def _copied_prefill(model, prompt):
    """Prompt on every row, right-padded to the GDN chunk -> last-token logits [rows, vocab]."""
    n = prompt.numel()
    t = -(-n // PREFILL_CHUNK) * PREFILL_CHUNK
    padded = torch.zeros(t, dtype=torch.long)
    padded[:n] = prompt
    return model.prefill(padded[None].expand(model.rows, t).contiguous(), valid_len=n if n < t else None)


def _decode(model, tokens):
    """Teacher-forced decode of tokens [steps] (the same token on every row) -> logits [rows, steps, vocab]."""
    return torch.stack([model.decode(torch.full((model.rows,), int(t))) for t in tokens], dim=1)


def _device_copies(t, rows_window=None):
    """Each device's copy of t, in mesh order (row-major) -> host tensors; rows_window (lo, hi): only rows lo .. hi - 1
    of dim -2 (sliced on device)."""
    owned = rows_window is not None
    if owned:
        lo, hi = rows_window
        start = [0] * len(t.shape)
        end = list(t.shape)
        start[-2], end[-2] = lo, hi
        t = ttnn.slice(t, start, end)
    try:
        return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]
    finally:
        if owned:
            ttnn.deallocate(t)


def _assert_rows_agree(model, cache_windows):
    """After a row-split prefill every mesh row must hold the same state (the copied prefill's layout): on each chip
    column, every row's GDN recurrent state and conv window, PLE conv history, attention KV cache and indexer key /
    block caches equal row 0's bit for bit. The rows run the same ops on gathered inputs, so any difference is a bug.
    cache_windows: [(lo, hi)] token rows of the KV and indexer key caches to compare (multiples of 32)."""
    rows, cols = model.rows, model.cols
    checks = []
    for i, layer in enumerate(model.layers):
        a = layer.attention
        if layer.is_linear:
            checks.append((f"layer {i} GDN recurrent state", a.rec_state, None))
            checks += [(f"layer {i} GDN conv window {j}", w, None) for j, w in enumerate(a.conv_states)]
        else:
            for win in cache_windows:
                checks.append((f"layer {i} KV cache rows {win}", a.kv_cache.rows, win))
                checks.append((f"layer {i} indexer key cache rows {win}", a.indexer._key_cache, win))
            checks.append((f"layer {i} indexer block cache", a.indexer._block_cache, None))
        if layer.ple_state is not None:
            checks.append((f"layer {i} PLE conv history", layer.ple_state.conv_history, None))
    for name, t, win in checks:
        copies = _device_copies(t, win)
        for c in range(cols):
            for r in range(1, rows):
                x, ref0 = copies[r * cols + c], copies[c]
                diff = (x - ref0).abs().max().item()
                assert torch.equal(
                    x, ref0
                ), f"{name}: mesh row {r} differs from row 0 on column {c} (max |diff| {diff:g})"
    print(f"row-split state: {len(checks)} tensors equal on every mesh row")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(8 * 3600)
@pytest.mark.parametrize("stack", ["gdn_ple", pytest.param("cycle", marks=_SDPA_SKIP)])
def test_row_split_matches_copied(mesh_device, stack):
    n_layers, budget, n, chunk = STACKS[stack]
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    max_seq_len = -(-(n + DECODE_STEPS + PREFILL_CHUNK) // 1024) * 1024
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=max_seq_len)
    args.moe_num_experts = N_EXPERTS
    qsa = {} if budget is None else {"indexer_budget": budget}
    cfg = ref.text_config(num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE, **qsa)
    indexer_cfg = None if budget is None else replace(IndexerConfig.from_args(args), budget=budget)
    hf_model = ref.causal_lm(cfg, n_layers)
    model = Qwen38FlashNextModel(
        mesh_device,
        args,
        StateDictCheckpoint(ref.state_dict(hf_model)),
        n_layers=n_layers,
        text_config=cfg,
        indexer_cfg=indexer_cfg,
        prefill_chunk=chunk,
    )
    g = torch.Generator().manual_seed(n_layers)
    tokens = torch.randint(0, cfg.vocab_size, (n + DECODE_STEPS,), generator=g)
    prompt, follow = tokens[:n], tokens[n:]

    expected = _copied_prefill(model, prompt)
    expected_decode = _decode(model, follow)
    actual = model.prefill_row_split(prompt)
    _assert_rows_agree(model, [(0, -(-n // 32) * 32)])
    actual_decode = _decode(model, follow)

    # prefill_one_prompt: a prompt of at most one prefill chunk takes the copied path (the same logits as prefill()).
    short = prompt[:chunk]
    short_expected = _copied_prefill(model, short)[0]
    short_actual = model.prefill_one_prompt(short)
    p_short = pcc(short_actual, short_expected)
    print(f"{stack}: prefill_one_prompt of {chunk} tokens (copied path): PCC {p_short:.6f} vs prefill()")
    assert p_short >= 0.99999, f"{stack}: short-prompt fallback PCC {p_short:.6f} vs the copied prefill"

    p = pcc(actual, expected[0])
    print(f"{stack}: row-split prefill of {n} tokens, last-token logits PCC {p:.6f} vs the copied prefill")
    assert p >= PCC, f"{stack}: prefill logits PCC {p:.6f} < {PCC}"
    for step in range(DECODE_STEPS):
        worst = min((pcc(actual_decode[r, step], expected_decode[r, step]), r) for r in range(model.rows))
        print(f"{stack}: decode {step}: worst-row PCC {worst[0]:.6f}")
        assert worst[0] >= PCC, f"{stack}: decode {step} PCC {worst[0]:.6f} < {PCC} on row {worst[1]}"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(6 * 3600)
@pytest.mark.parametrize(
    ("n", "max_chunk"), [(300, PREFILL_CHUNK), pytest.param(1085, PREFILL_CHUNK, marks=_SDPA_SKIP)]
)
def test_row_split_gdn_matches_hf(mesh_device, n, max_chunk):
    """One GDN block (random weights) against HF on one sequence of n tokens, prefilled row-split, then decode on
    every row. 300 tokens: one step, rows 0-1 full, row 2 partly padded, rows 3-7 padding (simulator); 1085: two steps
    (state, conv halo and carry across steps)."""
    from models.demos.blackhole.qwen36.tt.gdn.tp import load_gdn_weights_tp
    from models.demos.qwen38_flash_next.tests.galaxy import per_device, to_rows
    from models.demos.qwen38_flash_next.tt.gdn import Qwen38GatedDeltaNet
    from models.demos.qwen38_flash_next.tt.row_split import RowSplitMesh
    from models.tt_transformers.tt.ccl import TT_CCL

    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=2048)
    cfg = ref.text_config()
    hf_gdn = ref.gdn(cfg)
    gdn = Qwen38GatedDeltaNet(
        mesh_device, args, load_gdn_weights_tp(mesh_device, ref.state_dict(hf_gdn), args), TT_CCL(mesh_device)
    )
    gdn.reset_state()
    rows = mesh_device.shape[0]
    g = torch.Generator().manual_seed(5)
    x = torch.randn(1, n + DECODE_STEPS, args.dim, generator=g).to(torch.bfloat16)
    reference = ref.run_gdn(hf_gdn, x)[0]  # [n + steps, H]

    split = RowSplitMesh(mesh_device)
    steps = plan_row_split(n, rows, max_chunk)
    outputs = []
    for i, plan in enumerate(steps):
        step = RowSplitStep(split, plan, n, is_first=i == 0, is_last=i == len(steps) - 1, tokens=torch.zeros(n))
        xs = torch.zeros(rows, plan.chunk, args.dim, dtype=torch.bfloat16)
        for r in range(rows):
            v = step.valid(r)
            xs[r, :v] = x[0, plan.row_start(r) : plan.row_start(r) + v]
        out = per_device(mesh_device, gdn.forward_prefill_split(to_rows(mesh_device, xs[:, None]), step))
        out = out.reshape(rows, out.shape[1], plan.chunk, -1)  # [rows, cols, C, H]
        outputs.append([out[r, :, : step.valid(r)] for r in range(rows)])
        step.close()
    actual = torch.cat([part for step_out in outputs for part in step_out], dim=1)  # [cols, n, H]
    for c in range(actual.shape[0]):
        p = pcc(actual[c], reference[:n])
        print(f"GDN row-split prefill n={n}: chip column {c} PCC {p:.6f}")
        assert p >= PCC, f"GDN row-split prefill PCC {p:.6f} < {PCC} (column {c})"
    for s in range(DECODE_STEPS):
        t = n + s
        xt = x[0, t].expand(rows, 1, args.dim).contiguous()
        out = per_device(mesh_device, gdn.forward_decode(to_rows(mesh_device, xt[:, None])))
        out = out.reshape(rows, -1, args.dim)  # [rows, cols, H]: every chip's copy
        worst = min(pcc(out[r, c], reference[t]) for r in range(rows) for c in range(out.shape[1]))
        print(f"GDN decode {s} after the row-split prefill: worst-row PCC {worst:.6f}")
        assert worst >= PCC, f"GDN decode {s} PCC {worst:.6f} < {PCC}"


# ---------------------------------------------------------------- real weights


def _text_tokens(length):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(os.environ["HF_MODEL"])
    ids = tokenizer(json.loads(TEXT.read_text())[0]["prompt"], return_tensors="pt").input_ids[0]
    reps = -(-length // ids.numel())  # ~3.5K tokens of prose, repeated up to the length
    return ids.repeat(reps)[:length]


def _agreement(last_a, dec_a, last_b, dec_b):
    """Last-token logits [vocab] + decode logits [rows, steps, vocab] of two paths -> (last PCC, same argmax, decode
    median PCC, worst PCC, top-1 agreement)."""
    per_pos = [pcc(dec_a[r, s], dec_b[r, s]) for r in range(dec_a.shape[0]) for s in range(dec_a.shape[1])]
    return (
        pcc(last_a, last_b),
        int(last_a.argmax()) == int(last_b.argmax()),
        statistics.median(per_pos),
        min(per_pos),
        (dec_a.argmax(-1) == dec_b.argmax(-1)).float().mean().item(),
    )


def _fmt(name, a):
    return (
        f"{name}: last-token PCC {a[0]:.5f}, same argmax {a[1]}; decode median PCC {a[2]:.5f}, worst {a[3]:.5f}, "
        f"top-1 agreement {a[4]:.3f}"
    )


def _timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(6 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="real weights: hardware only")
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1 (~360 GB)")
def test_row_split_real_weights(mesh_device):
    n_layers = int(os.environ.get("QWEN38_N_LAYERS", "48"))
    lengths = [int(x) for x in os.environ.get("QWEN38_SPLIT_ISL", "1024,4096,8192").split(",")]
    decode_steps = int(os.environ.get("QWEN38_SPLIT_DECODE_STEPS", "32"))
    max_seq_len = -(-(max(lengths) + decode_steps + 2 * PREFILL_CHUNK) // 1024) * 1024
    # One sequence per mesh row (the layout prefill / decode / prefill_row_split use), not the generator's slots.
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=max_seq_len)
    model = Qwen38FlashNextModel(
        mesh_device, args, args.checkpoint(), n_layers=n_layers, cache_dir=args.weight_cache_path()
    )
    results = []
    for n in lengths:
        tokens = _text_tokens(n + decode_steps)
        prompt, follow = tokens[:n], tokens[n:]
        # Untimed first runs: program compilation and weight-cache loads.
        _copied_prefill(model, prompt)
        model.prefill_row_split(prompt)

        expected, t_copied = _timed(lambda: _copied_prefill(model, prompt))
        expected_decode = _decode(model, follow)
        actual, t_split = _timed(lambda: model.prefill_row_split(prompt))
        # The caches are compared at the prompt's start and end (all of them is ~GBs of readback at 48 layers).
        edge = n // 32 * 32
        _assert_rows_agree(model, [(0, min(256, edge)), (max(0, edge - 256), edge)])
        print(
            f"ISL {n}: TTFT copied {t_copied * 1e3:.0f} ms, row-split {t_split * 1e3:.0f} ms ({t_copied / t_split:.2f}x)"
        )
        actual_decode = _decode(model, follow)
        if os.environ.get("QWEN38_SPLIT_CONTROL") == "1":
            # Noise floor between two valid TT paths: the copied prefill again, in chunks of 1024 instead of 2048.
            chunk = model.prefill_chunk
            model.prefill_chunk = 1024
            try:
                control = _copied_prefill(model, prompt)
                control_decode = _decode(model, follow)
            finally:
                model.prefill_chunk = chunk
            print(
                f"ISL {n}: "
                + _fmt(
                    "CONTROL copied chunk 1024 vs copied chunk 2048",
                    _agreement(control[0], control_decode, expected[0], expected_decode),
                )
            )
            print(
                f"ISL {n}: "
                + _fmt("row-split vs copied chunk 1024", _agreement(actual, actual_decode, control[0], control_decode))
            )

        assert torch.isfinite(actual).all() and torch.isfinite(actual_decode).all(), "non-finite logits"
        p = pcc(actual, expected[0])
        same_top1 = int(actual.argmax()) == int(expected[0].argmax())
        per_pos = [
            pcc(actual_decode[r, s], expected_decode[r, s]) for r in range(model.rows) for s in range(decode_steps)
        ]
        top1 = (actual_decode.argmax(-1) == expected_decode.argmax(-1)).float().mean().item()
        median = statistics.median(per_pos)
        # Per row too: a pooled median would pass with a few rows entirely wrong.
        row_medians = [statistics.median(per_pos[r * decode_steps : (r + 1) * decode_steps]) for r in range(model.rows)]
        line = (
            f"ISL {n}: TTFT copied {t_copied * 1e3:.0f} ms, row-split {t_split * 1e3:.0f} ms "
            f"({t_copied / t_split:.2f}x); last-token PCC {p:.5f}, same argmax {same_top1}; "
            f"decode {decode_steps} steps x {model.rows} rows: median PCC {median:.5f}, worst {min(per_pos):.5f}, "
            f"top-1 agreement {top1:.3f}; per-row median PCC {' '.join(f'{m:.5f}' for m in row_medians)}"
        )
        print(line)
        results.append((n, p, same_top1, row_medians, top1))
    # Thresholds from the noise between two valid copied prefills over 48 layers (chunks of 1024 vs 2048, real
    # weights, 2026-11-06): last-token PCC 0.979 / 0.981 and decode median 0.981 / 0.976 at 4K / 8K, worst position
    # 0.73, top-1 agreement down to 0.59 (near-ties flip). Against HF (4 layers) both paths match equally (0.999+).
    for n, p, same_top1, row_medians, top1 in results:
        assert p >= REAL_SPLIT_PCC and same_top1, f"ISL {n}: last-token PCC {p:.5f}, same argmax {same_top1}"
        worst_row = min(range(len(row_medians)), key=row_medians.__getitem__)
        assert (
            row_medians[worst_row] >= REAL_SPLIT_PCC
        ), f"ISL {n}: decode median PCC {row_medians[worst_row]:.5f} on mesh row {worst_row}"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(6 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="real weights: hardware only")
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1")
def test_row_split_real_weights_vs_hf(mesh_device):
    """Diagnostic (no threshold): the first QWEN38_HF_N_LAYERS layers (default 4: GDN, GDN + PLE, GDN, attention) with
    the checkpoint's weights, real text of each length in QWEN38_SPLIT_HF_ISL (default 2176, 4096: sparse QSA): the
    copied and the row-split prefill (last token + 32 teacher-forced decode steps on every row) each against the
    official HF model on the host, and against each other. Shows which path an error of the 48-layer comparison
    comes from."""
    n_layers = int(os.environ.get("QWEN38_HF_N_LAYERS", "4"))
    lengths = [int(x) for x in os.environ.get("QWEN38_SPLIT_HF_ISL", "2176,4096").split(",")]
    decode_steps = int(os.environ.get("QWEN38_SPLIT_DECODE_STEPS", "32"))
    max_seq_len = -(-(max(lengths) + decode_steps + 2 * PREFILL_CHUNK) // 1024) * 1024
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=max_seq_len)
    model = Qwen38FlashNextModel(
        mesh_device, args, args.checkpoint(), n_layers=n_layers, cache_dir=args.weight_cache_path()
    )
    hf_model = ref.real_causal_lm(args.CKPT_DIR, n_layers, repo_id=args.hf_repo_id)
    for n in lengths:
        tokens = _text_tokens(n + decode_steps)
        prompt, follow = tokens[:n], tokens[n:]
        reference = ref.run_causal_lm(hf_model, tokens[None])[0]  # [n + steps, vocab]
        hf_last = reference[n - 1]
        hf_decode = reference[n : n + decode_steps][None].expand(model.rows, -1, -1)

        copied = _copied_prefill(model, prompt)[0]
        copied_decode = _decode(model, follow)
        split = model.prefill_row_split(prompt)
        split_decode = _decode(model, follow)
        print(
            f"{n_layers} layers, ISL {n}: "
            + _fmt("copied vs HF", _agreement(copied, copied_decode, hf_last, hf_decode))
        )
        print(
            f"{n_layers} layers, ISL {n}: "
            + _fmt("row-split vs HF", _agreement(split, split_decode, hf_last, hf_decode))
        )
        print(
            f"{n_layers} layers, ISL {n}: "
            + _fmt("row-split vs copied", _agreement(split, split_decode, copied, copied_decode))
        )
