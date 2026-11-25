# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host test (no device) of the row-split helpers' fixed-address behaviour (for tracing the split steps): the
conv halo advances its carry in place, zero_ keeps the tensor, RowSplitMesh.prepare builds every mesh constant up
front so a step uploads nothing, and the step inputs are written in place into persistent buffers (with one-hot picks
of where the prompt ends in place of host-value slices). A torch fake stands in for ttnn: a "device tensor" is a torch tensor [rows, *local]
holding every mesh row's local value (the columns are identical and left out), wrapped so .shape is the local one."""

import types

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tt import row_split, step_inputs
from models.demos.qwen38_flash_next.tt.row_split import RowSplitMesh, RowSplitStep, SplitStepPlan, zero_

ROWS = 8


class _FakeMesh:
    shape = (ROWS, 4)


class _T:
    """A fake device tensor: t [rows, *local]; shape / dtype are the local tensor's."""

    def __init__(self, t):
        self.t = t

    @property
    def shape(self):
        return tuple(self.t.shape[1:])

    @property
    def dtype(self):
        return ttnn.bfloat16 if self.t.dtype == torch.bfloat16 else ttnn.float32


def _fake_ttnn(uploads, host_writes):
    """The ttnn calls of RowSplitMesh / zero_ on per-row torch tensors. uploads: one entry per new device tensor from
    the host; host_writes: one per in-place host -> device copy."""

    def from_torch(host, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None):
        if device is not None:
            uploads.append(tuple(host.shape))
        if mesh_mapper == ("shard", (0, None)):  # host [rows, *rest] -> row r: [1, *rest]
            return _T(host.unsqueeze(1).clone())
        if mesh_mapper == ("shard", (0, 1)):  # host [rows, cols, *rest] -> chip (r, c): [1, 1, *rest] (column 0 kept)
            return _T(host[:, 0].unsqueeze(1).unsqueeze(1).clone())
        return _T(host.unsqueeze(0).expand(ROWS, *host.shape).clone())  # replicated

    def all_gather(x, dim, cluster_axis, memory_config=None):
        assert cluster_axis == 0
        joined = torch.cat([x.t[r] for r in range(ROWS)], dim=dim)  # the rows' locals concatenated on dim
        return _T(joined.unsqueeze(0).expand(ROWS, *joined.shape).clone())

    def slice_(t, begin, end, memory_config=None):
        idx = (slice(None),) + tuple(slice(b, e) for b, e in zip(begin, end))
        return _T(t.t[idx].clone())

    def copy(src, dst):
        assert src.shape == dst.shape, (src.shape, dst.shape)
        dst.t.copy_(src.t)

    return types.SimpleNamespace(
        bfloat16=ttnn.bfloat16,
        float32=ttnn.float32,
        uint32=ttnn.uint32,
        TILE_LAYOUT=ttnn.TILE_LAYOUT,
        ROW_MAJOR_LAYOUT=ttnn.ROW_MAJOR_LAYOUT,
        DRAM_MEMORY_CONFIG=ttnn.DRAM_MEMORY_CONFIG,
        ShardTensor2dMesh=lambda mesh, mesh_shape, dims: ("shard", tuple(dims)),
        ReplicateTensorToMesh=lambda mesh: "replicate",
        from_torch=from_torch,
        all_gather=all_gather,
        slice=slice_,
        multiply=lambda a, b, memory_config=None: _T(a.t * b.t),
        add=lambda a, b, memory_config=None: _T(a.t + b.t),
        copy=copy,
        zeros_like=lambda t: _T(torch.zeros_like(t.t)),
        deallocate=lambda t: None,
        copy_host_to_device_tensor=lambda src, dst: (host_writes.append(src.shape), copy(src, dst)),
    )


class _Uploads(list):
    """New device tensors from the host (the list) and in-place host writes (host_writes)."""

    def __init__(self):
        super().__init__()
        self.host_writes = []


@pytest.fixture
def fake(monkeypatch):
    uploads = _Uploads()
    fake_ttnn = _fake_ttnn(uploads, uploads.host_writes)
    monkeypatch.setattr(row_split, "ttnn", fake_ttnn)
    monkeypatch.setattr(step_inputs, "ttnn", fake_ttnn)
    return uploads


def test_halo_advances_the_carry_in_place(fake):
    split = RowSplitMesh(_FakeMesh()).prepare()
    L, W = 3, 64
    carry = _T(torch.zeros(ROWS, 1, 1, L, W))  # identical on every row
    storage = carry.t.data_ptr()
    before = carry.t.clone()
    g = torch.Generator().manual_seed(0)
    for step in range(3):
        tail = torch.randn(ROWS, 1, 1, L, W, generator=g)  # row r: its last L inputs of the step
        halo = split.halo(_T(tail), carry).t
        assert carry.t.data_ptr() == storage, "the carry moved"
        assert torch.equal(halo[0], before[0]), f"step {step}: row 0's halo is the carry"
        for r in range(1, ROWS):
            assert torch.equal(halo[r], tail[r - 1]), f"step {step}: row {r}'s halo is row {r - 1}'s tail"
        for r in range(ROWS):
            assert torch.equal(carry.t[r], tail[ROWS - 1]), f"step {step}: the carry is row {ROWS - 1}'s tail (row {r})"
        before = carry.t.clone()


def test_prepare_builds_every_constant_up_front(fake):
    split = RowSplitMesh(_FakeMesh()).prepare(identity_shapes=[(2, 4)])
    built = len(fake)
    assert built == 2 * ROWS + 2  # row weights in bf16 + fp32, one identity and one zero state
    w = split.row_weight(3, ttnn.float32).t
    assert [float(w[r].flatten()[0]) for r in range(ROWS)] == [float(r == 3) for r in range(ROWS)]
    assert torch.equal(split.identity_state(2, 4).t[5, 0, 1], torch.eye(4))
    assert torch.equal(split.zero_state(2, 4).t[5, 0, 1], torch.zeros(4, 4))
    split.halo(_T(torch.ones(ROWS, 1, 1, 3, 32)), _T(torch.zeros(ROWS, 1, 1, 3, 32)))
    split.pick([_T(torch.ones(ROWS, 1, 2, 4, 4))] * ROWS)
    assert len(fake) == built, "a step uploaded a mesh constant after prepare"


def test_zero_keeps_the_tensor(fake):
    t = _T(torch.randn(ROWS, 1, 3, 32))
    storage = t.t.data_ptr()
    zero_(t)
    assert t.t.data_ptr() == storage and not t.t.any()


def test_write_input_reuses_its_buffer(fake):
    split = RowSplitMesh(_FakeMesh())
    first, key = split.write_input("x", torch.ones(ROWS, 1, 4), ttnn.float32)
    second, _ = split.write_input("x", torch.full((ROWS, 1, 4), 2.0), ttnn.float32)
    assert second is first and len(fake) == 1 and len(fake.host_writes) == 1
    assert torch.equal(first.t, torch.full((ROWS, 1, 1, 4), 2.0)), "written in place"
    other, other_key = split.write_input("x", torch.ones(ROWS, 1, 8), ttnn.float32)  # another shape: its own buffer
    assert other is not first and other_key != key and len(fake) == 2
    split.retain_inputs({key})
    assert split._inputs == {key: first}, "retain_inputs keeps only the given keys"


def _last_step(split, n, chunk=128, capturing=False):
    plan = SplitStepPlan(start=0, chunk=chunk, rows=ROWS)
    return RowSplitStep(split, plan, n, is_first=True, is_last=True, tokens=torch.arange(n), capturing=capturing)


@pytest.mark.parametrize("n", [ROWS * 128, ROWS * 128 - 50, 3 * 128 + 7])
def test_step_inputs_mark_where_the_prompt_ends(fake, n):
    split = RowSplitMesh(_FakeMesh()).prepare()
    step = _last_step(split, n)
    mask = step.token_mask().t  # every last step has a mask (all ones without padding)
    for r in range(ROWS):
        assert torch.equal(mask[r, 0, :, 0], (torch.arange(128) < step.valid(r)).float())
    onehot = step.last_row_onehot(ttnn.float32)
    assert onehot.shape == (1, ROWS, 1, 1)
    assert torch.equal(onehot.t[:, 0, :, 0, 0], torch.eye(ROWS)[step.last_row].expand(ROWS, ROWS))
    assert step.last_row_onehot(ttnn.float32) is onehot, "written once per step"

    # The decode-window pick: one-hot @ [carry | chunk] == the slice at last_valid (the old code), on every row.
    K1, D = 3, 16
    select = step.window_select("w", K1, K1 + 128).t  # [rows, 1, K1, K1 + 128]
    joined = torch.randn(K1 + 128, D)
    v = step.last_valid
    for r in range(ROWS):
        assert torch.equal(select[r, 0] @ joined, joined[v : v + K1])

    # select_row: every row gets the last row's value (the old from_row(x, last_row)).
    x = _T(torch.randn(ROWS, 1, 1, K1, D))
    picked = split.select_row(x, onehot).t
    for r in range(ROWS):
        assert torch.equal(picked[r, 0, 0], x.t[step.last_row, 0, 0])


def test_next_step_writes_into_the_same_buffers(fake):
    split = RowSplitMesh(_FakeMesh()).prepare()
    a = _last_step(split, ROWS * 128 - 50)
    mask_a, onehot_a = a.token_mask(), a.last_row_onehot(ttnn.float32)
    a.close()
    built = len(fake)
    b = _last_step(split, 3 * 128 + 7)  # same shapes, another prompt end
    assert b.token_mask() is mask_a and b.last_row_onehot(ttnn.float32) is onehot_a
    assert len(fake) == built, "no new device tensor for the same shapes"
    assert float(onehot_a.t[0, 0, 3, 0, 0]) == 1.0 and float(onehot_a.t[0, 0, ROWS - 1, 0, 0]) == 0.0


def test_step_key_has_no_prompt_end(fake):
    split = RowSplitMesh(_FakeMesh()).prepare()
    assert _last_step(split, ROWS * 128 - 50).key == _last_step(split, 3 * 128 + 7).key == (128, True, True, None)


def _middle_step(split, start, variant, chunk=128):
    n = 16 * ROWS * chunk  # a long prompt: the steps below are neither its first nor its last
    plan = SplitStepPlan(start=start, chunk=chunk, rows=ROWS)
    return RowSplitStep(split, plan, n, is_first=False, is_last=False, tokens=torch.arange(n), variant=variant)


def test_middle_steps_of_one_width_share_a_key_and_their_block_start(fake):
    split = RowSplitMesh(_FakeMesh()).prepare()
    span = ROWS * 128
    width = ("qsa_split_sparse", 1024)
    a, b = _middle_step(split, 2 * span, width), _middle_step(split, 3 * span, width)
    assert a.key == b.key, "where a middle step starts does not select its trace"
    assert _middle_step(split, 2 * span, ("qsa_split_sparse", 2048)).key != a.key, "another QSA width does"
    ratio = 4
    first = a.block_start_positions(ratio)
    assert int(first.t.flatten()[0]) == 2 * span // ratio
    second = b.block_start_positions(ratio)
    assert second is first, "the block start is a step input: one buffer, written in place"
    assert int(first.t.flatten()[0]) == 3 * span // ratio


def test_replay_writes_another_steps_values_into_the_captured_buffers(fake):
    split = RowSplitMesh(_FakeMesh()).prepare()
    eager = _last_step(split, ROWS * 128 - 50)
    mask, onehot = eager.token_mask(), eager.last_row_onehot(ttnn.float32)
    eager.close()
    capture = _last_step(split, ROWS * 128 - 50, capturing=True)
    writes = len(fake.host_writes)
    assert capture.token_mask() is mask and capture.last_row_onehot(ttnn.float32) is onehot
    assert len(fake.host_writes) == writes, "a capture only looks the inputs up"
    recorded = dict(capture.recorded)

    other = _last_step(split, 3 * 128 + 7)  # same key, another prompt end
    built = len(fake)
    other.write_recorded(recorded)
    assert len(fake) == built and len(fake.host_writes) == writes + 2
    assert torch.equal(onehot.t[0, 0, :, 0, 0], torch.eye(ROWS)[other.last_row])
    for r in range(ROWS):
        assert torch.equal(mask.t[r, 0, :, 0], (torch.arange(128) < other.valid(r)).float())


def test_capture_needs_an_eager_run_first(fake, expect_error):
    split = RowSplitMesh(_FakeMesh()).prepare()
    with expect_error(AssertionError, "captured before an eager run"):
        _last_step(split, 300, capturing=True).token_mask()


def test_keep_history_always_copies_into_its_own_buffer(monkeypatch):
    """PLEUserState.keep_history runs the same copy whether the history buffer exists or not: a split step's eager run
    on a fresh state (no buffer) compiles the copy that its captured run (buffer present) records."""
    import sys

    from models.demos.qwen38_flash_next.tt.ple_state import PLEUserState

    copies = []

    class _H:
        def __init__(self, t):
            self.t, self.dtype, self.layout = t, "bf16", "rm"

        @property
        def shape(self):
            return tuple(self.t.shape)

    def copy(src, dst):
        copies.append(src.shape)
        dst.t.copy_(src.t)

    fake = types.SimpleNamespace(copy=copy, zeros_like=lambda t: _H(torch.zeros_like(t.t)), deallocate=lambda t: None)
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    state = PLEUserState.__new__(PLEUserState)
    state.conv_history = None
    first = _H(torch.ones(1, 1, 9, 4))
    state.keep_history(first)
    buffer = state.conv_history
    assert buffer is not first and copies == [(1, 1, 9, 4)], "the first history is copied into a new buffer"
    state.keep_history(_H(torch.full((1, 1, 9, 4), 2.0)))
    assert state.conv_history is buffer and len(copies) == 2, "same shape: copied in place"
    assert torch.equal(buffer.t, torch.full((1, 1, 9, 4), 2.0))
    state.keep_history(_H(torch.ones(1, 1, 5, 4)))
    assert state.conv_history is not buffer and state.conv_history.shape == (1, 1, 5, 4) and len(copies) == 3


def test_reset_without_release_keeps_the_history(monkeypatch):
    """PLEUserState.reset(release_device=False) (begin_slot_split) keeps the history buffer and the state's handle to
    it: a replayed last split step writes there without calling keep_history, and end_slot_split copies it out."""
    import sys

    import models.demos.qwen38_flash_next.tt.ple_state as ple_state_mod

    freed = []
    monkeypatch.setitem(sys.modules, "ttnn", types.SimpleNamespace(deallocate=freed.append))
    state = ple_state_mod.PLEUserState.__new__(ple_state_mod.PLEUserState)
    state.token_context = torch.zeros(2, 3, dtype=torch.long)
    buffer = object()
    state.conv_history = buffer
    state.reset(7, release_device=False)
    assert state.conv_history is buffer and freed == [] and bool((state.token_context == 7).all())
    state.reset(7)
    assert state.conv_history is None and freed == [buffer]
