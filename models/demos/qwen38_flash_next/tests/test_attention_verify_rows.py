# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The attention of a verify pass with its projections over all k + 1 rows (P3, QWEN38_SPEC_GDN_SCAN,
tt/slot_attention.py Qwen38SlotAttention.forward_verify_rows) on the host, against k + 1 calls of
forward_decode_slots, the per-input path.

Both run the real row bookkeeping (_own_segment / _own_verify_rows, _project_rows, verify_row, the concat of the gated
rows, _gather_row / _gather_verify_rows) on a torch stand-in for ttnn whose tensors carry one mesh row's chips in a
leading dim (mesh_partition and all_gather act across it). The projections and the per-input rest of the block
(_decode_projected: QSA indices, heads, norms, RoPE, KV write, attention, gate) are torch stand-ins with a per-chip state
that every input updates, so the order of the inputs and the rows each one gets are visible in the output.

Integer-valued inputs and weights: every matmul is exact in fp32, so the comparisons are bitwise (torch.equal). On the
device the batched projections are expected bitwise as well (n <= 32 rows are one tile row: the same matmul program
as one row, rows independent), which the Galaxy stage attn_rows_stack4 checks.
"""

from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tt import slot_attention as sa
from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer
from models.demos.qwen38_flash_next.tt.slot_attention import Qwen38SlotAttention, SlotQSAIndexer
from models.demos.qwen38_flash_next.tt.spec_verify import CHIP_USER

COLS = 4  # users (chips) per mesh row
DIM = 16  # residual width (the device: 4096)
NH, HD = 2, 4  # attention heads (the device: 24 x 256 per chip, all heads on every chip)
NHI, HDI = 3, 4  # indexer query heads and head dim (the device: 4 x 128)
TAIL = NH * HD  # the gated heads' width (wo's input)


class Dist:
    """A tensor on the COLS chips of one mesh row: data [COLS, *shape]; .shape is the per-chip shape (as ttnn's)."""

    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        return tuple(self.data.shape[1:])


class MeshOps:
    """The ttnn calls of the row bookkeeping on Dist tensors; counts the device ops (reshape of row-major data is a
    view on the device: not counted; to_memory_config to the same config returns the tensor itself)."""

    ROW_MAJOR_LAYOUT, TILE_LAYOUT = "rm", "tile"
    DRAM_MEMORY_CONFIG, L1_MEMORY_CONFIG = "dram", "l1"
    TILE_SIZE = 32

    def __init__(self):
        self.ops = 0
        self.freed = set()

    def _op(self):
        self.ops += 1

    def to_layout(self, x, layout, **_):
        self._op()
        return Dist(x.data.clone())

    @staticmethod
    def to_memory_config(x, memory_config):
        return x

    @staticmethod
    def reshape(x, shape, **_):
        return Dist(x.data.reshape(COLS, *shape))

    def slice(self, x, start, end, **_):
        self._op()
        return Dist(x.data[(slice(None),) + tuple(slice(s, e) for s, e in zip(start, end))].clone())

    def concat(self, parts, dim, **_):
        self._op()
        return Dist(torch.cat([p.data for p in parts], dim=dim + 1 if dim >= 0 else dim))

    def mesh_partition(self, x, dim, cluster_axis):
        """Chip c keeps the c-th of COLS equal parts of dim (x replicated over the row)."""
        self._op()
        assert torch.equal(x.data, x.data[:1].expand_as(x.data)), "mesh_partition of a tensor not replicated"
        parts = x.data[0].chunk(COLS, dim=dim)
        return Dist(torch.stack([p.clone() for p in parts]))

    def all_gather(self, x, dim, cluster_axis, **_):
        """Every chip gets the chips' tensors concatenated along dim, in chip order."""
        self._op()
        whole = torch.cat(list(x.data), dim=dim)
        return Dist(whole[None].expand(COLS, *whole.shape).clone())

    def deallocate(self, x):
        self.freed.add(id(x))


def _ints(*shape, seed, scale=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-scale, scale + 1, shape, generator=g).float()


class FakeAttention:
    """The projections and the per-input tail of Qwen38SlotAttention as exact torch stand-ins, with a per-chip state
    (the KV rows / block sum stand-in) that each input changes. Records what each input's tail received."""

    def __init__(self, seed=0):
        self.w_qg = _ints(DIM, 2 * TAIL, seed=seed + 1)
        self.w_k = _ints(DIM, HD, seed=seed + 2)
        self.w_v = _ints(DIM, HD, seed=seed + 3)
        self.w_i = _ints(DIM, (NHI + 1) * HDI, seed=seed + 4)
        self.w_o = _ints(TAIL, DIM, seed=seed + 5)
        self.state = torch.zeros(COLS)
        self.tails = []  # per tail call: the inputs it saw
        self.matmuls = 0

    def linear(self, x, w):
        self.matmuls += 1
        return Dist(x.data @ w)

    def project_indexer(self, x):
        """SlotQSAIndexer._project: [1, 1, T, H] -> q [1, NHI, T, HDI], k [1, 1, T, HDI]."""
        qk = self.linear(x, self.w_i).data  # [COLS, 1, 1, T, (NHI + 1) * HDI]
        T = qk.shape[-2]
        heads = qk.reshape(COLS, 1, T, NHI + 1, HDI).permute(0, 1, 3, 2, 4)  # [COLS, 1, NHI + 1, T, HDI]
        return Dist(heads[:, :, :NHI].contiguous()), Dist(heads[:, :, NHI:].contiguous())

    def qkv(self, x):
        return self.linear(x, self.w_qg), self.linear(x, self.w_k), self.linear(x, self.w_v)

    def tail(self, iq, ik, qg, kp, vp, cos, sin, rows, positions, active, qsa):
        """_decode_projected of one token per chip -> [1, 1, TAIL]; the state takes this input's keys first."""
        assert iq.shape == (1, NHI, 1, HDI) and ik.shape == (1, 1, 1, HDI), (iq.shape, ik.shape)
        assert qg.shape == (1, 1, 1, 2 * TAIL) and kp.shape == vp.shape == (1, 1, 1, HD), (qg.shape, kp.shape)
        self.tails.append([t.data.clone() for t in (iq, ik, qg, kp, vp)] + [cos.data.clone()])
        self.state = self.state + ik.data.sum(dim=(1, 2, 3, 4)) + kp.data.sum(dim=(1, 2, 3, 4)) * active
        mix = iq.data.sum(dim=(1, 2, 3, 4)) + vp.data.sum(dim=(1, 2, 3, 4)) + self.state + cos.data.flatten(1)[:, 0]
        out = qg.data[..., :TAIL] * 2 - qg.data[..., TAIL:] + mix[:, None, None, None, None]
        return Dist(out.reshape(COLS, 1, 1, TAIL))


def _attention(fake, ops):
    """A Qwen38SlotAttention with the stand-ins in place of its projections and per-input tail."""
    att = object.__new__(Qwen38SlotAttention)
    att.mesh = SimpleNamespace(shape=(1, COLS))
    att.model_args = SimpleNamespace(tp_axis=1)
    att.tw = {"wo": fake.w_o}
    att.reset_state = lambda: None
    att.indexer = SimpleNamespace(_project=fake.project_indexer)
    att._qkv = fake.qkv
    att._wo_proj = fake.linear
    att._decode_projected = fake.tail
    return att


def _steps(n, seed):
    """Per input: cos (one value per chip, distinct per input) and the rest of the SlotPass fields (opaque here)."""
    active = torch.tensor([1.0, 1.0, 0.0, 1.0])
    return [
        SimpleNamespace(
            cos=Dist(_ints(COLS, 1, 1, 1, 1, seed=seed + t)),
            sin=None,
            rows=None,
            positions=None,
            active=active,
            qsa=None,
        )
        for t in range(n)
    ]


def _row_residual(n, seed):
    """[1, 1, n * COLS, DIM] token-major, replicated over the row."""
    x = _ints(1, 1, n * COLS, DIM, seed=seed)
    return Dist(x[None].expand(COLS, *x.shape).clone())


def _per_input(x_row, steps, seed_attn, monkeypatch):
    """The per-input path: forward_decode_slots on each input's rows, outputs concatenated token-major."""
    ops, fake = MeshOps(), FakeAttention(seed_attn)
    monkeypatch.setattr(sa, "ttnn", ops)
    att = _attention(fake, ops)
    cols = COLS
    parts, states = [], []
    for t, step in enumerate(steps):
        x_t = ops.slice(x_row, (0, 0, t * cols, 0), (1, 1, (t + 1) * cols, DIM))  # VerifyPass.token_rows
        parts.append(
            att.forward_decode_slots(x_t, step.cos, step.sin, step.rows, step.positions, step.active, step.qsa)
        )
        states.append(fake.state.clone())
    out = torch.cat([p.data for p in parts], dim=3)
    return out, fake, ops, states


def _rows(x_row, steps, seed_attn, monkeypatch):
    ops, fake = MeshOps(), FakeAttention(seed_attn)
    monkeypatch.setattr(sa, "ttnn", ops)
    att = _attention(fake, ops)
    states = []
    out = att.forward_verify_rows(x_row, steps, lambda t: states.append(fake.state.clone()))
    return out.data, fake, ops, states


@pytest.mark.parametrize("n", [1, 2, 4, 5])
def test_rows_equal_per_input_decode(n, monkeypatch):
    """Outputs bitwise, every input's tail got the same rows in the same order, the state after each input the same."""
    x_row, steps = _row_residual(n, seed=10 + n), _steps(n, seed=100)
    want, fake_ref, _, states_ref = _per_input(x_row, steps, 7, monkeypatch)
    got, fake, _, states = _rows(x_row, steps, 7, monkeypatch)
    assert got.shape == want.shape == (COLS, 1, 1, n * COLS, DIM)
    assert torch.equal(got, want)
    assert torch.equal(got, got[:1].expand_as(got)), "output not replicated over the row"
    assert len(fake.tails) == len(fake_ref.tails) == n
    for t, (a, b) in enumerate(zip(fake.tails, fake_ref.tails)):
        for i, (u, v) in enumerate(zip(a, b)):
            assert torch.equal(u, v), f"input {t}: tail argument {i} differs"
    assert len(states) == n and all(torch.equal(a, b) for a, b in zip(states, states_ref))


def test_each_chip_gets_its_own_user_rows(monkeypatch):
    """Chip c's tail at input t sees user c's input t: row t * COLS + c of the token-major residual."""
    n = 3
    x_row, steps = _row_residual(n, seed=21), _steps(n, seed=200)
    _, fake, _, _ = _rows(x_row, steps, 3, monkeypatch)
    x = x_row.data[0, 0, 0]  # [n * COLS, DIM]
    for t in range(n):
        want = (x[t * COLS : (t + 1) * COLS] @ fake.w_qg)[:, None, None, None, :]  # [COLS, 1, 1, 1, 2 * TAIL]
        assert torch.equal(fake.tails[t][2], want)


def test_projections_once_per_pass(monkeypatch):
    """5 matmuls per pass (indexer q/k, q + gate, k, v, o) instead of 5 per input. The row bookkeeping stays at 5 ops
    per input (before: the input's row slice, 3 own-segment ops, 1 gather; after: 5 row slices of the projections);
    the indexer projection's own 6 split ops per input (here inside the stand-in) also go."""
    counts = {}
    for n in (1, 2, 4):
        x_row, steps = _row_residual(n, seed=31), _steps(n, seed=300)
        _, fake_ref, ops_ref, _ = _per_input(x_row, steps, 1, monkeypatch)
        _, fake, ops, _ = _rows(x_row, steps, 1, monkeypatch)
        assert fake_ref.matmuls == 5 * n and fake.matmuls == 5
        counts[n] = (ops_ref.ops, ops.ops)
    assert counts[2][0] - counts[1][0] == 5
    assert counts[2][1] - counts[1][1] == 5
    assert counts[4][1] - counts[2][1] == 2 * 5


def test_caller_tensors_not_freed(monkeypatch):
    n = 3
    x_row, steps = _row_residual(n, seed=41), _steps(n, seed=400)
    _, _, ops, _ = _rows(x_row, steps, 2, monkeypatch)
    owned = [x_row] + [s.cos for s in steps]
    assert not ops.freed & {id(t) for t in owned}


def test_more_than_a_tile_row_refused(monkeypatch, expect_error):
    n = 33
    x_row, steps = _row_residual(n, seed=51), _steps(n, seed=500)
    with expect_error(AssertionError, "one tile row"):
        _rows(x_row, steps, 2, monkeypatch)


def test_indexer_decode_projected_builds_inputs_only_without_qsa():
    """decode_projected: the step's shared QSA inputs as given; else built from positions / active and freed after
    (as decode); decode_static = _project + decode_static_projected."""
    calls = []
    inputs = SimpleNamespace(free=lambda: calls.append("free"))
    idx = SimpleNamespace(
        decode_inputs=lambda positions, active: calls.append(("build", positions, active)) or inputs,
        decode_static_projected=lambda q, k, qsa: calls.append(("static", q, k, qsa)) or "rows",
        _project=lambda x: ("q", "k"),
    )
    shared = object()
    assert SlotQSAIndexer.decode_projected(idx, "q", "k", "p", "a", shared) == "rows"
    assert calls == [("static", "q", "k", shared)]
    calls.clear()
    assert SlotQSAIndexer.decode_projected(idx, "q", "k", "p", "a") == "rows"
    assert calls == [("build", "p", "a"), ("static", "q", "k", inputs), "free"]
    calls.clear()
    assert SlotQSAIndexer.decode_static(idx, "x", shared) == "rows"
    assert calls == [("static", "q", "k", shared)]


class _Slots:
    def __init__(self, n):
        self.steps = [SimpleNamespace(cos=i, sin=i, rows=i, positions=i, active=i, qsa=i, keep=i) for i in range(n)]
        self.recorded = []
        self.n_tokens = n

    def record(self, t, states):
        self.recorded.append((t, states))

    def token_rows(self, x, t):
        return ("rows", t)


def _layer(verify_rows):
    layer = object.__new__(Qwen38FlashNextDecoderLayer)
    layer.is_linear = False
    layer.layer_idx = 3
    calls = []

    def forward_verify_rows(x, steps, after_input):
        calls.append(("rows", x, len(steps)))
        for t in range(len(steps)):
            after_input(t)
        return "out"

    indexer = SimpleNamespace(_acc="acc", prefix_ready=False)  # no block-sum prefix slots: the P3 path
    layer.attention = SimpleNamespace(forward_verify_rows=forward_verify_rows, indexer=indexer)
    if verify_rows:
        layer.attention_verify_rows = True
    return layer, calls


def test_layer_dispatch_with_the_switch():
    """attention_verify_rows on: one forward_verify_rows call, the block sum recorded after every input."""
    layer, calls = _layer(verify_rows=True)
    slots = _Slots(3)
    assert layer._attend_verify("x", slots) == "out"
    assert calls == [("rows", "x", 3)]
    assert [t for t, _ in slots.recorded] == [0, 1, 2]
    assert slots.recorded[0][1] == [("layer 3 qsa block sum", "acc", CHIP_USER)]


def test_layer_default_is_per_input(monkeypatch):
    """Off (the class default): forward_decode_slots per input as before; forward_verify_rows never called."""
    layer, calls = _layer(verify_rows=False)
    assert Qwen38FlashNextDecoderLayer.attention_verify_rows is False
    per_input = []
    layer.attention.forward_decode_slots = lambda x_t, *a, qsa=None: per_input.append(x_t) or ("y", x_t)
    from models.demos.qwen38_flash_next.tt import decoder_layer as dl

    monkeypatch.setattr(dl.ttnn, "deallocate", lambda t: None)
    monkeypatch.setattr(layer, "_concat_rows", lambda parts: parts, raising=False)
    slots = _Slots(2)
    assert layer._attend_verify("x", slots) == [("y", ("rows", 0)), ("y", ("rows", 1))]
    assert calls == [] and per_input == [("rows", 0), ("rows", 1)]


def test_verify_row_keeps_the_fused_projection_sentinel():
    """With the fused input projection (TEN-49, on by default) _qkv returns (qkv, gate, None): the P3 verify path
    takes row t of each projection and must pass the None through (Galaxy 2026-11-26: AttributeError on it)."""
    from models.demos.qwen38_flash_next.tt.slot_attention import verify_row

    assert verify_row(None, 2) is None
