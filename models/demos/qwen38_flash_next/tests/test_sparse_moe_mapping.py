# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the expert numbering the sparse prefill MoE (tt/sparse_moe.py) relies on: Flash-Next places
experts row-major over the mesh, the TTNN prefill MoE ops (ttnn.experimental.deepseek_prefill, whose combine derives
each chip's experts from a column-major numbering) see them under DeepSeek ids. No device, no other model's code."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tt import sparse_moe
from models.demos.qwen38_flash_next.tt.moe import MoEConfig
from models.demos.qwen38_flash_next.tt.sparse_moe import (
    BFP8_TILE_BYTES,
    COMBINE_FWD_REDUCTION,
    DISPATCH_FWD_VC_PAGES,
    FABRIC2D_MAX_PAYLOAD_BYTES,
    NUM_LINKS,
    SPARSE_MIN_TOKENS_PER_ROW,
    SPARSE_TOKEN_MULTIPLE,
    Fabric2dBuffers,
    deepseek_expert_ids,
    dispatch_buffer_rows,
    expert_dispatch_table,
    fabric2d_min_payload_bytes,
    global_expert_id_table,
    takes_sparse_path,
    to_deepseek_ids,
)

ROWS, COLS = 8, 4  # Galaxy mesh: dispatch along rows, one dispatch group per column
EXPERTS_PER_DEVICE = 16  # Flash-Next: 512 experts over 32 chips
N_EXPERTS = ROWS * COLS * EXPERTS_PER_DEVICE


def flash_next_placement(e):
    """(row, col, local slot) of Flash-Next expert e: device e // epd in row-major order."""
    device, slot = divmod(e, EXPERTS_PER_DEVICE)
    return device // COLS, device % COLS, slot


def test_deepseek_ids_are_a_permutation():
    ids = deepseek_expert_ids(ROWS, COLS, EXPERTS_PER_DEVICE)
    assert torch.equal(ids.sort().values, torch.arange(N_EXPERTS))


def test_deepseek_tables_send_each_expert_to_its_flash_next_device():
    """Dispatch table: DeepSeek id -> row within the column that holds it, -1 in every other column.
    Global id table: (column, row, slot) -> DeepSeek id of the expert in that slot."""
    ids = deepseek_expert_ids(ROWS, COLS, EXPERTS_PER_DEVICE)
    dispatch_table = expert_dispatch_table(N_EXPERTS, ROWS, COLS)
    global_ids = global_expert_id_table(ROWS, COLS, EXPERTS_PER_DEVICE)
    for e in range(N_EXPERTS):
        r, c, slot = flash_next_placement(e)
        ds = int(ids[e])
        assert [int(dispatch_table[g, ds]) for g in range(COLS)] == [r if g == c else -1 for g in range(COLS)]
        assert int(global_ids[c, r, slot]) == ds


def test_dispatch_table_layout():
    """The ops' table format (dispatch op docs: 16 experts, 2 groups of 4 chips): each group's experts on chips
    0..3 two by two, -1 outside the group, plus a trailing padding-sentinel column that is always -1."""
    table = expert_dispatch_table(16, rows=4, cols=2)
    assert table.dtype == torch.int32 and table.shape == (2, 17)
    assert table[0].tolist() == [0, 0, 1, 1, 2, 2, 3, 3] + [-1] * 9
    assert table[1].tolist() == [-1] * 8 + [0, 0, 1, 1, 2, 2, 3, 3, -1]


def test_deepseek_ids_match_the_combine_chip_formula():
    """The combine reads chip (r, c)'s counts at c * rows * epd + r * epd + slot (combine_program_factory.cpp)."""
    ids = deepseek_expert_ids(ROWS, COLS, EXPERTS_PER_DEVICE)
    for e in range(N_EXPERTS):
        r, c, slot = flash_next_placement(e)
        assert int(ids[e]) == c * ROWS * EXPERTS_PER_DEVICE + r * EXPERTS_PER_DEVICE + slot


class _TorchOps:
    """The bitwise ops to_deepseek_ids takes, on torch tensors (ttnn on device)."""

    bitwise_and = staticmethod(torch.bitwise_and)
    bitwise_or = staticmethod(torch.bitwise_or)
    bitwise_left_shift = staticmethod(torch.bitwise_left_shift)
    bitwise_right_shift = staticmethod(torch.bitwise_right_shift)

    @staticmethod
    def deallocate(t):
        pass


@pytest.mark.parametrize("experts_per_device", [2, EXPERTS_PER_DEVICE])  # 64 (tests) and 512 (Flash-Next) experts
def test_bit_ops_give_the_deepseek_ids(experts_per_device):
    """to_deepseek_ids (shifts and masks, run on device) == deepseek_expert_ids for every expert."""
    n_experts = ROWS * COLS * experts_per_device
    e = torch.arange(n_experts, dtype=torch.int32)
    got = to_deepseek_ids(e, ROWS, COLS, experts_per_device, ops=_TorchOps)
    assert torch.equal(got.long(), deepseek_expert_ids(ROWS, COLS, experts_per_device))


def test_non_power_of_two_layout_is_rejected(expect_error):
    with expect_error(ValueError, "not a power of two"):
        to_deepseek_ids(torch.arange(4), ROWS, 3, EXPERTS_PER_DEVICE, ops=_TorchOps)


TILE = 32  # offset_cumsum starts every expert region on a tile row


def region_rows(counts):
    """Rows the dispatch writes for per-expert counts: each region rounded up to whole tiles."""
    return sum(-(-c // TILE) * TILE for c in counts)


@pytest.mark.parametrize("top_k, epd", [(10, 16), (10, 2), (8, 16), (20, 16)])
@pytest.mark.parametrize("n", [SPARSE_MIN_TOKENS_PER_ROW, 2 * SPARSE_MIN_TOKENS_PER_ROW])
def test_dispatch_buffer_holds_the_worst_case_routing(top_k, epd, n):
    """No routing may overflow the buffer: every token of the column on this chip's experts (rows * n rows on each
    of min(top_k, epd) experts), and the same volume split so that every local expert ends on a partial tile."""
    per_expert_max = ROWS * n  # a token picks an expert at most once
    capacity = dispatch_buffer_rows(ROWS, n, top_k, epd)
    picked = min(top_k, epd)
    all_on_one_chip = [per_expert_max] * picked + [0] * (epd - picked)
    assert region_rows(all_on_one_chip) <= capacity
    if picked < epd:  # otherwise every local expert is already full and no other split exists
        total = picked * per_expert_max
        ragged = [total // epd] * epd
        ragged[-1] += total % epd
        ragged = [c - 1 for c in ragged[:-1]] + [ragged[-1] + epd - 1]  # partial tile on every expert, same total
        assert sum(ragged) == total and max(ragged) <= per_expert_max
        assert region_rows(ragged) <= capacity


def test_token_multiple():
    assert SPARSE_TOKEN_MULTIPLE == 64  # masked_bincount requirement


@pytest.mark.parametrize(
    "n, sparse",
    [
        (1, False),  # decode
        (32, False),
        (2 * SPARSE_TOKEN_MULTIPLE, False),  # multiple of 64 but below the threshold: dense is faster
        (512, False),  # no measurable full-model gain, so it stays dense
        (SPARSE_MIN_TOKENS_PER_ROW - 1, False),
        (SPARSE_MIN_TOKENS_PER_ROW, True),
        (SPARSE_MIN_TOKENS_PER_ROW + 1, True),  # padded
        (SPARSE_MIN_TOKENS_PER_ROW + 32, True),  # padded
        (SPARSE_MIN_TOKENS_PER_ROW + 63, True),  # padded
        (SPARSE_MIN_TOKENS_PER_ROW + 64, True),  # aligned
        (1920, True),
    ],
)
def test_sparse_path_from_the_threshold_on(n, sparse):
    assert takes_sparse_path(n) == sparse


def test_threshold_can_be_lowered_to_the_token_multiple():
    assert takes_sparse_path(SPARSE_TOKEN_MULTIPLE, min_tokens=SPARSE_TOKEN_MULTIPLE)


# Blackhole's fabric router limit (FabricEriscDatamoverBuilder::max_packet_payload_size_bytes_blackhole).
BLACKHOLE_MAX_PAYLOAD_BYTES = 14 * BFP8_TILE_BYTES
# Fabric packets are L1 aligned for their NoC transfers (Blackhole L1 alignment).
FABRIC_PAYLOAD_ALIGNMENT = 16


def test_fabric2d_payload_carries_a_token_within_the_hardware_limit():
    """The fabric-2D router config must carry a Flash-Next token (hidden 2560, bf16) plus its forwarding metadata,
    and stay a payload the Blackhole router accepts."""
    flash_next_hidden = 2560
    assert fabric2d_min_payload_bytes(flash_next_hidden) == 2 * flash_next_hidden + 64
    assert fabric2d_min_payload_bytes(flash_next_hidden) <= FABRIC2D_MAX_PAYLOAD_BYTES <= BLACKHOLE_MAX_PAYLOAD_BYTES
    assert FABRIC2D_MAX_PAYLOAD_BYTES % FABRIC_PAYLOAD_ALIGNMENT == 0


class _FakeMesh:
    shape = (ROWS, COLS)


class _Allocators:
    """Stands in for ttnn.experimental.deepseek_prefill's two buffer allocators: records their arguments and returns
    named stand-ins."""

    def __init__(self):
        self.calls, self.freed = [], []

    def dispatch_fabric2d_buffers(self, mesh, **kw):
        self.calls.append(("dispatch", kw))
        return "dispatch_forwarding", "dispatch_staging"

    def combine_fabric2d_buffers(self, mesh, **kw):
        self.calls.append(("combine", kw))
        return "combine_forwarding"


@pytest.fixture
def allocators(monkeypatch):
    fake = _Allocators()
    ops = SimpleNamespace(
        dispatch_fabric2d_buffers=fake.dispatch_fabric2d_buffers,
        combine_fabric2d_buffers=fake.combine_fabric2d_buffers,
    )
    monkeypatch.setattr(sparse_moe.ttnn, "experimental", SimpleNamespace(deepseek_prefill=ops))
    monkeypatch.setattr(sparse_moe.ttnn, "deallocate", fake.freed.append)
    return fake


def _flash_next_cfg(**kw):
    return MoEConfig(hidden=2560, n_experts=N_EXPERTS, top_k=10, inter=640, shared_inter=640, **kw)


def test_fabric2d_buffers_are_sized_for_the_ops_calls(allocators):
    """One set for the largest token count, with the arguments the dispatch / combine calls pass."""
    buffers = Fabric2dBuffers(_FakeMesh(), 2560, EXPERTS_PER_DEVICE, 10, 4096)
    assert buffers.tensors == ("dispatch_forwarding", "dispatch_staging", "combine_forwarding")
    assert allocators.calls == [
        (
            "dispatch",
            dict(
                emb_dim=2560,
                seq_len_per_chip=4096,
                cluster_axis=0,
                num_links=NUM_LINKS,
                fwd_vc_pages=DISPATCH_FWD_VC_PAGES,
            ),
        ),
        (
            "combine",
            dict(
                emb_dim=2560,
                seq_len_per_chip=4096,
                experts_per_chip=EXPERTS_PER_DEVICE,
                num_experts_per_tok=10,
                cluster_axis=0,
                num_links=NUM_LINKS,
                fwd_reduction=COMBINE_FWD_REDUCTION,
            ),
        ),
    ]
    buffers.deallocate()
    assert allocators.freed == list(buffers.tensors)


def test_fabric2d_buffers_refuse_more_tokens_than_allocated(allocators, expect_error):
    buffers = Fabric2dBuffers(_FakeMesh(), 2560, EXPERTS_PER_DEVICE, 10, 2048)
    buffers.check_tokens(2048)
    buffers.check_tokens(1024)  # a buffer sized for more serves fewer
    with expect_error(ValueError, "sparse_max_tokens"):
        buffers.check_tokens(2048 + SPARSE_TOKEN_MULTIPLE)


@pytest.mark.parametrize(
    "kw, shared",
    [
        (dict(sparse_prefill=True, sparse_fabric2d=True, sparse_max_tokens=4096), True),
        (dict(sparse_prefill=True, sparse_fabric2d=False, sparse_max_tokens=4096), False),  # Ring transport
        (dict(sparse_prefill=False, sparse_fabric2d=True, sparse_max_tokens=4096), False),  # dense prefill
        (dict(sparse_prefill=True, sparse_fabric2d=True, sparse_max_tokens=None), False),  # size unknown
    ],
)
def test_model_shares_buffers_only_on_the_fabric2d_sparse_path(allocators, kw, shared):
    buffers = Fabric2dBuffers.for_config(_FakeMesh(), _flash_next_cfg(**kw))
    assert (buffers is not None) == shared
    if shared:
        assert (buffers.hidden, buffers.experts_per_device, buffers.top_k, buffers.tokens) == (
            2560,
            EXPERTS_PER_DEVICE,
            10,
            4096,
        )


@pytest.mark.parametrize(
    "n, fabric2d, expected",
    [
        (1024, True, [1024]),
        (4096, True, [4096]),
        (4097, True, [4096, 1]),
        (4608, True, [4096, 512]),
        (8192, True, [4096, 4096]),
        (8256, True, [4096, 4096, 64]),
        (8192, False, [8192]),
    ],
)
def test_fabric2d_routed_chunking(monkeypatch, n, fabric2d, expected):
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.tt import sparse_moe as sm

    class FakeTensor:
        def __init__(self, n, width):
            self.shape = (1, 1, n, width)

    calls = []
    freed = []
    checked = []

    def fake_slice(tensor, start, end, **kwargs):
        return FakeTensor(end[2] - start[2], tensor.shape[-1])

    def fake_concat(parts, dim, **kwargs):
        assert dim == 2
        return FakeTensor(
            sum(part.shape[-2] for part in parts),
            parts[0].shape[-1],
        )

    def fake_single(x, indices, weights):
        assert x.shape[-2] == indices.shape[-2] == weights.shape[-2]
        calls.append(x.shape[-2])
        return FakeTensor(x.shape[-2], x.shape[-1])

    monkeypatch.setattr(sm.ttnn, "slice", fake_slice)
    monkeypatch.setattr(sm.ttnn, "concat", fake_concat)
    monkeypatch.setattr(
        sm.ttnn,
        "deallocate",
        lambda tensor, **kwargs: freed.append(tensor),
    )

    module = object.__new__(sm.SparseRoutedExperts)
    module.cfg = SimpleNamespace(sparse_fabric2d=fabric2d)
    module.check_tokens = checked.append
    module._fabric2d_buffers_for = checked.append
    module._routed_partial_single = fake_single

    x = FakeTensor(n, 2560)
    indices = FakeTensor(n, 10)
    weights = FakeTensor(n, 10)

    out = module.routed_partial(x, indices, weights)

    assert calls == expected
    assert out.shape == x.shape
    assert all(t not in freed for t in (x, indices, weights))
    assert out not in freed

    if fabric2d and n > sm.FABRIC2D_MAX_TOKENS_PER_PASS:
        assert checked == [sm.fabric2d_pass_tokens(n)]
        assert len(freed) == 4 * len(expected)
    else:
        assert checked == []
        assert freed == []


@pytest.mark.parametrize("n", [4097, 4608, 8192, 8256])
def test_fabric2d_repeated_chunked_requests_reuse_buffers(monkeypatch, allocators, n):
    """Large consecutive requests reuse one bounded lazy allocation."""
    sm = sparse_moe

    class FakeTensor:
        def __init__(self, n, width):
            self.shape = (1, 1, n, width)

    module = object.__new__(sm.SparseRoutedExperts)
    module.mesh = _FakeMesh()
    module.cfg = _flash_next_cfg(
        sparse_prefill=True,
        sparse_fabric2d=True,
        sparse_max_tokens=None,
    )
    module.experts_per_device = EXPERTS_PER_DEVICE
    module.fabric2d_buffers = None
    module._owns_fabric2d_buffers = False

    calls = []

    def fake_single(x, indices, weights):
        size = x.shape[-2]
        assert size == indices.shape[-2] == weights.shape[-2]

        buffers = module._fabric2d_buffers_for(sm.padded_sparse_tokens(size))

        assert buffers.tokens == 4096
        calls.append(size)
        return FakeTensor(size, x.shape[-1])

    monkeypatch.setattr(
        sm.ttnn,
        "slice",
        lambda tensor, start, end, **kw: FakeTensor(end[2] - start[2], tensor.shape[-1]),
    )

    monkeypatch.setattr(
        sm.ttnn,
        "concat",
        lambda parts, dim, **kw: FakeTensor(
            sum(part.shape[-2] for part in parts),
            parts[0].shape[-1],
        ),
    )

    monkeypatch.setattr(
        sm.ttnn,
        "deallocate",
        lambda tensor, **kw: None,
    )

    module._routed_partial_single = fake_single

    x = FakeTensor(n, 2560)
    indices = FakeTensor(n, 10)
    weights = FakeTensor(n, 10)

    expected = [min(4096, n - start) for start in range(0, n, 4096)]

    module.check_request_tokens(n)
    first = module.routed_partial(x, indices, weights)
    buffers = module.fabric2d_buffers

    module.check_request_tokens(n)
    second = module.routed_partial(x, indices, weights)

    assert first.shape == second.shape == x.shape
    assert module.fabric2d_buffers is buffers
    assert module._owns_fabric2d_buffers
    assert calls == expected * 2

    # One dispatch allocation and one combine allocation,
    # not another pair for the second request.
    assert len(allocators.calls) == 2

    for _, kwargs in allocators.calls:
        assert kwargs["seq_len_per_chip"] == 4096


@pytest.mark.parametrize(
    "n, expected",
    [
        (1024, 1024),
        (1025, 1088),
        (4095, 4096),
        (4096, 4096),
        (4097, 4096),
        (4608, 4096),
        (8192, 4096),
        (8256, 4096),
    ],
)
def test_fabric2d_physical_pass_capacity(n, expected):
    assert sparse_moe.fabric2d_pass_tokens(n) == expected


def test_shared_fabric2d_buffers_cap_large_requests(allocators):
    buffers = Fabric2dBuffers.for_config(
        _FakeMesh(),
        _flash_next_cfg(
            sparse_prefill=True,
            sparse_fabric2d=True,
            sparse_max_tokens=8192,
        ),
    )

    assert buffers.tokens == 4096

    for _, kwargs in allocators.calls:
        assert kwargs["seq_len_per_chip"] == 4096
