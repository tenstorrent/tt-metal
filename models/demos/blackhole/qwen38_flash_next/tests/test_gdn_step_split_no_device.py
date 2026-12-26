# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_step``'s column-block split without a device: the item plan, the page maps the kernels mirror, and the
kernels' tile schedule replayed in torch, split against whole-head bit for bit and against the oracle over steps and
resets."""

from pathlib import Path

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.reference import gated_delta_recurrent
from models.demos.blackhole.qwen38_flash_next.tp import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs

pytestmark = pytest.mark.skipif(TP_SIZE != 4, reason="the TP=4 column-block program")

KERNELS = Path(gs.__file__).parent / "kernels"
HT = gs.HEAD_DIM // 32
GRID = 110  # p150 / p150b compute grid with storage (11 x 10)


def _tile(state, page):
    """The 32x32 view of state page ``page`` of a ``[rows, 12, 128, 128]`` tensor."""

    head_index, t = divmod(page, gs.STATE_TILES)
    lane, head = divmod(head_index, gs.HEADS)
    kt, ct = divmod(t, HT)
    return state[lane, head, 32 * kt : 32 * kt + 32, 32 * ct : 32 * ct + 32]


def test_plan_places_one_item_per_core_when_split():
    assert gs.split_for(1, GRID) == 4 and gs.split_for(2, GRID) == 4 and gs.split_for(3, GRID) == 1
    for rows in (1, 2, 3, 8):
        split = gs.split_for(rows, GRID)
        items = gs.items_of(rows, split)
        assert len(items) == rows * gs.HEADS * split == len(set(items))
        if split > 1:
            assert len(items) <= GRID
        # a head's blocks are adjacent, so the split work keeps them on consecutive cores
        for start in range(0, len(items), split):
            group = items[start : start + split]
            assert {(lane, head) for lane, head, _ in group} == {group[0][:2]}
            assert [block for *_, block in group] == list(range(split))


@pytest.mark.parametrize("rows", [1, 2, 4])
def test_state_pages_partition_each_head(rows):
    for split in (1, 4):
        vbt = 4 // split
        seen = []
        for lane, head, block in gs.items_of(rows, split):
            pages = gs.state_pages(lane, head, block, vbt)
            assert len(pages) == 4 * vbt
            for position, page in enumerate(pages):
                kt, c = divmod(position, vbt)  # CB position kt * vbt + c holds state tile (kt, block * vbt + c)
                assert page == (lane * gs.HEADS + head) * gs.STATE_TILES + kt * HT + block * vbt + c
            seen.extend(pages)
        assert sorted(seen) == list(range(rows * gs.HEADS * gs.STATE_TILES))


@pytest.mark.parametrize("rows", [1, 2])
def test_newest_slot_and_output_tiles_written_once(rows):
    qkv_pages = gs.QKV_WIDTH // 32
    for split in (1, 4):
        vbt = 4 // split
        newest, outputs, shared = [], [], []
        for lane, head, block in gs.items_of(rows, split):
            pages = gs.conv_pages(head, block, vbt)
            assert len(pages) == 8 + vbt
            qk_head = head // 3
            assert pages[:8] == [qk_head * 4 + c for c in range(4)] + [16 + qk_head * 4 + c for c in range(4)]
            newest += [p for i, p in enumerate(pages) if gs.writes_newest(lane, head, block, vbt, i)]
            outputs += [(lane, head * 4 + block * vbt + c) for c in range(vbt)]
            if split > 1:
                # each q/k tile convolved once per key head and lane: by the owner the newest-slot rule names
                own = gs.own_qk_tile(head, block, split)
                mine = gs.conv_pages(head, block, vbt, share_qk=True)
                assert mine[-vbt:] == pages[-vbt:] and len(mine) == vbt + (own != gs.NO_QK_TILE)
                if own != gs.NO_QK_TILE:
                    # the owner is the item the newest-slot rule names for that tile (lane 0 writes the whole tile)
                    assert mine[0] == pages[own] and gs.writes_newest(0, head, block, vbt, own)
                    shared.append((lane, mine[0]))
                if lane == 0:
                    assert all(gs.writes_newest(lane, head, block, vbt, i, share_qk=True) for i in range(len(mine)))
        assert sorted(newest) == list(range(qkv_pages))
        if split > 1:
            assert sorted(shared) == [(lane, p) for lane in range(rows) for p in range(32)]
        assert sorted(outputs) == [(lane, t) for lane in range(rows) for t in range(gs.VALUE_WIDTH // 32)]


def test_kernels_mirror_the_host_tables():
    reader, writer, compute = [(KERNELS / name).read_text() for name in ("reader.cpp", "writer.cpp", "compute.cpp")]
    host = {index: pages for index, _, pages in gs.cb_table(1)}
    assert host[gs.CB_OROWS] == 4 and host[gs.CB_OBF] == 1 and host[7] == host[20] == host[21] == 4
    assert "cb_v = 28, cb_orows = 29, cb_qkown = 30, cb_obf = 31" in compute
    assert "cb_qk = 11" in compute and "cb_qk = 11" in writer and "cb_qkown = 30" in writer
    assert (gs.CB_QK, gs.CB_V, gs.CB_QKOWN) == (11, 28, 30)
    shared = {index: pages for index, _, pages in gs.cb_table(1, share_qk=True)}
    assert shared[0] == 2 and shared[1] == 6 and shared[2] == 8 and shared[gs.CB_QK] == 8 and shared[gs.CB_QKOWN] == 1
    # the q/k exchange counts eight arrivals; the gates come from the reader, the q/k norms and the RMS from the writer,
    # all as fp32 scalars the compute reads with read_tile_value
    assert "qk_arrivals.wait_min(qk_tiles)" in writer
    assert "cb_gs = 18" in reader and "cb_qs = 19" in writer and "cb_rs = 27" in writer
    assert all(f"read_tile_value({cb}" in compute for cb in ("cb_gs", "cb_qs", "cb_rs"))
    # the per-row sums of squares come from one small reduce per owned tile and ride the exchanges as 16 B partials
    assert "row_sums(cb_qkown" in compute and "row_sums(cb_obf" in compute and "cb_scaler" not in reader
    assert "part_slot" in writer and "o_slot" in writer
    # cross-core writes only after every key-head peer has started this program (program overlap shares CB addresses)
    assert writer.index("peers_started.begin_and_wait(qk_group - 1)") < writer.index("qk_arrivals.up(")
    assert '"gdn_step", tuple(' in (KERNELS.parent / "__init__.py").read_text()  # its own started key
    shared = {index: pages for index, _, pages in gs.cb_table(1, share_qk=True)}
    assert {index: pages for index, _, pages in gs.cb_table(4)}[gs.CB_PART] == 8 and shared[gs.CB_PART] == 1
    assert (gs.CB_GS, gs.CB_QS, gs.CB_RS) == (18, 19, 27)
    assert (gs.CB_OROWS, gs.CB_OBF, gs.CB_SNEW, gs.CB_OUTS) == (29, 31, 24, 25)
    # state pages, key-row tile major, in the reader and the writer
    page = "(lane * value_heads + head) * head_state_tiles + kt * head_tiles + block * block_tiles"
    assert page in reader and " ".join(page.split()) in " ".join(writer.split())
    # the recurrence indexes the item's state tiles as kt * block_tiles + j
    for call in (
        "matmul_tiles(cb_qk, cb_sdec, k_tile0 + i, i * block_tiles + j, j)",
        "copy_tile(cb_sdecc, i * block_tiles + j, j)",
        "matmul_tiles(cb_qk, cb_snew, i, i * block_tiles + j, j)",
    ):
        assert call in compute, call
    assert "head_tiles + j" not in compute
    # one exchange semaphore; the split form needs one item per core
    assert "exchange.wait_min(peers)" in writer
    assert "places one item per core" in Path(gs.__file__).read_text()


# ---------------------------------------------------------------- the tile schedule in torch


def _mm(a, b):
    return torch.mm(a, b)


def _item_recurrence(state, lane, head, block, vbt, q, k, v, beta, decay):
    """The compute's recurrence for one item, tile call for tile call; updates the item's state pages in ``state``
    in place and returns its o tiles ``[vbt, 1, 32]``. ``q``/``k``/``v`` are the lane's [128] fp32 rows."""

    pages = gs.state_pages(lane, head, block, vbt)
    sdec = [_tile(state, p) * decay for p in pages]
    kr = [k[32 * i : 32 * i + 32].view(1, 32) for i in range(HT)]
    qr = [q[32 * i : 32 * i + 32].view(1, 32) for i in range(HT)]
    vread = []
    for j in range(vbt):
        acc = torch.zeros(1, 32)
        for i in range(HT):
            acc = acc + _mm(kr[i], sdec[i * vbt + j])
        vread.append(acc)
    delta = [
        (v[32 * (block * vbt + j) : 32 * (block * vbt + j) + 32].view(1, 32) - vread[j]) * beta for j in range(vbt)
    ]
    snew = [None] * (HT * vbt)
    for i in range(HT):
        for j in range(vbt):
            snew[i * vbt + j] = sdec[i * vbt + j] + _mm(kr[i].T, delta[j])
    o = []
    for j in range(vbt):
        acc = torch.zeros(1, 32)
        for i in range(HT):
            acc = acc + _mm(qr[i], snew[i * vbt + j])
        o.append(acc * gs.HEAD_DIM**-0.5)
    for p, tile in zip(pages, snew):
        _tile(state, p).copy_(tile)
    return torch.stack(o)


def _gated_block(o_head, z, w, block, vbt):
    """The gated norm: the mean over the head's four o tiles, then only the item's columns."""

    o = o_head.reshape(-1).to(torch.bfloat16).float()
    rs = torch.rsqrt(o.square().sum() / gs.HEAD_DIM + gs.EPS)
    cols = slice(32 * block * vbt, 32 * (block + 1) * vbt)
    normed = (o[cols] * rs).to(torch.bfloat16).float()
    return ((w[cols] * normed).to(torch.bfloat16).float() * torch.sigmoid(z[cols])).to(torch.bfloat16)


def _step(state, inputs, split):
    """One step of every item of ``split``; returns gated ``[rows, 1536]`` bf16. The o exchange hands every block's
    tiles to every core of the head."""

    rows = state.shape[0]
    vbt = 4 // split
    o = {}
    for lane, head, block in gs.items_of(rows, split):
        q, k, v, beta, decay = (x[lane, head] for x in inputs[:5])
        o[(lane, head, block)] = _item_recurrence(state, lane, head, block, vbt, q, k, v, beta, decay)
    gated = torch.empty(rows, gs.VALUE_WIDTH, dtype=torch.bfloat16)
    z, w = inputs[5], inputs[6]
    for lane, head, block in gs.items_of(rows, split):
        o_head = torch.cat([o[(lane, head, b)] for b in range(split)])  # the assembled cb_orows
        cols = slice(head * 128 + 32 * block * vbt, head * 128 + 32 * (block + 1) * vbt)
        gated[lane, cols] = _gated_block(o_head, z[lane, head], w, block, vbt)
    return gated


def _inputs(rows, seed):
    rng = torch.Generator().manual_seed(seed)

    def unit(x):
        return x / x.norm(dim=-1, keepdim=True)

    q = unit(torch.randn(rows, gs.HEADS, 128, generator=rng))
    k = unit(torch.randn(rows, gs.HEADS, 128, generator=rng))
    v = torch.randn(rows, gs.HEADS, 128, generator=rng).to(torch.bfloat16).float()
    beta = torch.rand(rows, gs.HEADS, generator=rng)
    decay = torch.rand(rows, gs.HEADS, generator=rng) * 0.5 + 0.5
    z = torch.randn(rows, gs.HEADS, 128, generator=rng)
    w = (1.0 + 0.1 * torch.randn(128, generator=rng)).to(torch.bfloat16).float()
    return q, k, v, beta, decay, z, w


@pytest.mark.parametrize("rows", [1, 2])
def test_split_schedule_is_whole_head_bit_for_bit_across_steps_and_resets(rows):
    rng = torch.Generator().manual_seed(7)
    start = torch.randn(rows, gs.HEADS, 128, 128, generator=rng) * 0.05
    whole, split = start.clone(), start.clone()
    oracle = start.clone()
    for step in range(5):
        if step == 3:  # reset_inplace: the zero image copied over the same buffer
            for tensor in (whole, split, oracle):
                tensor.zero_()
        inputs = _inputs(rows, 100 + step)
        gated_whole = _step(whole, inputs, 1)
        gated_split = _step(split, inputs, 4)
        assert torch.equal(split, whole), f"state after step {step}"
        assert torch.equal(gated_split, gated_whole), f"gated output after step {step}"
        q, k, v, beta, decay = inputs[:5]
        _, oracle = gated_delta_recurrent(
            q.unsqueeze(1),
            k.unsqueeze(1),
            v.unsqueeze(1),
            decay.log().unsqueeze(1),
            beta.unsqueeze(1),
            oracle,
            l2_normalize_qk=False,
        )
        scale = oracle.abs().max().item()
        assert (split - oracle).abs().max().item() <= 1e-4 * max(scale, 1.0), f"oracle, step {step}"


def test_item_touches_only_its_state_pages():
    rows, split = 2, 4
    rng = torch.Generator().manual_seed(3)
    state = torch.randn(rows, gs.HEADS, 128, 128, generator=rng)
    before = state.clone()
    q, k, v, beta, decay, *_ = _inputs(rows, 5)
    lane, head, block = 1, 7, 2
    _item_recurrence(
        state, lane, head, block, 1, q[lane, head], k[lane, head], v[lane, head], beta[lane, head], decay[lane, head]
    )
    changed = (state != before).nonzero()
    assert changed.numel() and set(changed[:, 0].tolist()) == {lane} and set(changed[:, 1].tolist()) == {head}
    assert set((changed[:, 3] // 32).tolist()) == {block}
