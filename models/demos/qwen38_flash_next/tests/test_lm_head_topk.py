# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The top candidates kept inside a streamed LM head (tt/lm_head_topk.py, TEN-115 part 2), host reference: per-core
running top-k lists merged per chip and along the mesh row give exactly what the decode consumes today, from the full
logits: the per-chip greedy (index, value) of _greedy_device, the row's greedy id (torch.argmax: TEN-111's next-step
id), and each chip's best K with exact values (_candidates_host), whose merge is torch's stable top-k of the row. With
planted ties (in a core, across cores, across chips, -0 vs +0) and K = 32 (no bf16 margin needed)."""

import pytest
import torch

from models.demos.qwen38_flash_next.tt import lm_head_topk as lt
from models.demos.qwen38_flash_next.tt.sampling import MAX_CANDIDATE_TOP_K, merge_candidates

CHIPS = USERS = 4
PART = 248_320 // CHIPS


def test_order_key_sorts_as_the_values():
    v = torch.tensor([0.0, -0.0, 1.0, -1.0, 1e-45, -1e-45, 3.4e38, -3.4e38, float("inf"), float("-inf"), 0.5, -2.0])
    v = torch.cat([v, torch.randn(1000)])
    k = lt.order_key(v)
    for i in range(len(v)):
        assert torch.equal(k > k[i], v > v[i]) and torch.equal(k == k[i], v == v[i]), f"value {v[i]}"


# NaN bit patterns: quiet and signalling, both signs, smallest and largest payloads.
NAN_BITS = (0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001, 0x7FFFFFFF, 0xFFFFFFFF, 0x7FA5A5A5)
POS_NAN_BITS, NEG_NAN_BITS = 0x7FC00000, 0xFFC00000


def f32_from_bits(bits):
    """uint32 bit patterns (python ints) -> fp32 tensor with exactly those bits (NaN payloads kept)."""
    return torch.tensor([b - (1 << 32) if b >= 1 << 31 else b for b in bits], dtype=torch.int32).view(torch.float32)


def test_order_key_puts_every_nan_last():
    """One rule for NaN in the host key (order_key) and the kernels' key (_u32_key): any NaN is below -inf, every NaN
    has the same key (ties then go to the lower id), and both keys order every pair of values the same way."""
    nans = f32_from_bits(NAN_BITS)
    assert torch.isnan(nans).all()
    k = lt.order_key(nans)
    assert (k == lt.NAN_KEY).all() and lt.NO_KEY < lt.NAN_KEY < int(lt.order_key(torch.tensor([float("-inf")])))
    values = torch.cat([nans, torch.tensor([float("-inf"), -3.4e38, -1.0, -0.0, 0.0, 1e-45, 2.0, float("inf")])])
    bits = values.view(torch.int32).to(torch.int64) & lt.U32_MASK
    u32 = lt._u32_key(bits)
    assert (u32[: len(NAN_BITS)] == lt.U32_NAN_KEY).all() and lt.U32_EMPTY_KEY < lt.U32_NAN_KEY
    assert lt.U32_NAN_KEY < int(u32[len(NAN_BITS)]), "NaN below -inf in the kernels' key"
    host = lt.order_key(values)
    assert torch.equal(torch.sign(host[:, None] - host[None]), torch.sign(u32[:, None] - u32[None])), "key orders"


def test_stream_cores_cover_the_part(expect_error):
    for readers in (1, 3, 9):
        cores = lt.stream_cores(PART, readers=readers)
        assert cores[0][0] == 0 and cores[-1][1] == PART and len(cores) == 8 * readers
        assert all(a < b for a, b in cores) and all(cores[i][1] == cores[i + 1][0] for i in range(len(cores) - 1))
    with expect_error(AssertionError, "readers"):
        lt.stream_cores(PART, readers=2)


def _logits(seed):
    """[chips, users, part] fp32 with planted ties: user 0 an exact tie inside one core and across two cores of chip 1,
    user 1 the same maximum on chips 1 and 2 (and a lower id on chip 2's neighbour cell), user 2 a maximum of +0 on
    chip 3 and -0 on chip 0 (equal: the lower id wins), user 3 a k-th place tie across chips."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(CHIPS, USERS, PART, generator=g) * 4
    top = float(x.max()) + 1
    x[1, 0, 10] = x[1, 0, 20] = x[1, 0, 9000] = top  # inside core 0 (ids 0..7775) and core 1
    x[1, 1, 500] = x[2, 1, 7] = top
    x[:, 2] = -x[:, 2].abs() - 1
    x[3, 2, 5] = 0.0
    x[0, 2, 60000] = -0.0
    vals = torch.sort(x[:, 3].reshape(-1), descending=True).values
    kth = float(vals[MAX_CANDIDATE_TOP_K - 1])
    x[0, 3, 123] = x[2, 3, 456] = kth  # ties at the cut
    return x


@pytest.mark.parametrize("readers", [1, 3])
@pytest.mark.parametrize("seed", [0, 1])
def test_streamed_candidates_are_the_full_logits_choices(seed, readers):
    x = _logits(seed)
    out = lt.streamed_row(x, readers=readers)
    full = x.permute(1, 0, 2).reshape(USERS, -1)  # [users, vocab]: chip c's part at ids c * PART ..
    assert torch.equal(out["greedy"], torch.argmax(full, dim=-1)), "row greedy != torch.argmax"
    assert out["greedy"][2] == 60000, "-0 on chip 0 ties +0 on chip 3: the lower id"
    assert out["greedy"][1] == 500 + PART, "a tie across chips: the lower chip"
    for c in range(CHIPS):
        idx = torch.argmax(x[c], dim=-1)
        assert torch.equal(out["chip_greedy_idx"][c], idx), f"chip {c}: greedy index"
        want = x[c].gather(1, idx[:, None])[:, 0]
        assert torch.equal(out["chip_greedy_val"][c].view(torch.int32), want.view(torch.int32)), f"chip {c}: value"
    k = MAX_CANDIDATE_TOP_K
    flat_ids = out["cand_ids"].reshape(USERS, -1)
    assert torch.equal(out["cand_vals"].reshape(USERS, -1), full.gather(1, flat_ids)), "values are not the logits"
    for u in range(USERS):
        for c in range(CHIPS):
            top = torch.argsort(x[c, u], descending=True, stable=True)[:k] + c * PART
            assert torch.equal(out["cand_ids"][u, c], top), f"user {u} chip {c}: per-chip top-{k}"
        ids, _ = merge_candidates(flat_ids[u], out["cand_vals"][u].reshape(-1))
        assert torch.equal(ids[:k], torch.argsort(full[u], descending=True, stable=True)[:k]), f"user {u}: top-{k}"


# ------------------------------------------------------------------------------- 2A: the candidate program (emulated)
def test_tile_pages_match_ttnn_tilize():
    """tile_pages (the page layout the scan kernel reads) is ttnn's own fp32 tilize, padding zero."""
    import ttnn

    x = torch.randn(4, 100)
    t = ttnn.from_torch(x[None, None], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    raw = torch.from_dlpack(t.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0)).__array__()).clone().view(torch.int32)
    assert torch.equal(lt.tile_pages(x).reshape(-1), raw.to(torch.int64) & 0xFFFFFFFF)


def test_candidate_args_cover_every_tile_in_order():
    for width, cores in ((PART, 60), (3000, 7), (3000, 500), (40, 1)):
        a = lt.candidate_args(USERS, width, 64, cores)
        tiles = -(-width // 32)
        assert [r[0] for r in a.scan_rt] == [sum(r[1] for r in a.scan_rt[:i]) for i in range(len(a.scan_rt))]
        assert sum(r[1] for r in a.scan_rt) == tiles and all(r[1] > 0 for r in a.scan_rt)
        assert a.merge_ct[2] == len(a.scan_rt) == min(cores, tiles)


def _planted(width, seed):
    """[USERS, width] logits: user 0 more than K exact copies of its maximum (across scan cores), user 1 -0 / +0 maxima
    and -inf, user 2 ties at the K-th place, user 3 plain."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(USERS, width, generator=g)
    x[0, torch.randperm(width, generator=g)[:100]] = 5.0
    x[1] = -x[1].abs() - 1
    x[1, width - 1], x[1, width // 2] = 0.0, -0.0
    x[1, :7] = float("-inf")
    kth = float(torch.sort(x[2], descending=True).values[40])
    x[2, torch.randperm(width, generator=g)[:30]] = kth
    return x


@pytest.mark.parametrize("width, cores, k", [(3000, 7, 64), (3000, 1, 32), (PART, 60, 64)])
def test_candidate_program_is_torch_stable_topk(width, cores, k):
    """The scan + merge programs (emulated on their arguments) give each user the ids torch's stable top-k picks, the
    logits' own fp32 bits, and the greedy (index, value) of _greedy_device (torch.argmax)."""
    x = _planted(width, 3)
    a = lt.candidate_args(USERS, width, k, cores)
    idx, bits = lt.emulate_merge(a, lt.emulate_scan(a, lt.tile_pages(x)))
    want = torch.argsort(x, dim=1, descending=True, stable=True)[:, :k]
    assert torch.equal(idx, want), "candidate ids"
    assert torch.equal(lt.bits_to_f32(bits).view(torch.int32), x.gather(1, want).view(torch.int32)), "fp32 bits"
    assert torch.equal(idx[:, 0], torch.argmax(x, dim=1)), "greedy index"
    assert idx[1, 0] == width // 2, "-0 before +0 at a higher id: equal, the lower id first"


def test_candidate_program_rows_merge_to_the_full_topk():
    """Per chip outputs in _candidates_host's layout (global ids = part offset + index), merged over the row as the
    sampler does (merge_candidates): the full row's stable top-32 for every user."""
    width = 1000
    x = torch.randn(CHIPS, USERS, width, generator=torch.Generator().manual_seed(4))
    x[2, 0, 5] = x[1, 0, 900] = float(x.max()) + 1  # a cross-chip tie: the lower chip's id first
    a = lt.candidate_args(USERS, width, 64, 5)
    per_chip = [lt.emulate_merge(a, lt.emulate_scan(a, lt.tile_pages(x[c]))) for c in range(CHIPS)]
    ids = torch.stack([idx + c * width for c, (idx, _) in enumerate(per_chip)], dim=1)  # [users, chips, K]
    vals = torch.stack([lt.bits_to_f32(b) for _, b in per_chip], dim=1)
    full = x.permute(1, 0, 2).reshape(USERS, -1)
    for u in range(USERS):
        m_ids, _ = merge_candidates(ids[u].reshape(-1), vals[u].reshape(-1))
        k = MAX_CANDIDATE_TOP_K
        assert torch.equal(m_ids[:k], torch.argsort(full[u], descending=True, stable=True)[:k]), f"user {u}"
    assert ids[0, 1, 0] == 900 + width


# ------------------------------------------------------------------------------- NaN logits: one rule, ranked last
def nan_last_order(row):
    """Independent reference of the NaN rule: one user's logits [n] -> ids by (non-NaN first, value descending, id)."""
    vals = row.tolist()
    return torch.tensor(
        sorted(range(len(vals)), key=lambda i: (vals[i] != vals[i], -vals[i] if vals[i] == vals[i] else 0, i))
    )


# Planted NaN spacing (primes: they land at every offset of a tile, in every scan core's range) and the non-NaN
# logits of the mostly-NaN user (fewer than the K = 32 or 64 a list keeps).
POS_NAN_STRIDE, NEG_NAN_STRIDE, NEG_INF_OFFSET = 97, 89, 5
MOSTLY_NAN_VALID = 10


def with_nans(width, seed):
    """[USERS, width] logits with planted NaNs of both signs and several payloads: user 0 positive NaNs in every scan
    core's range (column 0 too, where a NaN ranked first would show), user 1 negative NaNs next to -inf, user 2 mostly
    NaN (fewer non-NaN logits than K, so NaNs fill the end of its list), user 3 only NaN."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(USERS, width, generator=g)
    nans = f32_from_bits(NAN_BITS)
    pick = torch.randint(0, len(NAN_BITS), (USERS, width), generator=g)
    x[0, ::POS_NAN_STRIDE] = f32_from_bits([POS_NAN_BITS])
    x[0, 0] = f32_from_bits([0x7FFFFFFF])  # the largest positive payload
    x[1, ::NEG_NAN_STRIDE] = f32_from_bits([NEG_NAN_BITS])
    x[1, NEG_INF_OFFSET::NEG_NAN_STRIDE] = float("-inf")
    keep = torch.randperm(width, generator=g)[:MOSTLY_NAN_VALID]
    row2 = nans[pick[2]]
    row2[keep] = x[2, keep]
    x[2] = row2
    x[3] = nans[pick[3]]
    return x


def _same_bits(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.parametrize("width, cores, k", [(3000, 7, 64), (3000, 1, 32), (PART, 60, 64)])
def test_candidate_program_ranks_nan_last(width, cores, k):
    """NaN logits through the scan + merge programs (emulated, the kernels' 32-bit key): every user's ids are the
    independent NaN-last order's, the values the logits' own bits (NaN payloads kept), for NaNs inside one core and
    across cores, a mostly-NaN user and an all-NaN one."""
    x = with_nans(width, 5)
    a = lt.candidate_args(USERS, width, k, cores)
    idx, bits = lt.emulate_merge(a, lt.emulate_scan(a, lt.tile_pages(x)))
    for u in range(USERS):
        want = nan_last_order(x[u])[:k]
        assert torch.equal(idx[u], want), f"user {u}: candidate ids"
        assert _same_bits(lt.bits_to_f32(bits[u]), x[u, want]), f"user {u}: fp32 bits"
    assert not torch.isnan(lt.bits_to_f32(bits[0])).any(), "user 0 has more than K non-NaN logits"
    valid = MOSTLY_NAN_VALID
    assert torch.isnan(lt.bits_to_f32(bits[2, valid:])).all() and not torch.isnan(lt.bits_to_f32(bits[2, :valid])).any()
    assert torch.equal(idx[3], torch.arange(k)), "all NaN: the lowest ids"


def test_nan_candidates_merge_over_the_row_as_the_reference():
    """NaNs on several chips of a row: each chip's program output (emulated) and the host model of the streamed head
    (streamed_row, the int64 key) agree, and the sampler's row merge (merge_candidates) gives the NaN-last order of the
    whole row: no NaN ahead of a valid logit on another chip."""
    width = 1000
    x = torch.stack([with_nans(width, 6 + c) for c in range(CHIPS)])  # [chips, users, width]
    x[1, 0, :] = f32_from_bits([POS_NAN_BITS])  # user 0: chip 1 all NaN, the others valid but for scattered NaNs
    a = lt.candidate_args(USERS, width, 64, 5)
    per_chip = [lt.emulate_merge(a, lt.emulate_scan(a, lt.tile_pages(x[c]))) for c in range(CHIPS)]
    ids = torch.stack([idx + c * width for c, (idx, _) in enumerate(per_chip)], dim=1)  # [users, chips, K]
    vals = torch.stack([lt.bits_to_f32(b) for _, b in per_chip], dim=1)
    host = lt.streamed_row(x, k=64, banks=4)
    assert torch.equal(host["cand_ids"], ids), "host key vs kernels' key"
    assert _same_bits(host["cand_vals"], vals)
    full = x.permute(1, 0, 2).reshape(USERS, -1)
    k = MAX_CANDIDATE_TOP_K
    for u in range(USERS):
        m_ids, m_vals = merge_candidates(ids[u].reshape(-1), vals[u].reshape(-1))
        assert torch.equal(m_ids[:k], nan_last_order(full[u])[:k]), f"user {u}: merged top-{k}"
        assert _same_bits(m_vals[:k], full[u, m_ids[:k]])
    assert host["greedy"][3] == 0, "an all-NaN row: the lowest id"
    assert not torch.isnan(full[0, host["greedy"][0]]), "a NaN chip does not win the row's greedy"
