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


def test_order_key_refuses_nan(expect_error):
    with expect_error(AssertionError, "NaN"):
        lt.order_key(torch.tensor([0.0, float("nan")]))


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
