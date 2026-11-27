# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of tests/mtp_reference.py (the CPU MTP head) and perf/mtp_acceptance.py's scoring. No device.

- every one of the checkpoint's mtp.* tensors maps to a parameter of the full-size head with the same shape (meta
  device: no memory), and no parameter is left without one;
- each variant's fusion of the hidden residual and the next embedding is what its docstring says;
- the head is causal over the sequence (a position's output does not change when later positions do);
- the head with a KV cache (run, crop_cache) equals one pass, and the chained drafts (chained_draft_logits) equal the
  chain recomputed without a cache;
- perf/mtp_acceptance.py's greedy pass simulation and rejection-sampling acceptance on hand-made cases.
"""

import json
import os
from pathlib import Path

import pytest
import torch

from models.demos.qwen38_flash_next.perf import mtp_acceptance as acc
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.mtp_reference import (
    MTP_PREFIX,
    VARIANTS,
    MtpHead,
    chained_draft_logits,
    crop_cache,
)

TINY = dict(
    hidden_size=64,
    hc_lowrank=16,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    num_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    indexer_n_heads=2,
    indexer_head_dim=32,
)


def _tiny(variant="per_stream", seed=0):
    torch.manual_seed(seed)
    head = MtpHead(ref.text_config(**TINY), variant)
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0, 0.05)
    return head.eval()


def _checkpoint_shapes():
    """{mtp.* key: shape} from the checkpoint's safetensors headers, or None without the checkpoint."""
    ckpt = Path(os.environ.get("HF_MODEL", ""))
    index = ckpt / "model.safetensors.index.json"
    if not index.is_file():
        return None
    weight_map = json.loads(index.read_text())["weight_map"]
    shapes = {}
    for name in {f for k, f in weight_map.items() if k.startswith(MTP_PREFIX)}:
        with open(ckpt / name, "rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            header = json.loads(fh.read(n))
        shapes.update({k: tuple(v["shape"]) for k, v in header.items() if k.startswith(MTP_PREFIX)})
    return shapes


def test_checkpoint_tensors_map_to_the_head():
    shapes = _checkpoint_shapes()
    if shapes is None:
        pytest.skip("needs HF_MODEL = the checkpoint directory")
    assert len(shapes) == 31
    with torch.device("meta"):
        head = MtpHead(ref.text_config())
    params = {n: tuple(p.shape) for n, p in head.named_parameters()}
    mapped = {MtpHead.module_name(k): s for k, s in shapes.items()}
    assert mapped.keys() == params.keys(), f"unmapped: {sorted(mapped.keys() ^ params.keys())}"
    differ = {n: (mapped[n], params[n]) for n in params if mapped[n] != params[n]}
    assert not differ, f"shape mismatches: {differ}"


def test_load_round_trip():
    head = _tiny()
    state = {
        MTP_PREFIX + (n[len("layer.") :] and "layers.0." + n[len("layer.") :] if n.startswith("layer.") else n): p
        for n, p in head.state_dict().items()
        if not n.startswith("rotary_emb.")
    }
    other = _tiny(seed=1).load(state)
    for n, p in head.state_dict().items():
        assert torch.equal(p, other.state_dict()[n]), n


@pytest.mark.parametrize("variant", VARIANTS)
def test_fusion(variant):
    head = _tiny(variant)
    H = head.config.hidden_size
    hidden4, e = torch.randn(1, 5, 4 * H), torch.randn(1, 5, H)
    x = head.fuse(hidden4, e)
    assert x.shape == (1, 5, 4 * H)
    emb = head.fc_embedding(head.pre_fc_norm_embedding(e))
    hs = head.pre_fc_norm_hidden(hidden4).unflatten(-1, (4, H))
    streams = x.unflatten(-1, (4, H))
    if variant == "stream_mean":
        want = head.fc_hidden(hs.mean(dim=-2)) + emb
        for s in range(4):
            torch.testing.assert_close(streams[..., s, :], want)
    else:
        for s in range(4):
            torch.testing.assert_close(streams[..., s, :], head.fc_hidden(hs[..., s, :]) + emb)
    if variant == "per_stream":  # grouped norm: each stream normalised on its own
        one = hidden4.clone()
        one[..., H:] *= 10.0  # scaling the other streams leaves stream 0's norm unchanged
        torch.testing.assert_close(head.pre_fc_norm_hidden(one)[..., :H], head.pre_fc_norm_hidden(hidden4)[..., :H])


def test_head_is_causal():
    head = _tiny()
    H = head.config.hidden_size
    hidden4, e = torch.randn(1, 8, 4 * H), torch.randn(1, 8, H)
    with torch.no_grad():
        out = head(hidden4, e)
        later = hidden4.clone()
        later[:, 5:] = torch.randn(1, 3, 4 * H)
        out2 = head(later, e)
    assert out.shape == (1, 8, H)
    torch.testing.assert_close(out[:, :5], out2[:, :5])
    assert not torch.allclose(out[:, 5:], out2[:, 5:])


def test_run_with_a_cache_equals_one_pass():
    head = _tiny()
    H = head.config.hidden_size
    hidden4, e = torch.randn(1, 10, 4 * H), torch.randn(1, 10, H)
    with torch.no_grad():
        res, out = head.run(hidden4, e)
        cache = head.new_cache()
        res_a, out_a = head.run(hidden4[:, :6], e[:, :6], cache)
        res_b, out_b = head.run(hidden4[:, 6:], e[:, 6:], cache)
        # A cropped copy continues as the cache of its length did; the original is left as it was.
        branch = crop_cache(cache, 4)
        res_c, out_c = head.run(hidden4[:, 4:], e[:, 4:], branch)
    assert cache.get_seq_length() == 10 and branch.get_seq_length() == 10
    torch.testing.assert_close(torch.cat([out_a, out_b], dim=1), out)
    torch.testing.assert_close(torch.cat([res_a, res_b], dim=1), res)
    torch.testing.assert_close(out_c, out[:, 4:])
    torch.testing.assert_close(res_c, res[:, 4:])


def test_chained_drafts_equal_the_chain_without_a_cache():
    head = _tiny()
    H, vocab, T, k = head.config.hidden_size, 50, 12, 3
    g = torch.Generator().manual_seed(1)
    hidden4 = torch.randn(T - 1, 4 * H, generator=g)
    tokens = torch.randint(0, vocab, (T,), generator=g)
    embed, lm_head = torch.randn(vocab, H, generator=g), torch.randn(vocab, H, generator=g)
    starts = [2, 5, T - 1 - k]
    got = chained_draft_logits(head, hidden4, tokens, embed, lm_head, starts, k)
    assert got.shape == (len(starts), k, vocab)
    with torch.no_grad():
        for i, s in enumerate(starts):
            # One full pass per depth over the real pairs 0..s, then the chained pairs so far.
            h, e = hidden4[: s + 1], embed[tokens[1 : s + 2]]
            for j in range(k):
                res, out = head.run(h[None], e[None])
                torch.testing.assert_close(got[i, j], out[0, -1] @ lm_head.T, rtol=1e-4, atol=1e-4)
                h, e = torch.cat([h, res[0, -1:]]), torch.cat([e, embed[tokens[s + 2 + j : s + 3 + j]]])


def test_leading_accepts():
    drafts = torch.tensor([[1, 2, 3], [1, 9, 3], [9, 2, 3], [1, 2, 3]])
    targets = torch.tensor([[1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 4]])
    assert acc.leading_accepts(drafts, targets).tolist() == [3, 1, 0, 2]


@pytest.mark.parametrize("accept, want", [(0, 1.0), (1, 2.0), (3, 4.0)])
def test_simulated_passes_yield_accepts_plus_one_tokens(accept, want):
    first, end = 9, 9 + 2 + 4 * 12  # end - 2 - first = 48 tokens after the prefill's: a multiple of 1, 2 and 4
    passes, produced = acc.simulate_passes(torch.full((end,), accept), first, end)
    assert produced == end - 2 - first
    assert produced / passes == want


def test_simulated_passes_follow_the_starts():
    # From start 0: 2 accepted -> 3 tokens, next start 3: 0 accepted -> 1 token, start 4: 1 accepted -> 2 tokens ...
    accepts = torch.tensor([2, 5, 5, 0, 1, 5, 0, 0, 0, 0])
    assert acc.simulate_passes(accepts, 0, 8) == (3, 6)  # 3 + 1 + 2 tokens; the third pass ends the transcript


def test_rejection_acceptance_and_expected_tokens():
    p = torch.tensor([0.5, 0.3, 0.2, 0.0])
    torch.testing.assert_close(acc.rejection_acceptance(p, p), torch.tensor(1.0))
    torch.testing.assert_close(acc.rejection_acceptance(p, torch.tensor([0.0, 0.0, 0.0, 1.0])), torch.tensor(0.0))
    torch.testing.assert_close(acc.rejection_acceptance(p, torch.tensor([0.2, 0.3, 0.5, 0.0])), torch.tensor(0.7))
    alpha = torch.tensor([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.5, 0.5, 0.0]])
    torch.testing.assert_close(acc.expected_tokens_per_pass(alpha), torch.tensor([4.0, 1.0, 1.75]))


def test_sampling_probs():
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0])
    torch.testing.assert_close(acc.sampling_probs(logits, 1.0), logits.softmax(-1))
    torch.testing.assert_close(acc.sampling_probs(logits, 0.5), (logits / 0.5).softmax(-1))
    torch.testing.assert_close(acc.sampling_probs(logits, 1.0, top_k=1), torch.tensor([1.0, 0.0, 0.0, 0.0]))
    # top_p keeps the smallest prefix whose mass reaches it: here the first two tokens (0.665 + 0.245 >= 0.8).
    want = logits[:2].softmax(-1)
    torch.testing.assert_close(acc.sampling_probs(logits, 1.0, top_p=0.8), torch.cat([want, torch.zeros(2)]))
