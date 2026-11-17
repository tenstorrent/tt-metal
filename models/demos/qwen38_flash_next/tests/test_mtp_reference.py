# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of tests/mtp_reference.py (the CPU MTP head) and perf/mtp_acceptance.py's scoring. No device.

- every one of the checkpoint's mtp.* tensors maps to a parameter of the full-size head with the same shape (meta
  device: no memory), and no parameter is left without one;
- each variant's fusion of the hidden residual and the next embedding is what its docstring says;
- the head is causal over the sequence (a position's output does not change when later positions do).
"""

import json
import os
from pathlib import Path

import pytest
import torch

from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.mtp_reference import MTP_PREFIX, VARIANTS, MtpHead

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
