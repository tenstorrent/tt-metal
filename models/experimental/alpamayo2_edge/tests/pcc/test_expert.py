# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TT action expert against the official model's capture on one Blackhole P100.

The expert attends over the official model's teacher-forced prefix cache, loaded into the TT cache as is, so the TT LM
plays no part and both sides see the same prefix rows.
"""


import pytest
import torch
from loguru import logger

from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tests._util import checkpoint_only, pcc
from models.experimental.alpamayo2_edge.validation.cases import PCC
from models.experimental.alpamayo2_edge.tt.expert import MASKED, TtExpert, TtExpertLayer, make_expert_frame
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality
from models.tt_dit.utils.substate import substate


def _prefix_rows(cache, rows: int, layers: int) -> list[torch.Tensor]:
    """K and V rows [0, rows) of the first `layers` layers, on the host."""
    return [tensor.to_torch(t)[:, :, :rows] for layer in range(layers) for t in cache.layer_kv(layer)]


# The mask depends on the CoT offsets only.
@checkpoint_only
def test_expert_frame_mask(device, cfg, sample_inputs, official):
    """The TT mask equals the official one over the prefix and the action rows, and also masks the rows from the
    prefix to the tile-aligned action rows."""
    n = cfg.action.n_waypoints
    offsets = official["offsets"][:1]
    prefix_len = int(offsets.max())
    frame = make_expert_frame(offsets, sample_inputs.rope_deltas, ecfg=cfg.expert, n_waypoints=n, device=device)
    mask = tensor.to_torch(frame.mask).bfloat16()
    expected = official["expert_attention_mask"][:1].clamp(min=MASKED).bfloat16()
    p_pad = frame.p_pad
    assert mask.shape == (1, 1, n, p_pad + n)
    assert torch.equal(mask[..., :prefix_len], expected[..., :prefix_len])
    assert torch.equal(mask[..., p_pad:], expected[..., prefix_len:])
    assert bool((mask[..., prefix_len:p_pad] < -1e8).all())


@pytest.mark.timeout(1500)
def test_expert_layer(device, cfg, model_dir, official, expert_setup):
    ecfg = cfg.expert
    n = cfg.action.n_waypoints
    cache, frame, prefix_len = expert_setup
    logger.info(f"prefix {prefix_len} rows, p_pad {frame.p_pad}, cache {cache.size} rows")

    # The official layer 0 on a bf16-exact input, so both sides start from the same input and `out - x` is the
    # layer's update alone, over sample 0's prefix as the official flow's `step_fn` calls it.
    captured = official["expert"]
    x, golden = captured["x"], captured["layer0"]
    golden_own_k, golden_own_v = captured["layer0_own_k"], captured["layer0_own_v"]

    layer = TtExpertLayer(ecfg, device=device)
    state = TtExpert.convert_state(load_weights(model_dir, "expert.expert.", num_layers=1))
    layer.load_torch_state_dict(substate(state, "layers.0"))

    k_before, v_before = _prefix_rows(cache, frame.p_pad, layers=1)
    tt_x = tensor.from_torch(x, device=device)
    first = tensor.to_torch(layer.forward(tt_x, layer_kv=cache.layer_kv(0), frame=frame))
    second = tensor.to_torch(layer.forward(tt_x, layer_kv=cache.layer_kv(0), frame=frame))
    k_after, v_after = (tensor.to_torch(t) for t in cache.layer_kv(0))

    rows = slice(frame.p_pad, frame.p_pad + n)
    own_k, own_v = k_after[:, :, rows], v_after[:, :, rows]
    logger.info(
        f"layer 0 PCC {pcc(golden, first) * 100:.4f} %, update PCC {pcc(golden - x, first - x) * 100:.4f} %, "
        f"own K PCC {pcc(golden_own_k, own_k) * 100:.4f} %, own V PCC {pcc(golden_own_v, own_v) * 100:.4f} %"
    )
    assert first.shape == golden.shape
    # The second call overwrites the rows the first one appended, so it sees the same keys.
    assert torch.equal(first, second)
    # The prefix and the poisoned rows after it are left as they were.
    assert torch.equal(k_after[:, :, : frame.p_pad], k_before)
    assert torch.equal(v_after[:, :, : frame.p_pad], v_before)
    assert_quality(golden, first, pcc=PCC)
    # The residual dominates the output; the layer's own update must match too.
    assert_quality(golden - x, first - x, pcc=PCC)
    assert_quality(golden_own_k, own_k, pcc=PCC)
    assert_quality(golden_own_v, own_v, pcc=PCC)


@pytest.mark.timeout(1500)
def test_expert_stack(device, cfg, model_dir, official, expert_setup):
    ecfg = cfg.expert
    cache, frame, prefix_len = expert_setup
    logger.info(f"prefix {prefix_len} rows, p_pad {frame.p_pad}, {ecfg.layers} expert layers")

    x, golden = official["expert"]["x"], official["expert"]["stack"]

    expert = TtExpert(ecfg, device=device)
    expert.load_torch_state_dict(
        TtExpert.convert_state(load_weights(model_dir, "expert.expert.", num_layers=ecfg.layers))
    )
    before = _prefix_rows(cache, frame.p_pad, layers=ecfg.layers)
    tt_x = tensor.from_torch(x, device=device)
    first = tensor.to_torch(expert.forward(tt_x, cache=cache, frame=frame))
    second = tensor.to_torch(expert.forward(tt_x, cache=cache, frame=frame))
    after = _prefix_rows(cache, frame.p_pad, layers=ecfg.layers)

    logger.info(f"expert stack PCC {pcc(golden, first) * 100:.4f} %")
    assert first.shape == golden.shape
    assert torch.equal(first, second)
    # Every layer leaves the prefix and the poisoned rows after it as they were.
    assert all(torch.equal(a, b) for a, b in zip(after, before))
    assert_quality(golden, first, pcc=PCC, ccc=PCC)
