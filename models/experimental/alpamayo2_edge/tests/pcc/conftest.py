# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Fixtures of the block PCC tests: the weights they run, and the TT cache over the official prefix."""

import pytest
import torch

import ttnn
from models.experimental.alpamayo2_edge.common.config import load_config, resolve_model_dir
from models.experimental.alpamayo2_edge.common.sampling import MAX_NEW_TOKENS
from models.experimental.alpamayo2_edge.common.weights import load_weights, make_random_checkpoint
from models.experimental.alpamayo2_edge.tt.utils import round_up
from models.experimental.alpamayo2_edge.tt.action import TtActionPath
from models.experimental.alpamayo2_edge.tt.expert import MASKED, ExpertFrame, make_expert_frame
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.validation import cases
from models.experimental.alpamayo2_edge.tt.text import AlpamayoCache
from models.tt_dit.utils import tensor

# Fills the cache rows between the prefix and p_pad: any attention weight that leaks onto them breaks the PCC.
POISON = 1000.0


def pytest_configure(config):
    config.addinivalue_line("markers", "weights_agnostic: runs on the checkpoint only (tests/_util.py)")


def pytest_collection_modifyitems(config, items):
    keep, drop = [], []
    for item in items:
        callspec = getattr(item, "callspec", None)
        random_run = callspec is not None and callspec.params.get("weights") == "random"
        (drop if random_run and item.get_closest_marker("weights_agnostic") else keep).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


@pytest.fixture(scope="session", params=["checkpoint", "random"])
def weights(request) -> str:
    """Every weight-dependent block test runs on the checkpoint and on seeded random weights of its shapes, each
    against its own official capture.

    Random weights move the activations away from the trained distribution, so a numerics bug that the trained
    weights happen to hide shows up in one of the two; `-k checkpoint` or `-k random` selects one.
    """
    return request.param


# `model_dir` and `cfg` override tests/conftest.py's. Both are redefined so that each is cached per `weights` value: a
# parent session fixture depending on an overridden one would keep its first value.
@pytest.fixture(scope="session")
def model_dir(weights, tmp_path_factory):
    checkpoint = resolve_model_dir()
    if weights == "checkpoint":
        return checkpoint
    return make_random_checkpoint(checkpoint, tmp_path_factory.mktemp("random_checkpoint"), seed=cases.RANDOM_SEED)


@pytest.fixture(scope="session")
def cfg(model_dir):
    return load_config(model_dir)


@pytest.fixture(scope="module")
def expert_weights(model_dir, cfg):
    return load_weights(model_dir, "expert.expert.", num_layers=cfg.expert.layers)


@pytest.fixture(scope="module")
def blocks(weights) -> dict:
    """The official single-block goldens of `weights`, with their inputs."""
    return load(cases.BLOCKS, weights)


@pytest.fixture
def action_path(device, cfg) -> TtActionPath:
    return TtActionPath.from_checkpoint(cfg, device=device)


@pytest.fixture
def expert_setup(device, cfg, sample_inputs, official) -> tuple[AlpamayoCache, ExpertFrame, int]:
    """The official prefix of sample 0 in a TT cache with rows [prefix_len, p_pad) poisoned, the frame built over it,
    and prefix_len."""
    inputs = sample_inputs
    n = cfg.action.n_waypoints
    offsets = official["offsets"][:1]
    prefix_len = int(offsets.max())
    p_pad = round_up(prefix_len, ttnn.TILE_SIZE)
    assert p_pad > prefix_len, "the sample must leave rows between the prefix and p_pad to poison"
    size = AlpamayoCache.size_for(inputs.input_ids.shape[1], max_new_tokens=MAX_NEW_TOKENS, action_rows=n)
    assert size >= p_pad + n

    pad = (0, 0, 0, p_pad - prefix_len)
    k = [torch.nn.functional.pad(k.float(), pad, value=POISON) for k in official["k"]]
    v = [torch.nn.functional.pad(v.float(), pad, value=POISON) for v in official["v"]]
    cache = AlpamayoCache.from_kv(k, v, size=size, device=device)
    frame = make_expert_frame(offsets, inputs.rope_deltas, ecfg=cfg.expert, n_waypoints=n, device=device)

    assert frame.p_pad == p_pad
    mask = tensor.to_torch(frame.mask).bfloat16()
    expected = official["expert_attention_mask"][:1].clamp(min=MASKED).bfloat16()
    assert mask.shape == (1, 1, n, p_pad + n)
    # The official model's mask covers the prefix and the action rows; the TT one also masks the rows up to p_pad.
    assert torch.equal(mask[..., :prefix_len], expected[..., :prefix_len])
    assert torch.equal(mask[..., p_pad:], expected[..., prefix_len:])
    assert bool((mask[..., prefix_len:p_pad] < -1e8).all())
    return cache, frame, prefix_len
