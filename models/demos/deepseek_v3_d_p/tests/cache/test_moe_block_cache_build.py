# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""TtPrefillBlock.build_ttnn_cache writes the cache of the MoE it is asked for: the MoE block's routed experts
(TtMoEBlockFfn.build_ttnn_cache), or TtMoe's full set.

The file tests convert small random experts on a mock Galaxy (host only):
    TT_METAL_MOCK_CLUSTER_DESC_PATH=$TT_METAL_HOME/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/\
blackhole_galaxy.yaml pytest models/demos/deepseek_v3_d_p/tests/cache/test_moe_block_cache_build.py"""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tt import tt_prefill_block
from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, report_and_clear

MOCK = "blackhole_galaxy" in os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH", "")
needs_mock = pytest.mark.skipif(not MOCK, reason="needs the mock Galaxy (TT_METAL_MOCK_CLUSTER_DESC_PATH)")

LAYER, EMB, HIDDEN, ROWS, COLS, EXPERTS_PER_CHIP = 3, 64, 32, 8, 4, 2
EXPERTS = ROWS * COLS * EXPERTS_PER_CHIP
FILES = EXPERTS_PER_CHIP * 3


class _Config:
    """A model no adapter names: its default is TtMoe."""

    NUM_DENSE_LAYERS = 0
    NUM_ROUTED_EXPERTS = EXPERTS
    NUM_EXPERTS_PER_TOKEN = 8
    EMB_SIZE = EMB
    MOE_INTERMEDIATE_SIZE = HIDDEN


@pytest.fixture(autouse=True)
def _moe_only(monkeypatch):
    """The norms and MLA write nothing and count as cached."""
    monkeypatch.delenv("MOE_IMPL", raising=False)
    for component in (TtDistributedRmsNorm, ttMLA):
        monkeypatch.setattr(component, "build_ttnn_cache", staticmethod(lambda *a, **k: None))
        monkeypatch.setattr(component, "check_cache_complete", staticmethod(lambda *a, **k: True))


@pytest.fixture(scope="module")
def mesh():
    device = ttnn.open_mesh_device(ttnn.MeshShape(ROWS, COLS))
    yield device
    ttnn.close_mesh_device(device)


def _experts(seed=0):
    g = torch.Generator().manual_seed(seed)
    shapes = {"gate_proj": (HIDDEN, EMB), "up_proj": (HIDDEN, EMB), "down_proj": (EMB, HIDDEN)}
    return [{k: torch.randn(*s, generator=g) for k, s in shapes.items()} for _ in range(EXPERTS)]


def _build(mesh, root, model_cfg=_Config, **kwargs):
    state = {
        "attn_norm_weight": None,
        "ffn_norm_weight": None,
        "gate_weights": "gate",
        "shared_expert_weights": "shared",
    }
    state.update(kwargs.pop("state", {}))
    TtPrefillBlock.build_ttnn_cache(state, LAYER, root, mesh, SimpleNamespace(hidden_size=EMB), model_cfg, **kwargs)


def _contents(root):
    return {p.name: p.read_bytes() for p in root.glob("*.tensorbin")}


@pytest.mark.parametrize(
    "model_cfg, moe_impl, block",
    [(GLM53Config, None, True), (GLM53Config, "ttmoe", False), (_Config, None, False), (_Config, "block", True)],
    ids=["glm-default", "glm-ttmoe", "ttmoe-default", "ttmoe-model-block"],
)
def test_builds_the_cache_of_the_chosen_moe(monkeypatch, tmp_path, model_cfg, moe_impl, block):
    monkeypatch.setattr(tt_prefill_block, "extract_mesh_config", lambda *a: SimpleNamespace(dispatch_group_size=8))
    monkeypatch.setattr(tt_prefill_block, "compute_constants", lambda *a: (EXPERTS_PER_CHIP, None, None, None))
    of_block, of_ttmoe = Mock(), Mock()
    monkeypatch.setattr(TtMoEBlockFfn, "build_ttnn_cache", of_block)
    monkeypatch.setattr(tt_prefill_block.TtMoe, "build_ttnn_cache", of_ttmoe)
    mesh = SimpleNamespace(shape=(ROWS, COLS), get_num_devices=lambda: ROWS * COLS)

    _build(mesh, tmp_path, model_cfg, moe_impl=moe_impl, state={"routed_expert_weights": "experts"})

    assert (of_block.call_count, of_ttmoe.call_count) == ((1, 0) if block else (0, 1))
    if not block:
        kwargs = of_ttmoe.call_args.kwargs
        assert (kwargs["gate_weights"], kwargs["shared_expert_weights"]) == ("gate", "shared")


def test_refuses_what_it_cannot_write(tmp_path):
    mesh = SimpleNamespace(shape=(ROWS, COLS))
    with pytest.raises(AssertionError, match="no routed experts"):
        TtMoEBlockFfn.build_ttnn_cache(None, mesh, _Config, LAYER, tmp_path)
    with pytest.raises(AssertionError, match="bfp4 or bfp8"):
        TtMoEBlockFfn.build_ttnn_cache([{}], mesh, _Config, LAYER, tmp_path, routed_expert_weights_dtype=ttnn.bfloat16)
    assert not list(tmp_path.iterdir())


@needs_mock
@pytest.mark.parametrize("dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b], ids=["bf4", "bf8"])
def test_files_are_ttmoes(mesh, tmp_path, dtype):
    experts, roots = _experts(), {}
    for impl in ("block", "ttmoe"):
        roots[impl] = tmp_path / impl
        roots[impl].mkdir()
        state = {"routed_expert_weights": experts, "gate_weights": None, "shared_expert_weights": None}
        _build(mesh, roots[impl], moe_impl=impl, state=state, routed_expert_weights_dtype=dtype)
    block, ttmoe = _contents(roots["block"]), _contents(roots["ttmoe"])
    assert len(block) == FILES and block.keys() == ttmoe.keys()
    assert not [name for name in block if block[name] != ttmoe[name]]

    init_checker(roots["block"])
    complete = lambda impl: TtPrefillBlock.check_cache_complete(  # noqa: E731
        roots["block"],
        LAYER,
        is_dense=False,
        experts_per_chip=EXPERTS_PER_CHIP,
        model_cfg=_Config,
        moe_impl=impl,
        routed_expert_weights_dtype=dtype,
    )
    try:
        assert complete("block") and not complete("ttmoe"), "no router or shared expert: not a cache for TtMoe"
    finally:
        report_and_clear()


@needs_mock
def test_resumes_and_names_by_the_override(mesh, tmp_path):
    build = lambda seed: TtMoEBlockFfn.build_ttnn_cache(  # noqa: E731
        _experts(seed), mesh, _Config, LAYER, tmp_path, cache_layer_idx_override=0
    )
    assert build(0) == FILES
    first = _contents(tmp_path)
    assert all(name.startswith("layer_0.routed_expert.") for name in first)
    next(tmp_path.glob("*local_1_down*")).unlink()
    assert build(0) == 1 and _contents(tmp_path) == first
    assert build(1) == 0 and _contents(tmp_path) == first, "existing files are kept"
