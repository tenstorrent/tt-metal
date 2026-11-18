from types import SimpleNamespace

import pytest

from models.demos.qwen38_flash_next.tt.moe import MoEConfig


def make_args():
    return SimpleNamespace(
        dim=2560,
        moe_num_experts=512,
        moe_top_k=10,
        moe_intermediate_size=640,
        moe_shared_intermediate_size=2560,
        moe_norm_topk_prob=True,
    )


def test_fused_routed_swiglu_disabled_by_default(monkeypatch):
    monkeypatch.delenv("TT_QWEN38_FUSED_ROUTED_SWIGLU", raising=False)
    monkeypatch.delenv("TT_QWEN38_FUSED_ROUTED_SWIGLU_MIN_M", raising=False)

    cfg = MoEConfig.from_args(make_args())

    assert cfg.fused_routed_swiglu is False
    assert cfg.fused_routed_swiglu_min_m == 256


def test_fused_routed_swiglu_enabled_by_environment(monkeypatch):
    monkeypatch.setenv("TT_QWEN38_FUSED_ROUTED_SWIGLU", "1")
    monkeypatch.setenv("TT_QWEN38_FUSED_ROUTED_SWIGLU_MIN_M", "512")

    cfg = MoEConfig.from_args(make_args())

    assert cfg.fused_routed_swiglu is True
    assert cfg.fused_routed_swiglu_min_m == 512


@pytest.mark.parametrize(
    "m, expected",
    [
        (8, False),
        (128, False),
        (255, False),
        (256, True),
        (512, True),
        (1024, True),
    ],
)
def test_fused_routed_swiglu_threshold(m, expected):
    cfg = MoEConfig(
        hidden=2560,
        n_experts=512,
        top_k=10,
        inter=640,
        shared_inter=2560,
        fused_routed_swiglu=True,
        fused_routed_swiglu_min_m=256,
    )

    use_fused = cfg.fused_routed_swiglu and m >= cfg.fused_routed_swiglu_min_m

    assert use_fused == expected
