# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The cache completeness checks resolve `moe_impl` as the build does. Host only, file names alone.

None is the model's default MoE - the MoE block for GLM-5.3, which writes only its routed experts. A check that asks for
TtMoe's router and shared expert files then never finds a block-built cache complete: the MTP layer's 256 experts are
read from the checkpoint at every start, and a cache without a checkpoint is refused."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tt import tt_prefill_runtime
from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import gate_bias_cache_name, gate_bias_centered
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.tt_mtp import TtFusedMTP, TtMTPPredictor
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.utils import MTP_CACHE_ENV
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, report_and_clear

LAYER, EXPERTS_PER_CHIP = 78, 2


@pytest.fixture
def cache(monkeypatch, tmp_path):
    """A folder with the layer's routed experts; everything outside the MoE counts as cached."""
    monkeypatch.delenv("MOE_IMPL", raising=False)
    for component in (TtDistributedRmsNorm, ttMLA, TtFusedMTP):
        monkeypatch.setattr(component, "check_cache_complete", staticmethod(lambda *a, **k: True))
    _touch(
        tmp_path, [f"routed_expert.local_{le}_{p}" for le in range(EXPERTS_PER_CHIP) for p in ("gate", "up", "down")]
    )
    init_checker(tmp_path)
    yield tmp_path
    report_and_clear()


def _touch(root, stems):
    for stem in stems:
        (root / f"layer_{LAYER}.{stem}_dtype_BFLOAT4_B_layout_TILE.tensorbin").touch()


def _block_check(root, **kwargs):
    return TtPrefillBlock.check_cache_complete(
        root, LAYER, is_dense=False, experts_per_chip=EXPERTS_PER_CHIP, model_cfg=GLM53Config, **kwargs
    )


def _mtp_check(root, **kwargs):
    return TtMTPPredictor.check_cache_complete(
        root, LAYER, experts_per_chip=EXPERTS_PER_CHIP, model_cfg=GLM53Config, owns_indexer=False, **kwargs
    )


@pytest.mark.parametrize("check", [_block_check, _mtp_check], ids=["block", "mtp"])
def test_checks_resolve_the_default_moe(cache, check):
    assert check(cache) and check(cache, moe_impl="block"), "a block-built layer is complete for GLM-5.3's default MoE"
    assert not check(cache, moe_impl="ttmoe"), "TtMoe's router and shared expert are missing"

    stems = ["gate.weight", f"gate.{gate_bias_cache_name(gate_bias_centered(GLM53Config))}"]
    _touch(cache, stems + [f"shared_expert.{p}" for p in ("gate_proj", "up_proj", "down_proj")])
    init_checker(cache)
    assert check(cache, moe_impl="ttmoe")

    assert not check(cache, routed_expert_weights_dtype=ttnn.bfloat8_b), "bfp4 files are not a bfp8 cache"

    next(cache.glob("*local_1_down*")).unlink()
    init_checker(cache)
    assert not check(cache) and not check(cache, moe_impl="ttmoe"), "a missing expert file is missing for either"


@pytest.mark.parametrize("moe_impl", ["block", "ttmoe", None])
def test_runtime_checks_the_mtp_cache_for_the_moe_it_builds(monkeypatch, tmp_path, moe_impl):
    seen = {}

    class _Predictor:
        def __init__(self, *args, **kwargs):
            seen["built"] = kwargs["moe_impl"]

        @staticmethod
        def check_cache_complete(*args, **kwargs):
            seen["checked"], seen["dtype"] = kwargs["moe_impl"], kwargs["routed_expert_weights_dtype"]
            return True

    monkeypatch.setattr(tt_prefill_runtime, "TtMTPPredictor", _Predictor)
    monkeypatch.setattr(
        tt_prefill_runtime,
        "MTPConfig",
        SimpleNamespace(
            from_hf_config=lambda hf_config, num_levels: SimpleNamespace(
                mtp_layer_idx=LAYER, index_share_for_mtp_iteration=None
            )
        ),
    )
    for var in ("GLM53_HF_MODEL", "PREFILL_HF_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("models.demos.deepseek_v3_d_p.tt.mla.indexer.resolve_has_indexer", lambda config: False)
    monkeypatch.setenv(MTP_CACHE_ENV, str(tmp_path / "mtp"))
    (tmp_path / "mtp" / "glm_5_3_bh_32dev" / "8x4").mkdir(parents=True)

    runtime = tt_prefill_runtime.TtPrefillRuntime.__new__(tt_prefill_runtime.TtPrefillRuntime)
    runtime.mesh_device, runtime.hf_config = None, Mock()
    runtime.config = Mock(
        mtp_levels=2,
        mtp_ack_levels=0,
        num_layers=78,
        mesh_shape=(8, 4),
        model_cfg=GLM53Config,
        weight_cache_path=str(tmp_path / "cache" / "glm_5_3_bh_32dev" / "8x4"),
        moe_impl=moe_impl,
        routed_expert_weights_dtype=ttnn.bfloat8_b,
    )
    runtime._build_mtp_predictor()
    report_and_clear()
    assert seen == {"checked": moe_impl, "built": moe_impl, "dtype": ttnn.bfloat8_b}
