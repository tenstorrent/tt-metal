# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: TtPrefillRuntime._build_mtp_predictor hands the predictor the trunk's MoE (config.moe_impl).

The device tests build predictors directly. This checks the production builder with stand-in weights and predictor.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from models.demos.deepseek_v3_d_p.tt import tt_prefill_runtime
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.utils import MTP_CACHE_ENV


@pytest.mark.parametrize("moe_impl", ["block", "ttmoe", None])
def test_build_mtp_predictor_passes_the_trunks_moe_impl(monkeypatch, tmp_path, moe_impl):
    built = {}

    class _Predictor:
        def __init__(self, *args, **kwargs):
            built.update(kwargs)

    monkeypatch.setattr(tt_prefill_runtime, "TtMTPPredictor", _Predictor)
    mtp_cfg = SimpleNamespace(mtp_layer_idx=78, index_share_for_mtp_iteration=None)
    monkeypatch.setattr(
        tt_prefill_runtime, "MTPConfig", SimpleNamespace(from_hf_config=lambda hf_config, num_levels: mtp_cfg)
    )
    monkeypatch.setattr(
        tt_prefill_runtime.weight_categories, "load_mtp_state_dict", lambda *args: {"mtp": {}, "layer": {}}
    )
    for var in ("GLM53_HF_MODEL", "PREFILL_HF_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(MTP_CACHE_ENV, str(tmp_path / "mtp_cache"))  # (empty: the builder takes the build path)

    runtime = tt_prefill_runtime.TtPrefillRuntime.__new__(tt_prefill_runtime.TtPrefillRuntime)
    runtime.mesh_device = None
    runtime.hf_config = Mock()
    runtime.config = Mock(
        mtp_levels=1,
        mtp_ack_levels=0,
        num_layers=78,
        mesh_shape=(8, 4),
        model_cfg=SimpleNamespace(NUM_ROUTED_EXPERTS=256),
        weight_cache_path=str(tmp_path / "cache" / "glm_5_3_bh_32dev" / "8x4"),
        hf_model_path="unused",
        moe_impl=moe_impl,
    )
    runtime._can_build_missing_cache = lambda: True

    runtime._build_mtp_predictor()

    assert "moe_impl" in built, "TtPrefillRuntime._build_mtp_predictor must pass moe_impl to TtMTPPredictor"
    assert built["moe_impl"] == moe_impl


@pytest.mark.parametrize("levels,depth", [(0, 0), (1, 1), (1, 4), (4, 4)])
def test_glm54_runtime_layout(levels, depth):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntimeConfig

    cfg = SimpleNamespace(mtp_levels=levels, mtp_decode_levels=depth)
    assert TtPrefillRuntimeConfig.mtp_ack_levels.fget(cfg) == depth


def test_glm54_release_cache_cold_warm_and_missing_index(tmp_path):
    """Exercise the published filenames and the production completeness checker without writing shared storage."""
    import os
    from pathlib import Path

    from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
    from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime
    from models.demos.deepseek_v3_d_p.tt.mtp_prefill.tt_mtp import TtMTPPredictor
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
    from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, report_and_clear

    if not os.environ.get("GLM54_HF_MODEL"):
        pytest.skip("requires the release checkpoint and prepared cache")
    adapter = GLM54Adapter()
    runtime = TtGlm54Runtime.__new__(TtGlm54Runtime)
    runtime.hf_config = adapter.load_hf_config()
    # Use the known BH cache leaf, even when collecting on a host with no visible devices.
    root = Path(os.environ["TT_GLM54_PREFILL_TTNN_CACHE"]) / "glm_5_4_bh_32dev" / "8x4"
    runtime.config = SimpleNamespace(weight_cache_path=root)
    cfg, path = runtime._mtp_config_and_cache(1)
    assert path == root / "mtp" and cfg.mtp_layer_idx == 78 and cfg.index_share_for_mtp_iteration
    (missing,) = path.glob("layer_78.mla.indexer_wk_*.tensorbin")
    for file in path.glob("*.tensorbin"):
        if file != missing:
            (tmp_path / file.name).symlink_to(file)
    try:
        for kv_only in (True, False):
            for cache, expected in ((path, True), (tmp_path, False), (path, True)):
                init_checker(cache)
                for _ in range(2):
                    assert (
                        TtMTPPredictor.check_cache_complete(
                            cache, 78, model_cfg=GLM54Config, kv_only=kv_only, owns_indexer=True
                        )
                        == expected
                    )
    finally:
        report_and_clear()
