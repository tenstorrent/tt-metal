# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of the Flash-Next RoPE (tt/rope.py) against HF Qwen4ExpTextRotaryEmbedding, plain and YaRN, and
of how Qwen38FlashNextModelArgs resolves the served RoPE config. No device, no download (the synthetic checkpoint of
test_weight_loading.py has the real text config fields).
"""
import copy
import functools
import json
import math

import pytest
import torch
from transformers import AutoConfig
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from models.demos.qwen38_flash_next.tests.hf_reference import YARN_ROPE_PARAMETERS as YARN
from models.demos.qwen38_flash_next.tests.hf_reference import rotary_embedding
from models.demos.qwen38_flash_next.tests.test_weight_loading import checkpoint  # noqa: F401 (fixture)
from models.demos.qwen38_flash_next.tt import rope as rope_module
from models.demos.qwen38_flash_next.tt.qwen4_exp_config import register_qwen4_exp_config
from models.demos.qwen38_flash_next.tt.rope import HF_OVERRIDES_ENV, RopeConfig, RopeTables, cos_sin
from models.demos.qwen38_flash_next.tt.run_config import MROPE_POSITIONS_FACTOR_ENV, RunConfig

ONE_M = 1 << 20
ORIGINAL = 262144  # the checkpoint's trained context, original_max_position_embeddings of the override
# Both ends of the trained context, the YaRN extension and the last served position.
POSITIONS = [0, 1, 262143, 262144, 524288, ONE_M - 1]
YARN_MSCALE = 0.1 * math.log(4.0) + 1.0  # 1.1386294...


def _text_config(checkpoint, rope_parameters=None):
    register_qwen4_exp_config()
    cfg = copy.deepcopy(AutoConfig.from_pretrained(checkpoint).get_text_config())
    if rope_parameters is not None:
        cfg.rope_parameters = dict(rope_parameters)
    return cfg


def _hf_cos_sin(cfg, positions, dtype):
    """HF cos / sin [N, rope_dim] at text positions (the same id on the three M-RoPE streams), with the served YaRN
    correction range (hf_reference.rotary_embedding)."""
    rotary = rotary_embedding(cfg)
    pos = torch.as_tensor(positions)[None, None].expand(3, 1, -1)
    cos, sin = rotary(torch.zeros(1, dtype=dtype), pos)
    return rotary, cos[0], sin[0]


def _default_inv_freq(dim=64, theta=1e7):
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))


@functools.lru_cache(maxsize=1)
def _served_tables(rope):
    """RopeTables of every served position (1M x 64 bf16 cos and sin), shared by the tests of this module."""
    return RopeTables(rope, ONE_M)


@pytest.mark.parametrize("positions_factor, low, high", [(4, 16, 24), (1, 14, 22)], ids=["vllm", "hf"])
def test_yarn_parameters_match_hf(checkpoint, positions_factor, low, high):
    """inv_freq and scaling are HF's for the position count the range is computed from: positions_factor x 262,144,
    written here into the HF config itself (4: vLLM's MRotaryEmbedding, the served one; 1: HF's own)."""
    cfg = _text_config(checkpoint, YARN)
    rope = RopeConfig.from_text_config(cfg, positions_factor=positions_factor)
    hf_cfg = _text_config(checkpoint, {**YARN, "original_max_position_embeddings": positions_factor * ORIGINAL})
    rotary = hf.Qwen4ExpTextRotaryEmbedding(hf_cfg)
    assert rope.rope_type == "yarn" and rope.dim == 64  # 256 x partial_rotary_factor 0.25
    assert torch.equal(rope.inv_freq, rotary.inv_freq)
    assert rope.attention_scaling == rotary.attention_scaling
    assert abs(rope.attention_scaling - YARN_MSCALE) < 1e-12
    assert rope.correction_range == (low, high)
    assert (rope.original_max_position, rope.correction_max_position) == (ORIGINAL, positions_factor * ORIGINAL)
    assert rope.max_position == ONE_M
    plain = _default_inv_freq()
    # Up to the start of the correction range the plain frequency, from its end the plain one / factor, blended in
    # between.
    assert torch.equal(rope.inv_freq[: low + 1], plain[: low + 1])
    assert torch.allclose(rope.inv_freq[high:], plain[high:] / 4, rtol=1e-6, atol=0)
    blended = rope.inv_freq[low + 1 : high]
    assert ((blended < plain[low + 1 : high]) & (blended > plain[low + 1 : high] / 4)).all()


def test_the_served_correction_range_is_the_default(checkpoint, monkeypatch, expect_error):
    """Without an argument the range is the run's: 4 x the original positions unless QWEN38_MROPE_POSITIONS_FACTOR
    says 1; the HF reference of the tests (hf_reference.rotary_embedding) follows it."""
    cfg = _text_config(checkpoint, YARN)
    monkeypatch.delenv(MROPE_POSITIONS_FACTOR_ENV, raising=False)
    served = RopeConfig.from_text_config(cfg)
    assert served == RopeConfig.from_text_config(cfg, positions_factor=4) and served.correction_range == (16, 24)
    assert torch.equal(rotary_embedding(cfg).inv_freq, served.inv_freq)
    assert cfg.rope_parameters["original_max_position_embeddings"] == ORIGINAL  # the caller's config is not changed
    monkeypatch.setenv(MROPE_POSITIONS_FACTOR_ENV, "1")
    hf_range = RopeConfig.from_text_config(cfg)
    assert hf_range == RopeConfig.from_text_config(cfg, positions_factor=1) and hf_range.correction_range == (14, 22)
    assert torch.equal(rotary_embedding(cfg).inv_freq, hf_range.inv_freq)
    assert torch.equal(hf_range.inv_freq, hf.Qwen4ExpTextRotaryEmbedding(cfg).inv_freq)
    monkeypatch.setenv(MROPE_POSITIONS_FACTOR_ENV, "2")
    with expect_error(ValueError, "expected 4"):
        RopeConfig.from_text_config(cfg)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_yarn_cos_sin_bit_exact_vs_hf(checkpoint, dtype):
    cfg = _text_config(checkpoint, YARN)
    rope = RopeConfig.from_text_config(cfg)
    # The listed positions plus a stride through the whole served range.
    positions = sorted(set(POSITIONS) | set(range(7, ONE_M, 65537)))
    _, cos_ref, sin_ref = _hf_cos_sin(cfg, positions, dtype)
    if dtype == torch.float32:
        cos, sin = cos_sin(rope, positions)
    else:
        cos, sin = _served_tables(rope).host(positions)
    assert cos.dtype == sin.dtype == dtype
    for name, ours, ref in (("cos", cos, cos_ref), ("sin", sin, sin_ref)):
        bad = (ours != ref).any(dim=-1).nonzero().flatten()
        assert not len(bad), f"{name} {dtype} differs from HF at positions {[positions[i] for i in bad[:8]]}"
    # The scaling is applied: |cos| reaches mscale (position 0), not 1.
    assert cos[0].float().max() == pytest.approx(YARN_MSCALE, rel=4e-3)


def test_prefill_and_decode_tables_agree(checkpoint, monkeypatch, expect_error):
    """The prefill rows at start.. and the decode rows at the same positions are identical (host stand-in for the
    device upload: _put returns the reshaped host tensor)."""
    rope = RopeConfig.from_text_config(_text_config(checkpoint, YARN))
    tables = _served_tables(rope)
    monkeypatch.setattr(RopeTables, "_put", lambda self, mesh, t, shape: t.reshape(shape))
    for start, length in ((0, 128), (262016, 256), (ONE_M - 128, 128)):
        cos_p, sin_p = tables.prefill(None, length, start=start)
        assert tuple(cos_p.shape) == (1, 1, length, 64)
        for i in (0, length // 2, length - 1):
            cos_d, sin_d = tables.decode(None, torch.tensor([start + i]))
            assert tuple(cos_d.shape) == (1, 1, 1, 64)
            assert torch.equal(cos_d[0, 0, 0], cos_p[0, 0, i]) and torch.equal(sin_d[0, 0, 0], sin_p[0, 0, i])
        block_cos, _ = tables.rows(None, torch.arange(start, start + length, 4))
        assert torch.equal(block_cos[0, 0], cos_p[0, 0, ::4])
    with expect_error(ValueError, "outside"):
        tables.host([ONE_M])


def test_default_rope_without_override(checkpoint):
    cfg = _text_config(checkpoint)
    assert cfg.rope_parameters["rope_type"] == "default"
    rope = RopeConfig.from_text_config(cfg)
    assert rope.rope_type == "default" and rope.attention_scaling == 1.0 and rope.max_position is None
    assert torch.equal(rope.inv_freq, _default_inv_freq())
    rotary, cos_ref, sin_ref = _hf_cos_sin(cfg, POSITIONS[:3], torch.float32)
    assert torch.equal(rope.inv_freq, rotary.inv_freq)
    cos, sin = cos_sin(rope, POSITIONS[:3])
    assert torch.equal(cos, cos_ref) and torch.equal(sin, sin_ref)


def test_unsupported_rope_type_raises(checkpoint, expect_error):
    cfg = _text_config(checkpoint, {**YARN, "rope_type": "linear"})
    with expect_error(ValueError, "not supported"):
        RopeConfig.from_text_config(cfg)


def test_the_two_correction_ranges_differ_in_nine_frequencies(checkpoint):
    """vLLM's range against HF's: other frequencies in dims 15-23, the same attention scaling."""
    cfg = _text_config(checkpoint, YARN)
    hf_rope = RopeConfig.from_text_config(cfg, positions_factor=1)
    vllm_rope = RopeConfig.from_text_config(cfg, positions_factor=4)
    assert (hf_rope.correction_range, vllm_rope.correction_range) == ((14, 22), (16, 24))
    assert vllm_rope.attention_scaling == hf_rope.attention_scaling
    differ = (vllm_rope.inv_freq != hf_rope.inv_freq).nonzero().flatten().tolist()
    assert differ == list(range(15, 24)), differ
    assert (vllm_rope.inv_freq[15:24] > hf_rope.inv_freq[15:24]).all()


def test_the_served_range_is_vllms(checkpoint, monkeypatch):
    """vLLM's own RoPE of the served override (get_rope -> MRotaryEmbedding) has the default inv_freq and scaling.
    Skipped without vLLM."""
    monkeypatch.setenv("VLLM_PLUGINS", "")
    monkeypatch.delenv(MROPE_POSITIONS_FACTOR_ENV, raising=False)
    custom_op = pytest.importorskip("vllm.model_executor.custom_op")
    # Skip the platform dispatch (no GPU); the inv_freq / mscale math in __init__ is unchanged.
    monkeypatch.setattr(custom_op.CustomOp, "dispatch_forward", lambda self, **kw: None)
    monkeypatch.setattr(custom_op.CustomOp, "enabled", classmethod(lambda cls: False))
    from vllm.model_executor.layers.rotary_embedding import get_rope

    vllm = get_rope(head_size=256, max_position=ORIGINAL, rope_parameters=dict(YARN), dtype=torch.bfloat16)
    rope = RopeConfig.from_text_config(_text_config(checkpoint, YARN))
    assert vllm.max_position_embeddings == rope.correction_max_position == ONE_M
    torch.testing.assert_close(vllm._compute_inv_freq(YARN["factor"]).float(), rope.inv_freq, rtol=1e-6, atol=0)
    assert rope.attention_scaling == pytest.approx(vllm.mscale, rel=1e-7)


def test_yarn_without_mrope_section_takes_the_ordinary_range(checkpoint, monkeypatch):
    """vLLM enlarges the position count only for parameters with an mrope_section. Without one the range is HF's
    whatever the switch or the argument says, and it is vLLM's ordinary YaRN embedding's (skipped without vLLM)."""
    plain = {k: v for k, v in YARN.items() if k not in ("mrope_section", "mrope_interleaved")}
    cfg = _text_config(checkpoint, plain)
    monkeypatch.delenv(MROPE_POSITIONS_FACTOR_ENV, raising=False)
    rope = RopeConfig.from_text_config(cfg)
    assert (rope.correction_max_position, rope.correction_range) == (ORIGINAL, (14, 22))
    assert rope == RopeConfig.from_text_config(cfg, positions_factor=4)
    assert torch.equal(
        rope.inv_freq, RopeConfig.from_text_config(_text_config(checkpoint, YARN), positions_factor=1).inv_freq
    )
    assert rope_module.hf_rope_config(cfg).rope_parameters["original_max_position_embeddings"] == ORIGINAL

    monkeypatch.setenv("VLLM_PLUGINS", "")
    custom_op = pytest.importorskip("vllm.model_executor.custom_op")
    monkeypatch.setattr(custom_op.CustomOp, "dispatch_forward", lambda self, **kw: None)
    monkeypatch.setattr(custom_op.CustomOp, "enabled", classmethod(lambda cls: False))
    from vllm.model_executor.layers.rotary_embedding import get_rope

    vllm = get_rope(head_size=256, max_position=ORIGINAL, rope_parameters=dict(plain), dtype=torch.bfloat16)
    assert type(vllm).__name__ == "YaRNScalingRotaryEmbedding"
    torch.testing.assert_close(vllm._compute_inv_freq(plain["factor"]).float(), rope.inv_freq, rtol=1e-6, atol=0)


# ------------------------------------------------------------------------------------- ModelArgs plumbing
@pytest.fixture
def model_args(checkpoint, monkeypatch):
    from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs

    monkeypatch.setenv("HF_MODEL", str(checkpoint))
    monkeypatch.delenv(HF_OVERRIDES_ENV, raising=False)
    monkeypatch.delenv(MROPE_POSITIONS_FACTOR_ENV, raising=False)
    # The synthetic checkpoint ships no tokenizer/processor files.
    monkeypatch.setattr(Qwen38FlashNextModelArgs, "create_tokenizer", lambda self: None)
    monkeypatch.setattr(Qwen38FlashNextModelArgs, "create_processor", lambda self: None)
    return Qwen38FlashNextModelArgs


def _served_hf_config(checkpoint, rope_parameters):
    """vLLM's hf_config after --hf-overrides {"text_config": {"rope_parameters": ...}} (nested dicts are merged)."""
    register_qwen4_exp_config()
    hf_config = AutoConfig.from_pretrained(checkpoint)
    text = hf_config.get_text_config()
    text.rope_parameters = {**text.rope_parameters, **rope_parameters}
    return hf_config


def test_model_args_default_to_the_served_yarn(model_args):
    """Without vLLM and without QWEN38_HF_OVERRIDES: the model card's YaRN the server runs (tt/run_config.py)."""
    args = model_args(mesh_device=None, max_seq_len=ONE_M)
    assert args.rope_parameters_source == "run_config"
    assert args.rope.rope_type == "yarn" and args.rope.factor == 4.0 and args.rope.correction_range == (16, 24)
    assert abs(args.rope_attention_scaling - YARN_MSCALE) < 1e-12


def test_model_args_take_the_correction_range_from_the_run_config(model_args, checkpoint, monkeypatch):
    """HF's range with mrope_positions_factor 1, from a RunConfig or QWEN38_MROPE_POSITIONS_FACTOR, with and without
    vLLM's hf_config."""
    args = model_args(mesh_device=None, max_seq_len=ONE_M, run_config=RunConfig(mrope_positions_factor=1))
    assert args.rope.correction_range == (14, 22) and args.rope.max_position == ONE_M
    monkeypatch.setenv(MROPE_POSITIONS_FACTOR_ENV, "1")
    for hf_config in (None, _served_hf_config(checkpoint, YARN)):
        args = model_args(mesh_device=None, max_seq_len=ONE_M, hf_config=hf_config)
        assert args.rope.correction_range == (14, 22) and args.rope.correction_max_position == ORIGINAL


def test_model_args_plain_rope_from_config_json(model_args, monkeypatch):
    monkeypatch.setenv(HF_OVERRIDES_ENV, "none")
    args = model_args(mesh_device=None)
    assert args.rope_parameters_source == "config.json"
    assert args.rope.rope_type == "default" and args.rope_attention_scaling == 1.0


def test_model_args_1m_without_yarn_raises(model_args, monkeypatch, expect_error):
    monkeypatch.setenv(HF_OVERRIDES_ENV, "none")
    with expect_error(ValueError, "max_seq_len 1048576 > 262144 positions of default RoPE"):
        model_args(mesh_device=None, max_seq_len=ONE_M)


def test_model_args_take_rope_from_served_hf_config(model_args, checkpoint, expect_error):
    """The vLLM path: config.json on disk has plain RoPE, the hf_config passed in carries the YaRN override."""
    args = model_args(mesh_device=None, max_seq_len=ONE_M, hf_config=_served_hf_config(checkpoint, YARN))
    assert args.rope_parameters_source == "hf_config"
    assert args.hf_config.get_text_config().rope_parameters["rope_type"] == "yarn"
    assert args.rope.rope_type == "yarn" and args.rope.factor == 4.0 and args.rope.correction_range == (16, 24)
    assert abs(args.rope_attention_scaling - YARN_MSCALE) < 1e-12
    assert (args.rope_theta, args.rope_head_dim, args.mrope_section) == (10000000, 64, [11, 11, 10])
    with expect_error(ValueError, "max_seq_len 1048704 > 1048576 positions of yarn RoPE"):
        model_args(mesh_device=None, max_seq_len=ONE_M + 128, hf_config=_served_hf_config(checkpoint, YARN))


def test_model_args_take_rope_from_env(model_args, monkeypatch):
    """Runs without vLLM (demo, bench, tests): QWEN38_HF_OVERRIDES takes the --hf-overrides JSON."""
    monkeypatch.setenv(HF_OVERRIDES_ENV, json.dumps({"text_config": {"rope_parameters": YARN}}))
    args = model_args(mesh_device=None, max_seq_len=ONE_M)
    assert args.rope_parameters_source == HF_OVERRIDES_ENV and args.rope.rope_type == "yarn"
    assert args.rope_tables.max_seq_len == ONE_M


def test_model_args_reject_conflicting_or_unsupported_overrides(model_args, checkpoint, monkeypatch, expect_error):
    monkeypatch.setenv(HF_OVERRIDES_ENV, json.dumps({"text_config": {"rope_parameters": YARN}}))
    other = _served_hf_config(checkpoint, {**YARN, "factor": 2.0})
    with expect_error(ValueError, "disagree"):
        model_args(mesh_device=None, hf_config=other)
    monkeypatch.setenv(HF_OVERRIDES_ENV, json.dumps({"text_config": {"max_position_embeddings": ONE_M}}))
    with expect_error(ValueError, "only text_config.rope_parameters"):
        model_args(mesh_device=None)


def test_env_override_merges_into_checkpoint_parameters(monkeypatch):
    """Like vLLM's nested --hf-overrides: keys not in the override keep the checkpoint's values."""
    base = {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25}
    monkeypatch.setenv(HF_OVERRIDES_ENV, json.dumps({"text_config": {"rope_parameters": {"rope_type": "yarn"}}}))
    assert rope_module.rope_parameters_from_env(base) == {**base, "rope_type": "yarn"}
    monkeypatch.delenv(HF_OVERRIDES_ENV)
    assert rope_module.rope_parameters_from_env(base) is None  # only an explicit override is checked against vLLM's
    monkeypatch.setenv(HF_OVERRIDES_ENV, "none")
    assert rope_module.rope_parameters_from_env(base) is None
