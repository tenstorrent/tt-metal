# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/run_config.py on the host: the switches, their single reader, and the active-configuration line."""

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.qwen38_flash_next.perf import compare
from models.demos.qwen38_flash_next.perf.compare import config_diff
from models.demos.qwen38_flash_next.tt import run_config as rc
from models.demos.qwen38_flash_next.tt.moe import (
    ROUTER_MULTICORE,
    ROUTER_TOPK,
    ROUTER_TOPK_PROBS,
    MoEConfig,
    router_path,
)
from models.demos.qwen38_flash_next.tt.run_config import RunConfig

PACKAGE = Path(rc.__file__).resolve().parents[1]


def test_defaults_without_any_variable():
    """The defaults are what serving runs (the table in tt/run_config.py)."""
    assert RunConfig.from_env({}) == RunConfig()
    assert RunConfig().as_dict() == {
        "gdn_decode_fused": True,
        "gdn_conv_fused": True,
        "gdn_norm_fused": True,
        "gdn_dram_readers": None,
        "sparse_prefill": True,
        "sparse_min_tokens": 1024,
        "batch_post_combine": False,
        "multicore_router": True,
        "fused_shared_expert": True,
        "fused_hc": True,
        "fused_hc_prefill": True,
        "hc_read_v2": True,
        "moe_decode_l1": True,
        "moe_decode_glue": True,
        "fused_router_tail": True,
        "moe_expert_weights": "bfp4",
        "moe_fused_ksum": True,
        "moe_active_experts": True,
        "moe_ksum_rm_weights": True,
        "fused_projections": True,
        "ngram_preload": True,
        "ngram_preload_wait_s": 300,
        "ngram_lookup_ahead": False,
        "fused_boundary": False,
        "async_tp_reduce": False,
        "row_split": True,
        "slot_prefill_cache": False,
        "slot_prefill_cache_c32": False,
        "slot_prefill_cache_c32_lengths": (128, 256, 512, 1024, 1152, 2048),
        "split_min_tokens": 2048,
        "split_keep_snapshots_s": 60.0,
        "split_keep_max_extra_s": 10.0,
        "split_keep_reuse": 1.0,
        "serving_dram_headroom_mb": 4096,
        "dram_census": False,
        "sparse_fabric2d": True,
        "decode_matmul_configs": True,
        "fused_candidates": True,
        "device_token_feedback": True,
        "device_sampling": False,
        "spec_gdn_scan": True,
        "spec_device_feedback": True,
        "spec_policy": "",
        "spec_gumbel": True,
        "spec_candidates_32": True,
        "kv_write_transposed": True,
        "spec_read_cq": True,
        "row_read_mesh": True,
        "plain_read_cq": True,
        "mtp_fuse_hifi4": True,
        "verify_ngram_bf16": True,
        "verify_chip_rows": True,
        "verify_gdn_cast_once": True,
        "verify_gdn_rows_scan": True,
        "ple_tap_chain": False,
        "qsa_fast_scores": True,
        "mrope_positions_factor": 4,
    }
    assert rc.trace_region_size({}) == rc.DEFAULT_TRACE_REGION_SIZE == 700 << 20
    assert rc.hf_overrides({}) is None
    assert not rc.gdn_state_bf16({}) and not rc.gdn_decode_bf16({})


@pytest.mark.parametrize(
    "env, field",
    [
        (rc.GDN_DECODE_FUSED_ENV, "gdn_decode_fused"),
        (rc.GDN_CONV_FUSED_ENV, "gdn_conv_fused"),
        (rc.GDN_NORM_FUSED_ENV, "gdn_norm_fused"),
        (rc.SPARSE_PREFILL_ENV, "sparse_prefill"),
        (rc.MULTICORE_ROUTER_ENV, "multicore_router"),
        (rc.FUSED_SHARED_EXPERT_ENV, "fused_shared_expert"),
        (rc.FUSED_HC_ENV, "fused_hc"),
        (rc.FUSED_HC_PREFILL_ENV, "fused_hc_prefill"),
        (rc.HC_READ_V2_ENV, "hc_read_v2"),
        (rc.MOE_DECODE_L1_ENV, "moe_decode_l1"),
        (rc.MOE_DECODE_GLUE_ENV, "moe_decode_glue"),
        (rc.FUSED_ROUTER_TAIL_ENV, "fused_router_tail"),
        (rc.MOE_FUSED_KSUM_ENV, "moe_fused_ksum"),
        (rc.MOE_ACTIVE_EXPERTS_ENV, "moe_active_experts"),
        (rc.MOE_KSUM_RM_WEIGHTS_ENV, "moe_ksum_rm_weights"),
        (rc.FUSED_PROJ_ENV, "fused_projections"),
        (rc.NGRAM_PRELOAD_ENV, "ngram_preload"),
        (rc.NGRAM_LOOKUP_AHEAD_ENV, "ngram_lookup_ahead"),
        (rc.ASYNC_TP_REDUCE_ENV, "async_tp_reduce"),
        (rc.ROW_SPLIT_ENV, "row_split"),
        (rc.SPARSE_FABRIC2D_ENV, "sparse_fabric2d"),
        (rc.BATCH_POST_COMBINE_ENV, "batch_post_combine"),
        (rc.SLOT_PREFILL_CACHE_ENV, "slot_prefill_cache"),
        (rc.SLOT_PREFILL_CACHE_C32_ENV, "slot_prefill_cache_c32"),
        (rc.DECODE_MATMUL_CONFIGS_ENV, "decode_matmul_configs"),
        (rc.FUSED_CANDIDATES_ENV, "fused_candidates"),
        (rc.DEVICE_TOKEN_FEEDBACK_ENV, "device_token_feedback"),
        (rc.DEVICE_SAMPLING_ENV, "device_sampling"),
        (rc.SPEC_GDN_SCAN_ENV, "spec_gdn_scan"),
        (rc.SPEC_DEVICE_FEEDBACK_ENV, "spec_device_feedback"),
        (rc.SPEC_GUMBEL_ENV, "spec_gumbel"),
        (rc.SPEC_CANDIDATES_32_ENV, "spec_candidates_32"),
        (rc.KV_WRITE_TRANSPOSED_ENV, "kv_write_transposed"),
        (rc.MTP_FUSE_HIFI4_ENV, "mtp_fuse_hifi4"),
        (rc.VERIFY_NGRAM_BF16_ENV, "verify_ngram_bf16"),
        (rc.ROW_READ_MESH_ENV, "row_read_mesh"),
        (rc.PLAIN_READ_CQ_ENV, "plain_read_cq"),
        (rc.VERIFY_CHIP_ROWS_ENV, "verify_chip_rows"),
        (rc.VERIFY_GDN_CAST_ONCE_ENV, "verify_gdn_cast_once"),
        (rc.VERIFY_GDN_ROWS_SCAN_ENV, "verify_gdn_rows_scan"),
        (rc.PLE_TAP_CHAIN_ENV, "ple_tap_chain"),
        (rc.QSA_FAST_SCORES_ENV, "qsa_fast_scores"),
    ],
)
def test_each_switch_reads_its_variable(env, field):
    default = RunConfig().as_dict()
    for raw, value in (("1", True), ("0", False)):
        assert RunConfig.from_env({env: raw}).as_dict() == {**default, field: value}
    assert RunConfig.from_env({env: ""}).as_dict() == default  # empty = unset


def test_the_expert_weight_format(expect_error):
    """QWEN38_MOE_EXPERT_WEIGHTS picks the routed experts' dtypes (gate / up, down) through MoEConfig.from_args; bfp4
    when unset; an unknown name raises. The names are the ones tt/moe.py knows."""
    import ttnn
    from models.demos.qwen38_flash_next.tt.moe import DEFAULT_EXPERT_WEIGHTS, EXPERT_WEIGHTS, expert_weights_name

    assert set(rc.EXPERT_WEIGHT_FORMATS) == set(EXPERT_WEIGHTS)
    assert RunConfig().moe_expert_weights == DEFAULT_EXPERT_WEIGHTS == "bfp4"
    assert RunConfig.from_env({rc.MOE_EXPERT_WEIGHTS_ENV: ""}) == RunConfig()
    expected = {
        "bf8": (ttnn.bfloat8_b, ttnn.bfloat8_b),
        "bfp4": (ttnn.bfloat4_b, ttnn.bfloat4_b),
        "bfp4-gate-up": (ttnn.bfloat4_b, ttnn.bfloat8_b),
    }
    dims = dict(
        dim=2560,
        moe_num_experts=512,
        moe_top_k=10,
        moe_intermediate_size=640,
        moe_shared_intermediate_size=2560,
        moe_norm_topk_prob=True,
    )
    for name, dtypes in expected.items():
        config = RunConfig.from_env({rc.MOE_EXPERT_WEIGHTS_ENV: name})
        assert config.as_dict() == {**RunConfig().as_dict(), "moe_expert_weights": name}
        args = SimpleNamespace(**dims)
        config.apply_to_args(args)
        cfg = MoEConfig.from_args(args)
        assert (cfg.expert_dtype, cfg.expert_down_dtype) == dtypes
        assert expert_weights_name(cfg) == name
    with expect_error(ValueError, "QWEN38_MOE_EXPERT_WEIGHTS='bf4'"):
        RunConfig.from_env({rc.MOE_EXPERT_WEIGHTS_ENV: "bf4"})
    with expect_error(ValueError, "expected one of"):
        MoEConfig.from_args(SimpleNamespace(**dims, moe_expert_weights="fp8"))


def test_the_fused_boundary_needs_the_fused_hyper_connections(expect_error):
    """QWEN38_FUSED_BOUNDARY composes the fused hyper-connection programs: with QWEN38_FUSED_HC on (the default) it
    reaches args.boundary_fused, with QWEN38_FUSED_HC=0 it raises."""
    config = RunConfig.from_env({rc.FUSED_BOUNDARY_ENV: "1"})
    assert RunConfig.from_env({rc.FUSED_BOUNDARY_ENV: "1", rc.FUSED_HC_ENV: "1"}) == config
    assert config.as_dict() == {**RunConfig().as_dict(), "fused_hc": True, "fused_boundary": True}
    assert RunConfig.from_env({rc.FUSED_BOUNDARY_ENV: "0"}) == RunConfig()
    args = SimpleNamespace()
    config.apply_to_args(args)
    assert args.boundary_fused and args.hc_fused
    with expect_error(ValueError, "QWEN38_FUSED_BOUNDARY=1 needs QWEN38_FUSED_HC=1"):
        RunConfig.from_env({rc.FUSED_BOUNDARY_ENV: "1", rc.FUSED_HC_ENV: "0"})


def test_the_row_split_threshold(monkeypatch):
    """QWEN38_SPLIT_MIN_TOKENS overrides the threshold, whose default is the model's PREFILL_CHUNK_TOKENS."""
    from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK_TOKENS

    assert RunConfig().split_min_tokens == PREFILL_CHUNK_TOKENS
    assert RunConfig.from_env({rc.SPLIT_MIN_TOKENS_ENV: "4096"}).split_min_tokens == 4096


def test_the_sparse_moe_threshold(expect_error):
    """QWEN38_SPARSE_MIN_TOKENS overrides the sparse MoE threshold, whose default is sparse_moe's, and reaches
    MoEConfig through the model args; it must be a positive multiple of the sparse token multiple."""
    from models.demos.qwen38_flash_next.tt.sparse_moe import SPARSE_MIN_TOKENS_PER_ROW, SPARSE_TOKEN_MULTIPLE

    assert RunConfig().sparse_min_tokens == SPARSE_MIN_TOKENS_PER_ROW
    assert rc.SPARSE_TOKEN_MULTIPLE == SPARSE_TOKEN_MULTIPLE
    config = RunConfig.from_env({rc.SPARSE_MIN_TOKENS_ENV: "256"})
    assert config.sparse_min_tokens == 256
    args = SimpleNamespace(
        dim=2560,
        moe_num_experts=512,
        moe_top_k=10,
        moe_intermediate_size=640,
        moe_shared_intermediate_size=640,
        moe_norm_topk_prob=True,
    )
    config.apply_to_args(args)
    assert MoEConfig.from_args(args).sparse_min_tokens == 256
    for bad in ("0", "100"):
        with expect_error(ValueError, "must be a positive multiple of 64"):
            RunConfig.from_env({rc.SPARSE_MIN_TOKENS_ENV: bad})


@pytest.mark.parametrize("value", ["64", "1024", " 128 "])
def test_the_sparse_moe_threshold_accepts_multiples_of_64(value):
    """64 (the smallest), 1024 (the default, set explicitly) and surrounding blanks are taken."""
    assert RunConfig.from_env({rc.SPARSE_MIN_TOKENS_ENV: value}).sparse_min_tokens == int(value)


@pytest.mark.parametrize(
    "value, message",
    [
        ("", "is set but empty"),
        ("  ", "is set but empty"),
        ("abc", "expected an integer"),
        ("1e3", "expected an integer"),
        ("64.0", "expected an integer"),
        ("-64", "must be a positive multiple of 64"),
        ("63", "must be a positive multiple of 64"),
        ("1023", "must be a positive multiple of 64"),
    ],
)
def test_the_sparse_moe_threshold_rejects(value, message, expect_error):
    """An empty value raises instead of silently taking the default, and so does anything not a positive multiple of
    64."""
    with expect_error(ValueError, message):
        RunConfig.from_env({rc.SPARSE_MIN_TOKENS_ENV: value})


def test_bf16_gdn_state_needs_the_unfused_decode(expect_error):
    with expect_error(ValueError, "needs QWEN38_GDN_DECODE_FUSED=0"):
        RunConfig.from_env({rc.GDN_STATE_BF16_ENV: "1"})
    assert not RunConfig.from_env({rc.GDN_STATE_BF16_ENV: "1", rc.GDN_DECODE_FUSED_ENV: "0"}).gdn_decode_fused


@pytest.mark.parametrize("raw", ["true", "on", "2", "yes"])
def test_a_switch_value_other_than_0_or_1_raises(raw, expect_error):
    with expect_error(ValueError, "expected 0 or 1"):
        RunConfig.from_env({rc.GDN_DECODE_FUSED_ENV: raw})


def test_prefix_cache_switches():
    """QWEN38_PREFIX_CACHE is on unless set to 0; QWEN38_PREFIX_CACHE_SNAPSHOTS defaults to 4 and needs at least
    one."""
    assert rc.prefix_cache({}) and rc.prefix_cache({rc.PREFIX_CACHE_ENV: "1"})
    assert not rc.prefix_cache({rc.PREFIX_CACHE_ENV: "0"})
    assert rc.prefix_snapshots({}) == rc.DEFAULT_PREFIX_SNAPSHOTS == 4
    assert rc.prefix_snapshots({rc.PREFIX_CACHE_SNAPSHOTS_ENV: "2"}) == 2
    assert {rc.PREFIX_CACHE_ENV, rc.PREFIX_CACHE_SNAPSHOTS_ENV} <= set(rc.SWITCH_ENVS)


def test_prefix_cache_values_are_checked(expect_error):
    with expect_error(ValueError, "expected 0 or 1"):
        rc.prefix_cache({rc.PREFIX_CACHE_ENV: "true"})
    with expect_error(ValueError, "at least one snapshot"):
        rc.prefix_snapshots({rc.PREFIX_CACHE_SNAPSHOTS_ENV: "0"})


def test_gdn_dram_readers_switch():
    """QWEN38_GDN_DRAM_READERS is unset by default (the interleaved GDN projections), takes 1-3 readers per DRAM bank
    and reaches the model args."""
    assert rc.gdn_dram_readers({}) is None and rc.gdn_dram_readers({rc.GDN_DRAM_READERS_ENV: ""}) is None
    for readers in (1, 2, 3):
        assert RunConfig.from_env({rc.GDN_DRAM_READERS_ENV: str(readers)}).gdn_dram_readers == readers
    args = SimpleNamespace()
    RunConfig.from_env({rc.GDN_DRAM_READERS_ENV: "2"}).apply_to_args(args)
    assert args.gdn_dram_readers == 2
    assert rc.GDN_DRAM_READERS_ENV in rc.SWITCH_ENVS


@pytest.mark.parametrize("raw", ["0", "4"])
def test_gdn_dram_readers_values_are_checked(raw, expect_error):
    with expect_error(ValueError, "expected 1-3 readers per DRAM bank"):
        rc.gdn_dram_readers({rc.GDN_DRAM_READERS_ENV: raw})


def test_trace_region_and_overrides_from_the_environment():
    assert rc.trace_region_size({rc.TRACE_REGION_SIZE_ENV: str(512 << 20)}) == 512 << 20
    assert rc.hf_overrides({rc.HF_OVERRIDES_ENV: '{"text_config": {}}'}) == '{"text_config": {}}'


def test_runs_without_vllm_default_to_the_served_yarn():
    """No variable: the model card's YaRN, as the serving spec's --hf-overrides; 'none': config.json's RoPE."""
    raw, source = rc.run_hf_overrides({})
    assert source == "run_config" and raw == rc.DEFAULT_HF_OVERRIDES
    rope = json.loads(raw)["text_config"]["rope_parameters"]
    assert rope["rope_type"] == "yarn" and rope["factor"] == 4.0 and rope["original_max_position_embeddings"] == 262144
    assert rc.run_hf_overrides({rc.HF_OVERRIDES_ENV: "none"}) == (None, "config.json")
    assert rc.run_hf_overrides({rc.HF_OVERRIDES_ENV: '{"x": 1}'}) == ('{"x": 1}', rc.HF_OVERRIDES_ENV)


def test_the_yarn_correction_range_switch(expect_error):
    """QWEN38_MROPE_POSITIONS_FACTOR: 4 (vLLM's range, the default) or 1 (HF's); anything else raises."""
    assert rc.MROPE_POSITIONS_FACTOR_ENV in rc.SWITCH_ENVS
    assert rc.mrope_positions_factor({}) == RunConfig().mrope_positions_factor == 4
    for raw, factor in (("4", 4), ("1", 1)):
        assert rc.mrope_positions_factor({rc.MROPE_POSITIONS_FACTOR_ENV: raw}) == factor
        assert RunConfig.from_env({rc.MROPE_POSITIONS_FACTOR_ENV: raw}).mrope_positions_factor == factor
    for raw, message in (("2", "expected 4"), ("0", "expected 4"), ("hf", "an integer"), ("", "set but empty")):
        with expect_error(ValueError, message):
            RunConfig.from_env({rc.MROPE_POSITIONS_FACTOR_ENV: raw})


def test_the_default_yarn_is_the_serving_specs():
    """DEFAULT_HF_OVERRIDES is the model card's override, the one the serving spec passes as --hf-overrides."""
    # The repos side by side (tt-metal and tt-inference-server checkouts in one directory), as in the workspace.
    spec = Path(__file__).resolve().parents[5] / "tenstorrent-tt-inference-server/workflows/model_specs/dev/llm.yaml"
    if not spec.exists():
        pytest.skip("no tt-inference-server checkout beside tt-metal")
    served = re.search(r"^\s+hf-overrides: '(.*)'$", spec.read_text(), re.M)
    if served is None:
        pytest.skip("the serving spec has no hf-overrides")
    assert json.loads(served.group(1)) == json.loads(rc.DEFAULT_HF_OVERRIDES)


class _MemoryView:
    def __init__(self, total):
        self.num_banks, self.total_bytes_per_bank = 8, total // 8


@pytest.mark.parametrize("mib, ok", [(700, True), (512, False), (1024, False)])
def test_the_trace_region_must_be_the_expected_one(monkeypatch, expect_error, mib, ok):
    from models.demos.qwen38_flash_next.tt import slot_trace

    monkeypatch.setattr(slot_trace, "TRACE_REGION_SIZE", 700 << 20)
    monkeypatch.setattr(slot_trace.ttnn, "get_memory_view", lambda mesh, kind: _MemoryView(mib << 20))
    if ok:
        assert slot_trace.check_trace_region(object()) == 700 << 20
    else:
        with expect_error(ValueError, "trace_region_size"):
            slot_trace.check_trace_region(object())


def test_the_line_shows_the_meshs_trace_region(monkeypatch):
    """With a mesh the line reports the region the mesh has (on the server: the spec's), not the expected one."""
    from models.demos.qwen38_flash_next.tt import slot_trace

    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "x")
    monkeypatch.setattr(slot_trace, "trace_region_bytes", lambda mesh: 512 << 20)
    model = _model(_cycle())
    model.mesh = object()
    assert rc.active_config(model, traced=True)["trace_region_mb"] == 512


def test_the_mtp_fuse_is_on_with_its_measurement():
    """The MTP fuse runs HiFi4 + fp32 accumulation by default, and the Galaxy measurement is written next to the switch."""
    assert RunConfig().mtp_fuse_hifi4
    source = Path(rc.__file__).read_text()
    block = source[source.index("# The MTP draft head's fuse") : source.index("MTP_FUSE_HIFI4_ENV = ")]
    assert "On by default" in block and "Galaxy" in block and "ms/token" in block


def test_the_switches_reach_the_model_args():
    """apply_to_args sets the ModelArgs fields the decoder layer reads: args.gdn_decode_fused (into
    Qwen38GatedDeltaNet(decode_fused=...)), the moe_* fields of MoEConfig.from_args and args.hc_fused / hc_read_v2
    (into HyperConnection(fused=..., read_v2=...))."""
    args = SimpleNamespace(
        dim=2560,
        moe_num_experts=512,
        moe_top_k=10,
        moe_intermediate_size=512,
        moe_shared_intermediate_size=512,
        moe_norm_topk_prob=True,
    )
    assert not (MoEConfig.from_args(args).decode_l1 or MoEConfig.from_args(args).decode_glue)  # no RunConfig applied
    RunConfig(sparse_prefill=True, multicore_router=True, fused_shared_expert=True, fused_hc=True).apply_to_args(args)
    cfg = MoEConfig.from_args(args)
    assert cfg.sparse_prefill and cfg.multicore_router and cfg.fused_shared_expert and args.hc_fused
    assert cfg.decode_l1 and cfg.decode_glue  # the defaults
    assert args.gdn_decode_fused and args.fused_candidates  # the defaults
    assert args.hc_read_v2  # the default
    assert args.decode_matmul_configs  # the default
    RunConfig(decode_matmul_configs=False).apply_to_args(args)
    assert not args.decode_matmul_configs
    RunConfig(
        gdn_decode_fused=False,
        sparse_prefill=False,
        multicore_router=False,
        fused_shared_expert=False,
        fused_hc=False,
        moe_decode_l1=False,
        moe_decode_glue=False,
        fused_candidates=False,
        hc_read_v2=False,
    ).apply_to_args(args)
    cfg = MoEConfig.from_args(args)
    assert not (cfg.sparse_prefill or cfg.multicore_router or cfg.fused_shared_expert or args.gdn_decode_fused)
    assert not (cfg.decode_l1 or cfg.decode_glue)
    assert not args.hc_fused and not args.boundary_fused and not args.hc_read_v2
    assert not args.fused_candidates
    assert args.gdn_conv_fused  # the default: on (TEN-106)
    RunConfig(gdn_conv_fused=False).apply_to_args(args)
    assert not args.gdn_conv_fused
    assert args.gdn_norm_fused  # the default: on (TEN-106)
    RunConfig(gdn_norm_fused=False).apply_to_args(args)
    assert not args.gdn_norm_fused
    assert args.spec_gdn_scan  # the default: on (Galaxy 48-layer bench, 2026-11-26)
    RunConfig(spec_gdn_scan=False).apply_to_args(args)
    assert not args.spec_gdn_scan
    assert args.kv_write_transposed  # the default: on (an optimization)
    RunConfig(kv_write_transposed=False).apply_to_args(args)
    assert not args.kv_write_transposed
    assert args.mtp_fuse_hifi4  # the default: on
    RunConfig(mtp_fuse_hifi4=False).apply_to_args(args)
    assert not args.mtp_fuse_hifi4
    assert args.qsa_fast_scores  # the default: on (an optimization)
    RunConfig(qsa_fast_scores=False).apply_to_args(args)
    assert not args.qsa_fast_scores


# An environment read of a variable: os.environ.get("X" / os.getenv("X" / os.environ["X" / .setdefault("X".
_READ = re.compile(r"""os\.(?:environ(?:\.get|\.setdefault|\.pop)?|getenv)\s*[\(\[]\s*["']([A-Z0-9_]+)["']""")


def test_run_config_is_the_only_reader_of_the_switches():
    """No other Flash-Next module (model code, bench, demo) reads a switch variable itself, so the entry points cannot
    disagree on a value. Tests may set them (monkeypatch), not read them."""
    readers = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name == "run_config.py" or "tests" in path.relative_to(PACKAGE).parts:
            continue
        for name in _READ.findall(path.read_text()):
            if name in rc.SWITCH_ENVS:
                readers.setdefault(name, []).append(str(path.relative_to(PACKAGE)))
    assert not readers, f"switch variables read outside tt/run_config.py: {readers}"


def _layer(linear, decode_fused=False, ple=None, kv_dtype=None, sparse_prefill=False):
    cfg = SimpleNamespace(
        sparse_prefill=sparse_prefill,
        batch_post_combine=False,
        sparse_fabric2d=False,
        multicore_router=False,
        fused_shared_expert=False,
        decode_l1=False,
        decode_glue=False,
        decode_matmul_configs=False,
    )
    attention = (
        SimpleNamespace(
            decode_fused=decode_fused,
            conv_fused=decode_fused,
            _norm_w_rows=object() if decode_fused else None,
            _row_rec=SimpleNamespace(dtype=ttnn.float32),
        )
        if linear
        else SimpleNamespace(kv_dtype=kv_dtype)
    )
    hc = SimpleNamespace(fused=False, fused_prefill=False, read_v2=True)
    moe = SimpleNamespace(cfg=cfg, router_path=ROUTER_TOPK)
    return SimpleNamespace(is_linear=linear, attention=attention, moe=moe, ple=ple, attn_hc=hc, mlp_hc=hc)


def _model(layers, slots=True):
    args = SimpleNamespace(
        max_seq_len=204800,
        rope=SimpleNamespace(rope_type="yarn", correction_range=(16, 24)),
        rope_parameters_source="QWEN38_HF_OVERRIDES",
    )
    return SimpleNamespace(
        layers=layers,
        args=args,
        slots=object() if slots else None,
        async_tp_reducer=SimpleNamespace(enabled=False),
        prefill_chunk=1024,
        n_layers=len(layers),
        fused_candidates=True,
        device_token_feedback=True,
        device_sampling=True,
        spec_gumbel=True,
        spec_candidates=32,
    )


def _cycle(decode_fused=True):
    """GDN, GDN + PLE, GDN, attention: the layer pattern of a 4-layer stack in the slot layout."""
    ple = SimpleNamespace(use_tiled_conv=False)
    return [
        _layer(True, decode_fused),
        _layer(True, decode_fused, ple=ple),
        _layer(True, decode_fused),
        _layer(False, kv_dtype=ttnn.fp8_e4m3),
    ]


def test_active_config_reads_the_built_model(monkeypatch):
    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "abc1234567")
    config = rc.active_config(_model(_cycle()), traced=True)
    assert config == {
        "traced_decode": "on",
        "sample_on_device": "off",
        "layout": "slot",
        "slot_prefill_cache": "off",
        "slot_prefill_cache_c32": "off",
        "slot_prefill_cache_c32_lengths": "128,256,512,1024,1152,2048",
        "sparse_prefill": "off",
        "batch_post_combine": "off",
        "sparse_fabric2d": "off",
        "multicore_router": "off",
        "router": "topk",
        "fused_shared_expert": "off",
        "fused_hc": "off",
        "fused_hc_prefill": "off",
        "hc_read_v2": "n/a",
        "moe_decode_l1": "off",
        "moe_decode_glue": "off",
        "fused_router_tail": "off",
        "moe_expert_weights": "bf8",
        "moe_fused_ksum": "off",
        "moe_active_experts": "off",
        "moe_ksum_rm_weights": "off",
        "fused_projections": "off",
        "ngram_preload": "off",
        "ngram_lookup_ahead": "off",
        "fused_boundary": "off",
        "decode_matmul_configs": "off",
        "async_tp_reduce": "n/a",
        "gdn_decode_fused": "on",
        "gdn_conv_fused": "on",
        "gdn_norm_fused": "on",
        "gdn_dram_readers": "off",
        "gdn_state": "fp32",
        "tiled_ple": "off",
        "ple_tap_chain": "off",
        "fused_candidates": "on",
        "device_token_feedback": "on",
        "device_sampling": "on",
        "spec_gumbel": "on",
        "spec_candidates": 32,
        "kv_cache": "fp8_e4m3",
        "trace_region_mb": 700,
        "prefill_chunk": 1024,
        "max_seq_len": 204800,
        "layers": 4,
        "rope": "yarn(QWEN38_HF_OVERRIDES)",
        "yarn_range": "16-24",
        "tt_metal": "abc1234567",
    }
    assert rc.describe(config).startswith("Flash-Next config: traced_decode=on sample_on_device=off layout=slot ")
    plain = _model(_cycle())
    plain.args.rope = SimpleNamespace(rope_type="default", correction_range=None)
    assert rc.active_config(plain, traced=True)["yarn_range"] == "n/a"


def test_the_line_shows_the_mtp_heads_precision(monkeypatch):
    """With an MTP head loaded, the line carries its fuse arithmetic (from the built head), before tt_metal; without
    one the line has no such key."""
    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "abc1234567")
    model = _model(_cycle())
    assert "mtp_fuse" not in rc.active_config(model, traced=True)
    for fuse_compute, fuse in ((None, "default"), (object(), "hifi4")):
        model.mtp = SimpleNamespace(fuse_compute=fuse_compute)
        config = rc.active_config(model, traced=True)
        assert config["mtp_fuse"] == fuse
        assert list(config)[-2:] == ["mtp_fuse", "tt_metal"]
        assert config["verify_inputs"] == "n/a" and config["verify_gdn_cast_once"] == "off"  # a stand-in model
        assert config["verify_gdn_rows_scan"] == "off"


def test_the_line_shows_the_gdn_dram_readers(monkeypatch):
    """The readers per DRAM bank when the built GDN layers run DRAM-sharded projections."""
    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "abc1234567")
    model = _model(_cycle())
    model.args.gdn_dram_readers = 2
    for layer in model.layers:
        if layer.is_linear:
            layer.attention._dram_sharded = True
    assert rc.active_config(model, traced=True)["gdn_dram_readers"] == 2


@pytest.mark.parametrize("read_v2, shown", [(True, "on"), (False, "off")], ids=["on", "off"])
def test_the_line_shows_the_merged_read_where_the_fused_programs_run(monkeypatch, read_v2, shown):
    """hc_read_v2: the built hyper-connections' read_v2 where they run the fused programs (fused_hc on), n/a without
    them (the default line above)."""
    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "x")
    layers = _cycle()
    for layer in layers:
        layer.attn_hc = layer.mlp_hc = SimpleNamespace(fused=True, read_v2=read_v2)
    config = rc.active_config(_model(layers), traced=True)
    assert config["fused_hc"] == "on" and config["hc_read_v2"] == shown


def test_the_line_shows_the_router_the_layers_run(monkeypatch):
    """router: the expert selection the built MoE layers run (Qwen38MoE.router_path), not the switch; mixed when they
    differ. ngram_preload: on when the model started a preload (its progress is not part of the line)."""
    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "x")
    layers = _cycle()
    for layer in layers:
        layer.moe.cfg.multicore_router = True
        layer.moe.router_path = ROUTER_MULTICORE
    model = _model(layers)
    model.ngram_preload = SimpleNamespace(state=lambda: "loading")
    config = rc.active_config(model, traced=True)
    assert config["multicore_router"] == "on" and config["router"] == "multicore_topk16"
    assert config["ngram_preload"] == "on"
    layers[3].moe.router_path = ROUTER_TOPK
    assert rc.active_config(model, traced=True)["router"] == "mixed"


def test_router_path_follows_the_switch_and_the_selection():
    """The multicore router replaces the TopK over the logits; without norm_topk_prob the selection is over the
    probabilities, where it does not apply."""
    cfg = MoEConfig(hidden=64, n_experts=512, top_k=10, inter=32, shared_inter=128)
    assert router_path(cfg) == ROUTER_TOPK
    assert router_path(MoEConfig(**{**cfg.__dict__, "multicore_router": True})) == ROUTER_MULTICORE
    probs = MoEConfig(**{**cfg.__dict__, "multicore_router": True, "norm_topk_prob": False})
    assert router_path(probs) == ROUTER_TOPK_PROBS


def test_async_tp_reduce_is_for_the_row_layout_only(monkeypatch):
    """It runs only on a decode step of one token per mesh row: with one user per chip it would never run, so it is
    logged as not supported and left off there; the line says n/a for that layout."""
    warnings = []
    monkeypatch.setattr(rc.logger, "warning", lambda message, *a, **k: warnings.append(message))
    assert rc.check_async_tp_reduce(slot_users=None, enabled=True)
    assert not rc.check_async_tp_reduce(slot_users=True, enabled=False) and not warnings
    assert not rc.check_async_tp_reduce(slot_users=True, enabled=True)
    assert len(warnings) == 1 and "not supported with one user per chip" in warnings[0]
    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "x")
    row = _model(_cycle(), slots=False)
    row.async_tp_reducer.enabled = True
    assert rc.active_config(row, traced=False)["async_tp_reduce"] == "on"
    assert rc.active_config(row, traced=False)["fused_candidates"] == "n/a", "slot decode only"
    assert rc.active_config(row, traced=False)["device_token_feedback"] == "n/a", "slot decode only"


def test_a_layer_that_differs_shows_as_mixed(monkeypatch):
    """A test that switches one layer (e.g. decode_fused on a single GDN) is visible in the line."""
    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "x")
    layers = _cycle(decode_fused=True)
    layers[0].attention.decode_fused = False
    assert rc.active_config(_model(layers), traced=False)["gdn_decode_fused"] == "mixed"


def test_the_line_is_logged_again_only_when_it_changes(monkeypatch):
    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "x")
    lines = []
    monkeypatch.setattr(rc.logger, "info", lambda message, *a, **k: lines.append(message))
    model = _model(_cycle())
    rc.log_active_config(model, traced=True)
    rc.log_active_config(model, traced=True)
    rc.log_active_config(model, traced=False)
    assert len(lines) == 2 and "traced_decode=on" in lines[0] and "traced_decode=off" in lines[1]


def test_compare_lists_the_switches_that_differ():
    base = {"active_config": {"gdn_decode_fused": "off", "layers": 48, "tt_metal": "a"}}
    cand = {"active_config": {"gdn_decode_fused": "on", "layers": 48, "tt_metal": "b"}}
    assert config_diff(base, cand) == {"gdn_decode_fused": ("off", "on")}
    assert config_diff(base, base) == {}
    assert config_diff({}, cand) is None  # a run from before run_config


def test_repo_commit_outside_a_checkout_is_unknown(tmp_path):
    assert rc.repo_commit(None) == "unknown"
    assert rc.repo_commit(str(tmp_path)) == "unknown"
    assert rc.tt_metal_commit() != "unknown"  # this checkout


def test_compare_leaves_the_revisions_out_of_the_configuration_diff():
    """The revisions are compared apart (env.json), so they never show as a switch that differs."""
    base = {"active_config": {"layers": 48, "vllm_tt_plugin": "p1", "tt_inference_server": "s1", "tt_metal": "a"}}
    cand = {"active_config": {"layers": 48, "vllm_tt_plugin": "p2", "tt_inference_server": "s2", "tt_metal": "b"}}
    assert config_diff(base, cand) == {}


def _run(label, tt_metal, dirty=False, switches=None):
    """A loaded bench run (compare.load) with one configuration and the given switches in its active configuration."""
    env = {"repos": {"tt_metal": {"commit": tt_metal + "0" * 30, "dirty_files": ["M x.py"] if dirty else []}}}
    config = {"metrics": {}, "active_config": {"sparse_prefill": "off", "multicore_router": "off", **(switches or {})}}
    configs = {(4224, 32, "on"): config}
    return {"label": label, "commit": None, "revision": compare.revision(env, configs), "configs": configs}


def test_compare_says_what_differs_from_the_baseline():
    """Each variant gets one neutral line: a repeat, switches, code, or both; only both is flagged, since its change
    cannot be put on the switches alone. Only tt-metal is shown: the bench uses neither the plugin nor the server."""
    base = _run("main", "aaaaaaaaaa")
    variants = [
        _run("repeat", "aaaaaaaaaa"),
        _run("sparse", "aaaaaaaaaa", switches={"sparse_prefill": "on"}),
        _run("branch", "bbbbbbbbbb"),
        _run("branch+router", "bbbbbbbbbb", dirty=True, switches={"multicore_router": "on"}),
    ]
    md = compare.markdown(base, variants, compare.compare_runs(base, variants))
    assert "| main | aaaaaaaaaa |" in md and "| branch+router | bbbbbbbbbb+dirty |" in md
    assert "- repeat: same code and switches (a repeat" in md
    assert "- sparse: switches (sparse_prefill off -> on)" in md
    assert "- branch: tt-metal code (aaaaaaaaaa -> bbbbbbbbbb)\n" in md
    assert (
        "- branch+router: tt-metal code (aaaaaaaaaa -> bbbbbbbbbb+dirty) and switches (multicore_router off -> on)."
        in md
    )
    assert md.count("cannot be put on the switches alone") == 1
    assert "vllm_tt_plugin" not in md and "tt_inference_server" not in md


def test_a_run_without_env_json_takes_the_stored_tt_metal_commit():
    configs = {(128, 32, "on"): {"active_config": {"tt_metal": "abc1234567"}}}
    assert compare.revision({}, configs) == "abc1234567"
    assert compare.revision({}, {}) is None
    unknown = {"label": "old", "revision": None}
    assert compare.code_diff(unknown, unknown) == (None, None)  # unknown counts as differing


def test_the_fabric2d_switches():
    """The fabric-2D sparse MoE is on by default, reaches the MoE config through the args, and the payload override is
    read only when set."""
    assert {rc.SPARSE_FABRIC2D_ENV, rc.FABRIC_PAYLOAD_BYTES_ENV} <= set(rc.SWITCH_ENVS)
    args = SimpleNamespace()
    RunConfig.from_env({}).apply_to_args(args)
    assert args.moe_sparse_fabric2d
    RunConfig.from_env({rc.SPARSE_FABRIC2D_ENV: "0"}).apply_to_args(args)
    assert not args.moe_sparse_fabric2d
    assert rc.fabric_payload_bytes({}) is None
    assert rc.fabric_payload_bytes({rc.FABRIC_PAYLOAD_BYTES_ENV: "8704"}) == 8704


@pytest.mark.parametrize(
    "fp32, budget, why",
    [(True, 2048, None), (False, 2048, "bf16_gdn_state"), (True, 256, "qsa_budget"), (True, None, None)],
)
def test_row_split_unsupported(fp32, budget, why):
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

    model = SimpleNamespace(split_state_fp32=fp32, rows=8, _qsa_budget=lambda: budget)
    assert Qwen38FlashNextModel.row_split_unsupported(model) == why


def test_the_gdn_state_comes_from_the_allocated_state(monkeypatch):
    """Read from the GDN state tensors, not the environment: a variable changed after the model was built does not
    change the line; a model whose state is bf16 shows bf16."""
    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "x")
    model = _model(_cycle())
    monkeypatch.setenv(rc.GDN_STATE_BF16_ENV, "1")
    assert rc.active_config(model, traced=True)["gdn_state"] == "fp32"
    for layer in model.layers:
        if layer.is_linear:
            layer.attention._row_rec = SimpleNamespace(dtype=ttnn.bfloat16)
    assert rc.active_config(model, traced=True)["gdn_state"] == "bf16"
    row_layout = SimpleNamespace(decode_fused=True, rec_state=SimpleNamespace(dtype=ttnn.float32))
    assert rc._state_dtype(row_layout) == "fp32"


def test_the_line_shows_the_fused_projections_of_the_built_layers(monkeypatch):
    """fused_projections reads the layers: on when every GDN layer folds [qkv | z | a | b] and every attention layer
    runs the fused [q | k | v | gate] projection, mixed when they disagree."""
    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "abc1234567")
    layers = _cycle()
    for layer in layers:
        setattr(layer.attention, "_fuse_ab" if layer.is_linear else "_fused_qkv", True)
    assert rc.active_config(_model(layers), traced=True)["fused_projections"] == "on"
    next(l for l in layers if not l.is_linear).attention._fused_qkv = False
    assert rc.active_config(_model(layers), traced=True)["fused_projections"] == "mixed"


def test_fused_projections_reach_the_model_args():
    args = SimpleNamespace()
    RunConfig().apply_to_args(args)
    assert args.fused_input_proj is True  # the default
    RunConfig(fused_projections=False).apply_to_args(args)
    assert args.fused_input_proj is False


COSTS = ((128, 1.0), (1024, 2.0), (2048, 4.0), (4096, 8.0))


@pytest.mark.parametrize(
    "tokens, seconds",
    [
        (64, 1.0),  # below the table: its first point
        (128, 1.0),
        (576, 1.5),  # inside the first step: interpolated
        (1024, 2.0),
        (1025, 4.0),  # one token past the first step: a whole second pass
        (2048, 4.0),
        (3000, 6.0),  # rounded up to 3072, between 2048 and 4096
        (4096, 8.0),
        (8192, 16.0),  # past the table: the last two points extrapolate
    ],
)
def test_prefill_costs_interpolate_whole_passes(tokens, seconds):
    assert rc.interpolate_cost(COSTS, tokens, step=1024) == pytest.approx(seconds)


def test_extrapolation_past_the_table_is_never_below_linear():
    # Faster than linear (x^2 through (2, 4), (4, 16)): the power law, above the linear 28 at 6.
    assert rc._interpolate(((2, 4.0), (4, 16.0)), 6) == pytest.approx(36.0)
    # Slower than linear (x^0.5 through (4, 2), (16, 4)): the linear estimate, above the power law's 5.66 at 32.
    assert rc._interpolate(((4, 2.0), (16, 4.0)), 32) == pytest.approx(4.0 + 2.0 * 16 / 12)
    # A point at 0 has no power law: linear.
    assert rc._interpolate(((0, 1.0), (1000, 3.0)), 2000) == pytest.approx(5.0)
    # Inside the table nothing changes.
    assert rc._interpolate(((2, 4.0), (4, 16.0)), 3) == pytest.approx(10.0)


def test_the_measured_split_extrapolates_by_its_growth():
    """Past 256K the split grows as measured from 128K to 256K (x^1.4), not linearly: dearer, so a long resume is
    not given up for a split estimated too cheap."""
    split = lambda n: rc.PREFILL_PATH_COSTS.t_split(n, 8 * 2048)  # noqa: E731
    k = math.log(69.62 / 26.41) / math.log(2)
    assert split(524288) == pytest.approx(69.62 * 2**k)  # ~184 s
    assert split(524288) > 69.62 + (69.62 - 26.41) * 2  # the linear 156 s
    assert split(1048576) == pytest.approx(69.62 * 4**k)  # ~484 s


def test_resume_costs_are_linear_in_the_snapshot_position():
    costs = rc.PrefillPathCosts(resume=((0, ((1024, 1.0),)), (1000, ((1024, 3.0),))), split=((1024, 1.0),))
    assert costs.t_resume(0, 512, 1024) == pytest.approx(1.0)
    assert costs.t_resume(250, 512, 1024) == pytest.approx(1.5)
    assert costs.t_resume(2000, 512, 1024) == pytest.approx(5.0)  # past the positions: extrapolated


def test_measured_prefill_costs_choose_as_measured():
    """The Galaxy timings (2026-11-22). From a snapshot at 8K: up to one 1024-token pass left beats any row split; two
    passes lose to a split of up to 16K (one split step) but beat a 32K split. Deeper snapshots make every pass dearer:
    8K left after a snapshot at 128K resume in ~35 s, slower than the ~32 s split of the whole prompt; 2K left there
    resume in ~9 s. Past 128K a pass hardly gets dearer (2026-11-23): at ~200K, 8K left resume (~35 s) faster than a
    split (~53 s), 16K left do not."""
    costs = rc.PREFILL_PATH_COSTS
    resume = lambda position, left: costs.t_resume(position, left, 1024)
    split = lambda n: costs.t_split(n, 8 * 2048)
    assert resume(8192, 1024) < min(split(n) for n in (4096, 8192, 16384, 32768, 65536))
    assert split(16384) < resume(8192, 2048) < split(32768)
    assert resume(8192, 1100) == pytest.approx(resume(8192, 2048))
    assert split(16385) == pytest.approx(split(32768))
    assert resume(131072, 4096) == pytest.approx(17.90) and split(262144) == pytest.approx(69.62)
    assert resume(131072, 8192) > split(131072 + 8192)
    assert resume(131072, 2048) < split(131072 + 2048)
    assert resume(8192, 1024) < resume(65536, 1024) < resume(131072, 1024)
    assert resume(196608, 1024) == pytest.approx(4.83) and resume(262144, 1024) == pytest.approx(4.98)
    assert resume(196608, 8192) < split(196608 + 8192)
    assert resume(196608, 16384) > split(196608 + 16384)


def test_the_decode_matmul_configs_switch():
    """On by default; reaches the MoE config and the QSA indexer's args."""
    assert rc.DECODE_MATMUL_CONFIGS_ENV in rc.SWITCH_ENVS
    args = SimpleNamespace(
        dim=2560,
        moe_num_experts=512,
        moe_top_k=10,
        moe_intermediate_size=640,
        moe_shared_intermediate_size=640,
        moe_norm_topk_prob=True,
    )
    RunConfig.from_env({}).apply_to_args(args)
    assert MoEConfig.from_args(args).decode_matmul_configs and args.decode_matmul_configs
    RunConfig.from_env({rc.DECODE_MATMUL_CONFIGS_ENV: "0"}).apply_to_args(args)
    assert not MoEConfig.from_args(args).decode_matmul_configs and not args.decode_matmul_configs


@pytest.mark.parametrize("raw, expected", [("0", False), ("1", True)])
def test_batch_post_combine_reaches_model_args(raw, expected):
    from types import SimpleNamespace

    config = RunConfig.from_env({rc.BATCH_POST_COMBINE_ENV: raw})
    args = SimpleNamespace()
    config.apply_to_args(args)

    assert config.batch_post_combine is expected
    assert args.moe_batch_post_combine is expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("128", (128,)),
        ("2048,128", (128, 2048)),
        ("512,128,512", (128, 512)),
        ("128, 256, 1152", (128, 256, 1152)),
        (
            "128,256,512,1024,1152,2048",
            (128, 256, 512, 1024, 1152, 2048),
        ),
    ],
)
def test_c32_prefill_cache_lengths(raw, expected):
    config = RunConfig.from_env(
        {
            rc.SLOT_PREFILL_CACHE_C32_ENV: "1",
            rc.SLOT_PREFILL_CACHE_C32_LENGTHS_ENV: raw,
        }
    )

    assert config.slot_prefill_cache_c32
    assert config.slot_prefill_cache_c32_lengths == expected
    assert config.as_dict()["slot_prefill_cache_c32_lengths"] == expected


@pytest.mark.parametrize(
    "raw",
    ["", "abc", "129", "4096", "-128", "128,", "128,,256"],
)
def test_invalid_c32_prefill_cache_lengths(raw, expect_error):
    with expect_error(ValueError, rc.SLOT_PREFILL_CACHE_C32_LENGTHS_ENV):
        RunConfig.from_env({rc.SLOT_PREFILL_CACHE_C32_LENGTHS_ENV: raw})


def test_c32_prefill_cache_configuration_is_stable(monkeypatch):
    monkeypatch.setenv(rc.SLOT_PREFILL_CACHE_C32_ENV, "1")
    monkeypatch.setenv(rc.SLOT_PREFILL_CACHE_C32_LENGTHS_ENV, "128,256")

    config = RunConfig.from_env()

    monkeypatch.setenv(rc.SLOT_PREFILL_CACHE_C32_ENV, "0")
    monkeypatch.setenv(rc.SLOT_PREFILL_CACHE_C32_LENGTHS_ENV, "2048")

    assert config.slot_prefill_cache_c32
    assert config.slot_prefill_cache_c32_lengths == (128, 256)

    updated = RunConfig.from_env()

    assert not updated.slot_prefill_cache_c32
    assert updated.slot_prefill_cache_c32_lengths == (2048,)


def test_active_config_reports_c32_prefill_cache(monkeypatch):
    monkeypatch.setattr(rc, "tt_metal_commit", lambda: "x")

    model = _model(_cycle())
    model.slot_prefill_cache_enabled = True
    model.slot_prefill_cache_c32 = True
    model.slot_prefill_cache_c32_lengths = (128, 512, 2048)

    # Changing the environment must not change the built model.
    monkeypatch.setenv(rc.SLOT_PREFILL_CACHE_C32_ENV, "0")
    monkeypatch.setenv(rc.SLOT_PREFILL_CACHE_C32_LENGTHS_ENV, "256")

    config = rc.active_config(model, traced=True)

    assert config["slot_prefill_cache"] == "on"
    assert config["slot_prefill_cache_c32"] == "on"
    assert config["slot_prefill_cache_c32_lengths"] == "128,512,2048"
