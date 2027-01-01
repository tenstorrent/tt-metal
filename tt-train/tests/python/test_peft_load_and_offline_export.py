# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``ttml.formats.peft.load_peft``, ``peft_to_lora``, and ``export_peft_from_checkpoint``
(host/device-free, multi-rank loopback, and device round-trips)."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ml_dtypes
import numpy as np
import pytest

import ttml.distributed_checkpointing as dcp
import ttnn
from dcp_test_helpers import make_fake_dcp_entry, make_fake_tensor_info, stub_canonical_model
from llama_safetensors_helpers import (
    MODEL_HEAD_DIM,
    N_HEADS,
    N_KV_HEADS,
    assert_same_tensors,
    e2e_config,
    hf_llama,
    hf_tensors,
    write_hf_checkpoint,
)
from lora_test_helpers import (
    PEFT_TEST_RANK as RANK,
    PEFT_TEST_SEQ as SEQ,
    PEFT_TEST_TARGETS as TARGETS,
    assert_same_adapter_dir,
    block_diagonal_mask,
    build_test_llama as _llama,
    make_fake_lora_module as _fake_lora_module,
    make_qkv_layer as _qkv_layer,
    randomize_adapters,
    small_llama_spec as _small_llama_spec,
)
from thread_ranks import run_ranks
from ttml.formats import FormatSpec, RopePermute, TensorRef, WeightRule, apply_to_ttml
from ttml.formats.peft import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    LoraLayer,
    adapter_config,
    export_peft,
    export_peft_from_checkpoint,
    load_peft,
    lora_layers,
    lora_targets,
    lora_to_peft,
    peft_keys,
    peft_to_lora,
)
from ttml.formats.peft._spec import _check_config, _normalize_peft_key_map
from ttml.formats.peft._writer import _write_adapter_validated
from ttml.modules import LoraBlocks, LoraConfig, LoraModel


def _write_test_adapter(layers, arrays, config, out_dir, dtype=np.float32):
    out_dir.mkdir(parents=True, exist_ok=True)
    return _write_adapter_validated(layers, arrays, config, out_dir, out_dir.resolve(), np.dtype(dtype))


def _write_raw_adapter(out_dir: Path, config_text: str, tensors: dict[str, np.ndarray]) -> Path:
    from safetensors.numpy import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ADAPTER_CONFIG_NAME).write_text(config_text, encoding="utf-8")
    save_file(tensors, str(out_dir / ADAPTER_WEIGHTS_NAME))
    return out_dir


def test_peft_to_lora_round_trips_and_validates_shared_a_and_inputs(expect_error):
    rng = np.random.default_rng(0)
    layer = _qkv_layer(adapted=(True, False, True))
    a = rng.standard_normal((2 * RANK, 6)).astype(np.float32)
    b = rng.standard_normal((32, RANK)).astype(np.float32)
    b[16:24] = 0.0
    tensors = lora_to_peft(a, b, layer)
    back_a, back_b = peft_to_lora(tensors, layer)
    np.testing.assert_array_equal(back_a, a)
    np.testing.assert_array_equal(back_b, b)

    # Shared-A round-trips when equal and refuses divergent A per projection.
    shared = _qkv_layer(shared=True)
    a_s = rng.standard_normal((RANK, 6)).astype(np.float32)
    b_s = rng.standard_normal((32, RANK)).astype(np.float32)
    shared_tensors = lora_to_peft(a_s, b_s, shared)
    back_as, back_bs = peft_to_lora(shared_tensors, shared)
    np.testing.assert_array_equal(back_as, a_s)
    np.testing.assert_array_equal(back_bs, b_s)
    shared_tensors[peft_keys("m.v_proj.weight")[0]] = shared_tensors[peft_keys("m.v_proj.weight")[0]] + 1.0
    with expect_error(ValueError, "a different A per projection"):
        peft_to_lora(shared_tensors, shared)

    # Dtype, shape, and key normalization guards (including unprefixed & mixed keys).
    key_a, key_b = peft_keys("m.q_proj.weight")
    single = _qkv_layer(adapted=(True, False, False))
    for bad_dtype in (np.int32, np.bool_, np.float64):
        with expect_error(ValueError, "expected a"):
            peft_to_lora(
                {key_a: np.zeros((RANK, 6), dtype=bad_dtype), key_b: np.zeros((16, RANK), dtype=np.float32)},
                single,
            )
    with expect_error(ValueError, "has shape"):
        peft_to_lora(
            {key_a: np.zeros((RANK, 99), dtype=np.float32), key_b: np.zeros((16, RANK), dtype=np.float32)},
            single,
        )
    assert _normalize_peft_key_map(["m.q_proj.lora_A.weight", key_b]) == {
        key_a: "m.q_proj.lora_A.weight",
        key_b: key_b,
    }
    with expect_error(ValueError, "collides"):
        _normalize_peft_key_map(["m.q_proj.lora_A.weight", key_a])
    with expect_error(ValueError, "non-empty"):
        _normalize_peft_key_map([""])


def test_peft_to_lora_and_load_peft_match_peft_merge_and_unload_on_host(tmp_path, monkeypatch):
    """Host-only check against real ``peft`` + ``transformers``: ``peft.get_peft_model`` -> ``save_pretrained`` ->
    ``load_peft`` (including ``LoraBlocks`` / partial ``adapted``) produces the exact same effective TTML weights as
    ``merge_and_unload()``."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft_lib = pytest.importorskip("peft")
    from safetensors.numpy import load_file

    torch.manual_seed(0)
    hf_cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    hf_model = transformers.LlamaForCausalLM(hf_cfg).eval()
    base_state = {k: v.detach().cpu().numpy().copy() for k, v in hf_model.state_dict().items()}

    targets = ["q_proj", "v_proj", "o_proj", "gate_proj"]
    peft_cfg = peft_lib.LoraConfig(r=RANK, lora_alpha=8, target_modules=targets, bias="none", task_type="CAUSAL_LM")
    peft_model = peft_lib.get_peft_model(hf_model, peft_cfg)
    rng = np.random.default_rng(42)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.from_numpy(rng.standard_normal(tuple(param.shape)).astype(np.float32) * 0.1))

    adapter_dir = tmp_path / "peft_adapter"
    peft_model.save_pretrained(adapter_dir)
    merged = peft_model.merge_and_unload()
    merged_state = {k: v.detach().cpu().numpy() for k, v in merged.state_dict().items()}

    spec = _small_llama_spec()
    peft_tensors = load_file(str(adapter_dir / ADAPTER_WEIGHTS_NAME))
    scaling = 8.0 / RANK

    # Build a host stub model whose LoRA layers match the real peft adapter (including fused LoraBlocks).
    layers: list[LoraLayer] = []
    params: dict[str, object] = {}
    named_mods: list[tuple[str, object]] = []
    param_shapes: dict[str, tuple[int, ...]] = {}
    for rule in spec.rules:
        if len(rule.ttml.tensors) != 1:
            continue
        adapted = tuple(ref.name.removesuffix(".weight").rsplit(".", 1)[-1] in targets for ref in rule.target.tensors)
        if not any(adapted):
            continue
        key = rule.ttml.tensors[0].name
        rel_prefix = key.split("/", 1)[1][: -len("/weight")]
        prefix = f"LoraModel/model/{rel_prefix}"
        rows = tuple(ref.shape[0] for ref in rule.target.tensors)
        in_features = rule.target.tensors[0].shape[1]
        shared = len(rule.target.tensors) == 1
        a_rows = RANK if shared else sum(adapted) * RANK
        blocks = None if shared else LoraBlocks(rows, adapted)
        mod = _fake_lora_module(
            (1, 1, a_rows, in_features), (1, 1, sum(rows), RANK), rank=RANK, scaling=scaling, blocks=blocks
        )
        a_name, b_name = f"{prefix}/lora_A", f"{prefix}/lora_B"
        params[a_name] = mod.lora_A.tensor
        params[b_name] = mod.lora_B.tensor
        param_shapes[a_name] = (1, 1, a_rows, in_features)
        param_shapes[b_name] = (1, 1, sum(rows), RANK)
        named_mods.append(("model." + rel_prefix.replace("/", "."), mod))
        layers.append(LoraLayer(a_name, b_name, rule, adapted, shared, RANK, scaling))

    assert len(layers) == 6
    stub = stub_canonical_model(
        monkeypatch,
        param_shapes=param_shapes,
        dtypes={name: "F32" for name in param_shapes},
        has_hf_spec=False,
    )
    fake_model = SimpleNamespace(parameters=lambda: params, named_modules=lambda: named_mods)
    load_peft(fake_model, spec, adapter_dir)
    assert stub.reshard_calls == [1] and not stub.cached_shards

    for layer in layers:
        a = stub.placed[layer.a].reshape(param_shapes[layer.a][-2:])
        b = stub.placed[layer.b].reshape(param_shapes[layer.b][-2:])
        for k, v in lora_to_peft(a, b, layer).items():
            np.testing.assert_array_equal(v, peft_tensors[k], err_msg=k)

        key = layer.rule.ttml.tensors[0].name
        w_base = apply_to_ttml({ref.name: base_state[ref.name] for ref in layer.rule.target.tensors}, layer.rule)[key]
        w_merged = apply_to_ttml({ref.name: merged_state[ref.name] for ref in layer.rule.target.tensors}, layer.rule)[
            key
        ]
        if layer.shared_a:
            w_lora = w_base + scaling * (b @ a)
        else:
            rows = tuple(ref.shape[0] for ref in layer.rule.target.tensors)
            b_bd = np.tile(b, (1, sum(layer.adapted))) * block_diagonal_mask(rows, layer.adapted, RANK)
            w_lora = w_base + scaling * (b_bd @ a)
        assert np.linalg.norm(w_merged - w_base) > 1e-3, f"{key}: premise"
        np.testing.assert_allclose(w_lora, w_merged, rtol=1e-5, atol=1e-5, err_msg=key)


def test_check_config_accepts_valid_and_inert_metadata():
    layer = _qkv_layer()
    valid = adapter_config([layer], "base")
    _check_config(valid, [layer], "base")
    for inert_init in (True, False, None, "gaussian", "orthogonal"):
        _check_config({**valid, "init_lora_weights": inert_init}, [layer], None)
    _check_config(
        {
            **valid,
            "peft_version": "0.19.1",
            "auto_mapping": {"base_model_class": "LlamaForCausalLM"},
            "qalora_group_size": 16,
            "use_qalora": False,
        },
        [layer],
        None,
    )
    r5_layer = _qkv_layer(rank=5, scaling=10.0 / math.sqrt(5))
    _check_config(adapter_config([r5_layer], "base", use_rslora=True), [r5_layer], "base")


@pytest.mark.parametrize(
    "cfg_override, base_model, rank, exc, pattern",
    [
        (["not", "a", "dict"], None, RANK, ValueError, "JSON object"),
        ({"peft_type": "IA3"}, None, RANK, ValueError, "peft_type"),
        ({"bias": "all"}, None, RANK, ValueError, "trained biases"),
        ({"r": None}, None, RANK, ValueError, "must specify 'r' and 'lora_alpha'"),
        ({"r": 10**400}, None, 10**400, ValueError, "too large to compute scaling"),
        ({"r": 10**400, "use_rslora": True}, None, 10**400, ValueError, "too large to compute scaling"),
        ({"r": RANK + 1}, None, RANK, ValueError, "rank"),
        ({"lora_alpha": 16}, None, RANK, ValueError, "scaling"),
        ({"lora_alpha": True}, None, RANK, TypeError, "finite real number"),
        ({"lora_alpha": float("inf")}, None, RANK, ValueError, "finite"),
        ({"use_rslora": "false"}, None, RANK, ValueError, "use_rslora"),
        ({}, "other-base", RANK, ValueError, "is for 'base'"),
        ({"init_lora_weights": "pissa"}, None, RANK, ValueError, "init_lora_weights"),
        ({"init_lora_weights": "pissa_niter_4"}, None, RANK, ValueError, "init_lora_weights"),
        ({"init_lora_weights": "olora"}, None, RANK, ValueError, "init_lora_weights"),
        ({"init_lora_weights": "corda"}, None, RANK, ValueError, "init_lora_weights"),
        ({"init_lora_weights": "eva"}, None, RANK, ValueError, "init_lora_weights"),
        ({"init_lora_weights": "loftq"}, None, RANK, ValueError, "init_lora_weights"),
        ({"init_lora_weights": "loftq_4bit"}, None, RANK, ValueError, "init_lora_weights"),
    ],
    ids=[
        "non_object",
        "bad_peft_type",
        "trained_biases",
        "missing_r",
        "huge_rank",
        "huge_rank_rslora",
        "rank_mismatch",
        "scaling_mismatch",
        "bool_alpha",
        "inf_alpha",
        "str_rslora",
        "base_mismatch",
        "init_pissa",
        "init_pissa_niter",
        "init_olora",
        "init_corda",
        "init_eva",
        "init_loftq",
        "init_loftq_4bit",
    ],
)
def test_check_config_rejects_malformed_fields(cfg_override, base_model, rank, exc, pattern, expect_error):
    layer = _qkv_layer(rank=rank, scaling=1.0 if rank > RANK else 2.0)
    valid = adapter_config([_qkv_layer()], "base")
    if isinstance(cfg_override, dict):
        cfg = {k: v for k, v in {**valid, **cfg_override}.items() if not (k == "r" and v is None)}
    else:
        cfg = cfg_override
    with expect_error(exc, pattern):
        _check_config(cfg, [layer], base_model)


@pytest.mark.parametrize(
    "bad_field",
    [
        {"use_dora": True},
        {"use_qalora": True},
        {"fan_in_fan_out": True},
        {"rank_pattern": {"q_proj": 8}},
        {"alpha_pattern": {"q_proj": 16}},
        {"modules_to_save": ["lm_head"]},
        {"alora_invocation_tokens": [1, 2, 3]},
        {"lora_bias": True},
        {"loftq_config": {"loftq_bits": 4}},
        {"corda_config": {"method": "kpm"}},
        {"eva_config": {"rho": 2.0}},
        {"arrow_config": {"top_k": 2}},
        {"use_bdlora": True},
        {"trainable_token_indices": [0, 1]},
        {"future_unsupported_peft_flag": True},
    ],
    ids=lambda d: next(iter(d)),
)
def test_check_config_rejects_unsupported_peft_flags(bad_field, expect_error):
    layer = _qkv_layer()
    valid = adapter_config([layer], "base")
    with expect_error(ValueError, "support"):
        _check_config({**valid, **bad_field}, [layer], None)


# ── Host: load_peft validation, single-pass I/O, and FSDP atomicity via real assign_canonical_stream ──


@pytest.fixture
def peft_load_env(tmp_path, monkeypatch):
    spec = _small_llama_spec()
    qkv_rule = next(r for r in spec.rules if r.ttml.tensors[0].name.endswith("blocks/0/attention/qkv_linear/weight"))
    layer = LoraLayer(
        "LoraModel/model/blocks/0/attention/qkv_linear/lora_A",
        "LoraModel/model/blocks/0/attention/qkv_linear/lora_B",
        qkv_rule,
        (True, True, True),
        True,
        RANK,
        2.0,
    )
    # Distinct values representable exactly in both BF16 and FP16 so RopePermute & dtype fidelity are truly tested.
    rng = np.random.default_rng(17)
    a_arr = rng.integers(-8, 8, (RANK, 64)).astype(np.float32) * 0.125
    b_arr = rng.integers(-8, 8, (128, RANK)).astype(np.float32) * 0.125
    cfg = adapter_config([layer], "base", spec=spec)
    adapter_dir = _write_test_adapter([layer], {layer.a: a_arr, layer.b: b_arr}, cfg, tmp_path / "adapter")
    peft_dict = lora_to_peft(a_arr, b_arr, layer)

    mod = _fake_lora_module((1, 1, RANK, 64), (1, 1, 128, RANK))
    fake_model = SimpleNamespace(
        parameters=lambda: {layer.a: mod.lora_A.tensor, layer.b: mod.lora_B.tensor},
        named_modules=lambda: [("model.blocks.0.attention.qkv_linear", mod)],
    )

    def wire_stub(*, a_dtype: str = "BF16", b_dtype: str = "BF16", b_tp_split=None, b_transform=None):
        tp_splits = {layer.b: b_tp_split} if b_tp_split is not None else None
        transforms = {layer.b: b_transform} if b_transform is not None else None
        return stub_canonical_model(
            monkeypatch,
            param_shapes={layer.a: (1, 1, RANK, 64), layer.b: (1, 1, 128, RANK)},
            dtypes={layer.a: a_dtype, layer.b: b_dtype},
            tp_splits=tp_splits,
            transforms=transforms,
            has_hf_spec=False,
        )

    return SimpleNamespace(
        spec=spec,
        layer=layer,
        a_arr=a_arr,
        b_arr=b_arr,
        cfg=cfg,
        cfg_json=json.dumps(cfg),
        adapter_dir=adapter_dir,
        peft_dict=peft_dict,
        fake_model=fake_model,
        wire_stub=wire_stub,
    )


@pytest.mark.parametrize(
    "kind, exc, pattern",
    [
        ("bad_spec", TypeError, "spec must be a FormatSpec"),
        ("bool_base", TypeError, "base_model_name_or_path must be a str"),
        ("blank_base", ValueError, "base_model_name_or_path must be a non-empty string"),
        ("missing_dir", FileNotFoundError, "does not exist"),
        ("not_dir", NotADirectoryError, "not a directory"),
        ("no_cfg", FileNotFoundError, ADAPTER_CONFIG_NAME),
        ("broken_symlink", FileNotFoundError, "Broken PEFT adapter symlink"),
    ],
    ids=["bad_spec", "bool_base", "blank_base", "missing_dir", "not_dir", "no_cfg", "broken_symlink"],
)
def test_load_peft_rejects_bad_args_and_paths_before_reshard(tmp_path, peft_load_env, kind, exc, pattern, expect_error):
    env = peft_load_env
    stub = env.wire_stub()
    spec: Any = "not_a_spec" if kind == "bad_spec" else env.spec
    base: Any = True if kind == "bool_base" else ("" if kind == "blank_base" else "base")
    path = env.adapter_dir
    if kind == "missing_dir":
        path = tmp_path / "missing"
    elif kind == "not_dir":
        path = tmp_path / "a_file"
        path.write_text("hi", encoding="utf-8")
    elif kind == "no_cfg":
        path = tmp_path / "no_cfg"
        path.mkdir()
    elif kind == "broken_symlink":
        path = tmp_path / "broken_sym"
        path.mkdir()
        (path / ADAPTER_CONFIG_NAME).symlink_to(tmp_path / "dangling")

    with expect_error(exc, pattern):
        load_peft(env.fake_model, spec, path, base_model_name_or_path=base)
    assert stub.reshard_calls == [0] and stub.cached_shards and not stub.placed


@pytest.mark.parametrize(
    "case, msg",
    [
        ("missing_key", "missing"),
        ("extra_key", "unexpected"),
        ("bad_shape", "shape"),
        ("nan_cfg", "non-standard JSON constant"),
        ("f64", "stored as F64"),
        ("div_a", "a different A per projection"),
    ],
    ids=["missing_key", "extra_key", "bad_shape", "nan_cfg", "f64", "div_a"],
)
def test_load_peft_rejects_bad_adapter_contents_before_reshard(tmp_path, peft_load_env, case, msg, expect_error):
    env = peft_load_env
    stub = env.wire_stub()
    first_k = next(iter(env.peft_dict))
    v_a_key = peft_keys("model.layers.0.self_attn.v_proj.weight")[0]
    cfg_text = '{"peft_type": "LORA", "r": 4, "lora_alpha": NaN}' if case == "nan_cfg" else env.cfg_json
    tensors = {
        "missing_key": dict(list(env.peft_dict.items())[:-1]),
        "extra_key": {**env.peft_dict, "base_model.model.extra.lora_A.weight": env.a_arr},
        "bad_shape": {**env.peft_dict, first_k: np.zeros((RANK, 32), dtype=np.float32)},
        "nan_cfg": env.peft_dict,
        "f64": {**env.peft_dict, first_k: env.peft_dict[first_k].astype(np.float64)},
        "div_a": {**env.peft_dict, v_a_key: env.peft_dict[v_a_key] + 1.0},
    }[case]
    bad_dir = _write_raw_adapter(tmp_path / case, cfg_text, tensors)
    with expect_error(ValueError, msg):
        load_peft(env.fake_model, env.spec, bad_dir, base_model_name_or_path="base")
    assert stub.reshard_calls == [0] and stub.cached_shards and not stub.placed


def test_load_peft_rejects_bad_model_layout_and_dtype_after_reshard_without_writes(peft_load_env, expect_error):
    env = peft_load_env

    stub_layout = env.wire_stub(b_tp_split=(1, 1, 2, 1), b_transform=dcp.fused_segments(2, (32, 64, 32), 2))
    with expect_error(ValueError, "disagree"):
        load_peft(env.fake_model, env.spec, env.adapter_dir, base_model_name_or_path="base")
    assert stub_layout.reshard_calls == [1] and stub_layout.cached_shards and not stub_layout.placed

    stub_dtype = env.wire_stub(a_dtype="BF16", b_dtype="I32")
    with expect_error(ValueError, "supports BF16, F32"):
        load_peft(env.fake_model, env.spec, env.adapter_dir, base_model_name_or_path="base")
    assert stub_dtype.reshard_calls == [1] and stub_dtype.cached_shards and not stub_dtype.placed


@pytest.mark.parametrize(
    ("tag", "dt", "strip_prefix"),
    [
        ("unprefixed_f32", np.float32, True),
        ("bf16", ml_dtypes.bfloat16, False),
        ("f16", np.float16, False),
    ],
)
def test_load_peft_loads_unprefixed_and_all_float_dtypes_in_single_pass(
    tmp_path, monkeypatch, peft_load_env, tag, dt, strip_prefix
):
    import safetensors

    env = peft_load_env
    out_tensors = {
        (k.removeprefix("base_model.model.") if strip_prefix else k): v.astype(dt) for k, v in env.peft_dict.items()
    }
    sub = _write_raw_adapter(tmp_path / f"ok_{tag}", env.cfg_json, out_tensors)

    read_counts: dict[str, int] = {}
    real_safe_open = safetensors.safe_open

    class _CountingHandle:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def keys(self):
            return self._inner.keys()

        def get_slice(self, key):
            return self._inner.get_slice(key)

        def get_tensor(self, key):
            read_counts[key] = read_counts.get(key, 0) + 1
            return self._inner.get_tensor(key)

    stub = env.wire_stub(a_dtype="BF16", b_dtype="BF16")
    with monkeypatch.context() as mp:
        mp.setattr(safetensors, "safe_open", lambda p, **kw: _CountingHandle(real_safe_open(p, **kw)))
        load_peft(env.fake_model, env.spec, sub, base_model_name_or_path="base", ranks=[0])

    assert stub.reshard_calls == [1] and not stub.cached_shards
    assert read_counts == {k: 1 for k in out_tensors}, f"expected single read per tensor, got {read_counts}"
    assert stub.placed[env.layer.a].shape == (1, 1, RANK, 64) and stub.placed[env.layer.a].dtype == ml_dtypes.bfloat16
    assert stub.placed[env.layer.b].shape == (1, 1, 128, RANK) and stub.placed[env.layer.b].dtype == ml_dtypes.bfloat16
    np.testing.assert_array_equal(stub.placed[env.layer.a].astype(np.float32).reshape(RANK, 64), env.a_arr)
    np.testing.assert_array_equal(stub.placed[env.layer.b].astype(np.float32).reshape(128, RANK), env.b_arr)


def test_load_peft_enforces_finiteness_before_reshard_and_bf16_overflow_before_writes(
    tmp_path, peft_load_env, expect_error
):
    env = peft_load_env
    bad_b_key = peft_keys("model.layers.0.self_attn.v_proj.weight")[1]

    # Finite A + NaN B fails in prepare() before FSDP resharding or writes.
    bad_b_arr = env.peft_dict[bad_b_key].copy()
    bad_b_arr[0, 0] = np.nan
    nan_b_dir = _write_raw_adapter(tmp_path / "nan_b", env.cfg_json, {**env.peft_dict, bad_b_key: bad_b_arr})
    stub_nan = env.wire_stub(a_dtype="BF16", b_dtype="BF16")
    with expect_error(ValueError, "non-finite"):
        load_peft(env.fake_model, env.spec, nan_b_dir, base_model_name_or_path="base")
    assert stub_nan.reshard_calls == [0] and stub_nan.cached_shards and not stub_nan.placed

    # F32 -> BF16 overflow on key_b fails in validate_model after resharding, before clearing _cached_shards or writing.
    ovf_b = env.peft_dict[bad_b_key].copy()
    ovf_b[0, 0] = np.float32(3.4e38)
    ovf_dir = _write_raw_adapter(tmp_path / "bf16_ovf", env.cfg_json, {**env.peft_dict, bad_b_key: ovf_b})
    stub_ovf_b = env.wire_stub(a_dtype="BF16", b_dtype="BF16")
    with expect_error(ValueError, "overflows to non-finite"):
        load_peft(env.fake_model, env.spec, ovf_dir, base_model_name_or_path="base")
    assert stub_ovf_b.reshard_calls == [1] and stub_ovf_b.cached_shards and not stub_ovf_b.placed

    # The exact same 3.4e38 F32 adapter succeeds when the model's parameters are F32.
    stub_f32 = env.wire_stub(a_dtype="F32", b_dtype="F32")
    load_peft(env.fake_model, env.spec, ovf_dir, base_model_name_or_path="base")
    assert stub_f32.reshard_calls == [1] and not stub_f32.cached_shards
    assert stub_f32.placed[env.layer.b].reshape(128, RANK)[96, 0] == np.float32(3.4e38)

    # Overflow on key_a also refuses BF16 target before clearing _cached_shards or writing.
    ovf_a = env.a_arr.copy()
    ovf_a[0, 0] = np.float32(3.4e38)
    ovf_a_dir = _write_raw_adapter(tmp_path / "bf16_ovf_a", env.cfg_json, lora_to_peft(ovf_a, env.b_arr, env.layer))
    stub_ovf_a = env.wire_stub(a_dtype="BF16", b_dtype="BF16")
    with expect_error(ValueError, "overflows to non-finite"):
        load_peft(env.fake_model, env.spec, ovf_a_dir, base_model_name_or_path="base")
    assert stub_ovf_a.reshard_calls == [1] and stub_ovf_a.cached_shards and not stub_ovf_a.placed


# ── Host: multi-rank loopback agreement and two-phase FSDP atomicity ──


@pytest.fixture
def multirank_peft_env(tmp_path, monkeypatch):
    from ttml.distributed_checkpointing import _canonical as canonical_mod
    from ttml.distributed_checkpointing._coordinator import Group, LoopbackTransport
    from ttml.distributed_checkpointing._state_dict import LiveTensor

    spec_a = _small_llama_spec(num_hidden_layers=1)
    qkv_rule_a = next(
        r for r in spec_a.rules if r.ttml.tensors[0].name.endswith("blocks/0/attention/qkv_linear/weight")
    )
    qkv_rule_b = WeightRule.fuse(
        qkv_rule_a.ttml.tensors[0].name,
        tuple(
            TensorRef(ref.name, ref.shape, (RopePermute(4),) if ref.transforms else ())
            for ref in qkv_rule_a.target.tensors
        ),
    )
    spec_b = FormatSpec(tuple(qkv_rule_b if r is qkv_rule_a else r for r in spec_a.rules))

    layer = LoraLayer(
        "LoraModel/model/blocks/0/attention/qkv_linear/lora_A",
        "LoraModel/model/blocks/0/attention/qkv_linear/lora_B",
        qkv_rule_a,
        (True, True, True),
        True,
        RANK,
        2.0,
    )
    a_arr = np.ones((RANK, 64), dtype=np.float32)
    b_arr = np.ones((128, RANK), dtype=np.float32)
    adapter_dir = _write_test_adapter(
        [layer], {layer.a: a_arr, layer.b: b_arr}, adapter_config([layer], "base", spec=spec_a), tmp_path / "adapter"
    )
    adapter_dir_alt = _write_test_adapter(
        [layer],
        {layer.a: np.full((RANK, 64), 2.0, dtype=np.float32), layer.b: b_arr},
        adapter_config([layer], "base", spec=spec_a),
        tmp_path / "adapter_alt",
    )

    mod = _fake_lora_module((1, 1, RANK, 64), (1, 1, 128, RANK))
    fake_model = SimpleNamespace(
        parameters=lambda: {layer.a: mod.lora_A.tensor, layer.b: mod.lora_B.tensor},
        named_modules=lambda: [("model.blocks.0.attention.qkv_linear", mod)],
    )
    fake_live = [
        LiveTensor(
            key=f"model/{n}",
            tensor=None,
            info=make_fake_tensor_info(n, shape, dtype="BF16"),
            fused_name=False,
        )
        for n, shape in ((layer.a, (1, 1, RANK, 64)), (layer.b, (1, 1, 128, RANK)))
    ]

    tls = threading.local()
    reshards = [0, 0]
    placed = [0, 0]
    fsdp_states = [SimpleNamespace(_cached_shards={"s": object()}), SimpleNamespace(_cached_shards={"s": object()})]

    stub_canonical_model(
        monkeypatch,
        live_tensors=fake_live,
        has_hf_spec=False,
        place_fn=lambda *_a, **_kw: placed.__setitem__(tls.rank, placed[tls.rank] + 1),
    )
    monkeypatch.setattr(
        canonical_mod,
        "current_group",
        lambda ranks=None: (
            Group(LoopbackTransport(tls.rank), (tls.rank,), tls.group.size) if ranks == [tls.rank] else tls.group
        ),
    )
    monkeypatch.setattr(canonical_mod, "mesh_holding", lambda: (0, 1, 1))

    def _reshard(_m):
        reshards[tls.rank] += 1
        return [fsdp_states[tls.rank]]

    monkeypatch.setattr(canonical_mod, "reshard_fsdp_modules", _reshard)

    def reset():
        reshards[:] = [0, 0]
        placed[:] = [0, 0]
        for state in fsdp_states:
            state._cached_shards = {"s": object()}

    def run(specs, dirs, *, ranks=None, base_models=("base", "base")):
        reset()

        def body(group, _fake):
            tls.rank = group.rank
            tls.group = group
            return load_peft(
                fake_model,
                specs[group.rank],
                dirs[group.rank],
                base_model_name_or_path=base_models[group.rank],
                ranks=ranks,
            )

        return run_ranks(2, body)

    return SimpleNamespace(
        spec_a=spec_a,
        spec_b=spec_b,
        adapter_dir=adapter_dir,
        adapter_dir_alt=adapter_dir_alt,
        fake_model=fake_model,
        tls=tls,
        reshards=reshards,
        placed=placed,
        fsdp_states=fsdp_states,
        reset=reset,
        run=run,
    )


def test_load_peft_multirank_happy_path_and_rank_subset(multirank_peft_env):
    env = multirank_peft_env

    _, ok_err = env.run([env.spec_a, env.spec_a], [env.adapter_dir, env.adapter_dir])
    assert not ok_err and env.reshards == [1, 1] and env.placed == [2, 2]
    assert all(not state._cached_shards for state in env.fsdp_states)

    env.reset()

    def rank0_only(group, _fake):
        env.tls.rank = group.rank
        env.tls.group = group
        if group.rank == 0:
            load_peft(env.fake_model, env.spec_a, env.adapter_dir, base_model_name_or_path="base", ranks=[0])

    _, r0_err = run_ranks(2, rank0_only)
    assert not r0_err and env.reshards == [1, 0] and env.placed == [2, 0]
    assert not env.fsdp_states[0]._cached_shards and env.fsdp_states[1]._cached_shards


def test_load_peft_multirank_catches_spec_path_and_same_path_byte_disagreement(
    tmp_path, monkeypatch, multirank_peft_env
):
    import safetensors

    env = multirank_peft_env

    _, dis_err = env.run([env.spec_a, env.spec_b], [env.adapter_dir, env.adapter_dir])
    assert set(dis_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "disagree" in str(v) for v in dis_err.values()
    )
    assert env.reshards == [0, 0] and env.placed == [0, 0]

    # Isolate per-tensor CRC32: both ranks receive the exact same adapter_dir path, while rank 1's safetensors read
    # is redirected to adapter_dir_alt (different tensor bytes, identical logical path, config, shapes, and dtypes).
    real_safe_open = safetensors.safe_open
    alt_weights = str(env.adapter_dir_alt / ADAPTER_WEIGHTS_NAME)

    def _redirect_rank1_open(path, *args, **kwargs):
        return real_safe_open(alt_weights if env.tls.rank == 1 else path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(safetensors, "safe_open", _redirect_rank1_open)
        _, bytes_err = env.run([env.spec_a, env.spec_a], [env.adapter_dir, env.adapter_dir])
    assert set(bytes_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "disagree" in str(v) for v in bytes_err.values()
    )
    assert env.reshards == [0, 0] and env.placed == [0, 0]

    _, fail_err = env.run([env.spec_a, env.spec_a], [env.adapter_dir, tmp_path / "missing"])
    assert set(fail_err) == {0, 1} and all(isinstance(v, dcp.CheckpointError) for v in fail_err.values())
    assert env.reshards == [0, 0] and env.placed == [0, 0]

    # Distinct existing directories with identical contents (logical_dir disagreement).
    import shutil

    copy_dir = tmp_path / "adapter_copy"
    shutil.copytree(env.adapter_dir, copy_dir)
    _, dir_err = env.run([env.spec_a, env.spec_a], [env.adapter_dir, copy_dir])
    assert set(dir_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "disagree" in str(v) for v in dir_err.values()
    )
    assert env.reshards == [0, 0] and env.placed == [0, 0]

    # Differing base_model_name_or_path ("base" vs None) across ranks.
    _, base_err = env.run([env.spec_a, env.spec_a], [env.adapter_dir, env.adapter_dir], base_models=("base", None))
    assert set(base_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "disagree" in str(v) for v in base_err.values()
    )
    assert env.reshards == [0, 0] and env.placed == [0, 0]

    # Differing inert adapter_config.json metadata on the same logical path (config disagreement).
    real_read_text = Path.read_text

    def _redirect_rank1_cfg(self, *args, **kwargs):
        text = real_read_text(self, *args, **kwargs)
        if env.tls.rank == 1 and self.name == ADAPTER_CONFIG_NAME:
            cfg = json.loads(text)
            cfg["peft_version"] = "0.19.1"
            return json.dumps(cfg)
        return text

    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_text", _redirect_rank1_cfg)
        _, cfg_err = env.run([env.spec_a, env.spec_a], [env.adapter_dir, env.adapter_dir])
    assert set(cfg_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "disagree" in str(v) for v in cfg_err.values()
    )
    assert env.reshards == [0, 0] and env.placed == [0, 0]


def test_load_peft_multirank_atomicity_pre_and_post_reshard(tmp_path, multirank_peft_env):
    from safetensors.numpy import load_file

    env = multirank_peft_env
    cfg_text = (env.adapter_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8")
    raw_tensors = load_file(str(env.adapter_dir / ADAPTER_WEIGHTS_NAME))
    b_key = next(k for k in sorted(raw_tensors) if k.endswith(".lora_B.weight"))

    # Pre-reshard failure (NaN weight) stops before resharding or clearing _cached_shards.
    nan_tensor = raw_tensors[b_key].copy()
    nan_tensor[0, 0] = np.nan
    nan_dir = _write_raw_adapter(tmp_path / "adapter_nan", cfg_text, {**raw_tensors, b_key: nan_tensor})
    _, nan_err = env.run([env.spec_a, env.spec_a], [nan_dir, nan_dir])
    assert set(nan_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "non-finite" in str(v) for v in nan_err.values()
    )
    assert env.reshards == [0, 0] and env.placed == [0, 0]
    assert all(state._cached_shards for state in env.fsdp_states)

    # Post-reshard validate_model failure (F32 -> BF16 overflow) reshards as documented, leaves _cached_shards intact,
    # and writes zero parameters.
    ovf_tensor = raw_tensors[b_key].copy()
    ovf_tensor[0, 0] = np.float32(3.4e38)
    ovf_dir = _write_raw_adapter(tmp_path / "adapter_ovf", cfg_text, {**raw_tensors, b_key: ovf_tensor})
    _, ovf_err = env.run([env.spec_a, env.spec_a], [ovf_dir, ovf_dir])
    assert set(ovf_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "overflows to non-finite" in str(v) for v in ovf_err.values()
    )
    assert env.reshards == [1, 1] and env.placed == [0, 0]
    assert all(state._cached_shards for state in env.fsdp_states)


# ── Host: export_peft_from_checkpoint guards and layout modes ──


def _mock_offline_checkpoint(monkeypatch, index, arrays):
    monkeypatch.setattr(dcp, "read_index", lambda _d: index)

    def _iter_canonical(_d, *, names, role, index):
        assert role == "param", f"expected role='param', got {role!r}"
        return [(n, arrays[n]) for n in names]

    monkeypatch.setattr(dcp, "iter_canonical", _iter_canonical)


def test_export_peft_from_checkpoint_rejects_non_rank0_and_unexportable_spec(tmp_path, monkeypatch, expect_error):
    spec = _small_llama_spec()
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
    monkeypatch.setattr(ttnn, "distributed_context_get_size", lambda: 2)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 1)
    with expect_error(RuntimeError, "rank 0 only"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "out", "base", ["q_proj"], 8.0)
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: False)

    class _UnexportableSpec(FormatSpec):
        def check_export(self) -> None:
            raise ValueError("spec cannot be exported")

    with expect_error(ValueError, "spec cannot be exported"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", _UnexportableSpec(spec.rules), tmp_path / "bad_s", "base", ["o_proj"], 8.0
        )


@pytest.mark.parametrize(
    "kwargs, exc, pattern",
    [
        ({"spec": "not_a_spec"}, TypeError, "spec must be a FormatSpec"),
        ({"per_projection": 1}, TypeError, "per_projection must be bool"),
        ({"target_modules": []}, ValueError, "target_modules must be non-empty"),
        ({"ckpt_dir": None}, TypeError, "ckpt_dir|PathLike|expected"),
        ({"ckpt_dir": 123}, TypeError, "ckpt_dir|PathLike|expected"),
        ({"ckpt_dir": b"/tmp/ckpt"}, TypeError, "ckpt_dir|PathLike|expected"),
        ({"revision": 123}, TypeError, "revision"),
    ],
    ids=["bad_spec", "bad_per_projection", "empty_targets", "none_ckpt", "int_ckpt", "bytes_ckpt", "int_revision"],
)
def test_export_peft_from_checkpoint_rejects_bad_args(tmp_path, kwargs, exc, pattern, expect_error):
    call: dict[str, Any] = {
        "ckpt_dir": tmp_path / "ckpt",
        "spec": _small_llama_spec(),
        "out_dir": tmp_path / "out",
        "base_model_name_or_path": "base",
        "target_modules": ["o_proj"],
        "lora_alpha": 8.0,
        **kwargs,
    }
    with expect_error(exc, pattern):
        export_peft_from_checkpoint(**call)


def _bad_export_entries(case: str) -> dict:
    out_a = "model/Llama/blocks/0/attention/out_linear/lora_A"
    out_b = "model/Llama/blocks/0/attention/out_linear/lora_B"
    out1_a = "model/LoraModel/model/blocks/1/attention/out_linear/lora_A"
    out1_b = "model/LoraModel/model/blocks/1/attention/out_linear/lora_B"
    dup_a = "model/Wrapper/blocks/0/attention/out_linear/lora_A"
    dup_b = "model/Wrapper/blocks/0/attention/out_linear/lora_B"
    return {
        "orphan_b": {out_b: make_fake_dcp_entry(out_b, (1, 1, 64, RANK))},
        "orphan_a": {out_a: make_fake_dcp_entry(out_a, (1, 1, RANK, 64))},
        "empty": {},
        "non_lora_trainable": {
            out_a: make_fake_dcp_entry(out_a, (1, 1, RANK, 64)),
            out_b: make_fake_dcp_entry(out_b, (1, 1, 64, RANK)),
            "model/Llama/blocks/0/attention/out_linear/bias": make_fake_dcp_entry(
                "model/Llama/blocks/0/attention/out_linear/bias", (1, 1, 1, 64)
            ),
        },
        "1d_shape": {
            out_a: make_fake_dcp_entry(out_a, (64,)),
            out_b: make_fake_dcp_entry(out_b, (1, 1, 64, RANK)),
        },
        "i32_dtype": {
            out_a: make_fake_dcp_entry(out_a, (1, 1, RANK, 64), dtype="I32"),
            out_b: make_fake_dcp_entry(out_b, (1, 1, 64, RANK), dtype="I32"),
        },
        "huge_rank": {
            out_a: make_fake_dcp_entry(out_a, (1, 1, 10**400, 64)),
            out_b: make_fake_dcp_entry(out_b, (1, 1, 64, 10**400)),
        },
        "huge_rank_rslora": {
            out_a: make_fake_dcp_entry(out_a, (1, 1, 10**400, 64)),
            out_b: make_fake_dcp_entry(out_b, (1, 1, 64, 10**400)),
        },
        "mismatched_ranks": {
            out_a: make_fake_dcp_entry(out_a, (1, 1, RANK, 64)),
            out_b: make_fake_dcp_entry(out_b, (1, 1, 64, RANK)),
            out1_a: make_fake_dcp_entry(out1_a, (1, 1, RANK * 2, 64)),
            out1_b: make_fake_dcp_entry(out1_b, (1, 1, 64, RANK * 2)),
        },
        "duplicate_rule": {
            out_a: make_fake_dcp_entry(out_a, (1, 1, RANK, 64)),
            out_b: make_fake_dcp_entry(out_b, (1, 1, 64, RANK)),
            dup_a: make_fake_dcp_entry(dup_a, (1, 1, RANK, 64)),
            dup_b: make_fake_dcp_entry(dup_b, (1, 1, 64, RANK)),
        },
    }[case]


@pytest.mark.parametrize(
    "case, use_rslora, msg",
    [
        ("orphan_b", False, "no matching lora_A"),
        ("orphan_a", False, "no lora_B"),
        ("empty", False, "no LoRA adapters"),
        ("non_lora_trainable", False, "trainable non-LoRA"),
        ("1d_shape", False, "2-D canonical shape"),
        ("i32_dtype", False, "supports BF16, F32 parameters, not I32"),
        ("huge_rank", False, "too large to compute scaling"),
        ("huge_rank_rslora", True, "too large to compute scaling"),
        ("mismatched_ranks", False, "mix ranks"),
        ("duplicate_rule", False, "maps to the same spec rule"),
    ],
    ids=lambda x: x if isinstance(x, str) else ("rslora" if x else "std"),
)
def test_export_peft_from_checkpoint_rejects_malformed_index_before_reading_bytes(
    tmp_path, monkeypatch, case, use_rslora, msg, expect_error
):
    spec = _small_llama_spec()
    iter_called: list[bool] = []
    monkeypatch.setattr(dcp, "iter_canonical", lambda *a, **kw: (iter_called.append(True), iter(()))[1])
    monkeypatch.setattr(
        dcp, "read_index", lambda _d: SimpleNamespace(trainable_only=True, entries=_bad_export_entries(case))
    )
    out = tmp_path / case
    with expect_error(ValueError, msg):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, out, "base", ["o_proj"], 8.0, use_rslora=use_rslora)
    assert not iter_called and not out.exists()


@pytest.mark.parametrize("trainable_only", [True, False], ids=["trainable_only", "full_ckpt"])
def test_export_peft_from_checkpoint_refuses_cross_block_and_cross_submodule_aliasing(
    tmp_path, monkeypatch, trainable_only, expect_error
):
    """``_infer_ckpt_root`` must never swallow block indices or mismatched submodule names on any checkpoint."""
    one_block_spec = FormatSpec(
        (
            WeightRule.one_to_one(
                "Model/blocks/0/attn/q_proj/weight", "model.layers.0.self_attn.q_proj.weight", (16, 16)
            ),
            WeightRule.one_to_one(
                "Model/blocks/0/mlp/down_proj/weight", "model.layers.0.mlp.down_proj.weight", (16, 16)
            ),
        )
    )
    block1_entries = {
        "model/LoraModel/model/blocks/1/attn/q_proj/lora_A": make_fake_dcp_entry(
            "model/LoraModel/model/blocks/1/attn/q_proj/lora_A", (1, 1, RANK, 16)
        ),
        "model/LoraModel/model/blocks/1/attn/q_proj/lora_B": make_fake_dcp_entry(
            "model/LoraModel/model/blocks/1/attn/q_proj/lora_B", (1, 1, 16, RANK)
        ),
        "model/LoraModel/model/blocks/1/mlp/down_proj/lora_A": make_fake_dcp_entry(
            "model/LoraModel/model/blocks/1/mlp/down_proj/lora_A", (1, 1, RANK, 16)
        ),
        "model/LoraModel/model/blocks/1/mlp/down_proj/lora_B": make_fake_dcp_entry(
            "model/LoraModel/model/blocks/1/mlp/down_proj/lora_B", (1, 1, 16, RANK)
        ),
    }
    if not trainable_only:
        block1_entries["model/LoraModel/model/blocks/1/attn/q_proj/weight"] = make_fake_dcp_entry(
            "model/LoraModel/model/blocks/1/attn/q_proj/weight", (1, 1, 16, 16)
        )
        block1_entries["model/LoraModel/model/blocks/1/mlp/down_proj/weight"] = make_fake_dcp_entry(
            "model/LoraModel/model/blocks/1/mlp/down_proj/weight", (1, 1, 16, 16)
        )
    monkeypatch.setattr(
        dcp, "read_index", lambda _d: SimpleNamespace(trainable_only=trainable_only, entries=block1_entries)
    )
    with expect_error(ValueError, "does not map"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", one_block_spec, tmp_path / "bad_blk", "base", ["q_proj", "down_proj"], 8.0
        )

    encoder_spec = FormatSpec(
        (
            WeightRule.one_to_one("Model/encoder/q_proj/weight", "model.encoder.q_proj.weight", (16, 16)),
            WeightRule.one_to_one("Model/encoder/v_proj/weight", "model.encoder.v_proj.weight", (16, 16)),
        )
    )
    decoder_entries = {
        "model/LoraModel/model/decoder/q_proj/lora_A": make_fake_dcp_entry(
            "model/LoraModel/model/decoder/q_proj/lora_A", (1, 1, RANK, 16)
        ),
        "model/LoraModel/model/decoder/q_proj/lora_B": make_fake_dcp_entry(
            "model/LoraModel/model/decoder/q_proj/lora_B", (1, 1, 16, RANK)
        ),
        "model/LoraModel/model/decoder/v_proj/lora_A": make_fake_dcp_entry(
            "model/LoraModel/model/decoder/v_proj/lora_A", (1, 1, RANK, 16)
        ),
        "model/LoraModel/model/decoder/v_proj/lora_B": make_fake_dcp_entry(
            "model/LoraModel/model/decoder/v_proj/lora_B", (1, 1, 16, RANK)
        ),
    }
    if not trainable_only:
        decoder_entries["model/LoraModel/model/decoder/q_proj/weight"] = make_fake_dcp_entry(
            "model/LoraModel/model/decoder/q_proj/weight", (1, 1, 16, 16)
        )
        decoder_entries["model/LoraModel/model/decoder/v_proj/weight"] = make_fake_dcp_entry(
            "model/LoraModel/model/decoder/v_proj/weight", (1, 1, 16, 16)
        )
    monkeypatch.setattr(
        dcp, "read_index", lambda _d: SimpleNamespace(trainable_only=trainable_only, entries=decoder_entries)
    )
    with expect_error(ValueError, "does not map"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", encoder_spec, tmp_path / "bad_sub", "base", ["q_proj", "v_proj"], 8.0
        )


def test_lora_layers_refuses_cross_block_aliasing_through_common_root(expect_error):
    """``_common_root`` stops before non-identifier block indices so live ``lora_layers`` never aliases blocks/1 onto blocks/0."""
    one_block_spec = FormatSpec(
        (
            WeightRule.one_to_one(
                "Model/blocks/0/attn/q_proj/weight", "model.layers.0.self_attn.q_proj.weight", (16, 16)
            ),
            WeightRule.one_to_one(
                "Model/blocks/0/mlp/down_proj/weight", "model.layers.0.mlp.down_proj.weight", (16, 16)
            ),
        )
    )
    q_mod = _fake_lora_module((1, 1, RANK, 16), (1, 1, 16, RANK))
    d_mod = _fake_lora_module((1, 1, RANK, 16), (1, 1, 16, RANK))
    fake_model = SimpleNamespace(
        parameters=lambda: {
            "LoraModel/model/blocks/1/attn/q_proj/lora_A": q_mod.lora_A.tensor,
            "LoraModel/model/blocks/1/attn/q_proj/lora_B": q_mod.lora_B.tensor,
            "LoraModel/model/blocks/1/mlp/down_proj/lora_A": d_mod.lora_A.tensor,
            "LoraModel/model/blocks/1/mlp/down_proj/lora_B": d_mod.lora_B.tensor,
        },
        named_modules=lambda: [
            ("model.blocks.1.attn.q_proj", q_mod),
            ("model.blocks.1.mlp.down_proj", d_mod),
        ],
    )
    with expect_error(ValueError, "does not map"):
        lora_layers(fake_model, one_block_spec)


def test_export_peft_from_checkpoint_qualified_targets_and_role_filtering(tmp_path, monkeypatch):
    from safetensors.numpy import load_file

    spec = _small_llama_spec()
    l0_a = "LoraModel/model/blocks/0/attention/qkv_linear/lora_A"
    l0_b = "LoraModel/model/blocks/0/attention/qkv_linear/lora_B"
    l1_a = "LoraModel/model/blocks/1/attention/qkv_linear/lora_A"
    l1_b = "LoraModel/model/blocks/1/attention/qkv_linear/lora_B"
    per_layer_idx = SimpleNamespace(
        trainable_only=True,
        entries={
            f"model/{l0_a}": make_fake_dcp_entry(f"model/{l0_a}", (1, 1, RANK, 64)),
            f"model/{l0_b}": make_fake_dcp_entry(f"model/{l0_b}", (1, 1, 128, RANK)),
            f"model/{l1_a}": make_fake_dcp_entry(f"model/{l1_a}", (1, 1, RANK, 64)),
            f"model/{l1_b}": make_fake_dcp_entry(f"model/{l1_b}", (1, 1, 128, RANK)),
            "model/LoraModel/model/rope_freqs": make_fake_dcp_entry(
                "model/LoraModel/model/rope_freqs", (1, 1, 1, 32), role="buffer"
            ),
            f"optimizer/{l0_a}/exp_avg": make_fake_dcp_entry(
                f"optimizer/{l0_a}/exp_avg", (1, 1, RANK, 64), role="optimizer_state"
            ),
        },
    )
    rng = np.random.default_rng(9)
    b0 = np.zeros((128, RANK), dtype=np.float32)
    b0[:64] = rng.standard_normal((64, RANK)).astype(np.float32)
    b1 = np.zeros((128, RANK), dtype=np.float32)
    b1[96:] = rng.standard_normal((32, RANK)).astype(np.float32)
    per_layer_arrays = {
        l0_a: rng.standard_normal((RANK, 64)).astype(np.float32),
        l0_b: b0,
        l1_a: rng.standard_normal((RANK, 64)).astype(np.float32),
        l1_b: b1,
    }
    _mock_offline_checkpoint(monkeypatch, per_layer_idx, per_layer_arrays)
    qual_targets = ["model.layers.0.self_attn.q_proj", "model.layers.1.self_attn.v_proj"]
    qual_out = export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "qual_out", "base", qual_targets, 8.0)
    assert json.loads((qual_out / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))["target_modules"] == sorted(
        qual_targets
    )
    qual_tensors = load_file(str(qual_out / ADAPTER_WEIGHTS_NAME))
    q0_a_key, q0_b_key = peft_keys("model.layers.0.self_attn.q_proj.weight")
    v1_a_key, v1_b_key = peft_keys("model.layers.1.self_attn.v_proj.weight")
    assert sorted(qual_tensors) == sorted([q0_a_key, q0_b_key, v1_a_key, v1_b_key])
    np.testing.assert_array_equal(qual_tensors[q0_a_key], per_layer_arrays[l0_a])
    np.testing.assert_array_equal(qual_tensors[q0_b_key], RopePermute(2).inverse_np(b0[:64]))
    np.testing.assert_array_equal(qual_tensors[v1_a_key], per_layer_arrays[l1_a])
    np.testing.assert_array_equal(qual_tensors[v1_b_key], b1[96:])


@pytest.mark.parametrize("trainable_only", [True, False], ids=["trainable_only", "full_ckpt"])
def test_export_peft_from_checkpoint_wrapped_multi_level_root(tmp_path, monkeypatch, trainable_only):
    from safetensors.numpy import load_file

    deep_a = "Outer/Inner/LoraModel/model/backbone/blocks/0/attention/out_linear/lora_A"
    deep_b = "Outer/Inner/LoraModel/model/backbone/blocks/0/attention/out_linear/lora_B"
    entries = {
        f"model/{deep_a}": make_fake_dcp_entry(f"model/{deep_a}", (1, 1, RANK, 64)),
        f"model/{deep_b}": make_fake_dcp_entry(f"model/{deep_b}", (1, 1, 64, RANK)),
    }
    if not trainable_only:
        deep_w = "model/Outer/Inner/LoraModel/model/backbone/blocks/0/attention/out_linear/weight"
        entries[deep_w] = make_fake_dcp_entry(deep_w, (1, 1, 64, 64))
    deep_arrays = {deep_a: np.ones((RANK, 64), dtype=np.float32), deep_b: np.full((64, RANK), 0.5, dtype=np.float32)}
    _mock_offline_checkpoint(monkeypatch, SimpleNamespace(trainable_only=trainable_only, entries=entries), deep_arrays)
    deep_out = export_peft_from_checkpoint(
        tmp_path / "ckpt", _small_llama_spec(root="Wrapper/backbone"), tmp_path / "deep_out", "base", ["o_proj"], 8.0
    )
    np.testing.assert_array_equal(
        load_file(str(deep_out / ADAPTER_WEIGHTS_NAME))[peft_keys("model.layers.0.self_attn.o_proj.weight")[1]],
        deep_arrays[deep_b],
    )


def test_export_peft_from_checkpoint_shared_a_and_unknown_target(tmp_path, monkeypatch, expect_error):
    from safetensors.numpy import load_file

    spec = _small_llama_spec()
    l0_a = "LoraModel/model/blocks/0/attention/qkv_linear/lora_A"
    l0_b = "LoraModel/model/blocks/0/attention/qkv_linear/lora_B"
    shared_idx = SimpleNamespace(
        trainable_only=True,
        entries={
            f"model/{l0_a}": make_fake_dcp_entry(f"model/{l0_a}", (1, 1, RANK, 64)),
            f"model/{l0_b}": make_fake_dcp_entry(f"model/{l0_b}", (1, 1, 128, RANK)),
        },
    )
    shared_arrays = {l0_a: np.ones((RANK, 64), dtype=np.float32), l0_b: np.ones((128, RANK), dtype=np.float32)}
    _mock_offline_checkpoint(monkeypatch, shared_idx, shared_arrays)
    with expect_error(ValueError, "per_projection=False"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", spec, tmp_path / "shared_refused", "base", ["q_proj", "k_proj", "v_proj"], 8.0
        )
    with expect_error(ValueError, "do not match"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", spec, tmp_path / "shared_partial", "base", ["q_proj"], 8.0, per_projection=False
        )
    shared_out = export_peft_from_checkpoint(
        tmp_path / "ckpt",
        spec,
        tmp_path / "shared_ok",
        "base",
        ["q_proj", "k_proj", "v_proj"],
        8.0,
        per_projection=False,
    )
    shared_tensors = load_file(str(shared_out / ADAPTER_WEIGHTS_NAME))
    for proj in ("q_proj", "k_proj", "v_proj"):
        np.testing.assert_array_equal(
            shared_tensors[peft_keys(f"model.layers.0.self_attn.{proj}.weight")[0]], shared_arrays[l0_a]
        )
    with expect_error(ValueError, "no adapter in the checkpoint adapts"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt",
            spec,
            tmp_path / "unk_out",
            "base",
            ["q_proj", "k_proj", "v_proj", "nonexistent"],
            8.0,
            per_projection=False,
        )


def test_export_peft_from_checkpoint_full_rslora(tmp_path, monkeypatch, expect_error):
    spec = _small_llama_spec()
    full_a = "LoraModel/model/blocks/0/attention/out_linear/lora_A"
    full_b = "LoraModel/model/blocks/0/attention/out_linear/lora_B"
    base_w = "LoraModel/model/blocks/0/attention/out_linear/weight"
    full_idx = SimpleNamespace(
        trainable_only=False,
        entries={
            f"model/{full_a}": make_fake_dcp_entry(f"model/{full_a}", (1, 1, 5, 64)),
            f"model/{full_b}": make_fake_dcp_entry(f"model/{full_b}", (1, 1, 64, 5)),
            f"model/{base_w}": make_fake_dcp_entry(f"model/{base_w}", (1, 1, 64, 64)),
        },
    )
    full_arrays = {full_a: np.ones((5, 64), dtype=np.float32), full_b: np.full((64, 5), 0.5, dtype=np.float32)}
    _mock_offline_checkpoint(monkeypatch, full_idx, full_arrays)
    rs_out = export_peft_from_checkpoint(
        tmp_path / "ckpt", spec, tmp_path / "full_rslora", "base", ["o_proj"], 10.0, use_rslora=True
    )
    rs_cfg = json.loads((rs_out / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    assert rs_cfg["use_rslora"] is True and rs_cfg["r"] == 5 and rs_cfg["lora_alpha"] == 10

    # A trainable_only=False checkpoint whose optimizer_state tracks a non-LoRA parameter is refused.
    trained_non_lora_idx = SimpleNamespace(
        trainable_only=False,
        entries={
            **full_idx.entries,
            f"optim/m/{base_w}": SimpleNamespace(role="optimizer_state", param_ref=f"model/{base_w}"),
        },
    )
    _mock_offline_checkpoint(monkeypatch, trained_non_lora_idx, full_arrays)
    with expect_error(ValueError, "trainable non-LoRA parameters"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "bad_full", "base", ["o_proj"], 10.0)


# ── Device: load_peft and export_peft_from_checkpoint round-trips ──


@pytest.mark.requires_device
def test_a_llama_adapter_loads_back_bit_for_bit(tmp_path, expect_error):
    base_dir, adapter_dir = tmp_path / "base", tmp_path / "adapter"
    model, spec = _llama(base_dir)
    targets, blocks = lora_targets(spec, TARGETS)
    config = LoraConfig(rank=RANK, alpha=8, target_modules=targets, target_blocks=blocks)
    lora = LoraModel(model, config)
    layers = lora_layers(lora, spec)
    saved = randomize_adapters(lora, layers, seed=4)
    export_peft(lora, spec, adapter_dir, base_model_name_or_path="base-model")

    fresh, _ = _llama(tmp_path / "base2")
    fresh_lora = LoraModel(fresh, config)
    with expect_error(ValueError, "is for 'base-model'"):
        load_peft(fresh_lora, spec, adapter_dir, base_model_name_or_path="another-model")
    load_peft(fresh_lora, spec, adapter_dir, base_model_name_or_path="base-model")
    assert_same_tensors(dict(dcp.canonical_parameters(fresh_lora, names=list(saved))), saved)


@pytest.mark.requires_device
def test_a_dcp_checkpoint_exports_the_adapter_the_live_model_does(tmp_path, expect_error):
    """Offline, from what a LoRA run saves with ``trainable_only``: an adapter per projection on the fused layers."""
    model, spec = _llama(tmp_path / "base")
    targets, blocks = lora_targets(spec, TARGETS)
    lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=targets, target_blocks=blocks))
    randomize_adapters(lora, lora_layers(lora, spec), seed=7)
    export_peft(lora, spec, tmp_path / "live", base_model_name_or_path="base")
    dcp.save(str(tmp_path / "ckpt"), model=lora, trainable_only=True)

    with expect_error(ValueError, "do not match"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "wrong", "base", [*TARGETS, "k_proj"], 8)
    with expect_error(ValueError, "do not match"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "wrong", "base", ["q_proj", "v_proj"], 8)
    with expect_error(ValueError, "non-zero"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", spec, tmp_path / "wrong", "base", ["q_proj", "k_proj", "o_proj", "gate_proj"], 8
        )
    assert not (tmp_path / "wrong").exists()
    offline = export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "offline", "base", TARGETS, 8)
    assert_same_adapter_dir(tmp_path / "live", offline)


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_tp_offline_export_load_and_fused_layout_refusal(tmp_path, expect_error):
    """TP=2 shared-A offline export, per-projection ``load_peft`` round-trip, and ``fused_segments`` refusal."""
    from ttml.models import EmbeddingPlacement
    from ttml.models.llama import Llama, LlamaConfig, load_from_safetensors
    from ttml.parallel import TPStrategy

    source = tmp_path / "source"
    source.mkdir()
    write_hf_checkpoint(source, hf_tensors())
    model = Llama(e2e_config(TPStrategy.TENSOR, EmbeddingPlacement.Replicated))
    load_from_safetensors(model, source)
    spec = Llama.hf_spec(model.config, model.parameters())
    hf_targets = ["q_proj", "k_proj", "v_proj"]
    target_modules, blocks = lora_targets(spec, hf_targets, per_projection=False)
    lora = LoraModel(model, LoraConfig(rank=RANK, alpha=8, target_modules=target_modules, target_blocks=blocks))
    randomize_adapters(lora, lora_layers(lora, spec), seed=6)
    valid_adapter = export_peft(lora, spec, tmp_path / "live", base_model_name_or_path="base")
    dcp.save(str(tmp_path / "ckpt"), model=lora, trainable_only=True)
    offline = export_peft_from_checkpoint(
        tmp_path / "ckpt", spec, tmp_path / "offline", "base", hf_targets, 8, per_projection=False
    )
    assert_same_adapter_dir(valid_adapter, offline)

    # Corrupted checkpoint_layout refused on both offline export and load_peft.
    q_rows, kv_rows = N_HEADS * MODEL_HEAD_DIM, N_KV_HEADS * MODEL_HEAD_DIM
    model.blocks[0].attention.qkv_linear.lora_B.checkpoint_layout = {
        "fused": (2, (("k", kv_rows), ("q", q_rows), ("v", kv_rows)))
    }
    dcp.save(str(tmp_path / "bad_ckpt"), model=lora, trainable_only=True)
    with expect_error(ValueError, "disagree"):
        export_peft_from_checkpoint(
            tmp_path / "bad_ckpt", spec, tmp_path / "bad_off", "base", hf_targets, 8, per_projection=False
        )
    assert not (tmp_path / "bad_off").exists()
    with expect_error(ValueError, "disagree"):
        load_peft(lora, spec, valid_adapter, base_model_name_or_path="base")

    # Per-projection TP load_peft restores canonical weights bit-for-bit.
    base_dir = tmp_path / "llama_base"
    hf_llama(base_dir, tied=False)
    m_tp = Llama(LlamaConfig.from_hf(base_dir, max_position_embeddings=SEQ, tp_strategy=TPStrategy.TENSOR))
    load_from_safetensors(m_tp, base_dir)
    spec_tp = Llama.hf_spec(m_tp.config, m_tp.parameters())
    tm, blk = lora_targets(spec_tp, TARGETS)
    l_tp = LoraModel(m_tp, LoraConfig(rank=RANK, alpha=8, target_modules=tm, target_blocks=blk))
    saved_tp = randomize_adapters(l_tp, lora_layers(l_tp, spec_tp), seed=8)
    ad_tp = export_peft(l_tp, spec_tp, tmp_path / "tp_ad", base_model_name_or_path=str(base_dir))

    m_fresh = Llama(LlamaConfig.from_hf(base_dir, max_position_embeddings=SEQ, tp_strategy=TPStrategy.TENSOR))
    load_from_safetensors(m_fresh, base_dir)
    l_fresh = LoraModel(m_fresh, LoraConfig(rank=RANK, alpha=8, target_modules=tm, target_blocks=blk))
    load_peft(l_fresh, spec_tp, ad_tp, base_model_name_or_path=str(base_dir))
    assert_same_tensors(dict(dcp.canonical_parameters(l_fresh, names=list(saved_tp))), saved_tp)
