# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``ttml.formats.peft.load_peft``, ``peft_to_lora``, ``with_peft_prefix``, and
``export_peft_from_checkpoint`` (host/device-free, multi-rank loopback, and device round-trips)."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

import ttml.distributed_checkpointing as dcp
import ttnn
from dcp_test_helpers import make_fake_dcp_entry, make_fake_tensor_info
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
from ttml.formats import FormatSpec, RopePermute, apply_to_ttml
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
    with_peft_prefix,
)
from ttml.formats.peft._spec import _check_config
from ttml.formats.peft._writer import _write_adapter_validated
from ttml.modules import LoraConfig, LoraModel


def _write_test_adapter(layers, arrays, config, out_dir, dtype=np.float32):
    out_dir.mkdir(parents=True, exist_ok=True)
    return _write_adapter_validated(layers, arrays, config, out_dir, out_dir.resolve(), np.dtype(dtype))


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

    # Dtype, shape, Mapping, and key normalization guards.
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
    for bad_map in ([], "", set(), ["a"]):
        with expect_error(TypeError, "must be a Mapping"):
            with_peft_prefix(bad_map)  # type: ignore[arg-type]
    with expect_error(ValueError, "collides"):
        with_peft_prefix({"m.q_proj.lora_A.weight": np.zeros((1,)), key_a: np.zeros((1,))})
    with expect_error(ValueError, "non-empty"):
        with_peft_prefix({"": np.zeros((1,))})


def test_peft_to_lora_matches_peft_merge_and_unload_on_host(tmp_path):
    """Host-only check against real ``peft`` + ``transformers``: ``peft.get_peft_model`` -> ``save_pretrained`` ->
    ``peft_to_lora`` produces the exact same effective TTML weights as ``merge_and_unload()``."""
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
    peft_tensors = with_peft_prefix(load_file(str(adapter_dir / ADAPTER_WEIGHTS_NAME)))
    adapter_cfg = json.loads((adapter_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    scaling = 8.0 / RANK

    layers: list[LoraLayer] = []
    for rule in spec.rules:
        if len(rule.ttml.tensors) != 1:
            continue
        adapted = tuple(ref.name.removesuffix(".weight").rsplit(".", 1)[-1] in targets for ref in rule.target.tensors)
        if not any(adapted):
            continue
        key = rule.ttml.tensors[0].name
        prefix = key[: -len("/weight")]
        layer = LoraLayer(
            f"{prefix}/lora_A", f"{prefix}/lora_B", rule, adapted, len(rule.target.tensors) == 1, RANK, scaling
        )
        layers.append(layer)
        a, b = peft_to_lora(peft_tensors, layer)
        for k, v in lora_to_peft(a, b, layer).items():
            np.testing.assert_array_equal(v, peft_tensors[k], err_msg=k)

        w_base = apply_to_ttml({ref.name: base_state[ref.name] for ref in rule.target.tensors}, rule)[key]
        w_merged = apply_to_ttml({ref.name: merged_state[ref.name] for ref in rule.target.tensors}, rule)[key]
        if layer.shared_a:
            w_lora = w_base + scaling * (b @ a)
        else:
            rows = tuple(ref.shape[0] for ref in rule.target.tensors)
            b_bd = np.tile(b, (1, sum(adapted))) * block_diagonal_mask(rows, adapted, RANK)
            w_lora = w_base + scaling * (b_bd @ a)
        assert np.linalg.norm(w_merged - w_base) > 1e-3, f"{key}: premise"
        np.testing.assert_allclose(w_lora, w_merged, rtol=1e-5, atol=1e-5, err_msg=key)

    assert len(layers) == 6
    _check_config(adapter_cfg, layers, None)


def test_check_config_rejects_malformed_and_unsupported_peft_configs(expect_error):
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

    with expect_error(ValueError, "JSON object"):
        _check_config(["not", "a", "dict"], [layer], None)
    with expect_error(ValueError, "peft_type"):
        _check_config({**valid, "peft_type": "IA3"}, [layer], None)
    with expect_error(ValueError, "trained biases"):
        _check_config({**valid, "bias": "all"}, [layer], None)
    with expect_error(ValueError, "must specify 'r' and 'lora_alpha'"):
        _check_config({k: v for k, v in valid.items() if k != "r"}, [layer], None)
    # rsLoRA positive check and huge-rank OverflowError guard (matching layer.rank so scaling calc runs).
    r5_layer = _qkv_layer(rank=5, scaling=10.0 / math.sqrt(5))
    _check_config(adapter_config([r5_layer], "base", use_rslora=True), [r5_layer], "base")
    huge_layer = _qkv_layer(rank=10**400, scaling=1.0)
    with expect_error(ValueError, "too large to compute scaling"):
        _check_config({**valid, "r": 10**400}, [huge_layer], None)
    with expect_error(ValueError, "too large to compute scaling"):
        _check_config({**valid, "r": 10**400, "use_rslora": True}, [huge_layer], None)
    with expect_error(ValueError, "rank"):
        _check_config({**valid, "r": RANK + 1}, [layer], None)
    with expect_error(ValueError, "scaling"):
        _check_config({**valid, "lora_alpha": 16}, [layer], None)
    with expect_error(TypeError, "finite real number"):
        _check_config({**valid, "lora_alpha": True}, [layer], None)
    with expect_error(ValueError, "finite"):
        _check_config({**valid, "lora_alpha": float("inf")}, [layer], None)
    with expect_error(ValueError, "use_rslora"):
        _check_config({**valid, "use_rslora": "false"}, [layer], None)

    # base_model_name_or_path validation rejects non-str / bool / Path / blank strings.
    for bad_base in (True, np.bool_(True), Path("base")):
        with expect_error(TypeError, "base_model_name_or_path must be a str"):
            _check_config({**valid, "base_model_name_or_path": 1}, [layer], bad_base)  # type: ignore[arg-type]
    with expect_error(ValueError, "base_model_name_or_path must be a non-empty string"):
        _check_config({**valid, "base_model_name_or_path": ""}, [layer], "")

    for bad_init in ("pissa", "pissa_niter_4", "olora", "corda", "eva", "loftq", "loftq_4bit"):
        with expect_error(ValueError, "init_lora_weights"):
            _check_config({**valid, "init_lora_weights": bad_init}, [layer], None)

    for bad_field in (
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
    ):
        with expect_error(ValueError, "support"):
            _check_config({**valid, **bad_field}, [layer], None)


def test_load_peft_stream_guards_dtypes_and_atomicity(tmp_path, monkeypatch, expect_error):
    from safetensors.numpy import save_file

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

    mod = _fake_lora_module((1, 1, RANK, 64), (1, 1, 128, RANK))
    fake_model = SimpleNamespace(
        parameters=lambda: {layer.a: mod.lora_A.tensor, layer.b: mod.lora_B.tensor},
        named_modules=lambda: [("model.blocks.0.attention.qkv_linear", mod)],
    )

    # 1. File / directory / symlink / base_model_name_or_path guards.
    with expect_error(TypeError, "base_model_name_or_path must be a str"):
        load_peft(fake_model, spec, adapter_dir, base_model_name_or_path=True)  # type: ignore[arg-type]
    with expect_error(ValueError, "base_model_name_or_path must be a non-empty string"):
        load_peft(fake_model, spec, adapter_dir, base_model_name_or_path="")
    with expect_error(FileNotFoundError, "does not exist"):
        load_peft(fake_model, spec, tmp_path / "missing", base_model_name_or_path="base")
    not_dir = tmp_path / "a_file"
    not_dir.write_text("hi", encoding="utf-8")
    with expect_error(NotADirectoryError, "not a directory"):
        load_peft(fake_model, spec, not_dir, base_model_name_or_path="base")
    no_cfg = tmp_path / "no_cfg"
    no_cfg.mkdir()
    with expect_error(FileNotFoundError, ADAPTER_CONFIG_NAME):
        load_peft(fake_model, spec, no_cfg, base_model_name_or_path="base")
    broken_sym = tmp_path / "broken_sym"
    broken_sym.mkdir()
    (broken_sym / ADAPTER_CONFIG_NAME).symlink_to(tmp_path / "dangling")
    with expect_error(FileNotFoundError, "Broken PEFT adapter symlink"):
        load_peft(fake_model, spec, broken_sym, base_model_name_or_path="base")

    # 2. Missing tensor key, unexpected tensor key, wrong shape, and NaN JSON constant are refused before streaming.
    peft_dict = lora_to_peft(a_arr, b_arr, layer)
    missing_key_dir = tmp_path / "missing_key"
    missing_key_dir.mkdir()
    (missing_key_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg), encoding="utf-8")
    save_file(dict(list(peft_dict.items())[:-1]), str(missing_key_dir / ADAPTER_WEIGHTS_NAME))
    with expect_error(ValueError, "missing"):
        load_peft(fake_model, spec, missing_key_dir, base_model_name_or_path="base")

    extra_key_dir = tmp_path / "extra_key"
    extra_key_dir.mkdir()
    (extra_key_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg), encoding="utf-8")
    save_file({**peft_dict, "base_model.model.extra.lora_A.weight": a_arr}, str(extra_key_dir / ADAPTER_WEIGHTS_NAME))
    with expect_error(ValueError, "unexpected"):
        load_peft(fake_model, spec, extra_key_dir, base_model_name_or_path="base")

    bad_shape_dir = tmp_path / "bad_shape"
    bad_shape_dir.mkdir()
    (bad_shape_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg), encoding="utf-8")
    first_k = next(iter(peft_dict))
    save_file({**peft_dict, first_k: np.zeros((RANK, 32), dtype=np.float32)}, str(bad_shape_dir / ADAPTER_WEIGHTS_NAME))
    with expect_error(ValueError, "shape"):
        load_peft(fake_model, spec, bad_shape_dir, base_model_name_or_path="base")

    nan_cfg_dir = tmp_path / "nan_cfg"
    nan_cfg_dir.mkdir()
    (nan_cfg_dir / ADAPTER_CONFIG_NAME).write_text('{"peft_type": "LORA", "r": 4, "lora_alpha": NaN}', encoding="utf-8")
    save_file(peft_dict, str(nan_cfg_dir / ADAPTER_WEIGHTS_NAME))
    with expect_error(ValueError, "non-standard JSON constant"):
        load_peft(fake_model, spec, nan_cfg_dir, base_model_name_or_path="base")

    # Unsupported stored safetensors dtype (F64) and divergent shared-A fail in prepare() before streaming.
    f64_dir = tmp_path / "f64_dir"
    f64_dir.mkdir()
    (f64_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg), encoding="utf-8")
    save_file({**peft_dict, first_k: peft_dict[first_k].astype(np.float64)}, str(f64_dir / ADAPTER_WEIGHTS_NAME))
    with expect_error(ValueError, "stored as F64"):
        load_peft(fake_model, spec, f64_dir, base_model_name_or_path="base")

    div_a_dir = tmp_path / "div_a_dir"
    div_a_dir.mkdir()
    (div_a_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg), encoding="utf-8")
    v_a_key = peft_keys("model.layers.0.self_attn.v_proj.weight")[0]
    save_file({**peft_dict, v_a_key: peft_dict[v_a_key] + 1.0}, str(div_a_dir / ADAPTER_WEIGHTS_NAME))
    with expect_error(ValueError, "a different A per projection"):
        load_peft(fake_model, spec, div_a_dir, base_model_name_or_path="base")

    # 3. Fusion layout disagreement, unsupported model dtype, non-finite B, and BF16 overflow fail before streaming.
    from contextlib import ExitStack

    def _mock_stream(a_info, b_info, *, captured=None, seen_ranks=None):
        def fake_stream(model, prepare, *, roles=("param",), wording=None, ranks=None):
            if seen_ranks is not None:
                seen_ranks.append(ranks)
            with ExitStack() as stack:
                plan = prepare(stack)
                plan.validate_model({layer.a: a_info, layer.b: b_info})
                for name, arr in plan.stream():
                    if captured is not None:
                        captured[name] = arr.copy()

        monkeypatch.setattr(dcp, "assign_canonical_stream", fake_stream)

    bad_b_info = make_fake_tensor_info(layer.b, (1, 1, 128, RANK))
    bad_b_info = dcp.TensorInfo(
        **{**bad_b_info.__dict__, "tp_split": (1, 1, 2, 1), "transform": dcp.fused_segments(2, (32, 64, 32), 2)}
    )
    _mock_stream(make_fake_tensor_info(layer.a, (1, 1, RANK, 64)), bad_b_info)
    with expect_error(ValueError, "disagree"):
        load_peft(fake_model, spec, adapter_dir, base_model_name_or_path="base")

    _mock_stream(
        make_fake_tensor_info(layer.a, (1, 1, RANK, 64), dtype="BF16"),
        make_fake_tensor_info(layer.b, (1, 1, 128, RANK), dtype="I32"),
    )
    with expect_error(ValueError, "supports BF16, F32"):
        load_peft(fake_model, spec, adapter_dir, base_model_name_or_path="base")

    # 4. Unprefixed keys and non-constant BF16 / FP16 adapters preserve RopePermute, exact bit values, and single-pass I/O.
    import safetensors

    real_safe_open = safetensors.safe_open
    for tag, dt, strip_prefix in (
        ("unprefixed_f32", np.float32, True),
        ("bf16", ml_dtypes.bfloat16, False),
        ("f16", np.float16, False),
    ):
        sub = tmp_path / f"ok_{tag}"
        sub.mkdir()
        (sub / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg), encoding="utf-8")
        out_tensors = {
            (k.removeprefix("base_model.model.") if strip_prefix else k): v.astype(dt) for k, v in peft_dict.items()
        }
        save_file(out_tensors, str(sub / ADAPTER_WEIGHTS_NAME))
        captured: dict[str, np.ndarray] = {}
        seen_ranks: list = []
        read_counts: dict[str, int] = {}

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

        _mock_stream(
            make_fake_tensor_info(layer.a, (1, 1, RANK, 64), dtype="BF16"),
            make_fake_tensor_info(layer.b, (1, 1, 128, RANK), dtype="BF16"),
            captured=captured,
            seen_ranks=seen_ranks,
        )
        with monkeypatch.context() as mp:
            mp.setattr(safetensors, "safe_open", lambda p, **kw: _CountingHandle(real_safe_open(p, **kw)))
            load_peft(fake_model, spec, sub, base_model_name_or_path="base", ranks=[0])
        assert seen_ranks == [[0]]
        assert read_counts == {k: 1 for k in out_tensors}, f"expected single read per tensor, got {read_counts}"
        np.testing.assert_array_equal(captured[layer.a], a_arr)
        np.testing.assert_array_equal(captured[layer.b], b_arr)

    # 5. Finite A + NaN B fails in prepare() before streaming A; BF16 overflow fails in validate_model before streaming.
    nan_b_dir = tmp_path / "nan_b"
    nan_b_dir.mkdir()
    (nan_b_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg), encoding="utf-8")
    bad_b_key = peft_keys("model.layers.0.self_attn.v_proj.weight")[1]
    bad_b_arr = peft_dict[bad_b_key].copy()
    bad_b_arr[0, 0] = np.nan
    save_file({**peft_dict, bad_b_key: bad_b_arr}, str(nan_b_dir / ADAPTER_WEIGHTS_NAME))
    streamed: dict[str, np.ndarray] = {}
    _mock_stream(
        make_fake_tensor_info(layer.a, (1, 1, RANK, 64), dtype="BF16"),
        make_fake_tensor_info(layer.b, (1, 1, 128, RANK), dtype="BF16"),
        captured=streamed,
    )
    with expect_error(ValueError, "non-finite"):
        load_peft(fake_model, spec, nan_b_dir, base_model_name_or_path="base")
    assert not streamed

    ovf_dir = tmp_path / "bf16_ovf"
    ovf_dir.mkdir()
    (ovf_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg), encoding="utf-8")
    ovf_b = peft_dict[bad_b_key].copy()
    ovf_b[0, 0] = np.float32(3.4e38)
    save_file({**peft_dict, bad_b_key: ovf_b}, str(ovf_dir / ADAPTER_WEIGHTS_NAME))
    _mock_stream(
        make_fake_tensor_info(layer.a, (1, 1, RANK, 64), dtype="BF16"),
        make_fake_tensor_info(layer.b, (1, 1, 128, RANK), dtype="BF16"),
        captured=streamed,
    )
    with expect_error(ValueError, "overflows to non-finite"):
        load_peft(fake_model, spec, ovf_dir, base_model_name_or_path="base")
    assert not streamed

    # The exact same 3.4e38 F32 adapter succeeds when the model's parameters are F32.
    f32_captured: dict[str, np.ndarray] = {}
    _mock_stream(
        make_fake_tensor_info(layer.a, (1, 1, RANK, 64), dtype="F32"),
        make_fake_tensor_info(layer.b, (1, 1, 128, RANK), dtype="F32"),
        captured=f32_captured,
    )
    load_peft(fake_model, spec, ovf_dir, base_model_name_or_path="base")
    assert f32_captured[layer.b][96, 0] == np.float32(3.4e38)

    # Overflow on key_a also refuses BF16 target before streaming.
    ovf_a_dir = tmp_path / "bf16_ovf_a"
    ovf_a_dir.mkdir()
    (ovf_a_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg), encoding="utf-8")
    ovf_a = a_arr.copy()
    ovf_a[0, 0] = np.float32(3.4e38)
    save_file(lora_to_peft(ovf_a, b_arr, layer), str(ovf_a_dir / ADAPTER_WEIGHTS_NAME))
    _mock_stream(
        make_fake_tensor_info(layer.a, (1, 1, RANK, 64), dtype="BF16"),
        make_fake_tensor_info(layer.b, (1, 1, 128, RANK), dtype="BF16"),
        captured=streamed,
    )
    with expect_error(ValueError, "overflows to non-finite"):
        load_peft(fake_model, spec, ovf_a_dir, base_model_name_or_path="base")
    assert not streamed


def test_load_peft_multirank_loopback_catches_spec_and_byte_disagreement(tmp_path, monkeypatch):
    from ttml.distributed_checkpointing import _canonical as canonical_mod
    from ttml.distributed_checkpointing._state_dict import LiveTensor
    from ttml.formats import TensorRef, WeightRule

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
    fake_infos = {
        layer.a: make_fake_tensor_info(layer.a, (1, 1, RANK, 64), dtype="BF16"),
        layer.b: make_fake_tensor_info(layer.b, (1, 1, 128, RANK), dtype="BF16"),
    }
    fake_live = [
        LiveTensor(key=f"model/{n}", tensor=None, info=info, fused_name=False) for n, info in fake_infos.items()
    ]
    from ttml.distributed_checkpointing._coordinator import Group, LoopbackTransport

    tls = threading.local()
    reshards = [0, 0]
    placed = [0, 0]

    monkeypatch.setattr(
        canonical_mod,
        "current_group",
        lambda ranks=None: (
            Group(LoopbackTransport(tls.rank), (tls.rank,), tls.group.size) if ranks == [tls.rank] else tls.group
        ),
    )
    monkeypatch.setattr(canonical_mod, "mesh_holding", lambda: (0, 1, 1))
    monkeypatch.setattr(canonical_mod, "collect_model", lambda _m: fake_live)
    monkeypatch.setattr(canonical_mod, "mesh_device", lambda: SimpleNamespace(shape=(1,)))
    monkeypatch.setattr(canonical_mod, "local_coords", lambda: [(0,)])
    monkeypatch.setattr(canonical_mod, "check_label_unchanged", lambda *_a, **_kw: None)
    monkeypatch.setattr(canonical_mod, "_place", lambda *_a, **_kw: placed.__setitem__(tls.rank, placed[tls.rank] + 1))

    def _reshard(_m):
        reshards[tls.rank] += 1
        return []

    monkeypatch.setattr(canonical_mod, "reshard_fsdp_modules", _reshard)

    def _run(specs, dirs, *, ranks=None):
        def body(group, _fake):
            tls.rank = group.rank
            tls.group = group
            return load_peft(
                fake_model, specs[group.rank], dirs[group.rank], base_model_name_or_path="base", ranks=ranks
            )

        return run_ranks(2, body)

    _, ok_err = _run([spec_a, spec_a], [adapter_dir, adapter_dir])
    assert not ok_err and reshards == [1, 1]

    reshards[:] = [0, 0]
    _, dis_err = _run([spec_a, spec_b], [adapter_dir, adapter_dir])
    assert set(dis_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "disagree" in str(v) for v in dis_err.values()
    )
    assert reshards == [0, 0]

    # Isolate per-tensor CRC32 by making both ranks report the exact same logical_dir while reading different bytes.
    from ttml.formats.peft import _reader as peft_reader_mod

    reshards[:] = [0, 0]
    with monkeypatch.context() as mp:
        mp.setattr(peft_reader_mod.os.path, "abspath", lambda _p: "/shared/peft_adapter")
        _, bytes_err = _run([spec_a, spec_a], [adapter_dir, adapter_dir_alt])
    assert set(bytes_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "disagree" in str(v) for v in bytes_err.values()
    )
    assert reshards == [0, 0]

    reshards[:] = [0, 0]
    _, fail_err = _run([spec_a, spec_a], [adapter_dir, tmp_path / "missing"])
    assert set(fail_err) == {0, 1} and all(isinstance(v, dcp.CheckpointError) for v in fail_err.values())
    assert reshards == [0, 0]

    from safetensors.numpy import load_file, save_file

    reshards[:] = [0, 0]
    placed[:] = [0, 0]
    nan_dir = tmp_path / "adapter_nan"
    nan_dir.mkdir()
    (nan_dir / ADAPTER_CONFIG_NAME).write_bytes((adapter_dir / ADAPTER_CONFIG_NAME).read_bytes())
    raw_tensors = load_file(str(adapter_dir / ADAPTER_WEIGHTS_NAME))
    b_key = next(k for k in sorted(raw_tensors) if k.endswith(".lora_B.weight"))
    nan_tensor = raw_tensors[b_key].copy()
    nan_tensor[0, 0] = np.nan
    save_file({**raw_tensors, b_key: nan_tensor}, str(nan_dir / ADAPTER_WEIGHTS_NAME))
    _, nan_err = _run([spec_a, spec_a], [nan_dir, nan_dir])
    assert set(nan_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "non-finite" in str(v) for v in nan_err.values()
    )
    assert reshards == [0, 0] and placed == [0, 0]

    # Post-reshard validate_model failure (F32 -> BF16 overflow) reshards as documented but writes zero parameters.
    reshards[:] = [0, 0]
    placed[:] = [0, 0]
    ovf_dir = tmp_path / "adapter_ovf"
    ovf_dir.mkdir()
    (ovf_dir / ADAPTER_CONFIG_NAME).write_bytes((adapter_dir / ADAPTER_CONFIG_NAME).read_bytes())
    ovf_tensor = raw_tensors[b_key].copy()
    ovf_tensor[0, 0] = np.float32(3.4e38)
    save_file({**raw_tensors, b_key: ovf_tensor}, str(ovf_dir / ADAPTER_WEIGHTS_NAME))
    _, ovf_err = _run([spec_a, spec_a], [ovf_dir, ovf_dir])
    assert set(ovf_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "overflows to non-finite" in str(v) for v in ovf_err.values()
    )
    assert reshards == [1, 1] and placed == [0, 0]

    reshards[:] = [0, 0]

    def rank0_only(group, _fake):
        tls.rank = group.rank
        tls.group = group
        if group.rank == 0:
            load_peft(fake_model, spec_a, adapter_dir, base_model_name_or_path="base", ranks=[0])

    _, r0_err = run_ranks(2, rank0_only)
    assert not r0_err and reshards == [1, 0]


def test_export_peft_from_checkpoint_guards_and_qualified_targets(tmp_path, monkeypatch, expect_error):
    from safetensors.numpy import load_file

    spec = _small_llama_spec()
    # Non-rank-0 guard.
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
    monkeypatch.setattr(ttnn, "distributed_context_get_size", lambda: 2)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 1)
    with expect_error(RuntimeError, "rank 0 only"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "out", "base", ["q_proj"], 8.0)
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: False)

    # Argument / check_export / orphan / empty / extra-trainable / 1-D guards.
    with expect_error(TypeError, "revision"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "bad_rev", "base", ["o_proj"], 8.0, revision=123)  # type: ignore[arg-type]

    class _UnexportableSpec(FormatSpec):
        def check_export(self) -> None:
            raise ValueError("spec cannot be exported")

    with expect_error(ValueError, "spec cannot be exported"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", _UnexportableSpec(spec.rules), tmp_path / "bad_s", "base", ["o_proj"], 8.0
        )

    for fake_entries, msg in (
        (
            {
                "model/Llama/blocks/0/attention/out_linear/lora_B": make_fake_dcp_entry(
                    "model/Llama/blocks/0/attention/out_linear/lora_B", (1, 1, 64, RANK)
                )
            },
            "no matching lora_A",
        ),
        (
            {
                "model/Llama/blocks/0/attention/out_linear/lora_A": make_fake_dcp_entry(
                    "model/Llama/blocks/0/attention/out_linear/lora_A", (1, 1, RANK, 64)
                )
            },
            "no lora_B",
        ),
        ({}, "no LoRA adapters"),
        (
            {
                "model/Llama/blocks/0/attention/out_linear/lora_A": make_fake_dcp_entry(
                    "model/Llama/blocks/0/attention/out_linear/lora_A", (1, 1, RANK, 64)
                ),
                "model/Llama/blocks/0/attention/out_linear/lora_B": make_fake_dcp_entry(
                    "model/Llama/blocks/0/attention/out_linear/lora_B", (1, 1, 64, RANK)
                ),
                "model/Llama/blocks/0/attention/out_linear/bias": make_fake_dcp_entry(
                    "model/Llama/blocks/0/attention/out_linear/bias", (1, 1, 1, 64)
                ),
            },
            "trainable non-LoRA",
        ),
        (
            {
                "model/Llama/blocks/0/attention/out_linear/lora_A": make_fake_dcp_entry(
                    "model/Llama/blocks/0/attention/out_linear/lora_A", (64,)
                ),
                "model/Llama/blocks/0/attention/out_linear/lora_B": make_fake_dcp_entry(
                    "model/Llama/blocks/0/attention/out_linear/lora_B", (1, 1, 64, RANK)
                ),
            },
            "2-D canonical shape",
        ),
    ):
        monkeypatch.setattr(
            dcp, "read_index", lambda _d, e=fake_entries: SimpleNamespace(trainable_only=True, entries=e)
        )
        with expect_error(ValueError, msg):
            export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "out", "base", ["o_proj"], 8.0)

    # Per-layer qualified targets: layer 0 adapts q_proj only, layer 1 adapts v_proj only.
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
    monkeypatch.setattr(dcp, "read_index", lambda _d: per_layer_idx)
    monkeypatch.setattr(
        dcp, "iter_canonical", lambda _d, names, index, **_kw: [(n, per_layer_arrays[n]) for n in names]
    )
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

    # Multi-level wrapped trainable_only checkpoint resolves against a multi-segment spec_root.
    deep_a = "Outer/Inner/LoraModel/model/backbone/blocks/0/attention/out_linear/lora_A"
    deep_b = "Outer/Inner/LoraModel/model/backbone/blocks/0/attention/out_linear/lora_B"
    deep_idx = SimpleNamespace(
        trainable_only=True,
        entries={
            f"model/{deep_a}": make_fake_dcp_entry(f"model/{deep_a}", (1, 1, RANK, 64)),
            f"model/{deep_b}": make_fake_dcp_entry(f"model/{deep_b}", (1, 1, 64, RANK)),
        },
    )
    deep_arrays = {deep_a: np.ones((RANK, 64), dtype=np.float32), deep_b: np.full((64, RANK), 0.5, dtype=np.float32)}
    monkeypatch.setattr(dcp, "read_index", lambda _d: deep_idx)
    monkeypatch.setattr(dcp, "iter_canonical", lambda _d, names, index, **_kw: [(n, deep_arrays[n]) for n in names])
    deep_out = export_peft_from_checkpoint(
        tmp_path / "ckpt", _small_llama_spec(root="Wrapper/backbone"), tmp_path / "deep_out", "base", ["o_proj"], 8.0
    )
    np.testing.assert_array_equal(
        load_file(str(deep_out / ADAPTER_WEIGHTS_NAME))[peft_keys("model.layers.0.self_attn.o_proj.weight")[1]],
        deep_arrays[deep_b],
    )

    # Single-slot lora_A on a fused multi-projection layer requires per_projection=False.
    shared_idx = SimpleNamespace(
        trainable_only=True,
        entries={
            f"model/{l0_a}": make_fake_dcp_entry(f"model/{l0_a}", (1, 1, RANK, 64)),
            f"model/{l0_b}": make_fake_dcp_entry(f"model/{l0_b}", (1, 1, 128, RANK)),
        },
    )
    shared_arrays = {l0_a: np.ones((RANK, 64), dtype=np.float32), l0_b: np.ones((128, RANK), dtype=np.float32)}
    monkeypatch.setattr(dcp, "read_index", lambda _d: shared_idx)
    monkeypatch.setattr(dcp, "iter_canonical", lambda _d, names, index, **_kw: [(n, shared_arrays[n]) for n in names])
    with expect_error(ValueError, "per_projection=False"):
        export_peft_from_checkpoint(
            tmp_path / "ckpt", spec, tmp_path / "shared_refused", "base", ["q_proj", "k_proj", "v_proj"], 8.0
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

    # Unknown target_modules, full checkpoint (trainable_only=False with frozen base weights), use_rslora=True, and
    # huge checkpoint rank OverflowError -> ValueError guard.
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

    full_a = "LoraModel/model/blocks/0/attention/out_linear/lora_A"
    full_b = "LoraModel/model/blocks/0/attention/out_linear/lora_B"
    full_idx = SimpleNamespace(
        trainable_only=False,
        entries={
            f"model/{full_a}": make_fake_dcp_entry(f"model/{full_a}", (1, 1, 5, 64)),
            f"model/{full_b}": make_fake_dcp_entry(f"model/{full_b}", (1, 1, 64, 5)),
            "model/LoraModel/model/blocks/0/attention/out_linear/weight": make_fake_dcp_entry(
                "model/LoraModel/model/blocks/0/attention/out_linear/weight", (1, 1, 64, 64)
            ),
        },
    )
    full_arrays = {full_a: np.ones((5, 64), dtype=np.float32), full_b: np.full((64, 5), 0.5, dtype=np.float32)}
    monkeypatch.setattr(dcp, "read_index", lambda _d: full_idx)
    monkeypatch.setattr(dcp, "iter_canonical", lambda _d, names, index, **_kw: [(n, full_arrays[n]) for n in names])
    rs_out = export_peft_from_checkpoint(
        tmp_path / "ckpt", spec, tmp_path / "full_rslora", "base", ["o_proj"], 10.0, use_rslora=True
    )
    rs_cfg = json.loads((rs_out / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    assert rs_cfg["use_rslora"] is True and rs_cfg["r"] == 5 and rs_cfg["lora_alpha"] == 10

    huge_idx = SimpleNamespace(
        trainable_only=True,
        entries={
            f"model/{full_a}": make_fake_dcp_entry(f"model/{full_a}", (1, 1, 10**400, 64)),
            f"model/{full_b}": make_fake_dcp_entry(f"model/{full_b}", (1, 1, 64, 10**400)),
        },
    )
    monkeypatch.setattr(dcp, "read_index", lambda _d: huge_idx)
    for use_rs in (False, True):
        with expect_error(ValueError, "too large to compute scaling"):
            export_peft_from_checkpoint(
                tmp_path / "ckpt", spec, tmp_path / f"huge_{use_rs}", "base", ["o_proj"], 8.0, use_rslora=use_rs
            )

    # Non-float (I32) LoRA checkpoint entries are refused instead of lossily cast to float32.
    i32_idx = SimpleNamespace(
        trainable_only=True,
        entries={
            "model/Llama/blocks/0/attention/out_linear/lora_A": make_fake_dcp_entry(
                "model/Llama/blocks/0/attention/out_linear/lora_A", (1, 1, RANK, 64), dtype="I32"
            ),
            "model/Llama/blocks/0/attention/out_linear/lora_B": make_fake_dcp_entry(
                "model/Llama/blocks/0/attention/out_linear/lora_B", (1, 1, 64, RANK), dtype="I32"
            ),
        },
    )
    monkeypatch.setattr(dcp, "read_index", lambda _d: i32_idx)
    with expect_error(ValueError, "supports BF16, F32 parameters, not I32"):
        export_peft_from_checkpoint(tmp_path / "ckpt", spec, tmp_path / "i32_out", "base", ["o_proj"], 8.0)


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
