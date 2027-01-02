# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Model verification (``ttml.jobs.verify``) on a small Llama ``transformers`` saves, and on model packages that get
something wrong: a tensor nothing reads, a layout that leaves a parameter out, a preset the model can't split for, a
preset whose hf_config isn't the model's, an adapter PEFT reads as another projection."""

from __future__ import annotations

import importlib
import json
import re
import shutil
import sys
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import ml_dtypes
import numpy as np
import pytest

from ttml.jobs import Block, EmptyOptions, register_model_provider, register_preset, register_trainable_model
from ttml.jobs.verify import main, verify_model
from ttml.models import Llama


class _NestedOpts(Block):
    nested: Optional[dict[str, str]] = None
    preset_only: Optional[str] = None


class _PresetOnlyOpts(Block):
    preset_only: Optional[str] = None


class _CustomOpts(Block):
    tag: Optional[str] = None


class _ScaleLossOpts(Block):
    scale: float = 1.0


class _RecordingOpts(Block):
    k: Optional[str] = None


safetensors_numpy = pytest.importorskip("safetensors.numpy")
pytest.importorskip("transformers")


@pytest.fixture(autouse=True)
def _isolate_plugin_env(monkeypatch):
    from importlib import metadata

    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)
    real = metadata.entry_points
    monkeypatch.setattr(
        metadata,
        "entry_points",
        lambda **kw: () if kw.get("group") == "ttml.jobs.plugins" else real(**kw),
    )


@pytest.fixture(scope="module", autouse=True)
def _no_open_device(release_metal_env):
    """Verification checks open and close their own device: start and end the module with none open."""
    release_metal_env()
    yield
    release_metal_env()


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    from llama_safetensors_helpers import hf_llama

    directory = tmp_path_factory.mktemp("llama")
    hf_llama(directory, tied=False)
    return directory


@pytest.fixture(scope="module")
def fp32_dir(hf_dir, tmp_path_factory):
    """The small Llama shipped in float32, with values bfloat16 can't hold, as some models ship."""
    import torch
    import transformers

    model = transformers.AutoModelForCausalLM.from_pretrained(str(hf_dir), dtype=torch.float32)
    torch.manual_seed(1)
    with torch.no_grad():
        for param in model.parameters():
            param.mul_(1 + 1e-3 * torch.randn_like(param))
    directory = tmp_path_factory.mktemp("llama_fp32")
    model.save_pretrained(directory)
    return directory


@pytest.fixture
def registries(hf_dir):
    """The trainable models, presets, model providers, losses, and loaded plug-ins as the test found them."""
    from jobs_test_helpers import restore_registries, snapshot_registries

    presets = importlib.import_module("ttml.jobs.presets")
    presets._load_builtins()
    saved = snapshot_registries()
    register_trainable_model({"id": str(hf_dir)})
    yield
    restore_registries(saved)


def _by_name(checks) -> dict:
    return {check.name: check for check in checks}


def _patch_no_norm(monkeypatch) -> str:
    """Patch ``Llama.hf_spec`` to leave the final norm out."""
    full_spec = Llama.hf_spec

    @classmethod
    def spec_without_norm(cls, config, parameter_names=None, root=None):
        full = full_spec(config, parameter_names, root=root)
        return replace(
            full,
            rules=tuple(r for r in full.rules if "Llama/ln_fc/gamma" not in {t.name for t in r.ttml.tensors}),
            prepare_load=None,
        )

    monkeypatch.setattr(Llama, "hf_spec", spec_without_norm)
    return "llama"


@pytest.fixture
def no_norm(monkeypatch):
    return _patch_no_norm(monkeypatch)


def test_a_checkpoint_the_package_builds_passes_the_checks_that_need_no_device(hf_dir):
    checks = _by_name(verify_model(hf_dir))
    assert checks["check_hf takes the checkpoint"].ok and checks["the layout reads every tensor"].ok
    assert checks["the presets' tensor-parallel splits"].ok is None, "no preset covers it"
    assert checks["its presets apply to a job"].ok is None


def test_a_tensor_nothing_reads_is_reported_naming_it(hf_dir, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(hf_dir, copy)
    tensors = safetensors_numpy.load_file(str(copy / "model.safetensors"))
    tensors["model.extra.weight"] = np.zeros((4, 4), dtype=ml_dtypes.bfloat16)
    safetensors_numpy.save_file(tensors, str(copy / "model.safetensors"))
    check = _by_name(verify_model(copy))["the layout reads every tensor"]
    assert check.ok is False and "['model.extra.weight']" in check.detail


def test_a_layout_that_leaves_a_parameter_out_is_reported_naming_its_tensor(hf_dir, no_norm):
    check = _by_name(verify_model(hf_dir, model_type=no_norm))["the layout reads every tensor"]
    assert check.ok is False and "['model.norm.weight']" in check.detail


def test_the_presets_of_the_model_are_checked(hf_dir, registries):
    def preset(name, mesh, tp):
        register_preset(
            {
                "preset": {
                    "name": name,
                    "model": str(hf_dir),
                    "method": "lora",
                },
                "device": {"type": "p150", "mesh_shape": mesh, "enable_tp": tp},
                "limits": {"general": {"max_sequence_length": 64}},
            }
        )

    preset("tiny/one", [1, 1], False)
    preset("tiny/two", [1, 2], True)
    checks = _by_name(verify_model(hf_dir))
    assert (
        checks["the presets' tensor-parallel splits"].ok
        and "[2]" in checks["the presets' tensor-parallel splits"].detail
    )
    assert checks["its presets apply to a job"].detail == "tiny/one, tiny/two"
    preset("tiny/four", [1, 4], True)  # 2 key/value heads don't split over 4 devices
    check = _by_name(verify_model(hf_dir))["the presets' tensor-parallel splits"]
    assert check.ok is False and "divisible by TP size" in check.detail


def test_a_presets_hf_config_must_be_the_checkpoints(hf_dir, registries):
    """A preset binds to a registered trainable model; its hf_config, what covers local copies of the model, is
    checked against the checkpoint. Without a model name, covering presets match the checkpoint's hf_config."""
    hidden = json.loads((hf_dir / "config.json").read_text())["hidden_size"]

    def preset(name, model_id, hidden_size):
        register_trainable_model({"id": model_id, "hf_config": {"model_type": "llama", "hidden_size": hidden_size}})
        register_preset(
            {
                "preset": {
                    "name": name,
                    "model": model_id,
                    "method": "full",
                },
                "device": {"type": "p150", "mesh_shape": [1, 1]},
                "limits": {"general": {"max_sequence_length": 64}},
            }
        )

    preset("tiny/one", "my-org/tiny", hidden)
    for name in ("my-org/tiny", None):
        check = _by_name(verify_model(hf_dir, model_name=name))["its presets apply to a job"]
        assert check.ok and check.detail == "tiny/one", name
    preset("tiny/wider", "my-org/tiny-wider", 2 * hidden)
    check = _by_name(verify_model(hf_dir, model_name="my-org/tiny-wider"))["its presets apply to a job"]
    assert check.ok is False and f"its config.json has hidden_size {hidden}, not {2 * hidden}" in check.detail


def test_the_command_line_reports_and_fails_on_a_failed_check(hf_dir, monkeypatch, capsys, expect_error):
    assert main([str(hf_dir), "--logits-tolerance", "0.05"]) == 0
    _patch_no_norm(monkeypatch)
    assert main([str(hf_dir)]) == 1
    assert "FAIL  the layout reads every tensor" in capsys.readouterr().out

    with expect_error(SystemExit, "2"):
        main([str(hf_dir), "--model-options", "{bad json"])
    with expect_error(SystemExit, "2"):
        main([str(hf_dir), "--model-options", "[1, 2]"])


@pytest.mark.parametrize(
    "got, expected, pattern",
    [
        (
            np.array([[np.nan, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            np.ones((2, 4), np.float32),
            "non-finite",
        ),
        (
            np.ones((2, 4), np.float32),
            np.array([[np.inf, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            "non-finite",
        ),
        (np.ones((2, 4), np.float32), np.zeros((2, 4), dtype=np.float32), "zero norm"),
        (np.ones((1, 4), np.float32), np.ones((2, 4), np.float32), "shape"),
        (np.ones((2, 2), np.float32), np.ones((2, 4), np.float32), "shape"),
    ],
    ids=["got_nan", "expected_inf", "zero_norm", "seq_mismatch", "narrow_vocab"],
)
def test_off_refuses_non_finite_zero_norm_and_shape_mismatches(got, expected, pattern, expect_error):
    from ttml.jobs.verify import _off

    with expect_error(AssertionError, pattern):
        _off(got, expected)


@pytest.mark.parametrize(
    "kwargs, exc, pattern",
    [
        ({"max_sequence_length": 16}, ValueError, "at least 32"),
        ({"max_sequence_length": 48}, ValueError, "multiple of 32"),
        ({"logits_tolerance": float("inf")}, ValueError, "logits_tolerance"),
        ({"logits_tolerance": float("nan")}, ValueError, "logits_tolerance"),
        ({"logits_tolerance": 0.0}, ValueError, "logits_tolerance"),
        ({"logits_tolerance": -0.1}, ValueError, "logits_tolerance"),
        ({"lora_targets": "q_proj"}, TypeError, "lora_targets"),
        ({"model_options": "bad"}, TypeError, "model_options must be a mapping"),
    ],
    ids=[
        "seq_lt_32",
        "seq_non_mult32",
        "tol_inf",
        "tol_nan",
        "tol_zero",
        "tol_neg",
        "str_lora_targets",
        "bad_model_options",
    ],
)
def test_verify_model_refuses_invalid_arguments(hf_dir, kwargs, exc, pattern, expect_error):
    with expect_error(exc, pattern):
        verify_model(hf_dir, **kwargs)


def test_verify_respects_preset_max_sequence_length_limit(hf_dir, registries, monkeypatch, expect_error):
    """Default max_sequence_length clamps to the selected preset's limit, explicit values past it fail, and
    presets_apply checks the preset's declared limit rather than overwriting it with 128."""
    from ttml.jobs.model import HfModelProvider

    seen_seq_lens: list[int] = []
    orig_init = HfModelProvider.__init__

    def _spy_init(self, settings, mesh):
        seen_seq_lens.append(settings.max_sequence_length)
        orig_init(self, settings, mesh)

    register_preset(
        {
            "preset": {"name": "tiny/seq64", "model": str(hf_dir), "method": "lora"},
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 64}, "model": {"lora": {"target_modules": ["q_proj"]}}},
        }
    )
    with monkeypatch.context() as mp:
        mp.setattr(HfModelProvider, "__init__", _spy_init)
        checks = _by_name(verify_model(hf_dir, preset="tiny/seq64"))
    assert checks["check_hf takes the checkpoint"].ok is True
    assert checks["its presets apply to a job"].ok is True
    assert seen_seq_lens and all(s == 64 for s in seen_seq_lens), seen_seq_lens

    with expect_error(ValueError, r"max_sequence_length \(128\) exceeds preset 'tiny/seq64' limit \(64\)"):
        verify_model(hf_dir, preset="tiny/seq64", max_sequence_length=128)

    # presets_apply passes p.limits.max_sequence_length (256), not the default 128, to build_model_provider.
    register_preset(
        {
            "preset": {"name": "tiny/seq256", "model": str(hf_dir), "method": "lora"},
            "device": {"type": "p300", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 256}, "model": {"lora": {"target_modules": ["q_proj"]}}},
        }
    )
    seen_seq_lens.clear()
    with monkeypatch.context() as mp:
        mp.setattr(HfModelProvider, "__init__", _spy_init)
        verify_model(hf_dir, preset="tiny/seq256", max_sequence_length=32)
    assert 256 in seen_seq_lens, f"presets_apply must test the preset's declared limit (256), saw {seen_seq_lens}"


def test_verify_allows_ignored_keys_and_checks_2d_ddp_tp_splits(hf_dir, tmp_path, registries):
    from llama_safetensors_helpers import hf_llama

    with_inv = tmp_path / "with_inv_freq"
    shutil.copytree(hf_dir, with_inv)
    tensors = safetensors_numpy.load_file(str(with_inv / "model.safetensors"))
    tensors["model.layers.0.self_attn.rotary_emb.inv_freq"] = np.zeros((16,), dtype=np.float32)
    safetensors_numpy.save_file(tensors, str(with_inv / "model.safetensors"))
    assert _by_name(verify_model(with_inv))["the layout reads every tensor"].ok

    tied_dir = tmp_path / "tied_llama"
    hf_llama(tied_dir, tied=True)
    tied_tensors = safetensors_numpy.load_file(str(tied_dir / "model.safetensors"))
    tied_tensors["lm_head.weight"] = tied_tensors["model.embed_tokens.weight"].copy()
    safetensors_numpy.save_file(tied_tensors, str(tied_dir / "model.safetensors"))
    register_trainable_model({"id": str(tied_dir)})
    register_preset(
        {
            "preset": {
                "name": "tiny/dp-tp-2x2",
                "model": str(tied_dir),
                "method": "lora",
            },
            "device": {"type": "p300x2", "mesh_shape": [2, 2], "enable_ddp": True, "enable_tp": True},
            "limits": {"general": {"max_sequence_length": 64}},
        }
    )
    tied_checks = _by_name(verify_model(tied_dir))
    assert tied_checks["the layout reads every tensor"].ok, tied_checks["the layout reads every tensor"]
    assert tied_checks["its presets apply to a job"].ok, tied_checks["its presets apply to a job"]
    tp_check = tied_checks["the presets' tensor-parallel splits"]
    assert tp_check.ok and "[2]" in tp_check.detail, tp_check

    # FSDP preset (dp_size=4, full fine-tune) also passes presets_apply with batch_size=dp_size.
    register_preset(
        {
            "preset": {"name": "tiny/fsdp-1x4-full", "model": str(tied_dir), "method": "full"},
            "device": {"type": "p300x2", "mesh_shape": [1, 4], "enable_fsdp": True},
            "limits": {"general": {"max_sequence_length": 64}},
        }
    )
    fsdp_checks = _by_name(verify_model(tied_dir, preset="tiny/fsdp-1x4-full"))
    assert fsdp_checks["its presets apply to a job"].ok, fsdp_checks["its presets apply to a job"]


def test_aliases_prepare_load_slice_rows_and_host_device_check_guards(hf_dir, tmp_path, registries, monkeypatch):
    """Host-only checks for HfSpec aliases, slice_rows, provider-options isolation, and mesh lifecycle guards."""
    from ttml.formats import WeightRule
    from ttml.formats.hf import HfLoadPlan, HfSpec
    from ttml.jobs.verify import _device_checks, _unread_tensors
    from ttml.jobs.model import BuiltModel, HfModelProvider, ModelSettings

    # 1. HfSpec.aliases (str -> str) + prepare_load(slice_rows) resolve cleanly in _unread_tensors & round_trip.
    alias_dir = tmp_path / "aliased_ckpt"
    alias_dir.mkdir()
    (alias_dir / "config.json").write_text(json.dumps({"model_type": "tiny_alias", "vocab_size": 16}))
    w_alias = np.arange(16, dtype=np.float32).reshape(4, 4)
    w_sliced = np.arange(32, dtype=np.float32).reshape(8, 4)
    safetensors_numpy.save_file({"alt.weight": w_alias, "pos.weight": w_sliced}, str(alias_dir / "model.safetensors"))

    alias_spec = HfSpec(
        rules=(
            WeightRule.one_to_one("M/lin/weight", "canon.weight", (4, 4)),
            WeightRule.one_to_one("M/pos/weight", "pos.weight", (4, 4)),
        ),
        aliases={"canon.weight": "alt.weight"},
        prepare_load=lambda _ckpt, _params, _spec: HfLoadPlan(slice_rows=("M/pos/weight",)),
    )
    assert _unread_tensors(str(alias_dir), alias_spec) == []

    # 2. _device_checks: (a) BuiltModel.loaded=None reports ok=None (does not falsely certify loading),
    #    (b) round_trip resolves aliases and slice_rows cleanly,
    #    (c) peft_round_trip uses inspect_model without calling canonical_parameters.
    import ttml.distributed_checkpointing as dcp_mod
    from ttml.formats import hf as hf_mod

    class _NoLoadedProvider:
        Options = EmptyOptions
        exports_hf = True

        def __init__(self, settings, mesh):
            self.hf_source_dir = str(alias_dir)

        def hf_spec(self, _names=None):
            return alias_spec

        def build(self):
            fake_mod = SimpleNamespace(eval=lambda: None, parameters=lambda: {"M/lin/weight": object()})
            return BuiltModel(model=fake_mod, base=fake_mod, hf_spec=alias_spec, hf_source_dir=str(alias_dir))

    register_model_provider("no_loaded_alias", _NoLoadedProvider)

    def _fake_hf_export(_base, out_dir, *, hf_source_dir, spec):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(hf_source_dir) / "config.json", Path(out_dir) / "config.json")
        safetensors_numpy.save_file(
            {"canon.weight": w_alias, "pos.weight": w_sliced[:4]},
            str(Path(out_dir) / "model.safetensors"),
        )

    fake_mesh = SimpleNamespace(
        fsdp=True,  # skip PEFT on this minimal stub while exercising builds + round_trip
        dp_size=1,
        mesh=SimpleNamespace(shape=(1, 1)),
        open=lambda: None,
        close=lambda: None,
    )
    settings = ModelSettings(
        provider="no_loaded_alias",
        name=str(alias_dir),
        max_sequence_length=32,
        options={},
    )
    with monkeypatch.context() as mp:
        mp.setattr(hf_mod, "export", _fake_hf_export)
        mp.setattr(
            dcp_mod,
            "canonical_parameters",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not call canonical_parameters")),
        )
        import ttml

        mp.setattr(ttml.autograd.AutoContext, "get_instance", lambda: SimpleNamespace(reset_graph=lambda: None))
        checks = _by_name(_device_checks(str(alias_dir), str(alias_dir), settings, fake_mesh, (), 0.03))
    assert checks["the device mesh opens"].ok is True
    assert checks["it builds with every parameter loaded"].ok is None
    assert "did not return BuiltModel.loaded" in checks["it builds with every parameter loaded"].detail
    assert checks["its HF export gives back the checkpoint"].ok is True, checks[
        "its HF export gives back the checkpoint"
    ]

    # 2b. Non-FSDP host-only peft_round_trip exercises dcp.inspect_model (never calling canonical_parameters) and
    #     zeroes unadapted rows of fused lora_B.
    from ttml.formats import TensorRef
    from ttml.formats import peft as peft_mod

    fused_rule = WeightRule.fuse(
        "M/qkv/weight",
        (TensorRef("model.q_proj.weight", (4, 4)), TensorRef("model.k_proj.weight", (4, 4))),
    )
    fake_layer = peft_mod.LoraLayer("M/qkv/lora_A", "M/qkv/lora_B", fused_rule, (True, False), False, 2, 2.0)
    assigned_peft: dict[str, np.ndarray] = {}
    non_fsdp_mesh = SimpleNamespace(
        fsdp=False,
        dp_size=1,
        mesh=SimpleNamespace(shape=(1, 1)),
        open=lambda: None,
        close=lambda: None,
    )

    def _fake_export_peft(_m, _spec, out_dir, **_kw):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        safetensors_numpy.save_file(
            {
                "base_model.model.model.q_proj.lora_A.weight": assigned_peft["M/qkv/lora_A"],
                "base_model.model.model.q_proj.lora_B.weight": assigned_peft["M/qkv/lora_B"][..., :4, :],
            },
            str(Path(out_dir) / "adapter_model.safetensors"),
        )

    with monkeypatch.context() as mp:
        mp.setattr(hf_mod, "export", _fake_hf_export)
        mp.setattr(
            dcp_mod,
            "canonical_parameters",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not call canonical_parameters")),
        )
        mp.setattr(
            dcp_mod,
            "inspect_model",
            lambda _m, roles=("param",): {
                "M/qkv/lora_A": SimpleNamespace(canonical_shape=(1, 1, 2, 4)),
                "M/qkv/lora_B": SimpleNamespace(canonical_shape=(1, 1, 8, 2)),
            },
        )
        mp.setattr(dcp_mod, "assign_canonical", lambda _m, vals: assigned_peft.update(vals))
        mp.setattr(peft_mod, "lora_layers", lambda _m, _spec: [fake_layer])
        mp.setattr(peft_mod, "export_peft", _fake_export_peft)
        mp.setattr(peft_mod, "load_peft", lambda *_a, **_kw: None)
        import ttml

        mp.setattr(ttml.autograd.AutoContext, "get_instance", lambda: SimpleNamespace(reset_graph=lambda: None))
        peft_checks = _by_name(
            _device_checks(str(alias_dir), str(alias_dir), settings, non_fsdp_mesh, ("q_proj",), 0.03)
        )
    assert peft_checks["a PEFT adapter exported from it loads back"].ok is True, peft_checks[
        "a PEFT adapter exported from it loads back"
    ]
    assert np.all(assigned_peft["M/qkv/lora_B"][..., 4:8, :] == 0.0), "unadapted fused lora_B rows must be zeroed"

    # 3. Failing mesh.open() is recorded as FAIL rather than crashing verify_model.
    bad_mesh = SimpleNamespace(
        fsdp=False,
        dp_size=1,
        mesh=SimpleNamespace(shape=(1, 4)),
        open=lambda: (_ for _ in ()).throw(RuntimeError("only 1 chip available")),
        close=lambda: (_ for _ in ()).throw(AssertionError("close must not run when open failed")),
    )
    open_checks = _by_name(_device_checks(str(alias_dir), str(alias_dir), settings, bad_mesh, (), 0.03))
    assert (
        open_checks["the device mesh opens"].ok is False
        and "only 1 chip available" in open_checks["the device mesh opens"].detail
    )


def test_device_checks_fail_on_bad_logits_hf_round_trip_peft_round_trip_and_zero_delta(
    tmp_path, registries, monkeypatch
):
    """Host-only mutation guards for the four core failure branches in ``_device_checks``."""
    import ttml
    import ttml.distributed_checkpointing as dcp_mod
    from ttml.formats import TensorRef, WeightRule
    from ttml.formats import hf as hf_mod
    from ttml.formats import peft as peft_mod
    from ttml.formats.hf import HfSpec
    from ttml.jobs.model import BuiltModel, ModelSettings
    from ttml.jobs.verify import _device_checks

    ckpt_dir = tmp_path / "fail_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "tiny_fail", "vocab_size": 8}))
    w = np.ones((4, 4), dtype=np.float32)
    safetensors_numpy.save_file({"w.weight": w}, str(ckpt_dir / "model.safetensors"))
    spec = HfSpec(rules=(WeightRule.one_to_one("M/w/weight", "w.weight", (4, 4)),))

    class _StubProvider:
        Options = EmptyOptions
        exports_hf = True
        tokenizer = None
        base_model = None

        def __init__(self, settings, mesh):
            self.hf_source_dir = str(ckpt_dir)

        def hf_spec(self, _n=None):
            return spec

        def build(self):
            m = SimpleNamespace(eval=lambda: None, parameters=lambda: {})
            return BuiltModel(model=m, base=m, hf_spec=spec, hf_source_dir=str(ckpt_dir), loaded=None)

    register_model_provider("fail_guard_prov", _StubProvider)
    settings = ModelSettings(provider="fail_guard_prov", name=str(ckpt_dir), max_sequence_length=32, options={})
    mesh = SimpleNamespace(
        fsdp=False, dp_size=1, mesh=SimpleNamespace(shape=(1, 1)), open=lambda: None, close=lambda: None
    )
    fused_rule = WeightRule.fuse(
        "M/qkv/weight", (TensorRef("model.q_proj.weight", (4, 4)), TensorRef("model.k_proj.weight", (4, 4)))
    )
    fake_layer = peft_mod.LoraLayer("M/qkv/lora_A", "M/qkv/lora_B", fused_rule, (True, False), False, 2, 2.0)

    def _run_guarded(
        *, hf_export_tensors, peft_second_tensors, peft_zero_b=False, ttml_logits_val, hf_base_val, hf_peft_val
    ):
        peft_call = {"n": 0}
        assigned: dict[str, np.ndarray] = {}

        def _fake_hf_export(_m, out_dir, **_kw):
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            safetensors_numpy.save_file(hf_export_tensors, str(Path(out_dir) / "model.safetensors"))

        def _fake_export_peft(_m, _spec, out_dir, **_kw):
            peft_call["n"] += 1
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            if peft_call["n"] == 1:
                b = (
                    np.zeros_like(assigned["M/qkv/lora_B"][..., :4, :])
                    if peft_zero_b
                    else assigned["M/qkv/lora_B"][..., :4, :]
                )
                data = {
                    "base_model.model.model.q_proj.lora_A.weight": assigned["M/qkv/lora_A"],
                    "base_model.model.model.q_proj.lora_B.weight": b,
                }
            else:
                data = peft_second_tensors(assigned)
            safetensors_numpy.save_file(data, str(Path(out_dir) / "adapter_model.safetensors"))

        hf_loads = {"n": 0}

        class _FakeAutoModel:
            @staticmethod
            def from_pretrained(*_a, **_kw):
                hf_loads["n"] += 1
                obj = SimpleNamespace(kind="base", config=SimpleNamespace(vocab_size=8))
                obj.eval = lambda: obj
                return obj

        class _FakePeftModel:
            @staticmethod
            def from_pretrained(*_a, **_kw):
                obj = SimpleNamespace(kind="peft", config=SimpleNamespace(vocab_size=8))
                obj.eval = lambda: obj
                return obj

        def _call_hf_logits(m, _ids):
            val = hf_peft_val if m.kind == "peft" else hf_base_val
            if callable(val):
                return val(m)
            return val

        def _call_ttml_logits(m, _ids, _mesh):
            if callable(ttml_logits_val):
                return ttml_logits_val(m)
            return ttml_logits_val

        with monkeypatch.context() as mp:
            mp.setattr(hf_mod, "export", _fake_hf_export)
            mp.setattr(
                dcp_mod,
                "inspect_model",
                lambda _m, roles=("param",): {
                    "M/qkv/lora_A": SimpleNamespace(canonical_shape=(1, 1, 2, 4)),
                    "M/qkv/lora_B": SimpleNamespace(canonical_shape=(1, 1, 8, 2)),
                },
            )
            mp.setattr(dcp_mod, "assign_canonical", lambda _m, vals: assigned.update(vals))
            mp.setattr(peft_mod, "lora_layers", lambda _m, _spec: [fake_layer])
            mp.setattr(peft_mod, "export_peft", _fake_export_peft)
            mp.setattr(peft_mod, "load_peft", lambda *_a, **_kw: None)
            mp.setattr(ttml.autograd.AutoContext, "get_instance", lambda: SimpleNamespace(reset_graph=lambda: None))
            mp.setattr("transformers.AutoModelForCausalLM", _FakeAutoModel)
            mp.setattr("peft.PeftModel", _FakePeftModel)
            mp.setattr("ttml.jobs.verify._hf_logits", _call_hf_logits)
            mp.setattr("ttml.jobs.verify._logits", _call_ttml_logits)
            res = _by_name(_device_checks(str(ckpt_dir), str(ckpt_dir), settings, mesh, ("q_proj",), 0.03))
            res["_hf_loads"] = hf_loads["n"]  # type: ignore[assignment]
            return res

    base_ref = np.ones((8, 8), dtype=np.float32)

    # 1. Base logits off tolerance + HF round_trip missing/differing + PEFT round_trip differ + PEFT logits tiny delta.
    res_bad = _run_guarded(
        hf_export_tensors={"w.weight": w + 1.0},
        peft_second_tensors=lambda a: {
            "base_model.model.model.q_proj.lora_A.weight": a["M/qkv/lora_A"],
            "base_model.model.model.q_proj.lora_B.weight": a["M/qkv/lora_B"][..., :4, :] + 1.0,
        },
        ttml_logits_val=base_ref * 1.5,
        hf_base_val=base_ref,
        hf_peft_val=base_ref * 1.001,
    )
    assert res_bad["its logits match transformers'"].ok is False
    assert "off transformers'" in res_bad["its logits match transformers'"].detail
    assert res_bad["its HF export gives back the checkpoint"].ok is False
    assert "the export differs from the checkpoint" in res_bad["its HF export gives back the checkpoint"].detail
    assert res_bad["a PEFT adapter exported from it loads back"].ok is False
    assert "differs after a PEFT round trip" in res_bad["a PEFT adapter exported from it loads back"].detail
    assert res_bad["its logits with a PEFT adapter match peft's"].ok is False
    assert "too little to compare" in res_bad["its logits with a PEFT adapter match peft's"].detail

    # 2. HF round_trip missing tensor + PEFT round_trip all-zero lora_B.
    res_zero = _run_guarded(
        hf_export_tensors={},
        peft_second_tensors=lambda a: {
            "base_model.model.model.q_proj.lora_A.weight": a["M/qkv/lora_A"],
            "base_model.model.model.q_proj.lora_B.weight": np.zeros_like(a["M/qkv/lora_B"][..., :4, :]),
        },
        peft_zero_b=True,
        ttml_logits_val=base_ref,
        hf_base_val=base_ref,
        hf_peft_val=base_ref * 1.5,
    )
    assert res_zero["its HF export gives back the checkpoint"].ok is False
    assert "the export lacks" in res_zero["its HF export gives back the checkpoint"].detail
    assert res_zero["a PEFT adapter exported from it loads back"].ok is False
    assert "exported lora_B tensors are all zero" in res_zero["a PEFT adapter exported from it loads back"].detail

    # 3. RuntimeError in _hf_logits is cached (from_pretrained runs only once), does not abort peft_round_trip,
    #    and surfaces as failure (not n/a) in peft_logits.
    same_peft = lambda a: {
        "base_model.model.model.q_proj.lora_A.weight": a["M/qkv/lora_A"],
        "base_model.model.model.q_proj.lora_B.weight": a["M/qkv/lora_B"][..., :4, :],
    }
    res_hf_err = _run_guarded(
        hf_export_tensors={"w.weight": w},
        peft_second_tensors=same_peft,
        ttml_logits_val=base_ref,
        hf_base_val=lambda _m: (_ for _ in ()).throw(RuntimeError("cpu op unsupported")),
        hf_peft_val=base_ref * 1.5,
    )
    assert res_hf_err["_hf_loads"] == 1
    assert res_hf_err["its logits match transformers'"].ok is False
    assert "cpu op unsupported" in res_hf_err["its logits match transformers'"].detail
    assert res_hf_err["a PEFT adapter exported from it loads back"].ok is True
    assert res_hf_err["its logits with a PEFT adapter match peft's"].ok is False
    assert "cpu op unsupported" in res_hf_err["its logits with a PEFT adapter match peft's"].detail

    # 4. Unexpected exception in adapted _logits does not abort peft_round_trip and surfaces in peft_logits.
    ttml_calls = {"n": 0}

    def _fail_second_logits(_m):
        ttml_calls["n"] += 1
        if ttml_calls["n"] == 2:
            raise RuntimeError("adapted forward boom")
        return base_ref

    res_adapt_err = _run_guarded(
        hf_export_tensors={"w.weight": w},
        peft_second_tensors=same_peft,
        ttml_logits_val=_fail_second_logits,
        hf_base_val=base_ref,
        hf_peft_val=base_ref * 1.5,
    )
    assert res_adapt_err["a PEFT adapter exported from it loads back"].ok is True
    assert res_adapt_err["its logits with a PEFT adapter match peft's"].ok is False
    assert "adapted forward boom" in res_adapt_err["its logits with a PEFT adapter match peft's"].detail


def test_non_hf_provider_and_nested_preset_model_options_isolation(hf_dir, registries):
    from ttml.jobs.model import HfModelProvider

    class _NonHfProvider:
        Options = EmptyOptions
        exports_hf = False
        tokenizer = None
        base_model = None

        def __init__(self, settings, mesh):
            pass

    register_model_provider("no_hf_prov", _NonHfProvider)
    no_hf_checks = _by_name(verify_model(hf_dir, model_provider="no_hf_prov", max_sequence_length=32))
    assert no_hf_checks["check_hf takes the checkpoint"].ok is True
    assert no_hf_checks["the layout reads every tensor"].ok is None

    # Nested frozen Preset.model_options (MappingProxyType) does not crash apply_preset, and --model-provider hf
    #    overriding a preset that pins another provider does not inherit that other provider's model.options.
    class _NestedOptsProvider(HfModelProvider):
        Options = _NestedOpts

        def __init__(self, settings, mesh):
            if settings.options.nested is not None:
                assert settings.options.nested == {"k": "v"}
            super().__init__(replace(settings, provider="hf", options={}, model_type="llama"), mesh)

    register_model_provider("nested_prov", _NestedOptsProvider)
    register_preset(
        {
            "preset": {
                "name": "nested/p150-lora",
                "model": str(hf_dir),
                "method": "lora",
            },
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 64}},
            "components": {"model": {"provider": "nested_prov", "options": {"nested": {"k": "v"}}}},
        }
    )
    register_preset(
        {
            "preset": {
                "name": "nested/p150-other",
                "model": str(hf_dir),
                "method": "lora",
            },
            "device": {"type": "p300", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 64}},
            "components": {"model": {"options": {"preset_only": "ok"}}},
        }
    )
    register_preset(
        {
            "preset": {
                "name": "nested/p150-empty-opts",
                "model": str(hf_dir),
                "method": "lora",
            },
            "device": {"type": "p300x2", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 64}},
            "components": {"model": {"options": {}}},
        }
    )
    nested_checks = _by_name(verify_model(hf_dir, preset="nested/p150-lora", max_sequence_length=32))
    assert nested_checks["its presets apply to a job"].ok is True, nested_checks["its presets apply to a job"]

    # Selecting a preset that pins options without provider still inherits those options for a non-hf provider.
    seen_preset_only: list[dict] = []

    class _PresetOnlyProvider(HfModelProvider):
        Options = _PresetOnlyOpts

        def __init__(self, settings, mesh):
            seen_preset_only.append(settings.options.model_dump(exclude_none=True))
            super().__init__(replace(settings, provider="hf", options={}, model_type="llama"), mesh)

    register_model_provider("preset_only_prov", _PresetOnlyProvider)
    po_checks = _by_name(
        verify_model(hf_dir, preset="nested/p150-other", model_provider="preset_only_prov", max_sequence_length=32)
    )
    assert po_checks["check_hf takes the checkpoint"].ok is True and seen_preset_only == [{"preset_only": "ok"}]

    override_checks = _by_name(
        verify_model(hf_dir, preset="nested/p150-lora", model_provider="hf", max_sequence_length=32)
    )
    assert override_checks["check_hf takes the checkpoint"].ok is True, override_checks["check_hf takes the checkpoint"]


def test_plugins_flag_loads_and_reports_bad_plugin(hf_dir, tmp_path, registries, monkeypatch):
    bad = _by_name(verify_model(hf_dir, plugins=["nonexistent_verify_plugin_xyz"]))
    assert bad["the plug-ins load"].ok is False

    mod_name = f"verify_plug_{uuid.uuid4().hex[:8]}"
    (tmp_path / f"{mod_name}.py").write_text("REGISTERED = True\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        ok = _by_name(verify_model(hf_dir, plugins=[mod_name], max_sequence_length=32))
        assert ok["the plug-ins load"].ok is True and mod_name in ok["the plug-ins load"].detail
    finally:
        sys.modules.pop(mod_name, None)


@pytest.mark.requires_device
@pytest.mark.parametrize("checkpoint", ["hf_dir", "fp32_dir"], ids=["bfloat16", "float32"])
def test_the_device_checks_pass_on_a_model_ttml_builds(checkpoint, request, release_metal_env):
    """In bfloat16, and in float32, which the model holds in bfloat16: its export is the checkpoint rounded to it."""
    pytest.importorskip("peft")
    release_metal_env()
    checks = _by_name(verify_model(request.getfixturevalue(checkpoint), max_sequence_length=32, on_device=True))
    failed = {name: check.detail for name, check in checks.items() if check.ok is False}
    assert not failed, failed
    for name in (
        "it builds with every parameter loaded",
        "its logits match transformers'",
        "its HF export gives back the checkpoint",
        "a PEFT adapter exported from it loads back",
        "its logits with a PEFT adapter match peft's",
    ):
        assert checks[name].ok, name
    rounded = "(the checkpoint's float32 to bfloat16)" in checks["its HF export gives back the checkpoint"].detail
    assert rounded == (checkpoint == "fp32_dir")


@pytest.mark.requires_device
def test_an_adapter_peft_reads_as_another_projection_fails_the_logits_check(
    hf_dir, tmp_path, monkeypatch, release_metal_env
):
    """A model package whose adapters PEFT reads as other projections, the same way on export and on load (as a wrong
    mapping does), round-trips: only peft's logits tell. Here q_proj's and o_proj's adapters (of one shape) trade
    names."""
    pytest.importorskip("peft")
    peft_io = importlib.import_module("ttml.formats.peft")
    export, load = peft_io.export_peft, peft_io.load_peft

    def trade(directory):
        path = Path(directory) / "adapter_model.safetensors"
        tensors = safetensors_numpy.load_file(str(path))
        other = {"q_proj": "o_proj", "o_proj": "q_proj"}
        traded = {re.sub(r"[qo]_proj", lambda m: other[m[0]], name): tensor for name, tensor in tensors.items()}
        safetensors_numpy.save_file(traded, str(path))

    def export_traded(model, layout, out_dir, **kwargs):
        export(model, layout, out_dir, **kwargs)
        trade(out_dir)

    def load_traded(model, layout, directory, **kwargs):
        copy = tmp_path / "traded"
        shutil.copytree(directory, copy, dirs_exist_ok=True)
        trade(copy)
        return load(model, layout, copy, **kwargs)

    monkeypatch.setattr(peft_io, "export_peft", export_traded)
    monkeypatch.setattr(peft_io, "load_peft", load_traded)
    release_metal_env()
    checks = _by_name(verify_model(hf_dir, max_sequence_length=32, lora_targets=("q_proj", "o_proj"), on_device=True))
    assert checks["a PEFT adapter exported from it loads back"].ok, "the round trip can't tell"
    check = checks["its logits with a PEFT adapter match peft's"]
    assert check.ok is False and "off peft's" in check.detail, check


@pytest.mark.requires_device
def test_a_parameter_left_at_its_initial_value_fails_the_build(hf_dir, no_norm, release_metal_env):
    release_metal_env()
    check = _by_name(verify_model(hf_dir, model_type=no_norm, max_sequence_length=32, on_device=True))[
        "it builds with every parameter loaded"
    ]
    assert check.ok is False and "Llama/ln_fc/gamma" in check.detail


def _register_custom_provider(name: str):
    """Register an external ModelProvider that accepts a custom HF model_type unknown to ttml.models.check_hf."""
    from ttml.jobs.model import HfModelProvider

    class CustomModelProvider(HfModelProvider):
        Options = _CustomOpts

        def __init__(self, settings, mesh):
            # Pretend the checkpoint's custom model_type maps onto Llama underneath (real model packages build their own
            # AbstractModuleBase + hf_spec). Strip custom options before delegating to HfModelProvider.
            self.custom_options = settings.options.model_dump(exclude_none=True)
            super().__init__(replace(settings, provider="hf", options={}, model_type="llama"), mesh)

    register_model_provider(name, CustomModelProvider)
    return CustomModelProvider


def test_an_external_model_provider_passes_verify_checks_without_device(hf_dir, tmp_path, registries):
    """A model package whose model_type is unknown to ttml.models.check_hf registers a ModelProvider and a Preset
    pinning sft_config.model.provider; verify_model validates it via --preset, --model-provider, or preset lookup."""
    custom_dir = tmp_path / "custom_arch"
    shutil.copytree(hf_dir, custom_dir)
    cfg = json.loads((custom_dir / "config.json").read_text())
    cfg["model_type"] = "custom_verify_arch"
    (custom_dir / "config.json").write_text(json.dumps(cfg))

    # Built-in hf provider refuses the unknown model_type.
    hf_checks = _by_name(verify_model(custom_dir))
    assert hf_checks["check_hf takes the checkpoint"].ok is False
    assert "custom_verify_arch" in hf_checks["check_hf takes the checkpoint"].detail

    _register_custom_provider("custom_verify")
    register_trainable_model(
        {
            "id": "my-org/custom-model",
            "hf_config": {"model_type": "custom_verify_arch", "hidden_size": cfg["hidden_size"]},
        }
    )
    register_preset(
        {
            "preset": {
                "name": "custom/p150-lora",
                "model": "my-org/custom-model",
                "method": "lora",
            },
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 64}},
            "components": {"model": {"provider": "custom_verify", "options": {"tag": "v1"}}},
        }
    )

    # Auto-resolved from covering preset, explicit --preset, and explicit --model-provider all pass.
    for kwargs in (
        {"model_name": "my-org/custom-model"},
        {"model_name": "my-org/custom-model", "preset": "custom/p150-lora"},
        {"model_provider": "custom_verify", "model_options": {"tag": "v1"}},
    ):
        checks = _by_name(verify_model(custom_dir, max_sequence_length=32, **kwargs))
        failed = {k: v.detail for k, v in checks.items() if v.ok is False}
        assert not failed, (kwargs, failed)
        assert checks["check_hf takes the checkpoint"].ok
        assert checks["the layout reads every tensor"].ok
        assert checks["its presets apply to a job"].ok

    # Unknown preset fails cleanly.
    bad = _by_name(verify_model(custom_dir, preset="custom/does-not-exist"))
    assert bad["the preset exists"].ok is False

    # CLI flags --model-provider, --model-options, and --preset all parse and pass.
    assert main([str(custom_dir), "--model-name", "my-org/custom-model", "--preset", "custom/p150-lora"]) == 0
    assert main([str(custom_dir), "--model-provider", "custom_verify", "--model-options", '{"tag": "v1"}']) == 0


def test_check_reuse_aborts_first_job_releases_metal_env_and_runs_second_job(hf_dir, registries, monkeypatch):
    """Host-only test of --check-reuse: validates generated config with read_config, verifies _AbortStep + synthetic
    dataset + preset method/precision forwarding, and checks failure reporting."""
    import ttml

    from ttml.jobs import read_config
    from ttml.jobs.verify import Check, _AbortStep

    events: list[str] = []
    seen_configs: list[dict] = []
    seen_errors: list[type[BaseException]] = []

    class FakeJob:
        def __init__(self, callbacks=(), dataset=None):
            self.callbacks = list(callbacks)
            self.dataset = dataset
            self.run_index = 0

        def setup(self, config):
            self.run_index += 1
            read_config(
                config, has_dataset=self.dataset is not None
            )  # ensure _reuse_checks builds a real valid job config
            seen_configs.append(config)
            train_rows = self.dataset.train_examples()
            assert train_rows and len(train_rows[0]["input_ids"]) == 32
            assert any(tok == -100 for tok in train_rows[0]["labels"])
            prov = config["training_config"]["sft_config"].get("model", {}).get("provider", "hf")
            events.append(f"setup:{self.run_index}:{prov}")

        def train(self):
            events.append(f"train:{self.run_index}")
            try:
                for cb in self.callbacks:
                    cb.on_after_forward(self, None, 1.25)
                for cb in self.callbacks:
                    cb.on_step_end(self, 1, 1.25, 1e-4)
            except BaseException as exc:
                seen_errors.append(type(exc))
                for cb in self.callbacks:
                    cb.on_train_error(self, exc)
                raise

        def cleanup(self):
            events.append(f"cleanup:{self.run_index}")

    monkeypatch.setattr("ttml.jobs.job.TrainingJob", FakeJob)
    monkeypatch.setattr(ttml.core.distributed, "release_metal_env", lambda: events.append("release"))

    checks = _by_name(verify_model(hf_dir, max_sequence_length=32, check_reuse=True))
    reuse = checks["back-to-back TrainingJob runs release the device cleanly"]
    assert reuse.ok is True, reuse.detail
    assert seen_errors == [_AbortStep]
    assert "2 jobs (1 aborted mid-step, 1 finished with loss 1.2500)" in reuse.detail
    assert events == [
        "setup:1:hf",
        "train:1",
        "cleanup:1",
        "release",
        "setup:2:hf",
        "train:2",
        "cleanup:2",
        "release",
    ]

    # When --preset selects a full fine-tune with precision, optimizer, and loss, _reuse_checks forwards all of them.
    from ttml.jobs import register_loss

    def _verify_test_loss(opts):
        return lambda logits, batch: logits

    _verify_test_loss.Options = _ScaleLossOpts
    register_loss("verify_test_loss", _verify_test_loss)
    register_preset(
        {
            "preset": {
                "name": "tiny/full-prec",
                "model": str(hf_dir),
                "method": "full",
            },
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 64}},
            "components": {
                "model": {"reduce_dtype": "float32"},
                "optimizer": {"type": "SGD", "master_dtype": "float32", "options": {"momentum": 0.9}},
                "loss": {"type": "verify_test_loss", "options": {"scale": 2.0}},
            },
        }
    )
    seen_configs.clear()
    full_checks = _by_name(verify_model(hf_dir, preset="tiny/full-prec", max_sequence_length=32, check_reuse=True))
    assert full_checks["its presets apply to a job"].ok is True, full_checks["its presets apply to a job"]
    assert full_checks["back-to-back TrainingJob runs release the device cleanly"].ok is True
    assert "lora" not in seen_configs[0]["training_config"]["sft_config"]
    assert seen_configs[0]["training_config"]["precision"] == {"reduce_dtype": "float32", "master_dtype": "float32"}
    assert seen_configs[0]["training_config"]["optimizer"] == {"type": "SGD", "momentum": 0.9, "lr": 1e-4}
    assert seen_configs[0]["training_config"]["sft_config"]["loss"] == {
        "type": "verify_test_loss",
        "options": {"scale": 2.0},
    }

    # LoRA preset bounds (max_rank + restricted target_modules) are respected by default and even when lora_targets=().
    register_preset(
        {
            "preset": {
                "name": "tiny/lora-bounded",
                "model": str(hf_dir),
                "method": "lora",
            },
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {
                "general": {"max_sequence_length": 64},
                "model": {"lora": {"max_rank": 2, "target_modules": ["q_proj", "o_proj"]}},
            },
        }
    )
    seen_configs.clear()
    bounded_checks = _by_name(
        verify_model(hf_dir, preset="tiny/lora-bounded", lora_targets=(), max_sequence_length=32, check_reuse=True)
    )
    assert bounded_checks["its presets apply to a job"].ok is True, bounded_checks["its presets apply to a job"]
    assert bounded_checks["back-to-back TrainingJob runs release the device cleanly"].ok is True
    assert seen_configs[0]["training_config"]["sft_config"]["lora"] == {
        "r": 2,
        "alpha": 4,
        "target_modules": ["q_proj", "o_proj"],
    }

    # A second run that fails (e.g. leaked device state) is reported as FAIL and still cleans up.
    events.clear()

    class FailingSecondJob(FakeJob):
        def train(self):
            if self.run_index == 2:
                raise RuntimeError("leaked tensor from first job")
            return super().train()

    monkeypatch.setattr("ttml.jobs.job.TrainingJob", FailingSecondJob)
    bad = _by_name(verify_model(hf_dir, max_sequence_length=32, check_reuse=True))
    assert bad["its presets apply to a job"].ok is True, bad["its presets apply to a job"]
    reuse_bad = bad["back-to-back TrainingJob runs release the device cleanly"]
    assert reuse_bad.ok is False and "leaked tensor from first job" in reuse_bad.detail
    assert events[-2:] == ["cleanup:2", "release"]

    # Specialized trainer that only fires on_step_end (no on_after_forward) with a metrics kwarg also works.
    seen_errors.clear()

    class StepEndOnlyJob(FakeJob):
        def train(self):
            try:
                for cb in self.callbacks:
                    cb.on_step_end(self, 1, metrics={"train_loss": 0.75})
            except BaseException as exc:
                seen_errors.append(type(exc))
                for cb in self.callbacks:
                    cb.on_train_error(self, exc)
                raise

    monkeypatch.setattr("ttml.jobs.job.TrainingJob", StepEndOnlyJob)
    step_only = _by_name(verify_model(hf_dir, max_sequence_length=32, check_reuse=True))
    assert step_only["its presets apply to a job"].ok is True, step_only["its presets apply to a job"]
    reuse_step = step_only["back-to-back TrainingJob runs release the device cleanly"]
    assert reuse_step.ok is True and "loss 0.7500" in reuse_step.detail and seen_errors == [_AbortStep]

    # Exercise _reuse_checks's fallback (can_apply_preset == False) when the preset's model_id != local hf_dir
    # and it has no hf_config: precision, optimizer, and loss still forward cleanly and pass read_config.
    register_trainable_model({"id": "hub-only/model"})
    register_preset(
        {
            "preset": {"name": "tiny/hub-only-full", "model": "hub-only/model", "method": "full"},
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 64}},
            "components": {
                "model": {"reduce_dtype": "float32"},
                "optimizer": {"type": "SGD", "master_dtype": "float32", "options": {"momentum": 0.9}},
                "loss": {"type": "verify_test_loss", "options": {"scale": 2.0}},
            },
        }
    )
    seen_configs.clear()
    monkeypatch.setattr("ttml.jobs.job.TrainingJob", FakeJob)
    fallback_checks = _by_name(
        verify_model(
            hf_dir, model_name="hub-only/model", preset="tiny/hub-only-full", max_sequence_length=32, check_reuse=True
        )
    )
    assert fallback_checks["back-to-back TrainingJob runs release the device cleanly"].ok is True
    assert seen_configs[0]["training_config"]["precision"] == {"reduce_dtype": "float32", "master_dtype": "float32"}
    assert seen_configs[0]["training_config"]["optimizer"] == {"type": "SGD", "momentum": 0.9, "lr": 1e-4}
    assert seen_configs[0]["training_config"]["sft_config"]["loss"] == {
        "type": "verify_test_loss",
        "options": {"scale": 2.0},
    }

    # Combined --device --check-reuse releases metal env between _device_checks and _reuse_checks.
    events.clear()
    with monkeypatch.context() as mp:
        mp.setattr(
            "ttml.jobs.verify._device_checks",
            lambda *_a, **_kw: (events.append("device_checks"), [Check("stub device", True, "ok")])[1],
        )
        combined = _by_name(verify_model(hf_dir, max_sequence_length=32, on_device=True, check_reuse=True))
    assert combined["stub device"].ok is True
    assert combined["back-to-back TrainingJob runs release the device cleanly"].ok is True
    assert events[:3] == ["device_checks", "release", "setup:1:hf"]


def test_hf_plan_load_refuses_bad_argument_types(hf_dir, expect_error):
    from ttml.formats.hf import HfCheckpoint, plan_load

    with expect_error(TypeError, "checkpoint must be an HfCheckpoint"):
        plan_load(str(hf_dir), object())  # type: ignore[arg-type]
    with HfCheckpoint(str(hf_dir)) as ckpt:
        with expect_error(TypeError, "spec must be an HfSpec"):
            plan_load(ckpt, object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "name, extra_preset, expected_detail",
    [
        ("tiny/bad-opt", {"components": {"optimizer": {"type": "UnregisteredOptXYZ"}}}, "UnregisteredOptXYZ"),
        ("tiny/bad-loss", {"components": {"loss": {"type": "unregistered_loss_xyz"}}}, "unregistered_loss_xyz"),
        ("tiny/bad-prov", {"components": {"model": {"provider": "unregistered_prov_xyz"}}}, "unregistered_prov_xyz"),
        (
            "tiny/bad-lora-targets",
            {
                "limits": {
                    "general": {"max_sequence_length": 64},
                    "model": {"lora": {"target_modules": ["q_proj", "nonexistent_proj"]}},
                }
            },
            "nonexistent_proj",
        ),
        (
            "tiny/embed-lora-target",
            {
                "limits": {
                    "general": {"max_sequence_length": 64},
                    "model": {"lora": {"target_modules": ["q_proj", "embed_tokens"]}},
                }
            },
            "embed_tokens",
        ),
    ],
    ids=["bad_optimizer", "bad_loss", "bad_provider", "nonexistent_lora_target", "embed_lora_target"],
)
def test_presets_apply_rejects_unregistered_components_and_invalid_lora_targets(
    hf_dir, registries, name, extra_preset, expected_detail
):
    preset_doc = {
        "preset": {"name": name, "model": str(hf_dir), "method": "lora"},
        "device": {"type": "p150", "mesh_shape": [1, 1]},
        "limits": {"general": {"max_sequence_length": 64}},
        **extra_preset,
    }
    register_preset(preset_doc)
    res = _by_name(verify_model(hf_dir, model_provider="hf", max_sequence_length=32))
    assert res["its presets apply to a job"].ok is False
    assert expected_detail in res["its presets apply to a job"].detail


def test_tp_empty_options_multidevice_logits_and_required_provider_options(hf_dir, registries, monkeypatch):
    """tensor_parallel respects explicit empty options, multi-device _logits gathers & resets graph, and required
    provider Options forward caller model_options in presets_apply."""
    import ttml
    import ttml.sharding as sharding_mod
    from ttml.jobs._block import Block, NonEmptyStr
    from ttml.jobs.model import HfModelProvider
    from ttml.jobs.verify import _logits

    tp_seen_opts: list[dict] = []

    class _RecordingProvider(HfModelProvider):
        Options = _RecordingOpts

        def __init__(self, settings, mesh):
            if mesh.tensor_parallel:
                tp_seen_opts.append(settings.options.model_dump(exclude_none=True))
            super().__init__(replace(settings, provider="hf", options={}, model_type="llama"), mesh)

    register_model_provider("rec_tp_prov", _RecordingProvider)
    presets_mod = importlib.import_module("ttml.jobs.presets")
    register_preset(
        {
            "preset": {"name": "rec/p150-lora", "model": str(hf_dir), "method": "lora"},
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 64}},
            "components": {"model": {"provider": "rec_tp_prov", "options": {"k": "v"}}},
        }
    )
    register_preset(
        {
            "preset": {"name": "rec/tp-empty-opts", "model": str(hf_dir), "method": "lora"},
            "device": {"type": "p300", "mesh_shape": [1, 2], "enable_tp": True},
            "limits": {"general": {"max_sequence_length": 64}},
            "components": {"model": {"provider": "rec_tp_prov", "options": {}}},
        }
    )
    tp_checks = _by_name(verify_model(hf_dir, preset="rec/p150-lora", lora_targets=(), max_sequence_length=32))
    assert tp_checks["the presets' tensor-parallel splits"].ok is True
    assert tp_checks["its presets apply to a job"].ok is True, tp_checks["its presets apply to a job"]
    assert tp_seen_opts == [{}], f"expected explicit empty options {{}}, got {tp_seen_opts}"

    reset_calls: list[int] = []
    gather_calls: list[bool] = []
    fake_out = np.arange(8, dtype=np.float32).reshape(1, 1, 2, 4)

    class _FakeSharding:
        def gather(self, _tensor, *, verify_replicas=False):
            gather_calls.append(verify_replicas)
            return fake_out

    with monkeypatch.context() as mp:
        mp.setattr(ttml.autograd.Tensor, "from_numpy", staticmethod(lambda arr, *_a, **_kw: arr))
        mp.setattr("ttml.common.utils.build_causal_mask", lambda _n, device=True: None)
        mp.setattr(
            ttml.autograd.AutoContext,
            "get_instance",
            lambda: SimpleNamespace(
                get_gradient_mode=lambda: None,
                set_gradient_mode=lambda _m: None,
                reset_graph=lambda: reset_calls.append(1),
            ),
        )
        mp.setattr(sharding_mod.Sharding, "from_tensor", classmethod(lambda cls, _t: _FakeSharding()))
        out = _logits(
            lambda _t, _m: object(),
            np.array([1, 2], dtype=np.int64),
            SimpleNamespace(mesh=SimpleNamespace(shape=(1, 2))),
        )
    assert gather_calls == [True] and reset_calls == [1]
    np.testing.assert_array_equal(out, fake_out.reshape(2, 4))

    class _ReqOptsProvider(HfModelProvider):
        class Options(Block):
            tag: NonEmptyStr

        Options.model_rebuild(_types_namespace={"NonEmptyStr": NonEmptyStr})

        def __init__(self, settings, mesh):
            super().__init__(replace(settings, provider="hf", options={}, model_type="llama"), mesh)

    register_model_provider("req_opts_prov", _ReqOptsProvider)
    presets_mod._PRESETS.pop("rec/p150-lora", None)
    presets_mod._PRESETS.pop("rec/tp-empty-opts", None)
    register_preset(
        {
            "preset": {"name": "req/p150-lora", "model": str(hf_dir), "method": "lora"},
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 64}},
            "components": {"model": {"provider": "req_opts_prov"}},
        }
    )
    req_checks = _by_name(
        verify_model(hf_dir, preset="req/p150-lora", model_options={"tag": "v1"}, max_sequence_length=32)
    )
    assert req_checks["its presets apply to a job"].ok is True, req_checks["its presets apply to a job"]


def test_embedding_placement_isolation_bounded_lora_and_reuse_error_unwinding(
    hf_dir, tmp_path, registries, monkeypatch, expect_error
):
    import ttml
    from llama_safetensors_helpers import hf_llama
    from ttml.jobs.model import HfModelProvider
    from ttml.jobs.verify import _preset_lora_params, _reuse_checks, _synthetic_dataset

    tied_dir = Path(hf_dir).parent / f"tied_tp_leak_{uuid.uuid4().hex[:8]}"
    hf_llama(tied_dir, tied=True)
    try:
        register_trainable_model({"id": str(tied_dir)})
        register_preset(
            {
                "preset": {"name": "tied/p150-rep", "model": str(tied_dir), "method": "lora"},
                "device": {"type": "p150", "mesh_shape": [1, 1]},
                "limits": {"general": {"max_sequence_length": 64}},
                "components": {"model": {"embedding_placement": "replicated"}},
            }
        )
        register_preset(
            {
                "preset": {"name": "tied/p300-tp", "model": str(tied_dir), "method": "lora"},
                "device": {"type": "p300", "mesh_shape": [1, 2], "enable_tp": True},
                "limits": {"general": {"max_sequence_length": 64}},
            }
        )
        leak_checks = _by_name(verify_model(tied_dir, preset="tied/p150-rep", max_sequence_length=32))
        assert leak_checks["the presets' tensor-parallel splits"].ok is True, leak_checks[
            "the presets' tensor-parallel splits"
        ]
    finally:
        shutil.rmtree(tied_dir, ignore_errors=True)

    with expect_error(SystemExit, "2"):
        main([str(hf_dir), "--model-options", '{"a": NaN}'])

    bounded_preset = register_preset(
        {
            "preset": {"name": "bounded/lora", "model": str(hf_dir), "method": "lora"},
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {
                "general": {"max_sequence_length": 64},
                "model": {"lora": {"max_rank": 4, "target_modules": ["q_proj", "o_proj"]}},
            },
        }
    )
    assert _preset_lora_params(bounded_preset, ["model.layers.0.self_attn.q_proj"], default_rank=8, strict=True) == (
        4,
        ["model.layers.0.self_attn.q_proj"],
    )
    with expect_error(ValueError, "not allowed by preset"):
        _preset_lora_params(bounded_preset, ["typo_proj"], default_rank=8, strict=True)
    disallowed_checks = _by_name(
        verify_model(hf_dir, preset="bounded/lora", lora_targets=["typo_proj"], max_sequence_length=32)
    )
    assert disallowed_checks["check_hf takes the checkpoint"].ok is False
    assert "not allowed by preset" in disallowed_checks["check_hf takes the checkpoint"].detail

    small_ds = _synthetic_dataset(str(tmp_path / "no_cfg"), 64, 4, vocab_size=32)
    assert all(0 <= tok < 32 for ex in small_ds.train_examples() for tok in ex["input_ids"])

    class _ExplodingJob:
        def __init__(self, callbacks=(), dataset=None):
            pass

        def setup(self, cfg):
            raise RuntimeError("root setup failure")

        def cleanup(self):
            pass

    with monkeypatch.context() as mp:
        mp.setattr("ttml.jobs.job.TrainingJob", _ExplodingJob)
        mp.setattr(
            ttml.core.distributed,
            "release_metal_env",
            lambda: (_ for _ in ()).throw(RuntimeError("secondary release error")),
        )
        reuse_res = _reuse_checks(
            str(hf_dir),
            str(hf_dir),
            SimpleNamespace(
                provider="hf",
                options={},
                max_sequence_length=32,
                model_type=None,
                runner_type=None,
                embedding_placement=None,
            ),
            {"mesh_shape": [1, 1]},
            SimpleNamespace(dp_size=1, fsdp=False),
            ("q_proj",),
            vocab_size=32,
        )
    assert len(reuse_res) == 1 and reuse_res[0].ok is False and "root setup failure" in reuse_res[0].detail

    # Caller model_type override preserved in presets_apply, and external providers skipping lora_targets still fail.
    compat_dir = Path(hf_dir).parent / f"compat_llama_{uuid.uuid4().hex[:8]}"
    shutil.copytree(hf_dir, compat_dir)
    try:
        cfg = json.loads((compat_dir / "config.json").read_text())
        cfg["model_type"] = "mistral_compat_test"
        (compat_dir / "config.json").write_text(json.dumps(cfg))
        register_trainable_model({"id": str(compat_dir)})
        register_preset(
            {
                "preset": {"name": "compat/lora", "model": str(compat_dir), "method": "lora"},
                "device": {"type": "p150", "mesh_shape": [1, 1]},
                "limits": {
                    "general": {"max_sequence_length": 64},
                    "model": {"lora": {"max_rank": 4, "target_modules": ["q_proj", "o_proj"]}},
                },
            }
        )
        compat_checks = _by_name(verify_model(compat_dir, model_type="llama", max_sequence_length=32))
        assert compat_checks["its presets apply to a job"].ok is True, compat_checks["its presets apply to a job"]

        class _NoLoraCheckProvider(HfModelProvider):
            Options = EmptyOptions

            def __init__(self, settings, mesh):
                super().__init__(replace(settings, provider="hf", options={}, model_type="llama", lora=None), mesh)

        register_model_provider("no_lora_check_prov", _NoLoraCheckProvider)
        register_preset(
            {
                "preset": {"name": "compat/bad-ext-targets", "model": str(compat_dir), "method": "lora"},
                "device": {"type": "p300", "mesh_shape": [1, 1]},
                "limits": {
                    "general": {"max_sequence_length": 64},
                    "model": {"lora": {"target_modules": ["q_proj", "typo_proj"]}},
                },
                "components": {"model": {"provider": "no_lora_check_prov"}},
            }
        )
        ext_bad = _by_name(verify_model(compat_dir, preset="compat/bad-ext-targets", max_sequence_length=32))
        assert ext_bad["its presets apply to a job"].ok is False
        assert "typo_proj" in ext_bad["its presets apply to a job"].detail
    finally:
        shutil.rmtree(compat_dir, ignore_errors=True)


@pytest.mark.requires_device
def test_external_provider_back_to_back_reuse_checks(hf_dir, tmp_path, registries, release_metal_env):
    """On a device, an external ModelProvider passes host checks + --check-reuse (two back-to-back TrainingJob runs
    with an aborted first job and release_metal_env() between them)."""
    release_metal_env()
    custom_dir = tmp_path / "custom_arch_dev"
    shutil.copytree(hf_dir, custom_dir)
    cfg = json.loads((custom_dir / "config.json").read_text())
    cfg["model_type"] = "custom_verify_arch"
    (custom_dir / "config.json").write_text(json.dumps(cfg))

    _register_custom_provider("custom_verify_dev")
    register_trainable_model(
        {
            "id": "my-org/custom-dev",
            "hf_config": {"model_type": "custom_verify_arch", "hidden_size": cfg["hidden_size"]},
        }
    )
    register_preset(
        {
            "preset": {
                "name": "custom-dev/p150-lora",
                "model": "my-org/custom-dev",
                "method": "lora",
            },
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 32}},
            "components": {"model": {"provider": "custom_verify_dev"}},
        }
    )

    checks = _by_name(
        verify_model(
            custom_dir,
            model_name="my-org/custom-dev",
            preset="custom-dev/p150-lora",
            max_sequence_length=32,
            check_reuse=True,
        )
    )
    failed = {name: check.detail for name, check in checks.items() if check.ok is False}
    assert not failed, failed
    assert checks["check_hf takes the checkpoint"].ok
    assert checks["its presets apply to a job"].ok
    assert checks["back-to-back TrainingJob runs release the device cleanly"].ok
    assert "2 jobs (1 aborted mid-step" in checks["back-to-back TrainingJob runs release the device cleanly"].detail


def test_verify_records_release_metal_env_failure_and_logits_reshards_fsdp(hf_dir, monkeypatch, expect_error):
    """If release_metal_env() fails between --device and --check-reuse, prior checks are returned with a failed
    release check instead of crashing; and _logits() reshards gathered FSDP submodules even when forward raises."""
    import ttml
    from ttml.jobs import verify as verify_mod

    device_sentinel = verify_mod.Check("device sentinel", True, "ok")
    reuse_called = []
    monkeypatch.setattr(verify_mod, "_device_checks", lambda *a, **kw: [device_sentinel])
    monkeypatch.setattr(verify_mod, "_reuse_checks", lambda *a, **kw: reuse_called.append(True) or [])
    monkeypatch.setattr(
        ttml.core.distributed,
        "release_metal_env",
        lambda: (_ for _ in ()).throw(RuntimeError("Cannot destroy MetalContext while devices are still open")),
    )
    checks = verify_model(hf_dir, max_sequence_length=32, on_device=True, check_reuse=True)
    by_name = _by_name(checks)
    assert by_name["device sentinel"].ok is True
    assert by_name["the device environment releases after device checks"].ok is False
    assert "devices are still open" in by_name["the device environment releases after device checks"].detail
    assert not reuse_called

    import contextlib

    resharded: list[bool] = []
    reset_called: list[bool] = []

    class _FakeFsdpModel:
        _fsdp_state = object()

        def named_modules(self):
            return [("", self)]

        def reshard(self):
            resharded.append(True)

        def __call__(self, *_a, **_kw):
            raise RuntimeError("boom in forward")

    monkeypatch.setattr(ttml.autograd.Tensor, "from_numpy", staticmethod(lambda *a, **kw: object()))
    monkeypatch.setattr("ttml.common.utils.build_causal_mask", lambda *a, **kw: object())
    monkeypatch.setattr("ttml.common.utils.no_grad", contextlib.nullcontext)
    monkeypatch.setattr(
        ttml.autograd.AutoContext,
        "get_instance",
        lambda: SimpleNamespace(reset_graph=lambda: reset_called.append(True)),
    )
    with expect_error(RuntimeError, "boom in forward"):
        verify_mod._logits(
            _FakeFsdpModel(), np.array([1, 2], dtype=np.int64), SimpleNamespace(mesh=SimpleNamespace(shape=(1, 1)))
        )
    assert resharded == [True] and reset_called == [True]
