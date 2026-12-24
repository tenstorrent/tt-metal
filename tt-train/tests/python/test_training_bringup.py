# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The bring-up kit (``ttml.jobs.bringup``) on a small Llama ``transformers`` saves, and on bring-ups that get
something wrong: a tensor nothing reads, a layout that leaves a parameter out, a preset the model can't split for, a
preset whose hf_config isn't the model's, an adapter PEFT reads as another projection."""

from __future__ import annotations

import importlib
import json
import re
import shutil
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from ttml.models import Llama
from ttml.jobs import register_preset
from ttml.jobs.bringup import check_bringup, main

safetensors_numpy = pytest.importorskip("safetensors.numpy")
pytest.importorskip("transformers")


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
def registries():
    """The presets and model providers as the test found them, afterwards."""
    presets = importlib.import_module("ttml.jobs.presets")
    model_mod = importlib.import_module("ttml.jobs.model")
    presets._load_builtins()
    saved_presets = dict(presets._PRESETS)
    saved_providers = dict(model_mod._MODEL_PROVIDERS._factories)
    yield
    presets._PRESETS.clear()
    presets._PRESETS.update(saved_presets)
    model_mod._MODEL_PROVIDERS._factories.clear()
    model_mod._MODEL_PROVIDERS._factories.update(saved_providers)


def _by_name(checks) -> dict:
    return {check.name: check for check in checks}


@pytest.fixture
def no_norm(monkeypatch):
    """Patch Llama.hf_spec to leave the final norm out."""
    from dataclasses import replace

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


def test_a_checkpoint_the_package_builds_passes_the_checks_that_need_no_device(hf_dir):
    checks = _by_name(check_bringup(hf_dir))
    assert checks["check_hf takes the checkpoint"].ok and checks["the layout reads every tensor"].ok
    assert checks["the presets' tensor-parallel splits"].ok is None, "no preset covers it"
    assert checks["its presets apply to a job"].ok is None


def test_a_tensor_nothing_reads_is_reported_naming_it(hf_dir, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(hf_dir, copy)
    tensors = safetensors_numpy.load_file(str(copy / "model.safetensors"))
    tensors["model.extra.weight"] = np.zeros((4, 4), dtype=ml_dtypes.bfloat16)
    safetensors_numpy.save_file(tensors, str(copy / "model.safetensors"))
    check = _by_name(check_bringup(copy))["the layout reads every tensor"]
    assert check.ok is False and "['model.extra.weight']" in check.detail


def test_a_layout_that_leaves_a_parameter_out_is_reported_naming_its_tensor(hf_dir, no_norm):
    check = _by_name(check_bringup(hf_dir, model_type=no_norm))["the layout reads every tensor"]
    assert check.ok is False and "['model.norm.weight']" in check.detail


def test_the_presets_of_the_model_are_checked(hf_dir, registries):
    def preset(name, mesh, tp):
        register_preset(
            {
                "preset": {
                    "name": name,
                    "models": [str(hf_dir)],
                    "device_type": "p150",
                    "method": "lora",
                    "limits": {"max_sequence_length": 64, "max_tokens_per_device": 64},
                },
                "device_config": {"mesh_shape": mesh, "enable_tp": tp},
            }
        )

    preset("tiny/one", [1, 1], False)
    preset("tiny/two", [1, 2], True)
    checks = _by_name(check_bringup(hf_dir))
    assert (
        checks["the presets' tensor-parallel splits"].ok
        and "[2]" in checks["the presets' tensor-parallel splits"].detail
    )
    assert checks["its presets apply to a job"].detail == "tiny/one, tiny/two"
    preset("tiny/four", [1, 4], True)  # 2 key/value heads don't split over 4 devices
    check = _by_name(check_bringup(hf_dir))["the presets' tensor-parallel splits"]
    assert check.ok is False and "divisible by TP size" in check.detail


def test_a_presets_hf_config_must_be_the_checkpoints(hf_dir, registries):
    """A preset names the model's hub id; its hf_config, what covers local copies of the model, is checked against
    the checkpoint. Without a model name, the presets are the ones whose hf_config the checkpoint has."""
    hidden = json.loads((hf_dir / "config.json").read_text())["hidden_size"]

    def preset(name, hidden_size):
        register_preset(
            {
                "preset": {
                    "name": name,
                    "models": ["my-org/tiny"],
                    "hf_config": {"model_type": "llama", "hidden_size": hidden_size},
                    "device_type": "p150",
                    "method": "full",
                    "limits": {"max_sequence_length": 64, "max_tokens_per_device": 64},
                },
                "device_config": {"mesh_shape": [1, 1]},
            }
        )

    preset("tiny/one", hidden)
    for name in ("my-org/tiny", None):
        check = _by_name(check_bringup(hf_dir, model_name=name))["its presets apply to a job"]
        assert check.ok and check.detail == "tiny/one", name
    preset("tiny/wider", 2 * hidden)
    check = _by_name(check_bringup(hf_dir, model_name="my-org/tiny"))["its presets apply to a job"]
    assert check.ok is False and f"its config.json has hidden_size {hidden}, not {2 * hidden}" in check.detail


def test_the_command_line_reports_and_fails_on_a_failed_check(hf_dir, monkeypatch, capsys):
    from dataclasses import replace

    assert main([str(hf_dir), "--logits-tolerance", "0.05"]) == 0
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
    assert main([str(hf_dir)]) == 1
    assert "FAIL  the layout reads every tensor" in capsys.readouterr().out


def test_bringup_guards_nan_logits_seq_len_ignored_keys_and_2d_tp(hf_dir, tmp_path, registries, expect_error):
    from llama_safetensors_helpers import hf_llama
    from ttml.jobs.bringup import _off

    # _off refuses NaN/Inf and zero-norm reference logits instead of silently passing.
    ones = np.ones((2, 4), dtype=np.float32)
    with expect_error(AssertionError, "non-finite"):
        _off(np.array([[np.nan, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32), ones)
    with expect_error(AssertionError, "non-finite"):
        _off(ones, np.array([[np.inf, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    with expect_error(AssertionError, "zero norm"):
        _off(ones, np.zeros((2, 4), dtype=np.float32))

    # Non-tile-aligned or < 32 max_sequence_length is refused up front.
    with expect_error(ValueError, "at least 32"):
        check_bringup(hf_dir, max_sequence_length=16)
    with expect_error(ValueError, "multiple of 32"):
        check_bringup(hf_dir, max_sequence_length=48)

    # Ignored checkpoint keys (rotary_emb.inv_freq) are allowed by _unread_tensors.
    with_inv = tmp_path / "with_inv_freq"
    shutil.copytree(hf_dir, with_inv)
    tensors = safetensors_numpy.load_file(str(with_inv / "model.safetensors"))
    tensors["model.layers.0.self_attn.rotary_emb.inv_freq"] = np.zeros((16,), dtype=np.float32)
    safetensors_numpy.save_file(tensors, str(with_inv / "model.safetensors"))
    assert _by_name(check_bringup(with_inv))["the layout reads every tensor"].ok

    # Hybrid [2, 2] DDP+TP preset checks tp_size=2 (not 4), and tied Llama TP auto-uses VocabParallel.
    tied_dir = tmp_path / "tied_llama"
    hf_llama(tied_dir, tied=True)
    register_preset(
        {
            "preset": {
                "name": "tiny/dp-tp-2x2",
                "models": [str(tied_dir)],
                "device_type": "p300x2",
                "method": "lora",
                "limits": {"max_sequence_length": 64, "max_tokens_per_device": 128},
            },
            "device_config": {"mesh_shape": [2, 2], "enable_ddp": True, "enable_tp": True},
        }
    )
    tp_check = _by_name(check_bringup(tied_dir))["the presets' tensor-parallel splits"]
    assert tp_check.ok and "[2]" in tp_check.detail, tp_check


@pytest.mark.requires_device
@pytest.mark.parametrize("checkpoint", ["hf_dir", "fp32_dir"], ids=["bfloat16", "float32"])
def test_the_device_checks_pass_on_a_model_ttml_builds(checkpoint, request, release_metal_env):
    """In bfloat16, and in float32, which the model holds in bfloat16: its export is the checkpoint rounded to it."""
    release_metal_env()
    checks = _by_name(check_bringup(request.getfixturevalue(checkpoint), max_sequence_length=32, on_device=True))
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
    """A bring-up whose adapters PEFT reads as other projections, the same way on export and on load (as a wrong
    mapping does), round-trips: only peft's logits tell. Here q_proj's and o_proj's adapters (of one shape) trade
    names."""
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
    checks = _by_name(check_bringup(hf_dir, max_sequence_length=32, lora_targets=("q_proj", "o_proj"), on_device=True))
    assert checks["a PEFT adapter exported from it loads back"].ok, "the round trip can't tell"
    check = checks["its logits with a PEFT adapter match peft's"]
    assert check.ok is False and "off peft's" in check.detail, check


@pytest.mark.requires_device
def test_a_parameter_left_at_its_initial_value_fails_the_build(hf_dir, no_norm, release_metal_env):
    release_metal_env()
    check = _by_name(check_bringup(hf_dir, model_type=no_norm, max_sequence_length=32, on_device=True))[
        "it builds with every parameter loaded"
    ]
    assert check.ok is False and "Llama/ln_fc/gamma" in check.detail


def _register_custom_provider(name: str):
    """Register an external ModelProvider that accepts a custom HF model_type unknown to ttml.models.check_hf."""
    from dataclasses import replace

    from ttml.jobs import register_model_provider
    from ttml.jobs.model import HfModelProvider

    class CustomBringupProvider(HfModelProvider):
        def __init__(self, settings, mesh):
            # Pretend the checkpoint's custom model_type maps onto Llama underneath (real bring-ups build their own
            # AbstractModuleBase + hf_spec). Strip custom options before delegating to HfModelProvider.
            self.custom_options = dict(settings.options)
            super().__init__(replace(settings, provider="hf", options={}, model_type="llama"), mesh)

    register_model_provider(name, CustomBringupProvider)
    return CustomBringupProvider


def test_an_external_model_provider_passes_bringup_checks_without_device(hf_dir, tmp_path, registries):
    """A bring-up package whose model_type is unknown to ttml.models.check_hf registers a ModelProvider and a Preset
    pinning sft_config.model.provider; check_bringup validates it via --preset, --model-provider, or preset lookup."""
    custom_dir = tmp_path / "custom_arch"
    shutil.copytree(hf_dir, custom_dir)
    cfg = json.loads((custom_dir / "config.json").read_text())
    cfg["model_type"] = "custom_bringup_arch"
    (custom_dir / "config.json").write_text(json.dumps(cfg))

    # Built-in hf provider refuses the unknown model_type.
    hf_checks = _by_name(check_bringup(custom_dir))
    assert hf_checks["check_hf takes the checkpoint"].ok is False
    assert "custom_bringup_arch" in hf_checks["check_hf takes the checkpoint"].detail

    _register_custom_provider("custom_bringup")
    register_preset(
        {
            "preset": {
                "name": "custom/p150-lora",
                "models": ["my-org/custom-model"],
                "hf_config": {"model_type": "custom_bringup_arch", "hidden_size": cfg["hidden_size"]},
                "device_type": "p150",
                "method": "lora",
                "limits": {"max_sequence_length": 64, "max_tokens_per_device": 64},
            },
            "device_config": {"mesh_shape": [1, 1]},
            "training_config": {"sft_config": {"model": {"provider": "custom_bringup", "options": {"tag": "v1"}}}},
        }
    )

    # Auto-resolved from covering preset, explicit --preset, and explicit --model-provider all pass.
    for kwargs in (
        {"model_name": "my-org/custom-model"},
        {"model_name": "my-org/custom-model", "preset": "custom/p150-lora"},
        {"model_provider": "custom_bringup", "model_options": {"tag": "v1"}},
    ):
        checks = _by_name(check_bringup(custom_dir, max_sequence_length=32, **kwargs))
        failed = {k: v.detail for k, v in checks.items() if v.ok is False}
        assert not failed, (kwargs, failed)
        assert checks["check_hf takes the checkpoint"].ok
        assert checks["the layout reads every tensor"].ok
        assert checks["its presets apply to a job"].ok

    # Unknown preset fails cleanly.
    bad = _by_name(check_bringup(custom_dir, preset="custom/does-not-exist"))
    assert bad["the preset exists"].ok is False

    # CLI flags --model-provider, --model-options, and --preset all parse and pass.
    assert main([str(custom_dir), "--model-name", "my-org/custom-model", "--preset", "custom/p150-lora"]) == 0
    assert main([str(custom_dir), "--model-provider", "custom_bringup", "--model-options", '{"tag": "v1"}']) == 0


def test_check_reuse_aborts_first_job_releases_metal_env_and_runs_second_job(hf_dir, monkeypatch):
    """Host-only test of --check-reuse: verifies two jobs run on one TrainingJob instance with release_metal_env()
    between them and after the second run, and that a failing second run reports FAIL."""
    import ttml

    from ttml.jobs.bringup import _AbortStep

    events: list[str] = []

    class FakeJob:
        def __init__(self, callbacks=(), dataset=None):
            self.callbacks = list(callbacks)
            self.dataset = dataset
            self.run_index = 0

        def setup(self, config):
            self.run_index += 1
            events.append(f"setup:{self.run_index}:{config['training_config']['sft_config']['model']['provider']}")

        def train(self):
            events.append(f"train:{self.run_index}")
            try:
                for cb in self.callbacks:
                    cb.on_after_forward(self, None, 1.25)
                for cb in self.callbacks:
                    cb.on_step_end(self, 1, 1.25, 1e-4)
            except BaseException as exc:
                for cb in self.callbacks:
                    cb.on_train_error(self, exc)
                raise

        def cleanup(self):
            events.append(f"cleanup:{self.run_index}")

    monkeypatch.setattr("ttml.jobs.job.TrainingJob", FakeJob)
    monkeypatch.setattr(ttml.core.distributed, "release_metal_env", lambda: events.append("release"))

    checks = _by_name(check_bringup(hf_dir, max_sequence_length=32, check_reuse=True))
    reuse = checks["back-to-back TrainingJob runs release the device cleanly"]
    assert reuse.ok is True, reuse.detail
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

    # A second run that fails (e.g. leaked device state) is reported as FAIL and still cleans up.
    events.clear()

    class FailingSecondJob(FakeJob):
        def train(self):
            if self.run_index == 2:
                raise RuntimeError("leaked tensor from first job")
            return super().train()

    monkeypatch.setattr("ttml.jobs.job.TrainingJob", FailingSecondJob)
    bad = _by_name(check_bringup(hf_dir, max_sequence_length=32, check_reuse=True))
    reuse_bad = bad["back-to-back TrainingJob runs release the device cleanly"]
    assert reuse_bad.ok is False and "leaked tensor from first job" in reuse_bad.detail
    assert events[-2:] == ["cleanup:2", "release"]
    assert _AbortStep.__name__ == "_AbortStep"


@pytest.mark.requires_device
def test_external_provider_device_and_back_to_back_reuse_checks(hf_dir, tmp_path, registries, release_metal_env):
    """On a device, an external ModelProvider passes both --device checks and --check-reuse (two back-to-back
    TrainingJob runs with an aborted first job and release_metal_env() between them)."""
    release_metal_env()
    custom_dir = tmp_path / "custom_arch_dev"
    shutil.copytree(hf_dir, custom_dir)
    cfg = json.loads((custom_dir / "config.json").read_text())
    cfg["model_type"] = "custom_bringup_arch"
    (custom_dir / "config.json").write_text(json.dumps(cfg))

    _register_custom_provider("custom_bringup_dev")
    register_preset(
        {
            "preset": {
                "name": "custom-dev/p150-lora",
                "models": ["my-org/custom-dev"],
                "hf_config": {"model_type": "custom_bringup_arch", "hidden_size": cfg["hidden_size"]},
                "device_type": "p150",
                "method": "lora",
                "limits": {"max_sequence_length": 32, "max_tokens_per_device": 64},
            },
            "device_config": {"mesh_shape": [1, 1]},
            "training_config": {"sft_config": {"model": {"provider": "custom_bringup_dev"}}},
        }
    )

    checks = _by_name(
        check_bringup(
            custom_dir,
            model_name="my-org/custom-dev",
            preset="custom-dev/p150-lora",
            max_sequence_length=32,
            on_device=True,
            check_reuse=True,
        )
    )
    failed = {name: check.detail for name, check in checks.items() if check.ok is False}
    assert not failed, failed
    assert checks["it builds with every parameter loaded"].ok
    assert checks["its HF export gives back the checkpoint"].ok
    assert checks["a PEFT adapter exported from it loads back"].ok
    assert checks["back-to-back TrainingJob runs release the device cleanly"].ok
    assert "2 jobs (1 aborted mid-step" in checks["back-to-back TrainingJob runs release the device cleanly"].detail
