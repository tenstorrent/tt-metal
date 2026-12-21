# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The bring-up kit (``ttml.training.bringup``) on a small Llama ``transformers`` saves, and on bring-ups that get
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
from ttml.training import register_preset
from ttml.training.bringup import check_bringup, main

safetensors_numpy = pytest.importorskip("safetensors.numpy")
pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    from test_llama_safetensors_loader import hf_llama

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
    """The presets as the test found them, afterwards."""
    presets = importlib.import_module("ttml.training.presets")
    presets._load_builtins()
    saved = dict(presets._PRESETS)
    yield
    presets._PRESETS.clear()
    presets._PRESETS.update(saved)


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
