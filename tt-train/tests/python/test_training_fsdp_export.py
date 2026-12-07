# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.training`` at scale: a full fine-tune sharded with FSDP, and its ``tt`` checkpoints exported as HuggingFace
model directories on the host (``ttml.training.export``)."""

from __future__ import annotations

import json

import numpy as np
import pytest

import ttnn
import ttml
from ttml.training import Training, TrainingCallback, read_config
from ttml.training.export import export_training_checkpoint, main

from test_training import _config, _provider, _run, _sft

safetensors_numpy = pytest.importorskip("safetensors.numpy")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    from test_llama_safetensors_loader import hf_llama

    directory = tmp_path_factory.mktemp("llama")
    hf_llama(directory, tied=False)
    return directory


@pytest.fixture(scope="module", autouse=True)
def _no_open_device(release_metal_env):
    """``Training`` opens and closes its own device: start the module with none open."""
    release_metal_env()
    yield


FSDP = {"mesh_shape": [1, 2], "enable_fsdp": True}


def _tensors(directory) -> dict[str, np.ndarray]:
    tensors = {}
    for path in sorted(directory.glob("*.safetensors")):
        tensors.update(safetensors_numpy.load_file(str(path)))
    return tensors


# ── Device-free ──


def test_fsdp_is_read_and_what_it_does_not_run_is_refused(hf_dir, expect_error):
    config = {**_config(hf_dir, lora=False), "device_config": {**FSDP, "fsdp_replicate_params": [r"ln_fc"]}}
    device = read_config(config).device
    assert device.enable_fsdp and device.fsdp_replicate_params == [r"ln_fc"]
    with expect_error(ValueError, "LoRA under FSDP isn't supported yet"):
        read_config({**_config(hf_dir), "device_config": FSDP})
    with expect_error(ValueError, r"doesn't run device_config.enable_ddp with enable_fsdp \(HSDP\) yet"):
        read_config(
            {
                **_config(hf_dir, lora=False),
                "device_config": {"mesh_shape": [2, 2], "enable_ddp": True, "enable_fsdp": True},
            }
        )
    with expect_error(ValueError, "doesn't run device_config.enable_tp with enable_fsdp yet"):
        read_config(
            {
                **_config(hf_dir, lora=False),
                "device_config": {"mesh_shape": [2, 2], "enable_tp": True, "enable_fsdp": True},
            }
        )


def test_from_hf_refuses_fsdp_with_tensor_parallel(hf_dir, expect_error):
    """Refused before it reads the checkpoint or touches a device: the combination has no test yet."""
    from ttml.models import from_hf
    from ttml.parallel import TPStrategy

    with expect_error(ValueError, "FSDP with tensor parallel isn't supported yet"):
        from_hf(hf_dir, max_sequence_length=32, tp_strategy=TPStrategy.TENSOR, fsdp=[])


def test_a_checkpoint_without_a_dcp_state_is_refused(tmp_path, expect_error):
    with expect_error(FileNotFoundError, "holds no complete dcp state"):
        export_training_checkpoint(tmp_path / "ckpt-step-1", tmp_path / "out")


# ── Device ──


@pytest.mark.requires_device
def test_an_fsdp_run_trains_as_one_device_does_with_every_weight_sharded(hf_dir, tmp_path, fresh_metal_env):
    """Two devices, each with half of every weight and of every batch: the losses and the model one device gives."""

    class Losses(TrainingCallback):
        def __init__(self) -> None:
            self.train: list[float] = []
            self.sharded: dict[str, bool] = {}

        def on_train_begin(self, trainer):
            for name, tensor in trainer.model.parameters().items():
                placements = ttml.Sharding.from_tensor(tensor).placements
                self.sharded[name] = any(isinstance(p, ttnn.PlacementShard) for p in placements)

        def on_step_end(self, trainer, step, loss, lr):
            self.train.append(loss)

    one, two = Losses(), Losses()
    keys = dict(lora=False, max_steps=3, eval_on_start=False, eval_on_end=False, model_save_interval=3)
    _run(Training([one], dataset=_provider()), _config(hf_dir, tmp_path / "one", **keys))
    config = {**_config(hf_dir, tmp_path / "two", **keys), "device_config": FSDP}
    with fresh_metal_env((1, 2), what="an FSDP run"):
        _run(Training([two], dataset=_provider()), config)
    assert not any(one.sharded.values())
    assert two.sharded and all(two.sharded.values()), "every weight sharded over the fsdp axis"
    assert len(two.train) == 3 and two.train == pytest.approx(one.train, rel=2e-2)
    ones, twos = _tensors(tmp_path / "one" / "ckpt-step-3"), _tensors(tmp_path / "two" / "ckpt-step-3")
    assert ones.keys() == twos.keys()
    for name in ones:
        a, b = ones[name].astype(np.float32), twos[name].astype(np.float32)
        assert np.linalg.norm(a - b) <= 2e-2 * np.linalg.norm(a), name


@pytest.mark.requires_device
def test_a_tt_checkpoint_exports_as_the_hf_checkpoint_of_its_step(hf_dir, tmp_path, monkeypatch, capsys):
    """An hf checkpoint with resume_state holds both: the HF files written in-process, and the state exported here
    with no device must give the same model."""
    config = _config(hf_dir, tmp_path / "run", lora=False, fmt="hf", max_steps=2)
    _sft(config)["checkpoint"]["resume_state"] = True
    _run(Training(dataset=_provider()), config)
    checkpoint = tmp_path / "run" / "ckpt-step-2"

    def no_device(*args, **kwargs):
        raise AssertionError("the export opened a device")

    monkeypatch.setattr(ttml, "open_device_mesh", no_device)
    exported = export_training_checkpoint(checkpoint, tmp_path / "exported")
    written, read = _tensors(checkpoint), _tensors(exported)
    assert written.keys() == read.keys() and all(np.array_equal(written[n], read[n]) for n in written)
    assert json.loads((exported / "config.json").read_text()) == json.loads((checkpoint / "config.json").read_text())

    assert main([str(checkpoint), str(tmp_path / "cli"), "--dtype", "float32"]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "cli")
    assert {array.dtype for array in _tensors(tmp_path / "cli").values()} == {np.dtype(np.float32)}

    ids = np.array([[1, 5, 9, 13, 17, 21, 25, 29]])
    with torch.no_grad():
        logits = [
            transformers.AutoModelForCausalLM.from_pretrained(str(d)).eval()(torch.from_numpy(ids)).logits
            for d in (checkpoint, exported)
        ]
    assert torch.equal(logits[0], logits[1])


@pytest.mark.requires_device
def test_a_lora_runs_checkpoint_is_refused(hf_dir, tmp_path, expect_error):
    _run(Training(dataset=_provider()), _config(hf_dir, tmp_path, fmt="tt", max_steps=1))
    with expect_error(ValueError, "is a LoRA run's: its state holds the adapters, not the model"):
        export_training_checkpoint(tmp_path / "ckpt-step-1", tmp_path / "out")
