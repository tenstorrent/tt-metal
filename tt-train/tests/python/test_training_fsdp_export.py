# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.jobs`` at scale: a full fine-tune sharded with FSDP, and its ``tt`` checkpoints exported as HuggingFace
model directories on the host (``ttml.jobs.export``)."""

from __future__ import annotations

import json

import numpy as np
import pytest

import ttnn
import ttml
from ttml.jobs import JobCallback, TrainingJob, read_config
from ttml.jobs.export import export_training_checkpoint, main

from test_jobs import _config, _provider, _run, _sft

safetensors_numpy = pytest.importorskip("safetensors.numpy")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    from llama_safetensors_helpers import hf_llama

    directory = tmp_path_factory.mktemp("llama")
    hf_llama(directory, tied=False)
    return directory


@pytest.fixture(scope="module", autouse=True)
def _no_open_device(release_metal_env):
    """``TrainingJob`` opens and closes its own device: start and end the module with none open."""
    release_metal_env()
    yield
    release_metal_env()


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
    from dataclasses import replace

    from ttml.models import check_hf, from_hf
    from ttml.modules import LoraConfig
    from ttml.parallel import TPStrategy

    with expect_error(ValueError, "FSDP with tensor parallel isn't supported yet"):
        from_hf(hf_dir, max_sequence_length=32, tp_strategy=TPStrategy.TENSOR, fsdp=[])
    with expect_error(TypeError, "fsdp must be a list of regex patterns"):
        from_hf(hf_dir, max_sequence_length=32, fsdp="ln_fc")  # type: ignore[arg-type]
    with expect_error(TypeError, "tp_strategy must be a TPStrategy"):
        from_hf(hf_dir, max_sequence_length=32, tp_strategy="bad", fsdp=[])  # type: ignore[arg-type]

    lora_cfg = LoraConfig(rank=4, alpha=8, target_modules=["q_proj"])
    spec_none = check_hf(hf_dir, max_sequence_length=32, tp_strategy=TPStrategy.NONE)
    with expect_error(ValueError, "LoRA under FSDP isn't supported yet"):
        from_hf(replace(spec_none, lora_config=lora_cfg), fsdp=[])
    with expect_error(ValueError, "LoRA under FSDP isn't supported yet"):
        from_hf(hf_dir, max_sequence_length=32, lora=lora_cfg, fsdp=[])


def test_a_checkpoint_without_a_dcp_state_is_refused(tmp_path, monkeypatch, expect_error):
    import ttml.distributed_checkpointing as dcp

    with expect_error(FileNotFoundError, "holds no complete dcp state"):
        export_training_checkpoint(tmp_path / "ckpt-step-1", tmp_path / "out")

    # Missing IDENTITY and non-SFT strategy IDENTITY are refused cleanly with ValueError.
    ckpt = tmp_path / "fake_ckpt"
    (ckpt / "state").mkdir(parents=True)
    monkeypatch.setattr(dcp, "is_complete", lambda _p: True)
    monkeypatch.setattr(dcp, "read_header", lambda _p: {})
    with expect_error(ValueError, "no ttml.jobs run saved"):
        export_training_checkpoint(ckpt, tmp_path / "out")
    monkeypatch.setattr(dcp, "read_header", lambda _p: {"job": {"custom_strategy": True}})
    with expect_error(ValueError, "not saved by an SFT ttml.jobs run"):
        export_training_checkpoint(ckpt, tmp_path / "out")


# ── Device ──


@pytest.mark.timeout(1800)
@pytest.mark.requires_device
def test_an_fsdp_run_trains_as_one_device_does_with_every_weight_sharded(
    hf_dir, tmp_path, fresh_metal_env, skip_if_host_too_small, monkeypatch
):
    """Two devices, each with half of every weight and of every batch: the losses and the model one device gives."""
    skip_if_host_too_small((1, 2), "an FSDP run")

    class Losses(JobCallback):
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
    _run(TrainingJob([one], dataset=_provider()), _config(hf_dir, tmp_path / "one", **keys))
    config = {**_config(hf_dir, tmp_path / "two", **keys), "device_config": FSDP}
    _sft(config)["checkpoint"]["resume_state"] = True
    with fresh_metal_env((1, 2), what="an FSDP run"):
        _run(TrainingJob([two], dataset=_provider()), config)
    assert not any(one.sharded.values())
    assert two.sharded and all(two.sharded.values()), "every weight sharded over the fsdp axis"
    assert len(two.train) == 3 and two.train == pytest.approx(one.train, rel=2e-2)
    ones, twos = _tensors(tmp_path / "one" / "ckpt-step-3"), _tensors(tmp_path / "two" / "ckpt-step-3")
    assert ones.keys() == twos.keys()
    for name in ones:
        a, b = ones[name].astype(np.float32), twos[name].astype(np.float32)
        assert np.linalg.norm(a - b) <= 2e-2 * np.linalg.norm(a), name
    # Exporting the 2-device FSDP DCP state offline on the host matches its in-process HF checkpoint bit-for-bit.
    monkeypatch.setattr(
        ttml, "open_device_mesh", lambda *a, **k: (_ for _ in ()).throw(AssertionError("opened device"))
    )
    offline = export_training_checkpoint(tmp_path / "two" / "ckpt-step-3", tmp_path / "two_exported")
    off_tensors = _tensors(offline)
    assert off_tensors.keys() == twos.keys() and all(np.array_equal(off_tensors[n], twos[n]) for n in twos)


@pytest.mark.requires_device
def test_a_tt_checkpoint_exports_as_the_hf_checkpoint_of_its_step(hf_dir, tmp_path, monkeypatch, capsys):
    """An hf checkpoint with resume_state holds both: the HF files written in-process, and the state exported here
    with no device must give the same model."""
    config = _config(hf_dir, tmp_path / "run", lora=False, fmt="hf", max_steps=2)
    _sft(config)["checkpoint"]["resume_state"] = True
    _run(TrainingJob(dataset=_provider()), config)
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
    _run(TrainingJob(dataset=_provider()), _config(hf_dir, tmp_path, fmt="tt", max_steps=1))
    with expect_error(ValueError, "is a LoRA run's: its state holds the adapters, not the model"):
        export_training_checkpoint(tmp_path / "ckpt-step-1", tmp_path / "out")
