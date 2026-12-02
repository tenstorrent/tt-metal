# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.jobs.TrainingJob`` with the SFT strategy, on a small Llama ``transformers`` saves.

The job holds no loop: a short run through it must equal the same run built by hand with ``SFTTrainer``. Around the
loop it owns the error hooks, validation at the ends of the run, the checkpoints and cleanup.
"""

from __future__ import annotations

import json
from functools import partial

import numpy as np
import pytest
from pydantic import ValidationError

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
from ttml.jobs import InMemoryProvider, JobCallback, SFTJobConfig, TrainingJob

SEQ = 32


@pytest.fixture(scope="module", autouse=True)
def _no_open_device(release_metal_env):
    """The job opens and closes its own device: start the module with none open."""
    release_metal_env()
    yield


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    from test_llama_safetensors_loader import hf_llama

    directory = tmp_path_factory.mktemp("llama")
    hf_llama(directory, tied=False)
    return directory


def _examples(n: int, seed: int) -> list[dict]:
    """Prompt/response examples of different lengths, up to SEQ: the job pads every batch to SEQ."""
    rng = np.random.default_rng(seed)
    examples = []
    for i in range(n):
        length = SEQ - 3 * (i % 4)
        ids = rng.integers(1, 128, length + 1).tolist()
        prompt = 8
        labels = [-100] * (prompt - 1) + ids[prompt:]
        examples.append({"input_ids": ids[:-1], "labels": labels[:length]})
    return examples


def _provider() -> InMemoryProvider:
    return InMemoryProvider(_examples(8, seed=0), _examples(3, seed=1))


def _config(hf_dir, out=None, lora=True, fmt=None, **run) -> dict:
    """A small job; with *out*, checkpoints every 2 steps in *fmt* (by default the adapter of a LoRA run, the model of a
    full fine-tune)."""
    config = {
        "model": {"name": str(hf_dir), "max_sequence_length": SEQ},
        "data": {"provider": "in_memory", "batch_size": 2},
        "optimizer": {"type": "AdamW", "lr": 1e-3},
        "run": {"max_steps": 4, **run},
    }
    if lora:
        config["model"]["lora"] = {"r": 4, "alpha": 8, "target_modules": ["q_proj", "v_proj"]}
    if out is not None:
        config["checkpoint"] = {"output_dir": str(out), "format": fmt or ("peft" if lora else "hf"), "every": 2}
    return config


class Record(JobCallback):
    def __init__(self) -> None:
        self.events: list[tuple] = []

    def on_eval_end(self, trainer, step, eval_loss):
        self.events.append(("eval", step, eval_loss))

    def on_save(self, trainer, step, path):
        self.events.append(("save", step, path))

    def on_train_end(self, trainer):
        self.events.append(("end",))

    def on_setup_error(self, job, exception):
        self.events.append(("setup_error", type(exception).__name__))

    def on_train_error(self, trainer, exception):
        self.events.append(("train_error", str(exception)))


def _run(job: TrainingJob, config) -> None:
    try:
        job.setup(config)
        job.train()
    finally:
        job.cleanup()


# ── Device-free: the config and a setup that fails early ──


def test_the_config_is_checked_field_by_field(hf_dir, expect_error):
    with expect_error(ValidationError, "exactly one of run.max_steps and run.epochs"):
        SFTJobConfig.model_validate(_config(hf_dir, epochs=1))
    with expect_error(ValidationError, "multiple of 32"):
        SFTJobConfig.model_validate({**_config(hf_dir), "model": {"name": str(hf_dir), "max_sequence_length": 50}})
    with expect_error(ValidationError, "learning_rate"):
        SFTJobConfig.model_validate({**_config(hf_dir), "learning_rate": 1e-3})


def test_the_checkpoint_format_is_named_and_suits_the_run(hf_dir, expect_error):
    for lora, fmt in [(True, "peft"), (True, "tt"), (False, "hf"), (False, "tt")]:
        SFTJobConfig.model_validate(_config(hf_dir, "out", lora=lora, fmt=fmt))
    with expect_error(ValidationError, "'peft' writes a LoRA adapter, so it needs model.lora"):
        SFTJobConfig.model_validate(_config(hf_dir, "out", lora=False, fmt="peft"))
    with expect_error(ValidationError, "adapters are not merged"):
        SFTJobConfig.model_validate(_config(hf_dir, "out", lora=True, fmt="hf"))
    unnamed = _config(hf_dir, "out")
    del unnamed["checkpoint"]["format"]
    with expect_error(ValidationError, "checkpoint.format"):
        SFTJobConfig.model_validate(unnamed)
    with expect_error(ValidationError, "'peft', 'hf' or 'tt'"):
        SFTJobConfig.model_validate(_config(hf_dir, "out", fmt="auto"))


@pytest.mark.parametrize("bad,error", [({"name": "/does/not/exist"}, "FileNotFoundError")], ids=["missing model"])
def test_a_bad_request_fails_before_a_device_opens(hf_dir, bad, error, expect_error):
    record = Record()
    job = TrainingJob([record], dataset=_provider())
    config = _config(hf_dir)
    config["model"].update(bad)
    with expect_error(Exception, ""):
        job.setup(config)
    assert record.events == [("setup_error", error)] and not job._mesh_open
    job.cleanup()


def test_an_unknown_data_provider_is_refused_before_a_device_opens(hf_dir, expect_error):
    job = TrainingJob()
    with expect_error(ValueError, "no dataset provider named 'in_memory'"):
        job.setup(_config(hf_dir))
    assert not job._mesh_open
    job.cleanup()


def test_a_tensor_parallel_split_the_model_cannot_take_is_refused_before_a_device_opens(hf_dir, expect_error):
    record = Record()
    job = TrainingJob([record], dataset=_provider())
    config = {**_config(hf_dir), "device": {"mesh_shape": [1, 4], "enable_tp": True}}  # 2 key/value heads
    with expect_error(ValueError, "key/value heads must be divisible by TP size"):
        job.setup(config)
    assert record.events == [("setup_error", "ValueError")] and not job._mesh_open
    job.cleanup()


# ── Device ──


@pytest.mark.requires_device
@pytest.mark.parametrize("steps", [4, 5], ids=["last_step_on_the_interval", "last_step_off_it"])
def test_a_lora_job_validates_and_saves_peft_adapters_with_their_losses(hf_dir, tmp_path, steps):
    record = Record()
    _run(TrainingJob([record], dataset=_provider()), _config(hf_dir, tmp_path, eval_interval=2, max_steps=steps))

    evals = {event[1]: event[2] for event in record.events if event[0] == "eval"}
    last = [steps] if steps % 2 else []
    assert [e[1] for e in record.events if e[0] == "eval"] == [0, 2, 4, *last], "the first step, every 2, the last once"
    saves = [(event[1], event[2]) for event in record.events if event[0] == "save"]
    assert [step for step, _ in saves] == [2, 4, *last]
    assert record.events[-2][:2] == ("save", steps) and record.events[-1] == ("end",)
    for step, path in saves:
        files = sorted(p.name for p in (tmp_path / f"ckpt-step-{step}").iterdir())
        assert files == ["adapter_config.json", "adapter_model.safetensors", "trainer_state.json"]
        state = json.loads((tmp_path / f"ckpt-step-{step}" / "trainer_state.json").read_text())
        assert state["step"] == step and state["val_loss"] == pytest.approx(evals[step]) and state["train_loss"]
        assert path == str(tmp_path / f"ckpt-step-{step}")
    adapter = json.loads((tmp_path / "ckpt-step-4" / "adapter_config.json").read_text())
    assert adapter["base_model_name_or_path"] == str(hf_dir) and adapter["r"] == 4


@pytest.mark.requires_device
def test_a_callback_failure_reaches_on_train_error_and_skips_on_train_end(hf_dir, expect_error):
    class Fails(JobCallback):
        def on_step_end(self, trainer, step, *args, **kwargs):
            if step == 2:
                raise RuntimeError("cancelled at step 2")

    record = Record()
    job = TrainingJob([Fails(), record], dataset=_provider())
    job.setup(_config(hf_dir))
    with expect_error(RuntimeError, "cancelled at step 2"):
        job.train()
    assert ("train_error", "cancelled at step 2") in record.events and ("end",) not in record.events
    job.cleanup()
    job.cleanup()


@pytest.mark.requires_device
def test_one_job_runs_one_config_after_another(hf_dir):
    record = Record()
    job = TrainingJob([record], dataset=_provider())
    _run(job, _config(hf_dir, max_steps=1))
    _run(job, _config(hf_dir, lora=False, max_steps=1))
    assert record.events.count(("end",)) == 2


def _canonical(model) -> dict[str, bytes]:
    return {name: array.tobytes() for name, array in dcp.canonical_parameters(model)}


@pytest.mark.requires_device
def test_a_job_runs_the_trainer_it_would_be_built_by_hand(hf_dir):
    """Full fine-tuning: the job's run and SFTTrainer's on the same pieces end on the same weights."""
    from ttml.datasets import InMemoryDataloader, sft_collate_fn
    from ttml.models import from_hf
    from ttml.trainers import SFTConfig, SFTTrainer

    final = {}

    class Keep(JobCallback):
        def on_train_end(self, trainer):
            final.update(_canonical(trainer.model))

    _run(
        TrainingJob([Keep()], dataset=_provider()),
        _config(hf_dir, lora=False, max_steps=2, eval_on_start=False, eval_on_end=False),
    )

    ttml.open_device_mesh((1, 1))
    try:
        ttml.manual_seed(0)
        np.random.seed(0)
        built = from_hf(hf_dir, max_sequence_length=SEQ)
        loader = InMemoryDataloader(
            _examples(8, seed=0),
            partial(sft_collate_fn, max_seq_len=SEQ, pad_token_id=0, pad_to=SEQ),
            batch_size=2,
            shuffle=True,
            seed=0,
        )
        trainer = SFTTrainer(
            built.model,
            loader,
            None,
            SFTConfig(max_steps=2, eval_interval=0, save_interval=0, disable_progress_bar=True),
            optimizer=ttml.optimizers.create_optimizer({"type": "AdamW", "lr": 1e-3}, built.model.parameters()),
            lr_lambda=lambda step: 1.0,
        )
        trainer.train()
        assert _canonical(built.model) == final
    finally:
        ttml.autograd.AutoContext.get_instance().reset_graph()
        ttml.close_device_mesh()


@pytest.mark.requires_device
@pytest.mark.parametrize("fmt", ["peft", "tt"], ids=["peft_with_resume_state", "tt"])
def test_a_run_resumes_from_its_last_state(hf_dir, tmp_path, fmt):
    straight = {}

    class Keep(JobCallback):
        def __init__(self, into):
            self.into = into

        def on_train_end(self, trainer):
            self.into.update(_canonical(trainer.model))

    def config(out, steps):
        c = _config(hf_dir, out, fmt=fmt, max_steps=steps, eval_on_start=False, eval_on_end=False)
        if fmt != "tt":  # a tt checkpoint is the state
            c["checkpoint"]["resume_state"] = True
        return c

    _run(TrainingJob([Keep(straight)], dataset=_provider()), config(tmp_path / "straight", 4))
    _run(TrainingJob(dataset=_provider()), config(tmp_path / "resumed", 2))
    resumed = {}
    job = TrainingJob([Keep(resumed)], dataset=_provider())
    try:
        job.setup(config(tmp_path / "resumed", 4))
        assert job.trainer.step == 2, "picked up the step-2 state"
        job.train()
    finally:
        job.cleanup()
    lora = {name for name in straight if name.endswith(("lora_A", "lora_B"))}
    assert lora and {n: straight[n] for n in lora} == {n: resumed[n] for n in lora}


@pytest.mark.requires_device
def test_checkpoints_record_the_trainer_metrics_and_keep_the_best(hf_dir, tmp_path):
    scores = {1: 9.0, 2: 1.0, 3: 2.0, 4: 3.0}

    class Score(JobCallback):
        def on_step_end(self, trainer, step, loss, lr):
            trainer.metrics["score"] = scores[step]

    record = Record()
    config = _config(hf_dir, tmp_path, eval_interval=2)
    config["checkpoint"].update(
        every=1, resume_state=True, keep_last=1, keep_best=1, best_metric="score", best_mode="max"
    )
    _run(TrainingJob([Score(), record], dataset=_provider()), config)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-step-1", "ckpt-step-4"], "the best and the newest"
    evals = {event[1]: event[2] for event in record.events if event[0] == "eval"}
    first = json.loads((tmp_path / "ckpt-step-1" / "trainer_state.json").read_text())
    assert first["val_loss"] is None, "step 1 wasn't validated"
    assert first["metrics"]["score"] == 9.0 and first["metrics"]["val_step"] == 0
    last = json.loads((tmp_path / "ckpt-step-4" / "trainer_state.json").read_text())
    assert last["val_loss"] == pytest.approx(evals[4]) and last["metrics"]["val_step"] == 4
    assert last["metrics"]["train_loss"] == last["train_loss"]
    assert dcp.read_header(str(tmp_path / "ckpt-step-4" / "state"))["metrics"] == last["metrics"]


@pytest.mark.requires_device
def test_a_full_fine_tune_saves_a_huggingface_model(hf_dir, tmp_path):
    _run(TrainingJob(dataset=_provider()), _config(hf_dir, tmp_path, lora=False, max_steps=2))
    files = {p.name for p in (tmp_path / "ckpt-step-2").iterdir()}
    assert {"model.safetensors", "config.json", "trainer_state.json"} <= files


@pytest.mark.requires_device
@pytest.mark.parametrize("lora", [True, False], ids=["lora", "full"])
def test_a_tt_checkpoint_is_the_dcp_state_alone(hf_dir, tmp_path, lora):
    _run(TrainingJob(dataset=_provider()), _config(hf_dir, tmp_path, lora=lora, fmt="tt", max_steps=2))
    directory = tmp_path / "ckpt-step-2"
    assert sorted(p.name for p in directory.iterdir()) == ["state", "trainer_state.json"]
    assert json.loads((directory / "trainer_state.json").read_text())["format"] == "tt"
    entries = dcp.read_index(str(directory / "state")).entries
    weights = {key for key, entry in entries.items() if key.startswith("model/") and entry.role == "param"}
    adapters = {key for key in weights if key.endswith(("lora_A", "lora_B"))}
    if lora:
        assert adapters and weights == adapters, "a LoRA run saves its adapters, not the frozen base"
    else:
        assert weights and not adapters, "a full fine-tune saves every weight"


@pytest.mark.requires_device
def test_a_data_parallel_job_trains_as_one_device_does(hf_dir, fresh_metal_env):
    """Two devices with half of every batch each give the losses one device gives: the collate splits each batch,
    pads the short last validation batch so that it splits too, and the trainer averages the gradients."""

    class Losses(JobCallback):
        def __init__(self) -> None:
            self.train: list[float] = []
            self.val: list[float] = []
            self.rows: set[tuple[int, ...]] = set()  # each device's rows of a training batch

        def on_after_forward(self, trainer, batch, loss):
            self.rows.add(tuple(shard.shape[0] for shard in ttnn.get_device_tensors(batch.input_ids.get_value())))

        def on_step_end(self, trainer, step, loss, lr):
            self.train.append(loss)

        def on_eval_end(self, trainer, step, eval_loss):
            self.val.append(eval_loss)

    one, two = Losses(), Losses()
    _run(TrainingJob([one], dataset=_provider()), _config(hf_dir, max_steps=3))  # batches of 2, 3 validation examples
    config = {**_config(hf_dir, max_steps=3), "device": {"mesh_shape": [1, 2], "enable_ddp": True}}
    with fresh_metal_env((1, 2), what="a data-parallel job"):
        _run(TrainingJob([two], dataset=_provider()), config)
    assert one.rows == {(2,)} and two.rows == {(1, 1)}, "each of the two devices holds half of every batch"
    assert len(two.train) == 3 and len(two.val) == 2, "three steps, validated before the first and after the last"
    assert two.train == pytest.approx(one.train, rel=2e-2)
    assert two.val == pytest.approx(one.val, rel=2e-2)
