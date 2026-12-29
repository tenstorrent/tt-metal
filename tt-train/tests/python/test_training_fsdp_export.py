# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.jobs`` at scale: a full fine-tune sharded with FSDP, and its ``tt`` checkpoints exported on the host with no
device (``ttml.jobs.export`` -> HuggingFace model for full fine-tunes, PEFT adapter for LoRA runs)."""

from __future__ import annotations

import json
import logging
import math
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
import ttnn
from jobs_test_helpers import (
    job_config as _config,
    provider as _provider,
    run_job as _run,
    sft_block as _sft,
    write_minimal_dcp_state as _write_minimal_dcp_state,
)
from llama_safetensors_helpers import assert_same_tensors, hf_llama, read_safetensors_dir
from lora_test_helpers import assert_same_adapter_dir
from ttml.jobs import JobCallback, TrainingJob, export_training_checkpoint, read_config
from ttml.jobs.export import main


pytest.importorskip("safetensors.numpy")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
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


# ── Device-free ──


def test_fsdp_is_read_and_what_it_does_not_run_is_refused(hf_dir, expect_error):
    from ttml.common.config import DeviceConfig
    from ttml.jobs.device import MeshPlan

    config = {
        **_config(hf_dir, lora=False),
        "device_config": {**FSDP, "fsdp_replicate_params": [r"ln_fc"], "lazy_parameter_init": False},
    }
    device = read_config(config).device
    assert device.enable_fsdp and device.fsdp_replicate_params == [r"ln_fc"] and device.lazy_parameter_init is False
    plan = MeshPlan(device, None)
    assert plan.lazy_parameter_init is False and plan.data_axis == "fsdp"

    hsdp_plan = MeshPlan(DeviceConfig({"device_config": {"enable_ddp": True, "enable_fsdp": True}}), None)
    with expect_error(ValueError, "HSDP"):
        _ = hsdp_plan.data_axis

    for bad_patterns in ("ln_fc", [123]):
        with expect_error(ValueError, "fsdp_replicate_params"):
            read_config(
                {**_config(hf_dir, lora=False), "device_config": {**FSDP, "fsdp_replicate_params": bad_patterns}}
            )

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


def test_from_hf_fsdp_guards_and_unmatched_pattern_warning(hf_dir, monkeypatch, caplog, expect_error):
    """Refused before reading the checkpoint or touching a device; unmatched replicate patterns warn after wrapping."""
    from ttml.models import check_hf, from_hf
    from ttml.models.builder import _sharded
    from ttml.modules import LoraConfig
    from ttml.parallel import TPStrategy

    with expect_error(ValueError, "FSDP with tensor parallel isn't supported yet"):
        from_hf(hf_dir, max_sequence_length=32, tp_strategy=TPStrategy.TENSOR, fsdp=[])
    with expect_error(TypeError, "fsdp must be a list of regex patterns"):
        from_hf(hf_dir, max_sequence_length=32, fsdp="ln_fc")  # type: ignore[arg-type]
    with expect_error(TypeError, "fsdp patterns must be strings"):
        from_hf(hf_dir, max_sequence_length=32, fsdp=[123])  # type: ignore[list-item]
    with expect_error(ValueError, "invalid pattern"):
        from_hf(hf_dir, max_sequence_length=32, fsdp=["["])
    with expect_error(ValueError, "empty string"):
        from_hf(hf_dir, max_sequence_length=32, fsdp=[""])
    with expect_error(TypeError, "fsdp_lazy_init must be bool"):
        from_hf(hf_dir, max_sequence_length=32, fsdp_lazy_init="no")  # type: ignore[arg-type]
    with expect_error(TypeError, "fsdp_lazy_init must be bool"):
        from_hf(hf_dir, max_sequence_length=32, fsdp=[], fsdp_lazy_init="no")  # type: ignore[arg-type]
    with expect_error(TypeError, "tp_strategy must be a TPStrategy"):
        from_hf(hf_dir, max_sequence_length=32, tp_strategy="bad", fsdp=[])  # type: ignore[arg-type]
    with expect_error(TypeError, "lora must be a LoraConfig"):
        from_hf(hf_dir, max_sequence_length=32, lora="bad", fsdp=[])  # type: ignore[arg-type]

    lora_cfg = LoraConfig(rank=4, alpha=8, target_modules=["q_proj"])
    spec_none = check_hf(hf_dir, max_sequence_length=32, tp_strategy=TPStrategy.NONE)
    with expect_error(ValueError, "LoRA under FSDP isn't supported yet"):
        from_hf(replace(spec_none, lora_config=lora_cfg), fsdp=[])
    with expect_error(ValueError, "LoRA under FSDP isn't supported yet"):
        from_hf(hf_dir, max_sequence_length=32, lora=lora_cfg, fsdp=[])
    tp_cfg_spec = replace(spec_none, config=replace(spec_none.config, tp_strategy=TPStrategy.TENSOR))
    with expect_error(ValueError, "FSDP with tensor parallel isn't supported yet"):
        from_hf(tp_cfg_spec, fsdp=[])

    # _sharded checks mesh.has_axis("fsdp") before constructing the model (even with lazy_init=False).
    built_called = False

    def _never_construct(_cfg):
        nonlocal built_called
        built_called = True
        return SimpleNamespace()

    with monkeypatch.context() as mp:
        mp.setattr(ttml, "mesh", lambda: SimpleNamespace(has_axis=lambda _axis: False))
        with expect_error(ValueError, "requires an open mesh with an 'fsdp' axis"):
            _sharded(_never_construct, object(), [], lazy_init=False)
    assert not built_called

    # _sharded runs unmatched_replicate_patterns AFTER fully_shard wraps blocks and root.
    events: list[str] = []

    class _FakeModel:
        def __init__(self, _cfg):
            self.blocks = [SimpleNamespace(name="b0")]

    def _fake_fully_shard(mod, replicate=()):
        events.append(f"shard:{getattr(mod, 'name', 'root')}")

    def _fake_unmatched(mod, patterns):
        events.append("check_unmatched")
        return ["missing_pattern"]

    with monkeypatch.context() as mp:
        mp.setattr(ttml, "mesh", lambda: SimpleNamespace(has_axis=lambda axis: axis == "fsdp"))
        mp.setattr(ttml.fsdp, "fully_shard", _fake_fully_shard)
        mp.setattr(ttml.fsdp, "unmatched_replicate_patterns", _fake_unmatched)
        with caplog.at_level(logging.WARNING, logger="ttml.models.builder"):
            _sharded(_FakeModel, object(), ["missing_pattern"], lazy_init=False)
    assert events == ["shard:b0", "shard:root", "check_unmatched"]
    assert any("matched no parameters: ['missing_pattern']" in r.getMessage() for r in caplog.records)


def test_export_training_checkpoint_guards_rank0_header_and_non_hf_provider(tmp_path, monkeypatch, expect_error):
    # Non-rank-0 guard fails immediately before touching the filesystem or loading plugins.
    with monkeypatch.context() as mp:
        mp.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
        mp.setattr(ttnn, "distributed_context_get_size", lambda: 2)
        mp.setattr(ttnn, "distributed_context_get_rank", lambda: 1)
        with expect_error(RuntimeError, "rank 0 only"):
            export_training_checkpoint(tmp_path / "missing", tmp_path / "out")

    with expect_error(FileNotFoundError, "holds no complete dcp state"):
        export_training_checkpoint(tmp_path / "ckpt-step-1", tmp_path / "out")

    ckpt = tmp_path / "fake_ckpt"
    (ckpt / "state").mkdir(parents=True)
    real_is_complete = dcp.is_complete
    monkeypatch.setattr(dcp, "is_complete", lambda p: str(p).endswith("/state"))

    for bad_header, msg in (
        ({}, "no ttml.jobs run saved"),
        ({"job": "not_a_mapping"}, "invalid 'job' identity"),
        ({"job": {"custom_strategy": True}}, "not saved by an SFT ttml.jobs run"),
        (
            {
                "job": {
                    "training_config": {"sft_config": {"model": {"provider": 123}}},
                    "transformer_config": {"max_sequence_length": 32},
                }
            },
            "not saved by an SFT ttml.jobs run",
        ),
        (
            {
                "job": {
                    "training_config": {"sft_config": {"model": {"provider": "hf", "options": 123}}},
                    "transformer_config": {"max_sequence_length": 32},
                }
            },
            "invalid sft_config.model.options",
        ),
    ):
        monkeypatch.setattr(dcp, "read_header", lambda _p, h=bad_header: h)
        with expect_error(ValueError, msg):
            export_training_checkpoint(ckpt, tmp_path / "out")

    bad_lora_header = {
        "job": {
            "training_config": {
                "model_source": str(tmp_path),
                "sft_config": {"model": {"provider": "hf"}, "lora": {"r": 4}},
            },
            "transformer_config": {"max_sequence_length": 32},
        }
    }
    monkeypatch.setattr(dcp, "read_header", lambda _p: bad_lora_header)
    with monkeypatch.context() as mp:
        mp.setattr(
            "ttml.jobs.export._provider",
            lambda *_a, **_kw: SimpleNamespace(exports_hf=True, hf_spec=lambda _n: None, base_model="base"),
        )
        with expect_error(ValueError, "invalid sft_config.lora"):
            export_training_checkpoint(ckpt, tmp_path / "out")

    # Non-HF model provider (exports_hf=False) is refused cleanly.
    non_hf_header = {
        "job": {
            "training_config": {"model_source": None, "sft_config": {"model": {"provider": "no_hf"}}},
            "transformer_config": {"max_sequence_length": 32},
        }
    }
    monkeypatch.setattr(dcp, "read_header", lambda _p: non_hf_header)
    monkeypatch.setattr(
        "ttml.jobs.export._provider",
        lambda *_a, **_kw: SimpleNamespace(exports_hf=False, hf_spec=None),
    )
    with expect_error(ValueError, "no HuggingFace form"):
        export_training_checkpoint(ckpt, tmp_path / "out")

    # Blank checkpoint / out_dir are rejected (never resolving to CWD); non-zero MPI env rank is rejected host-only;
    # corrupt LoRA header use_rslora/dropout types raise ValueError instead of coercing.
    for bad_ckpt in ("", "   "):
        with expect_error(ValueError, "checkpoint"):
            export_training_checkpoint(bad_ckpt, tmp_path / "out")
    for bad_out in ("", "   "):
        with expect_error(ValueError, "out_dir"):
            export_training_checkpoint(ckpt, bad_out)

    with monkeypatch.context() as mp:
        mp.setenv("OMPI_COMM_WORLD_SIZE", "2")
        mp.setenv("OMPI_COMM_WORLD_RANK", "1")
        mp.delenv("TT_METAL_MPI_INIT", raising=False)
        with expect_error(RuntimeError, "rank 0 only"):
            export_training_checkpoint(ckpt, tmp_path / "out")

    for bad_lora, pat in (
        ({"r": 4, "alpha": 8, "target_modules": ["q_proj"], "use_rslora": "false"}, "use_rslora"),
        ({"r": 4, "alpha": 8, "target_modules": ["q_proj"], "dropout": False}, "dropout"),
        ({"r": 4, "alpha": 8, "target_modules": ["q_proj"], "dropout": None}, "dropout"),
    ):
        hdr = {
            "job": {
                "training_config": {
                    "model_source": str(tmp_path),
                    "sft_config": {"model": {"provider": "hf"}, "lora": bad_lora},
                },
                "transformer_config": {"max_sequence_length": 32},
            }
        }
        monkeypatch.setattr(dcp, "read_header", lambda _p, h=hdr: h)
        with monkeypatch.context() as mp:
            mp.setattr(
                "ttml.jobs.export._provider",
                lambda *_a, **_kw: SimpleNamespace(exports_hf=True, hf_spec=lambda _n: None, base_model="base"),
            )
            with expect_error(ValueError, pat):
                export_training_checkpoint(ckpt, tmp_path / "out")

    # Resolving '.' inside state/ (and '~' paths) still finds parent trainer_state.json's base_model.
    from ttml.jobs.export import _recorded_base_model, _resolve_state_dir

    monkeypatch.setattr(dcp, "is_complete", real_is_complete)
    rel_ckpt = tmp_path / "rel_ckpt"
    _write_minimal_dcp_state(rel_ckpt / "state", {"step": 1})
    (rel_ckpt / "trainer_state.json").write_text('{"base_model": "org/recorded-base"}', encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.chdir(rel_ckpt / "state")
        root, resolved_state = _resolve_state_dir(".")
        assert _recorded_base_model(root) == "org/recorded-base" and resolved_state == Path(".")
    with monkeypatch.context() as mp:
        mp.setenv("HOME", str(tmp_path))
        root_t, _ = _resolve_state_dir("~/rel_ckpt")
        assert root_t == rel_ckpt


def test_export_training_checkpoint_host_config_only_override_state_dir_plugin_and_lora(
    hf_dir, tmp_path, monkeypatch, capsys, expect_error
):
    from ttml.formats import hf as hf_mod
    from ttml.formats import peft as peft_mod

    # Build a config-only HF directory (NO .safetensors files!) to prove offline export never needs base weights.
    config_only = tmp_path / "config_only_hf"
    config_only.mkdir()
    shutil.copy2(hf_dir / "config.json", config_only / "config.json")
    assert not list(config_only.glob("*.safetensors"))

    ckpt = tmp_path / "ckpt-step-4"
    identity = {
        "training_config": {
            "model_source": str(tmp_path / "deleted_original_hf_dir"),
            "sft_config": {"model": {"provider": "hf", "revision": None, "options": {}}, "lora": None},
        },
        "transformer_config": {"model_type": None, "max_sequence_length": 32},
    }
    _write_minimal_dcp_state(ckpt / "state", {"step": 4, "job": identity})

    seen_hf: dict = {}

    def _fake_hf_export(state, spec, out_dir, *, hf_source_dir, max_shard_size, dtype):
        seen_hf.update(
            state=state,
            spec=spec(None),
            out_dir=out_dir,
            hf_source_dir=hf_source_dir,
            max_shard_size=max_shard_size,
            dtype=dtype,
        )
        return Path(out_dir)

    with monkeypatch.context() as mp:
        mp.setattr(hf_mod, "export_from_checkpoint", _fake_hf_export)
        # Passing <ckpt>/state directly + hf_source_dir override works with zero base .safetensors on disk.
        out = export_training_checkpoint(
            ckpt / "state",
            tmp_path / "hf_out",
            hf_source_dir=config_only,
            max_shard_size="256MB",
            dtype="float32",
        )
    assert out == tmp_path / "hf_out"
    assert seen_hf["state"] == ckpt / "state"
    assert seen_hf["hf_source_dir"] == str(config_only)
    assert seen_hf["max_shard_size"] == "256MB" and seen_hf["dtype"] == "float32"
    assert seen_hf["spec"].rules

    # Tilde-expanded hf_source_dir resolves through provider.hf_source_dir, and blank hf_source_dir is refused.
    seen_hf.clear()
    with monkeypatch.context() as mp:
        mp.setenv("HOME", str(tmp_path))
        mp.setattr(hf_mod, "export_from_checkpoint", _fake_hf_export)
        export_training_checkpoint(ckpt, tmp_path / "tilde_out", hf_source_dir="~/config_only_hf")
    assert seen_hf["hf_source_dir"] == str(config_only)
    with expect_error(ValueError, "hf_source_dir"):
        export_training_checkpoint(ckpt, tmp_path / "blank_out", hf_source_dir="")

    # HfModelProvider.for_export accepts EmptyOptions() and rejects unknown or non-mapping options cleanly.
    from ttml.common.config import DeviceConfig
    from ttml.jobs import EmptyOptions, PluginError
    from ttml.jobs.device import plan_mesh
    from ttml.jobs.model import HfModelProvider, ModelSettings

    empty_mesh = plan_mesh(DeviceConfig({}))
    exp_prov = HfModelProvider.for_export(
        ModelSettings(provider="hf", name=str(config_only), max_sequence_length=32, options=EmptyOptions()),
        empty_mesh,
    )
    assert exp_prov.directory == str(config_only)
    for bad_opts in ({"unknown": 1}, 123):
        with expect_error(ValueError, "model.options"):
            HfModelProvider.for_export(
                ModelSettings(provider="hf", name=str(config_only), max_sequence_length=32, options=bad_opts),
                empty_mesh,
            )

    # CLI wires --plugin, --hf-source-dir, --max-shard-size, and --dtype cleanly, and rejects module:function specs.
    with expect_error(PluginError, "not 'module:function'"):
        main([str(ckpt), str(tmp_path / "cli_out"), "--plugin", "my.plugin:register"])
    loaded_plugins: list[list[str]] = []
    seen_hf.clear()
    with monkeypatch.context() as mp:
        mp.setattr("ttml.jobs.export.load_plugins", lambda ps: loaded_plugins.append(list(ps)))
        mp.setattr(hf_mod, "export_from_checkpoint", _fake_hf_export)
        assert (
            main(
                [
                    str(ckpt),
                    str(tmp_path / "cli_out"),
                    "--plugin",
                    "my.plugin",
                    "--hf-source-dir",
                    str(config_only),
                    "--max-shard-size",
                    "128MB",
                    "--dtype",
                    "bfloat16",
                ]
            )
            == 0
        )
    assert capsys.readouterr().out.strip() == str(tmp_path / "cli_out")
    assert loaded_plugins == [["my.plugin"]]
    assert seen_hf["hf_source_dir"] == str(config_only)
    assert seen_hf["max_shard_size"] == "128MB" and seen_hf["dtype"] == "bfloat16"

    # LoRA tt checkpoint dispatches to peft.export_peft_from_checkpoint using header["job"] + trainer_state base_model.
    lora_ckpt = tmp_path / "lora-ckpt-step-2"
    lora_identity = {
        "training_config": {
            "model_source": "meta-llama/Llama-3.2-1B",
            "sft_config": {
                "model": {"provider": "hf", "revision": "rev-1", "options": {}},
                "lora": {
                    "r": 4,
                    "alpha": 8.0,
                    "dropout": 0.05,
                    "target_modules": ["q_proj", "v_proj"],
                    "use_rslora": True,
                },
            },
        },
        "transformer_config": {"model_type": None, "max_sequence_length": 32},
    }
    _write_minimal_dcp_state(lora_ckpt / "state", {"step": 2, "job": lora_identity})
    (lora_ckpt / "trainer_state.json").write_text(json.dumps({"base_model": "custom/base"}), encoding="utf-8")

    seen_peft: dict = {}

    def _fake_peft_export(
        state, spec, out_dir, base_model, target_modules, lora_alpha, *, use_rslora, lora_dropout, revision, dtype
    ):
        seen_peft.update(
            state=state,
            spec=spec,
            out_dir=out_dir,
            base_model=base_model,
            target_modules=target_modules,
            lora_alpha=lora_alpha,
            use_rslora=use_rslora,
            lora_dropout=lora_dropout,
            revision=revision,
            dtype=dtype,
        )
        return Path(out_dir)

    with monkeypatch.context() as mp:
        mp.setattr(peft_mod, "export_peft_from_checkpoint", _fake_peft_export)
        out_peft = export_training_checkpoint(lora_ckpt, tmp_path / "peft_out", hf_source_dir=config_only)
    assert out_peft == tmp_path / "peft_out"
    assert seen_peft["state"] == lora_ckpt / "state"
    assert seen_peft["base_model"] == "custom/base"
    assert seen_peft["target_modules"] == ["q_proj", "v_proj"]
    assert seen_peft["lora_alpha"] == 8.0
    assert seen_peft["use_rslora"] is True and seen_peft["lora_dropout"] == pytest.approx(0.05)
    assert seen_peft["revision"] == "rev-1" and seen_peft["dtype"] is np.float32


# ── Device ──


@pytest.mark.timeout(1800)
@pytest.mark.requires_device
@pytest.mark.usefixtures("strict_ccl_topology")
def test_an_fsdp_run_trains_as_one_device_does_with_every_weight_sharded(
    hf_dir, tmp_path, fresh_metal_env, skip_if_host_too_small, monkeypatch, caplog
):
    """Two devices, each with half of every weight (except ``fsdp_replicate_params``) and of every batch: matches one
    device's losses and weights, logs unmatched replicate patterns, and exports identically offline."""
    skip_if_host_too_small((1, 2), "an FSDP run")

    class Losses(JobCallback):
        def __init__(self, *, check_replicas: bool = False) -> None:
            self.check_replicas = check_replicas
            self.train: list[float] = []
            self.rows: set[tuple[int, ...]] = set()
            self.sharded: dict[str, bool] = {}
            self.replica_mismatches: list[str] = []

        def on_train_begin(self, trainer):
            for name, tensor in trainer.model.parameters().items():
                placements = ttml.Sharding.from_tensor(tensor).placements
                self.sharded[name] = any(isinstance(p, ttnn.PlacementShard) for p in placements)

        def on_after_forward(self, trainer, batch, loss):
            self.rows.add(tuple(shard.shape[0] for shard in ttnn.get_device_tensors(batch.input_ids.get_value())))

        def on_step_end(self, trainer, step, loss, lr):
            self.train.append(loss)

        def on_train_end(self, trainer):
            if not self.check_replicas:
                return
            for name, tensor in trainer.model.parameters().items():
                if not self.sharded.get(name, True):
                    shards = ttnn.get_device_tensors(tensor.get_value())
                    ref = ttnn.to_torch(shards[0]).float().numpy()
                    if len(shards) != 2 or not np.all(np.isfinite(ref)):
                        self.replica_mismatches.append(f"{name}: bad shards")
                        continue
                    if not np.array_equal(ref, ttnn.to_torch(shards[1]).float().numpy()):
                        self.replica_mismatches.append(name)

    one, two = Losses(), Losses(check_replicas=True)
    keys = dict(lora=False, max_steps=3, eval_on_start=False, eval_on_end=False, model_save_interval=3)
    _run(TrainingJob([one], dataset=_provider()), _config(hf_dir, tmp_path / "one", **keys))
    config = {
        **_config(hf_dir, tmp_path / "two", **keys),
        "device_config": {**FSDP, "fsdp_replicate_params": ["ln_fc", "nonexistent_param_xyz"]},
    }
    _sft(config)["checkpoint"]["resume_state"] = True
    with fresh_metal_env((1, 2), what="an FSDP run"):
        with caplog.at_level(logging.WARNING, logger="ttml.models.builder"):
            _run(TrainingJob([two], dataset=_provider()), config)
    assert one.rows == {(2,)} and two.rows == {(1, 1)}
    assert one.sharded and not any(one.sharded.values())
    assert two.sharded and not two.replica_mismatches
    replicated = [n for n, is_sharded in two.sharded.items() if not is_sharded]
    assert replicated and all("ln_fc" in n for n in replicated), f"expected only ln_fc replicated, got {replicated}"
    assert any("nonexistent_param_xyz" in r.getMessage() for r in caplog.records)
    assert len(two.train) == 3 and all(math.isfinite(x) and x > 0 for x in one.train + two.train)
    assert two.train == pytest.approx(one.train, rel=2e-2)

    init_weights = read_safetensors_dir(hf_dir)
    ones = read_safetensors_dir(tmp_path / "one" / "ckpt-step-3")
    twos = read_safetensors_dir(tmp_path / "two" / "ckpt-step-3")
    assert ones and ones.keys() == twos.keys()
    assert any(not np.array_equal(init_weights[k], twos[k]) for k in init_weights), "weights must move during FSDP"
    for name in ones:
        a, b = ones[name].astype(np.float32), twos[name].astype(np.float32)
        assert np.linalg.norm(a - b) <= 2e-2 * np.linalg.norm(a), name
    # Exporting the 2-device FSDP DCP state offline on the host matches its in-process HF checkpoint bit-for-bit.
    monkeypatch.setattr(
        ttml, "open_device_mesh", lambda *a, **k: (_ for _ in ()).throw(AssertionError("opened device"))
    )
    offline = export_training_checkpoint(tmp_path / "two" / "ckpt-step-3", tmp_path / "two_exported")
    assert_same_tensors(read_safetensors_dir(offline), twos)


@pytest.mark.requires_device
def test_a_tt_checkpoint_exports_as_the_hf_checkpoint_of_its_step(hf_dir, tmp_path, monkeypatch, capsys):
    """An hf checkpoint with resume_state holds both: the HF files written in-process, and the state exported here
    with no device must give the same model bit-for-bit."""
    config = _config(hf_dir, tmp_path / "run", lora=False, fmt="hf", max_steps=2)
    _sft(config)["checkpoint"]["resume_state"] = True
    _run(TrainingJob(dataset=_provider()), config)
    checkpoint = tmp_path / "run" / "ckpt-step-2"

    def no_device(*args, **kwargs):
        raise AssertionError("the export opened a device")

    monkeypatch.setattr(ttml, "open_device_mesh", no_device)
    exported = export_training_checkpoint(checkpoint, tmp_path / "exported")
    written, read = read_safetensors_dir(checkpoint), read_safetensors_dir(exported)
    assert written
    assert_same_tensors(read, written)
    assert json.loads((exported / "config.json").read_text()) == json.loads((checkpoint / "config.json").read_text())

    assert main([str(checkpoint), str(tmp_path / "cli"), "--dtype", "float32"]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "cli")
    cli_tensors = read_safetensors_dir(tmp_path / "cli")
    assert cli_tensors and {array.dtype for array in cli_tensors.values()} == {np.dtype(np.float32)}
    cli_cfg = json.loads((tmp_path / "cli" / "config.json").read_text())
    assert cli_cfg.get("torch_dtype") == "float32" or cli_cfg.get("dtype") == "float32"

    ids = np.array([[1, 5, 9, 13, 17, 21, 25, 29]])
    with torch.no_grad():
        logits = [
            transformers.AutoModelForCausalLM.from_pretrained(str(d)).eval()(torch.from_numpy(ids)).logits
            for d in (checkpoint, exported)
        ]
    assert torch.equal(logits[0], logits[1])


@pytest.mark.requires_device
def test_a_lora_tt_checkpoint_exports_as_the_peft_checkpoint_of_its_step(hf_dir, tmp_path, monkeypatch, capsys):
    """A LoRA checkpoint with resume_state holds both the in-process PEFT adapter and state/: exporting state/ on the
    host with no device matches the in-process PEFT adapter directory bit-for-bit."""
    config = _config(hf_dir, tmp_path / "lora_run", lora=True, fmt="peft", max_steps=2)
    _sft(config)["checkpoint"]["resume_state"] = True
    _run(TrainingJob(dataset=_provider()), config)
    checkpoint = tmp_path / "lora_run" / "ckpt-step-2"

    monkeypatch.setattr(
        ttml, "open_device_mesh", lambda *a, **k: (_ for _ in ()).throw(AssertionError("opened device"))
    )
    exported = export_training_checkpoint(checkpoint, tmp_path / "exported_peft")
    assert_same_adapter_dir(checkpoint, exported)

    assert main([str(checkpoint / "state"), str(tmp_path / "cli_peft")]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "cli_peft")
    assert_same_adapter_dir(checkpoint, tmp_path / "cli_peft")
