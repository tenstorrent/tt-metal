# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the model descriptor the prefill runner writes for tt-d-gen."""

import json
import os
from types import SimpleNamespace

import pytest

from models.demos.common.prefill.runners import model_descriptor
from models.demos.common.prefill.tests.producer_inputs import check_worker_descriptor, configure_producer
from models.demos.deepseek_v3_d_p.tests.prefill_cases import TWO_STAGE_MODELS, get_case

ARGS = dict(
    model_id="moonshotai/Kimi-K2.7-Code",
    max_slots=16,
    kv_depth=131072,
    num_layers=61,
    page_tokens=32,
    chunk_size=5120,
    sp_factor=8,
    max_chunks_per_batch=2,
    num_mtp_tokens=1,
    service_id="example_prefill",
    ack_shm_name="/tt_prefill_layer_completions_example_prefill",
)


def test_the_descriptor_carries_the_runners_settings():
    d = model_descriptor.prefill_descriptor(**ARGS)
    producer = d.pop("producer")
    assert producer["name"] == "tt-metal-prefill" and producer["pid"] == os.getpid()
    assert producer["started_at"] == pytest.approx(model_descriptor.process_started_at(), abs=0.01)
    assert d == {
        "schema_version": 1,
        "role": "prefill",
        "model": {"id": "moonshotai/Kimi-K2.7-Code"},
        "capacity": {"max_slots": 16, "kv_depth": 131072},
        "kv": {"num_layers": 61, "layer_begin": 0, "layer_end": 61, "page_tokens": 32},
        "prefill": {"chunk_size": 5120, "sp_factor": 8, "max_chunks_per_batch": 2, "num_mtp_tokens": 1},
        "io": {"service_id": "example_prefill", "ack_shm_name": "/tt_prefill_layer_completions_example_prefill"},
    }


def test_write_replaces_the_file_in_one_rename(tmp_path):
    path = tmp_path / "model.json"
    path.write_text("{}")
    model_descriptor.write(str(path), model_descriptor.prefill_descriptor(**ARGS))
    assert json.loads(path.read_text())["prefill"]["chunk_size"] == 5120
    assert [p.name for p in tmp_path.iterdir()] == ["model.json"]


def test_remove_drops_a_previous_runs_descriptor(tmp_path):
    path = tmp_path / "model.json"
    path.write_text("{}")
    model_descriptor.remove(str(path))
    assert not path.exists()
    model_descriptor.remove(str(path))


def test_a_master_rank_launched_without_the_descriptor_path_stops_the_run(monkeypatch, expect_error):
    """Only the master rank writes the descriptor, so the ranks agree on its path before any of them sets up."""
    from models.demos.common.prefill.runners import prefill_runner as runner

    monkeypatch.setattr(runner, "ADAPTER", SimpleNamespace(name="kimi_k3", default_sparse_kv_cache_format=None))
    monkeypatch.setenv(model_descriptor.PATH_ENV, "/run/model.json")
    rank0 = []
    monkeypatch.setattr(runner.ttnn, "distributed_context_allgather_int", lambda d: rank0.append(d) or [d, d])
    runner._assert_ranks_agree_on_config(0, 2)
    monkeypatch.delenv(model_descriptor.PATH_ENV)
    monkeypatch.setattr(runner.ttnn, "distributed_context_allgather_int", lambda d: [rank0[0], d])
    with expect_error(RuntimeError, "DIFFERENT prefill configs"):
        runner._assert_ranks_agree_on_config(1, 2)


def test_the_checkpoint_falls_back_to_the_default_when_prefill_hf_model_is_empty(monkeypatch):
    from models.demos.common.prefill.adapter import PrefillModelAdapter

    adapter = SimpleNamespace(hf_model_default="/ckpt/default")
    monkeypatch.setenv("PREFILL_HF_MODEL", "")
    assert PrefillModelAdapter.hf_model_path.fget(adapter) == "/ckpt/default"
    monkeypatch.setenv("PREFILL_HF_MODEL", "/ckpt/override")
    assert PrefillModelAdapter.hf_model_path.fget(adapter) == "/ckpt/override"


def test_an_mla_model_names_the_checkpoint_its_weights_come_from(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mla import MLAPrefillAdapter

    adapter = SimpleNamespace(env_var="KIMI_K3_HF_MODEL", hf_model_default="/ckpt/default")
    monkeypatch.delenv("PREFILL_HF_MODEL", raising=False)
    monkeypatch.setenv("KIMI_K3_HF_MODEL", "/ckpt/k3")
    assert MLAPrefillAdapter.hf_model_path.fget(adapter) == "/ckpt/k3"
    monkeypatch.setenv("PREFILL_HF_MODEL", "/ckpt/override")
    assert MLAPrefillAdapter.hf_model_path.fget(adapter) == "/ckpt/override"


def test_minimax_names_an_hf_model_checkpoint(monkeypatch):
    """MiniMax-M3 loads ``$HF_MODEL`` when ``$PREFILL_HF_MODEL`` is unset; the descriptor must say so."""
    from models.demos.minimax_m3.tt.runners.adapters.minimax_m3 import MiniMaxM3PrefillAdapter

    adapter = SimpleNamespace(variant=SimpleNamespace(weights_dir="/ckpt/variant"))
    monkeypatch.delenv("PREFILL_HF_MODEL", raising=False)
    monkeypatch.delenv("HF_MODEL", raising=False)
    assert MiniMaxM3PrefillAdapter.hf_model_path.fget(adapter) == "/ckpt/variant"
    monkeypatch.setenv("HF_MODEL", "/ckpt/m3")
    assert MiniMaxM3PrefillAdapter.hf_model_path.fget(adapter) == "/ckpt/m3"


def _descriptor(stage, width, checkpoint):
    from models.demos.common.prefill.runners.layer_completion_ring_reader import scheduler_shm_name

    return model_descriptor.prefill_descriptor(
        model_id=str(checkpoint),
        max_slots=stage.slots[width],
        kv_depth=1064960,
        num_layers=sum(stage.layers),
        page_tokens=32,
        chunk_size=2560,
        sp_factor=4,
        max_chunks_per_batch=width,
        num_mtp_tokens=0,
        service_id="dedicated",
        ack_shm_name=scheduler_shm_name("dedicated"),
    )


@pytest.fixture(params=TWO_STAGE_MODELS)
def stage(request):
    return get_case(request.param).STAGE


def test_worker_descriptor(tmp_path, expect_error, monkeypatch, stage):
    path = tmp_path / "worker.json"
    monkeypatch.setenv(model_descriptor.PATH_ENV, str(path))
    monkeypatch.setenv("PREFILL_HF_MODEL", str(tmp_path))
    monkeypatch.setenv("PREFILL_H2D_SERVICE_ID", "dedicated")
    for width in stage.slots:
        doc = _descriptor(stage, width, tmp_path)
        env = stage.env(width)
        for section, key, bad in (
            (None, "role", "decode"),
            (None, "schema_version", True),
            ("model", "id", "/wrong/snapshot"),
            ("capacity", "max_slots", stage.slots[width] + 1),
            ("capacity", "max_slots", 0),
            ("capacity", "kv_depth", 1048576),
            ("kv", "layer_begin", 1),
            ("kv", "layer_end", sum(stage.layers) - 1),
            ("kv", "num_layers", sum(stage.layers) + 1),
            ("kv", "page_tokens", 128),
            ("prefill", "max_chunks_per_batch", 2),
            ("prefill", "max_chunks_per_batch", True),
            ("prefill", "chunk_size", 5120),
            ("prefill", "sp_factor", 8),
            ("prefill", "num_mtp_tokens", 1),
            ("io", "service_id", ""),
            ("io", "ack_shm_name", "/previous_worker"),
        ):
            fields = doc[section] if section else doc
            original, fields[key] = fields[key], bad
            for _ in range(2):
                path.write_text(json.dumps(doc))
                with expect_error(ValueError, "worker descriptor"):
                    check_worker_descriptor(stage, width, env, tmp_path)
                fields.pop(key, None)
            fields[key] = original


def test_worker_reconnect(tmp_path, monkeypatch, expect_error, stage):
    from models.demos.common.prefill.runners import prefill_producer as producer

    path = tmp_path / "worker.json"
    for width in stage.slots:
        doc = _descriptor(stage, width, tmp_path)
        path.write_text(json.dumps(doc))
        # The worker manifest is applied in another process. The producer cannot
        # assume its parent shell inherited SP4 or 2,560-token chunks.
        with monkeypatch.context() as env:
            for key in ("CHUNK_SIZE", "SP", "TP", "MAX_SEQ_LEN", "LAYER_ACK_D2H", "NUM_USERS"):
                env.delenv(f"PREFILL_{key}", raising=False)
            env.setenv("PREFILL_MODEL", stage.name)
            env.setenv("PREFILL_FORWARD_TOKENS_BUDGET", str(width * 2560))
            env.setenv("PREFILL_H2D_SERVICE_ID", "dedicated")
            env.setenv("PREFILL_MODEL_DESCRIPTOR_PATH", str(path))
            env.setenv("PREFILL_HF_MODEL", str(tmp_path))
            assert configure_producer(env, stage) == width
            assert producer.prefill_chunk_tokens() == 2560
            assert os.environ["PREFILL_SP"] == os.environ["PREFILL_TP"] == "4"
            assert os.environ["PREFILL_MAX_SEQ_LEN"] == "1064960"
            assert os.environ["PREFILL_LAYER_ACK_D2H"] == "1"
            with monkeypatch.context() as stale:
                stale.setenv("PREFILL_H2D_SERVICE_ID", "replacement")
                with expect_error(ValueError, "io.service_id"):
                    configure_producer(stale, stage)
            with monkeypatch.context() as reduced:
                reduced.delenv("PREFILL_MODEL_DESCRIPTOR_PATH")
                reduced.setenv("PREFILL_NUM_USERS", str(stage.slots[width] - 1))
                with expect_error(ValueError, "PREFILL_NUM_USERS"):
                    configure_producer(reduced, stage)
            doc["capacity"]["max_slots"] = stage.slots[width] - 1
            path.write_text(json.dumps(doc))
            with expect_error(ValueError, "capacity.max_slots"):
                configure_producer(env, stage)
            doc["capacity"]["max_slots"] = stage.slots[width]
            doc["prefill"]["max_chunks_per_batch"] = 5 - width
            path.write_text(json.dumps(doc))
            with expect_error(ValueError, "live worker descriptor"):
                configure_producer(env, stage)
            env.setenv("PREFILL_CHUNK_SIZE", "5120")
            with expect_error(ValueError, "PREFILL_CHUNK_SIZE"):
                configure_producer(env, stage)
            env.setenv("PREFILL_FORWARD_TOKENS_BUDGET", str(2560 * 2))
            with expect_error(ValueError, "forward token budget"):
                configure_producer(env, stage)
