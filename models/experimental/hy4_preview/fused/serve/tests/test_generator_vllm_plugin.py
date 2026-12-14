# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The Hy4 vLLM model class (generator_vllm.py) driven by the plugin's OWN code on the host, with the plugin's ttnn
stub: registration through TT_MODEL_CLASS_OVERRIDES, the platform's admission of the class's declarations, and
requests through the lane path's real pieces (TTLaneInputBatch.apply_step_plan / build_model_input,
TTModelRunner.submit_prefill, TTAsyncDecodeController.submit_decode / finalize_decode, check_perform_device_sampling,
_finish_lane_sync with vLLM's host Sampler). The harness follows the plugin's tests/spec/test_spec_lane_e2e.py: a
runner object that carries the real TTModelRunner methods. What is NOT here: the vLLM engine and scheduler, the
worker (mesh open, KV sizing, warmup order) and any device. Run with tests/run_plugin_tests.sh; skipped where vLLM
or the plugin is missing."""

import inspect
import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")
import vllm.config  # noqa: E402,F401  (vLLM first: the plugin's import re-enters vllm.platforms)

pytest.importorskip("vllm_tt_plugin")
import ttnn  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput  # noqa: E402
from vllm.v1.sample.sampler import Sampler  # noqa: E402

import vllm_tt_plugin.platform as tt_platform  # noqa: E402
from models.experimental.hy4_preview.fused.serve import generator_vllm  # noqa: E402
from models.experimental.hy4_preview.fused.serve.generator_vllm import HYV4ForCausalLM  # noqa: E402
from models.experimental.hy4_preview.fused.serve.scripted_model import hash_token  # noqa: E402
from vllm_tt_plugin.async_decode import TTAsyncDecodeController  # noqa: E402
from vllm_tt_plugin.input_batch import TTLaneInputBatch  # noqa: E402
from vllm_tt_plugin.lane_scheduler import TTStepPlan  # noqa: E402
from vllm_tt_plugin.model_runner import TTModelRunner  # noqa: E402

TARGET = "models.experimental.hy4_preview.fused.serve.generator_vllm:HYV4ForCausalLM"
V, ROWS, BLOCK, MAX_LEN = 1000, 4, 16, 256
MESH = object()


def test_the_ttnn_here_is_the_plugins_stub():
    assert "host-stubs" in ttnn.__file__, f"a real ttnn would be imported: {ttnn.__file__}"


# ---- registration and admission ------------------------------------------------------------------------------------
def test_the_class_is_found_through_the_override(monkeypatch):
    from vllm.model_executor.models.registry import ModelRegistry

    monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", f"HYV4ForCausalLM={TARGET}")
    tt_platform.register_tt_models()
    assert "TTHYV4ForCausalLM" in ModelRegistry.get_supported_archs()
    assert ModelRegistry._try_load_model_cls("TTHYV4ForCausalLM") is HYV4ForCausalLM


def vllm_config(**tt):
    """The plugin tests' config (tests/conftest.py vllm_config), with what a Hy4 launch asks for."""
    return SimpleNamespace(
        additional_config={"tt": dict(tt)},
        parallel_config=SimpleNamespace(
            data_parallel_size=1, data_parallel_size_local=1, data_parallel_rank=0, data_parallel_rank_local=0,
            data_parallel_index=0, data_parallel_external_lb=False, data_parallel_hybrid_lb=False,
            tensor_parallel_size=1, pipeline_parallel_size=1, world_size=1, local_world_size=1,
            assigned_physical_gpu_ids=None, worker_cls="auto", data_parallel_backend="mp", nnodes=1, node_rank=0,
            dp_engine_core_proc_cls="vllm.v1.engine.core.DPEngineCoreProc",
        ),
        model_config=SimpleNamespace(
            model="tencent/Hy4-preview", hf_config=SimpleNamespace(architectures=["HYV4ForCausalLM"]), max_logprobs=10,
            max_model_len=16384, original_max_model_len=None, is_moe=True, multimodal_config=None,
            get_sliding_window=lambda: None,
        ),
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=True, async_scheduling=True, scheduler_cls=None, max_num_seqs=8,
            max_num_batched_tokens=4096, max_num_scheduled_tokens=None, verify_max_model_len=lambda _max_model_len: None,
        ),
        speculative_config=None, lora_config=None, cache_config=SimpleNamespace(enable_prefix_caching=True),
        structured_outputs_config=SimpleNamespace(disable_any_whitespace=False),
    )  # fmt: skip


def admit(monkeypatch, config):
    with monkeypatch.context() as m:
        m.setattr("vllm_tt_plugin.platform.register_tt_models", lambda *a, **k: None)
        m.setattr("vllm_tt_plugin.platform._resolve_standard_dp_visible_device_groups", lambda _cfg: None)
        m.setattr(
            "vllm.model_executor.models.registry.ModelRegistry.get_supported_archs", lambda: ["TTHYV4ForCausalLM"]
        )
        m.setattr("vllm.model_executor.model_loader.utils.get_model_architecture", lambda _mc: (HYV4ForCausalLM, None))
        tt_platform.TTPlatform.check_and_update_config(config)
    return config


def test_the_platform_admits_the_class_and_turns_off_what_it_does_not_declare(monkeypatch):
    from vllm_tt_plugin.config import (
        TT_LANE_SCHEDULER_CLS,
        get_tt_data_parallel_size,
        get_tt_per_lane_max_num_seqs,
        uses_tt_lane_coordinator,
    )

    saved = {k: tt_platform.TTPlatform.__dict__.get(k) for k in ("sample_on_device_mode", "_tt_vllm_config")}
    try:
        # a launch that asks for what MiMo's launch asks for
        c = admit(monkeypatch, vllm_config(sample_on_device_mode="decode_only", trace_mode="decode_only"))
        assert c.model_config.hf_config.architectures == ["TTHYV4ForCausalLM"]
        assert tt_platform.TTPlatform.sample_on_device_mode == "decode_only"  # supports_sample_on_device
        assert c.cache_config.enable_prefix_caching is False  # asked for, not declared
        assert c.scheduler_config.enable_chunked_prefill is False and c.scheduler_config.max_num_batched_tokens == 16384
        assert c.scheduler_config.async_scheduling is False  # no supports_async_decode
        # folds_dp_into_lanes: the lane path with one lane
        assert uses_tt_lane_coordinator(c) and c.scheduler_config.scheduler_cls == TT_LANE_SCHEDULER_CLS
        assert get_tt_data_parallel_size(c) == 1 and get_tt_per_lane_max_num_seqs(c) == 8
        print(
            "\n  admitted: device sampling decode_only, prefix caching off, chunked prefill off, async off, lane scheduler"
        )
    finally:
        for k, v in saved.items():
            if v is None:
                if k in tt_platform.TTPlatform.__dict__:
                    delattr(tt_platform.TTPlatform, k)
            else:
                setattr(tt_platform.TTPlatform, k, v)


# ---- requests through the lane path ----------------------------------------------------------------------------------
def make_runner(monkeypatch, sample_on_device_mode="decode_only", **model_args):
    monkeypatch.setenv(
        generator_vllm.MODEL_ENV, "models.experimental.hy4_preview.fused.serve.scripted_model:ScriptedModel.on_mesh"
    )
    monkeypatch.setenv(
        generator_vllm.MODEL_ARGS_ENV, json.dumps({"rows": ROWS, "record": True, "vocab": V, **model_args})
    )
    model = HYV4ForCausalLM.initialize_vllm_model(
        None, MESH, max_batch_size=ROWS, max_seq_len=MAX_LEN, tt_data_parallel=1
    )
    batch = TTLaneInputBatch(
        num_lanes=1, per_lane=ROWS, max_model_len=MAX_LEN, max_num_batched_tokens=MAX_LEN, vocab_size=V,
        block_sizes=[BLOCK], kernel_block_sizes=[BLOCK],
    )  # fmt: skip
    runner = SimpleNamespace(
        model=model, input_batch=batch, lane_batch=batch, requests={}, encoder_cache={},
        kv_caches=model.allocate_kv_cache((64, 1, BLOCK, 64), torch.float32, 78),
        trace_mode="decode_only", request_specific_rope=False, supports_stage_outputs=False, supports_stage_inputs=False,
        _output_tokens_per_step=1, _is_block_output_model=False, _is_adaptive_block_output=False,
        _num_speculative_tokens=0, async_decode_scheduling=False, _spec_plan=None, _spec_method=None,
        _spec_supports_narrow_decode=False, _spec_accept_modes=(), _spec_drafts_from_model=False,
        _req_accepted_counts={}, _proposed_draft_token_ids={}, _req_state_slot={}, _ngram_proposer=None,
        tt_per_lane_max_num_seqs=ROWS, tt_data_parallel_size=1, vocab_size=V, max_num_blocks_per_req=MAX_LEN // BLOCK,
        model_config=SimpleNamespace(is_multimodal_model=False, max_model_len=MAX_LEN, logits_processors=None),
        # what check_perform_device_sampling reads (TTModelRunner.__init__ sets them from the launch)
        sample_on_device_mode=sample_on_device_mode, seeded_sampling_policy="device", num_devices=32,
        supports_device_grammar=False, supports_topk_logprobs=False,
        host_sampler=Sampler(), _block_tables_per_layer=lambda _: None,
        _decode_layout_changed_since_last_decode=False,
        note_decode_layout_consumed=lambda: None, note_decode_state_slots_settled=lambda: None,
    )  # fmt: skip
    for name, member in vars(
        TTModelRunner
    ).items():  # every other method is the real one (test_spec_greedy_e2e._runner)
        if hasattr(runner, name):
            continue
        if isinstance(member, staticmethod):
            setattr(runner, name, member.__func__)
        elif isinstance(member, classmethod):
            setattr(runner, name, member.__func__.__get__(TTModelRunner))
        elif inspect.isfunction(member):
            setattr(runner, name, member.__get__(runner))
    runner.async_decode = TTAsyncDecodeController(runner)
    return runner


def plan_for(rows: dict, is_decode: bool) -> TTStepPlan:
    ordered = tuple(sorted(rows.values()))
    return TTStepPlan(
        is_decode=is_decode, capacity=ROWS, scheduled_req_ids=tuple(sorted(rows, key=rows.get)), scheduled_rows=ordered,
        input_rows=ordered, req_id_to_row=dict(rows), batch_size_per_dp=(len(ordered),),
        prefill_empty_slots=None if is_decode else ordered,
    )  # fmt: skip


def committed(output) -> dict:
    return {r: [int(t) for t in toks] for r, toks in zip(output.req_ids, output.sampled_token_ids, strict=True)}


def prefill_step(runner, new: dict, params: dict) -> dict:
    """New requests {req_id: (slot, prompt)} through apply_step_plan, build_model_input, submit_prefill and the
    lane finish. Returns {req_id: [first token]}."""
    batch = runner.lane_batch
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = [
        SimpleNamespace(req_id=r, sampling_params=params[r], prompt_token_ids=list(p), mm_features=None,
                        num_computed_tokens=0, block_ids=([slot + 1],), lora_request=None, prompt_embeds=None)
        for r, (slot, p) in new.items()
    ]  # fmt: skip
    out.num_scheduled_tokens = {r: len(p) for r, (_, p) in new.items()}
    out.total_num_scheduled_tokens = sum(out.num_scheduled_tokens.values())
    plan = plan_for({r: slot for r, (slot, _) in new.items()}, is_decode=False)
    batch.apply_step_plan(out, plan, runner.requests, runner.encoder_cache)
    model_input = batch.build_model_input(runner, out, None, plan)
    tt_out = runner.submit_prefill(model_input, model_input.unpadded_batch_size)
    result = TTModelRunner._finish_lane_sync(
        runner, None, tt_out=tt_out, tt_log_probs=None, model_input=model_input, scheduled_rows=list(plan.scheduled_rows),
        is_decode=False, lane_total=batch.max_num_reqs, decode_submission=None,
    )  # fmt: skip
    return committed(result), model_input


def decode_step(runner, req_ids) -> dict:
    """One decode step over these live requests (tests/spec/test_spec_lane_e2e.py _step)."""
    batch = runner.lane_batch
    rows = {r: batch.req_id_to_index[r] for r in req_ids}
    for row in rows.values():
        batch.num_computed_tokens_cpu[row] = batch.num_tokens[row]  # stands in for _update_states
    out = SchedulerOutput.make_empty()
    out.num_scheduled_tokens = dict.fromkeys(req_ids, 1)
    out.total_num_scheduled_tokens = len(req_ids)
    out.scheduled_cached_reqs = CachedRequestData(
        req_ids=list(req_ids), resumed_req_ids=set(), new_token_ids=[[] for _ in req_ids], all_token_ids={},
        new_block_ids=[None for _ in req_ids], num_computed_tokens=[int(batch.num_tokens[r]) for r in rows.values()],
        num_output_tokens=[0 for _ in req_ids],
    )  # fmt: skip
    plan = plan_for(rows, is_decode=True)
    model_input = batch.build_model_input(runner, out, None, plan)
    scheduled = list(plan.scheduled_rows)
    submission = runner.async_decode.submit_decode(
        model_input, read_from_device=True, async_read=False, sampling_rows=scheduled
    )
    finalized = runner.async_decode.finalize_decode(submission, sampling_rows=scheduled)
    result = TTModelRunner._finish_lane_sync(
        runner, None, tt_out=finalized.tt_out, tt_log_probs=finalized.tt_log_probs, model_input=model_input,
        scheduled_rows=scheduled, is_decode=True, lane_total=ROWS, decode_submission=submission,
    )  # fmt: skip
    return committed(result), model_input


def prompt(seed, n):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (n,), generator=g).tolist()


def test_greedy_requests_through_the_lane_path(monkeypatch):
    """Two greedy requests at slots 2 and 0, then a third into slot 1 while they decode: every token the plugin
    commits is the scripted model's own function of that request's history; decode steps are device-sampled (the
    class's ids), the prefill is host-sampled from the class's logits."""
    runner = make_runner(monkeypatch)
    scripted = runner.model.model
    greedy = SamplingParams(temperature=0.0)
    prompts = {"a": prompt(1, 7), "b": prompt(2, 3), "c": prompt(3, 5)}
    got = {r: [] for r in prompts}
    first, mi = prefill_step(runner, {"a": (2, prompts["a"]), "b": (0, prompts["b"])}, {"a": greedy, "b": greedy})
    assert mi.perform_device_sampling is False  # decode_only: the prefill's token comes from logits on the host
    for r, toks in first.items():
        got[r] += toks
    for step in range(4):
        out, mi = decode_step(runner, ["a", "b"])
        assert mi.perform_device_sampling is True  # all greedy: the class's ids
        for r, toks in out.items():
            got[r] += toks
    first, _ = prefill_step(runner, {"c": (1, prompts["c"])}, {"c": greedy})
    got["c"] += first["c"]
    for step in range(5):
        out, _ = decode_step(runner, ["a", "b", "c"])
        for r, toks in out.items():
            got[r] += toks
    for r, p in prompts.items():
        assert got[r] == scripted.expected(p, len(got[r]))[0], r
    assert (len(got["a"]), len(got["b"]), len(got["c"])) == (10, 10, 6)
    # the passes: 7 (a and b in lockstep) + 4 + 5 (c alone, a and b idle) + 5
    assert scripted.passes == 21 and runner.model.passes == {"prefill": 12, "decode": 9, "warmup": 0}
    assert scripted.resets == [1, 1, 1, 0]
    print(
        f"\n  3 requests, {sum(map(len, got.values()))} tokens committed by the plugin's lane path equal the model's own"
    )


def test_a_sampled_request_is_sampled_on_the_host_from_the_class_logits(monkeypatch):
    """temperature > 0 without top_k = 1: check_perform_device_sampling (max_device_top_k = 1) sends the whole step
    to the host sampler, the class returns logits, and the committed tokens are DRAWN: with the scripted logits
    (top 10.0, runner-up 9.0, the rest 0) at temperature 1 both the top and the runner-up appear."""
    runner = make_runner(monkeypatch)
    scripted = runner.model.model
    sampled = SamplingParams(temperature=1.0, seed=11)
    p = prompt(5, 4)
    first, mi = prefill_step(runner, {"s": (3, p)}, {"s": sampled})
    assert mi.perform_device_sampling is False
    history, kinds = p + first["s"], []
    for _ in range(190):
        before = list(history)
        out, mi = decode_step(runner, ["s"])
        assert mi.perform_device_sampling is False  # host sampling: the class was asked for logits
        token = out["s"][0]
        top = hash_token(before)
        kinds.append("top" if token == top else "second" if token == (top + 1) % V else "other")
        history.append(token)
    # softmax of (10, 9, 0 x 998) at T = 1: p(top) = 0.708, p(runner-up) = 0.260, p(any other) = 0.032
    n = len(kinds)
    assert 0.58 * n < kinds.count("top") < 0.83 * n and 0.15 * n < kinds.count("second") < 0.38 * n, kinds
    assert kinds.count("other") < 0.09 * n
    print(
        f"\n  {n} host-sampled steps at T = 1: top {kinds.count('top')}, runner-up {kinds.count('second')}, other {kinds.count('other')}"
    )
    assert scripted.calls[-1][1][3] == len(history) - 2  # the row followed the sampled history, position by position
    # a mixed step: one greedy and one sampled request -> the host for both, and the greedy one still gets argmax
    runner = make_runner(monkeypatch)
    g, s = prompt(6, 3), prompt(7, 3)
    first, _ = prefill_step(runner, {"g": (0, g), "s": (1, s)}, {"g": SamplingParams(temperature=0.0), "s": sampled})
    hg = g + first["g"]
    for _ in range(6):
        out, mi = decode_step(runner, ["g", "s"])
        assert mi.perform_device_sampling is False
        hg += out["g"]
    assert hg[len(g) :] == runner.model.model.expected(g, 7)[0]
    # temperature with top_k = 1 is greedy: it stays on the device
    runner = make_runner(monkeypatch)
    k = prompt(8, 3)
    first, _ = prefill_step(runner, {"k": (0, k)}, {"k": SamplingParams(temperature=0.7, top_k=1)})
    out, mi = decode_step(runner, ["k"])
    assert mi.perform_device_sampling is True and out["k"] == [hash_token(k + first["k"])]
    print("\n  sampled rows: host sampler on the class's logits; greedy rows and top_k = 1: the class's ids")


def test_logprobs_and_penalties_go_to_the_host(monkeypatch):
    runner = make_runner(monkeypatch)
    p = prompt(9, 4)
    first, _ = prefill_step(runner, {"l": (0, p)}, {"l": SamplingParams(temperature=0.0, logprobs=2)})
    out, mi = decode_step(runner, ["l"])
    assert mi.perform_device_sampling is False and out["l"] == [hash_token(p + first["l"])]
    runner = make_runner(monkeypatch)
    first, _ = prefill_step(runner, {"r": (0, p)}, {"r": SamplingParams(temperature=0.0, repetition_penalty=1.3)})
    _, mi = decode_step(runner, ["r"])
    assert mi.perform_device_sampling is False
