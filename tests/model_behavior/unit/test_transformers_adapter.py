# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import inspect
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from tests.model_behavior.adapters import ADAPTERS
from tests.model_behavior.adapters import transformers as adapters
from tests.model_behavior.adapters.profiles import PROFILES, select_sku
from tests.model_behavior.adapters.transformers import TransformersAdapter, sampled_logprob, vocabulary_groups
from tests.model_behavior.driver import Request, RequestDriver, RequestState, Sample, Sampling
from tests.model_behavior.test_logprobs import assert_logprobs_align
from tests.model_behavior.unit.test_driver import RecordingAdapter


@pytest.mark.parametrize("backend", ADAPTERS)
def test_behavior_jobs_keep_hardware_tiers_and_workflow_selectors(backend):
    root = Path(__file__).parents[3]
    model = "llama3.3-70b-galaxy" if backend == "galaxy-llama70b" else backend
    # #62191 moved the Qwen3.6-27B e2e job to Qwen3.8-27B (same qwen36 demo and SKU); the
    # Qwen3.6-27B request-behavior sweep keeps the Qwen3.6 checkpoint and the e2e job's tiers.
    e2e_model = {"qwen3.6-27b": "qwen3.8-27b"}.get(model, model)
    entries = yaml.safe_load((root / "tests/pipeline_reorg/models_e2e_tests.yaml").read_text())
    entries = [entry for entry in entries if entry["model"] in (model, e2e_model)]
    original = next(entry for entry in entries if " e2e tests" in entry["name"])
    assert not any("request behavior" in entry["name"] for entry in entries)
    sweeps = yaml.safe_load((root / "tests/pipeline_reorg/models_sweep_tests.yaml").read_text())
    behavior_entries = [entry for entry in sweeps if entry["model"] == model and "request behavior" in entry["name"]]
    assert len(behavior_entries) == 1
    behavior = behavior_entries[0]
    assert behavior["budget_type"] == "sweep"
    if backend == "galaxy-llama70b":
        skus, hf_model = ("wh_galaxy_perf",), "meta-llama/Llama-3.3-70B-Instruct"
    else:
        skus, hf_model = PROFILES[backend].skus, PROFILES[backend].hf_model
    assert set(skus) == set(original["skus"])
    assert hf_model in behavior["cmd"]
    assert e2e_model != model or hf_model in original["cmd"]
    assert f"--model-behavior-backend={backend}" in behavior["cmd"]
    # Llama's single-device sweeps use CIv2 runners for the same hardware profiles.
    ci_skus = {"wh_n150": "wh_n150_civ2", "bh_p150": "bh_p150b_civ2"} if backend == "llama3.1-8b" else {}
    expected_tiers = {ci_skus.get(sku, sku): config["tier"] for sku, config in original["skus"].items()}
    assert {sku: config["tier"] for sku, config in behavior["skus"].items()} == expected_tiers
    assert set(expected_tiers.values()) <= {1, 2}
    for tier in (1, 2):
        workflow = yaml.load(
            (root / f".github/workflows/models-t{tier}-sweep-tests.yaml").read_text(), Loader=yaml.BaseLoader
        )
        # The model input is a free-form filter list since #58226, so every sweep model can be dispatched.
        model_input = workflow["on"]["workflow_dispatch"]["inputs"]["model"]
        assert model_input["type"] == "string" and model_input["default"] == "all"
        tier_skus = {sku for sku, sku_tier in expected_tiers.items() if sku_tier == tier}
        sku_choices = workflow["on"]["workflow_dispatch"]["inputs"]["sku"]["options"]
        assert tier_skus <= {choice.split()[0] for choice in sku_choices}
        resolver = next(step for step in workflow["jobs"]["resolve-skus"]["steps"] if step["id"] == "resolve")
        scheduled_skus = re.search(r'ALL_SKUS="([^"]+)"', resolver["run"])
        assert scheduled_skus is not None
        assert tier_skus <= set(scheduled_skus.group(1).split(","))


def test_architecture_and_sku_mismatches_fail_before_model_creation():
    assert select_sku("llama3.1-8b", "wormhole_b0", 32, "wh_llmbox_perf") == "wh_llmbox_perf"
    assert select_sku("gpt-oss-120b", "wormhole_b0", 32) == "wh_galaxy_perf"
    for backend, arch, count, sku in [
        ("qwen3.6-27b", "wormhole_b0", 32, "bh_quietbox_2"),
        ("gemma-4-26b-a4b", "blackhole", 32, "bh_galaxy"),
        ("llama3.1-8b", "wormhole_b0", 1, "wh_llmbox_perf"),
        ("llama3.1-8b", "wormhole_b0", 32, None),
    ]:
        with pytest.raises(ValueError):  # allow-pytest.raises: host-only isolated suite
            select_sku(backend, arch, count, sku)


@pytest.mark.parametrize(
    "backend,sku,traced,restricted",
    [
        ("gemma-4-26b-a4b", "wh_llmbox_perf", True, True),
        ("gemma-4-26b-a4b", "wh_llmbox_perf", False, False),
        ("gemma-4-26b-a4b", "bh_quietbox_2", True, True),
        ("gemma-4-26b-a4b", "bh_quietbox_2", False, False),
        ("llama3.1-8b", "wh_llmbox_perf", True, False),
    ],
)
def test_gemma_short_trace_policy_preserves_full_eager_warmup(backend, sku, traced, restricted):
    lengths = [128, 512, 1024, 2048, 4096]
    args = SimpleNamespace(
        trace_prefill_supported_seq_lens=list(lengths),
        can_enable_trace=lambda prefill_seq_len, num_cached_tokens=0, batch_size=1: (
            prefill_seq_len in lengths and num_cached_tokens == 0 and batch_size <= 32
        ),
    )
    calls = []

    def warmup(phase, enable_trace):
        calls.append((phase, enable_trace, list(args.trace_prefill_supported_seq_lens)))

    adapter = TransformersAdapter.__new__(TransformersAdapter)
    adapter.profile, adapter.sku = PROFILES[backend], sku
    adapter.enable_trace = traced
    adapter.capacity = 32
    adapter.supports_chunked_prefill = True
    adapter.kv_cache = object()
    adapter.page_table = torch.zeros(32, 128)
    adapter.generator = SimpleNamespace(
        model_args=[args],
        model_capabilities={},
        warmup_model_prefill=lambda cache, trace, **kw: warmup("prefill", trace),
        warmup_model_decode=lambda cache, trace, *a, **kw: warmup("decode", trace),
    )
    adapter.warmup()

    expected = [128, 1024] if restricted else lengths
    assert calls[:2] == [("prefill", False, lengths), ("decode", False, lengths)]
    assert calls[2:] == ([("prefill", True, expected), ("decode", True, expected)] if traced else [])
    assert args.trace_prefill_supported_seq_lens == expected
    assert args.can_enable_trace(128)
    assert args.can_enable_trace(1024)
    assert args.can_enable_trace(2048) is not restricted
    assert not args.can_enable_trace(128, num_cached_tokens=64)
    assert not args.can_enable_trace(128, batch_size=64)


@pytest.mark.parametrize("backend", ["qwen3.6-27b", "qwen3.6-35b-a3b"])
def test_qwen_opens_mesh_with_gdn_scratch_and_linear_fabric(monkeypatch, backend):
    opened, fabrics, closed = [], [], []
    mesh = SimpleNamespace(enable_program_cache=lambda: None)
    adapter = SimpleNamespace(warmup=lambda: None, close=lambda: closed.append("adapter"))
    runtime = SimpleNamespace(
        get_arch_name=lambda: "blackhole",
        get_num_devices=lambda: 4,
        FabricConfig=SimpleNamespace(DISABLED="disabled", FABRIC_1D="linear", FABRIC_1D_RING="ring"),
        set_fabric_config=fabrics.append,
        MeshShape=lambda *shape: shape,
        open_mesh_device=lambda **kwargs: opened.append(kwargs) or mesh,
        close_mesh_device=lambda device: closed.append(device),
    )
    monkeypatch.setitem(sys.modules, "ttnn", runtime)
    monkeypatch.setitem(
        sys.modules,
        "models.demos.utils.trace_region_sizes",
        SimpleNamespace(resolve_trace_region_size=lambda model, sku: 123456),
    )
    monkeypatch.setattr(adapters, "QwenAdapter", lambda *args, **kwargs: adapter)

    with adapters.open_adapter("eager", backend=backend, sku="bh_quietbox_2") as result:
        assert result is adapter
        assert opened == [dict(mesh_shape=(1, 4), trace_region_size=123456, l1_small_size=24576)]
        assert fabrics == ["linear"]
    assert fabrics == ["linear", "disabled"]
    assert closed == ["adapter", mesh]


@pytest.mark.parametrize(
    "backend, sku, arch, device_count, shape, fabric, l1_small_size",
    [
        # The Galaxy throughput-experts path builds a fabric mux in selective_reduce_combine,
        # which TT_FATALs when the mesh is opened with l1_small_size=0 (#56784, #56769).
        ("gpt-oss-120b", "wh_galaxy_perf", "wormhole_b0", 32, (4, 8), "ring", 16384),
        ("gpt-oss-120b", "bh_quietbox_2", "blackhole", 4, (1, 4), "ring", 16384),
        # Families outside the table keep the ttnn default.
        ("llama3.1-8b", "wh_llmbox_perf", "wormhole_b0", 8, (1, 8), "ring", 0),
    ],
)
def test_open_adapter_reserves_l1_small_by_family(
    monkeypatch, backend, sku, arch, device_count, shape, fabric, l1_small_size
):
    opened, fabrics, closed = [], [], []
    mesh = SimpleNamespace(enable_program_cache=lambda: None)
    adapter = SimpleNamespace(warmup=lambda: None, close=lambda: closed.append("adapter"))
    runtime = SimpleNamespace(
        get_arch_name=lambda: arch,
        get_num_devices=lambda: device_count,
        FabricConfig=SimpleNamespace(DISABLED="disabled", FABRIC_1D="linear", FABRIC_1D_RING="ring"),
        set_fabric_config=fabrics.append,
        MeshShape=lambda *shape: shape,
        open_mesh_device=lambda **kwargs: opened.append(kwargs) or mesh,
        close_mesh_device=lambda device: closed.append(device),
    )
    monkeypatch.setitem(sys.modules, "ttnn", runtime)
    monkeypatch.setitem(
        sys.modules,
        "models.demos.utils.trace_region_sizes",
        SimpleNamespace(resolve_trace_region_size=lambda model, sku: 123456),
    )
    monkeypatch.setattr(adapters, "TransformersAdapter", lambda *args, **kwargs: adapter)

    with adapters.open_adapter("eager", backend=backend, sku=sku) as result:
        assert result is adapter
        assert opened == [dict(mesh_shape=shape, trace_region_size=123456, l1_small_size=l1_small_size)]
        assert fabrics == [fabric]
    assert fabrics == [fabric, "disabled"]
    assert closed == ["adapter", mesh]


@pytest.mark.parametrize("backend", ["qwen3.6-27b", "qwen3.6-35b-a3b"])
@pytest.mark.parametrize("warmup_mode", ["eager", "traced"])
def test_qwen_warmup_compiles_sampling_sweep_before_decode_capture(monkeypatch, backend, warmup_mode):
    from models.common.warmup.warmup_utils import WarmupForwardMixin
    from models.demos.blackhole.qwen36.tt.model import Qwen36Model

    monkeypatch.delenv("TT_LEAN_DECODE_WARMUP", raising=False)
    bound = []
    prefill_prepares = []
    prefill_records = []
    slot_warmups = []

    def checked(name, calls):
        signature = inspect.signature(getattr(Qwen36Model, name))

        def call(*args, **kwargs):
            signature.bind(None, *args, **kwargs)
            calls.append(kwargs)

        return call

    def warmup_gdn_slot_ops():
        assert not prefill_records, "Compile GDN slot ops before any trace capture"
        slot_warmups.append(True)

    model = SimpleNamespace(
        _bind_gdn_prefill_scratch=lambda: bound.append(True) or "batched-state",
        _unbind_gdn_prefill_scratch=lambda previous: bound.pop(),
        prepare_prefill_trace_chunked=checked("prepare_prefill_trace_chunked", prefill_prepares),
        record_prefill_trace_chunked=checked("record_prefill_trace_chunked", prefill_records),
        warmup_gdn_slot_ops=warmup_gdn_slot_ops,
    )

    class CompileCheckedGenerator(WarmupForwardMixin):
        def __init__(self):
            self.model = [model]
            self.mesh_device = object()
            self.compiled = set()
            self.prepared_variants = set()
            self.captures = 0
            self.replays = 0

        def _prepare_decode_trace_variant(self):
            raise AssertionError("Stage decode through decode_forward with the batched GDN state bound")

        def decode_forward(self, **kwargs):
            assert not bound, "Decode must use the restored batched GDN state"
            key = repr(kwargs["sampling_params"])
            if kwargs["enable_trace"]:
                assert key in self.compiled, "Cannot compile a new sampling configuration during trace capture"
                self.replays += 1
            else:
                assert not prefill_records, "Compile decode before recording the prefill trace"
                assert kwargs["prepare_trace"]
                self.compiled.add(key)
                self.prepared_variants.add(kwargs["sampling_params"] is not None)

        def precapture_decode_trace_variants(self, params, *args):
            assert {repr(param) for param in params} <= self.compiled, "Compile every sampling variant before capture"
            assert self.prepared_variants == {False, True}
            self.captures += 1
            return True

    adapter = adapters.QwenAdapter.__new__(adapters.QwenAdapter)
    adapter.profile = PROFILES[backend]
    adapter.enable_trace = warmup_mode == "traced"
    adapter.capacity = 32
    adapter.kv_cache = object()
    adapter.page_table = torch.zeros(32, 128, dtype=torch.int32)
    adapter.generator = CompileCheckedGenerator()
    adapter.warmup()

    assert prefill_prepares == [dict(chunk_size=2048)]
    assert prefill_records == [{}]
    assert slot_warmups == [True]
    assert len(adapter.generator.compiled) == 6  # Four penalty/logprob combinations, greedy, and host sampling.
    assert adapter.generator.captures == int(adapter.enable_trace)
    assert adapter.generator.replays == (6 if adapter.enable_trace else 0)


def test_vocab_oracle_preserves_tp_and_dp_domains():
    assert vocabulary_groups((1, 8), 0, 1) == [list(range(8))]
    assert vocabulary_groups((8, 4), 0, 1) == [[0, 4, 8, 12, 16, 20, 24, 28]]
    assert vocabulary_groups((2, 4), 1, 2) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert vocabulary_groups((2, 4), 1, 1) == [[0, 1, 2, 3]]


def test_topk_logprob_lookup_uses_token_id_not_token_rank():
    logprobs = (torch.tensor([[-0.25, -2.0], [-0.5, -1.0]]), torch.tensor([[7, 9], [9, 7]]))
    assert sampled_logprob(logprobs, 0, 9) == -2.0
    assert sampled_logprob(logprobs, 1, 9) == -0.5
    with pytest.raises(ValueError, match="absent"):  # allow-pytest.raises: host-only isolated suite
        sampled_logprob(logprobs, 1, 12)


def test_prefill_oracle_uses_last_prompt_tile_row_not_admission_slot():
    adapter = TransformersAdapter.__new__(TransformersAdapter)
    adapter.capacity = 32
    adapter._prefill_reference_row = 6
    ids = torch.arange(32) + 100
    refs = -torch.arange(32, dtype=torch.float32)
    state = RequestState(Request("last", "x", Sampling(enable_log_probs=True)), 31, (1,) * 7)
    result = adapter._map_samples([state], torch.tensor([106]), torch.tensor([-6.0]), [(ids, refs)], prefill=True)
    assert result == {31: Sample(106, -6.0, -6.0)}
    with pytest.raises(ValueError, match="differs"):  # allow-pytest.raises: host-only isolated suite
        adapter._map_samples([state], torch.tensor([131]), torch.tensor([-6.0]), [(ids, refs)], prefill=True)


def test_decode_oracle_selects_physical_rows_in_later_sampling_domain():
    adapter = TransformersAdapter.__new__(TransformersAdapter)
    adapter.capacity = 128
    ids = torch.arange(128) + 100
    refs = -torch.arange(128, dtype=torch.float32)
    state = RequestState(Request("tail", "x", Sampling(enable_log_probs=True)), 127, (1,))
    result = adapter._map_samples([state], ids, refs, [(ids, refs)], prefill=False)
    assert result == {127: Sample(227, -127.0, -127.0)}


def test_decode_only_logprobs_do_not_excuse_missing_decode_observations():
    adapter = RecordingAdapter()
    adapter.logprob_phases = ("decode",)
    driver = RequestDriver(adapter)
    state = RequestState(Request("a", "x", Sampling(enable_log_probs=True), max_tokens=3), 0, (1,))
    driver._record([state], {0: 2}, phase="prefill")
    with pytest.raises(  # allow-pytest.raises: host-only isolated suite
        ValueError, match="Missing sampled-token logprob"
    ):
        driver._record([state], {0: 3}, phase="decode")
    driver._record([state], {0: Sample(3, -1.0, -1.0)}, phase="decode")
    state.request = Request("a", "x", Sampling(enable_log_probs=True), max_tokens=2)
    assert_logprobs_align(state, start_index=1)
    with pytest.raises(AssertionError, match="Missing"):  # allow-pytest.raises: host-only isolated suite
        assert_logprobs_align(state)


def test_resumed_prefill_observation_keeps_requested_slot_and_local_row():
    adapter = TransformersAdapter.__new__(TransformersAdapter)
    adapter.prefill_events = []
    adapter.generator = SimpleNamespace(
        prefill_forward_single_user_text=lambda **kwargs: 17,
        _easy_trace_prefill=lambda **kwargs: 17,
    )
    adapter._prefill_call = lambda *args: adapter.generator.prefill_forward_single_user_text(
        user_id=0, num_cached_tokens=1024
    )
    state = RequestState(Request("tail", "x"), 31, (1,) * 1500)
    adapter._checked_prefill_call([state], [1500], [1024], None)
    event = adapter.prefill_events[0]
    assert event["slot"] == 31
    assert event["observed"] == [dict(method="prefill_forward_single_user_text", slot=31, local_slot=0, start=1024)]


def test_compacted_logprobs_cannot_pass_when_only_first_row_is_enabled():
    adapter = TransformersAdapter.__new__(TransformersAdapter)
    adapter.capacity = 32
    state = RequestState(Request("head", "x", Sampling(enable_log_probs=True)), 0, (1,))
    ids = torch.arange(32)
    with pytest.raises(ValueError, match="Logprob rows"):  # allow-pytest.raises: host-only isolated suite
        adapter._map_samples([state], ids, torch.tensor([-1.0]), [(ids, -torch.ones(32))], prefill=False)


@pytest.mark.parametrize("domains,short_length,blocks", [(1, 1024, 1024), (1, 2048, 2048), (4, 1024, 1024)])
def test_pages_never_alias_between_requests_in_the_same_device_cache(domains, short_length, blocks):
    from tests.model_behavior.adapters.transformers import allocate_pages

    capacity = 32 * domains
    long_slots = (0, (capacity - 1) // 2, capacity // 2, capacity - 1)
    lengths = [8192 if slot in long_slots else short_length for slot in range(capacity)]
    table = allocate_pages(lengths, 64, blocks, domains)
    assert table.shape == (capacity, 128)
    for group in table.reshape(domains, 32, 128):
        owned = group[group != 0]
        assert owned.numel() == owned.unique().numel()
        assert int(owned.min()) == 1 and int(owned.max()) < blocks
    for slot, length in enumerate(lengths):
        assert (table[slot, : length // 64] > 0).all()
        assert (table[slot, length // 64 :] == 0).all()
    with pytest.raises(ValueError, match="exceed"):  # allow-pytest.raises: host-only isolated suite
        allocate_pages(lengths, 64, 128, domains)


def test_gemma_releases_only_completed_requests_prefill_scratch(monkeypatch):
    from tests.model_behavior.adapters.paged import PagedAdapter

    adapter = TransformersAdapter.__new__(TransformersAdapter)
    adapter.backend = "gemma-4-26b-a4b"
    adapter.profile = PROFILES[adapter.backend]
    adapter.supports_chunked_prefill = True
    adapter.page_table = torch.tensor([[1, 2], [129, 130]])
    tails = {2: "other request's unfinished prefix", 130: "completed prefix"}
    persistent_pool = object()
    attention = SimpleNamespace(
        _release_sliding_prefill_tail=lambda *, req_key: tails.pop(req_key),
        _tail_pool=persistent_pool,
    )
    adapter.generator = SimpleNamespace(model=[SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)])])
    state = RequestState(Request("tail", "x", prefill_chunk_ends=(128,)), 1, (1,) * 256)

    def complete_prefill(self, admitted):
        assert admitted == [state]
        # Tails must survive through all intermediate chunks and final sampling.
        assert 130 in tails and 2 in tails
        return {1: 17}

    monkeypatch.setattr(PagedAdapter, "prefill", complete_prefill)
    assert adapter.prefill([state]) == {1: 17}
    assert tails == {2: "other request's unfinished prefix"}
    assert attention._tail_pool is persistent_pool
