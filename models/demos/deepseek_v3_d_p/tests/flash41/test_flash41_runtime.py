# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Host checks of Flash sequencing. No assertions about numerical device results."""

import json
from types import SimpleNamespace

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import SlotState
from models.demos.deepseek_v3_d_p.tests.flash41.runner import flash_runner, forward_payload
from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import runtime as R
from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import stage as S


def test_flash_moe_config(monkeypatch, tmp_path):
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.deepseek_v3_d_p.reference.deepseek_v41_config import FlashConfig
    from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import MODELS
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import shared_experts
    from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_dims, moe_block_fabric_payload_size

    # Construct the real shared block, stopping before weights or a mesh are needed.
    config = dict(
        hidden_size=5120,
        n_routed_experts=384,
        num_experts_per_tok=6,
        moe_intermediate_size=2304,
        n_shared_experts=1,
        swiglu_limit=10,
        routed_scaling_factor=1.5,
        rms_norm_eps=1e-20,
    )
    weights = SimpleNamespace(load=lambda name: {name: torch.ones(5120)})
    monkeypatch.setattr(shared_experts, "TtLocalRmsNorm", lambda *args, **kwargs: None)
    monkeypatch.setattr(shared_experts, "expert_cache", lambda *args: tmp_path)
    block = shared_experts.SharedFlashExperts(SimpleNamespace(shape=(8, 4)), weights, 0, config, None).ffn
    adapter = get_adapter("deepseek_v41_flash_d_p")
    assert adapter.model_config is FlashConfig
    assert block.adapter is adapter
    assert block.host_sd is None and block.cache == tmp_path and block.hf_config is weights

    monkeypatch.delenv("MOE_BLOCK_SPLIT_ROWS", raising=False)
    assert moe_block_fabric_payload_size(FlashConfig, 0, "block") == adapter.fabric_payload_size() == 6208
    case = MODELS["dsv41_flash"]
    assert issubclass(case.cfg, FlashConfig)
    assert case.mesh_params()["fabric_payload_size"] == 10304
    dims, activation = moe_block_dims(case.cfg)
    assert activation == block.act == "clamped_silu"
    for field in ("emb_dim", "num_experts", "top_k", "routed_expert_hidden_dim", "shared_expert_hidden_dim"):
        assert getattr(dims, field) == getattr(block.dims, field)


@pytest.mark.parametrize("failure", ["record", "end", "replay"])
def test_component_trace_released_on_failure(monkeypatch, expect_error, failure):
    from models.demos.deepseek_v3_d_p.tests.measure.trace import recorded_call

    events = []

    def event(name):
        events.append(name)
        if name == failure:
            raise RuntimeError(f"failed to {name}")

    monkeypatch.setattr(R.ttnn, "begin_trace_capture", lambda mesh, cq_id: 42)
    monkeypatch.setattr(R.ttnn, "end_trace_capture", lambda mesh, trace, cq_id: event("end"))
    monkeypatch.setattr(R.ttnn, "release_trace", lambda mesh, trace: events.append(("release", trace)))
    with expect_error(RuntimeError, f"failed to {failure}"):
        with recorded_call(None, event, "record"):
            event("replay")
    previous = ["record", "end", "replay"] if failure == "replay" else ["record", "end"]
    assert events == [*previous, ("release", 42)]


def test_stage_order(monkeypatch):
    events = []
    stage = S.FlashStage.__new__(S.FlashStage)
    stage.front = lambda ids, meta: (0, 0, 0, {1: 1, 14: 14})
    stage.front.input = SimpleNamespace(compute_record=None, expert_span="relative")
    stage.sliding = lambda positions: False
    stage.compressed = lambda positions: True

    def block(i):
        def residual(x, pre, *, rows, attention, ffn):
            assert x == pre == i
            assert rows == (i if i in (1, 14) else None)
            assert ffn(attention(x)) == i + 1
            return x + 1, pre + 1

        def attention(x, rope, meta, **kwargs):
            assert rope == (i >= 2)
            events.append(("attention", i))
            return x

        def experts(x, positions):
            assert positions == "relative"
            events.append(("experts", i))
            return x + 1

        attention.window = SimpleNamespace(cache=i)
        return residual, attention, experts

    stage.blocks = [block(i) for i in range(20)]
    stage.head = lambda x, pre, angles, pos: (x, pre)

    def history(layer, meta, kv, keys):
        assert layer == 20
        assert kv == (("bfp4", 20), 160, 512)
        assert keys == (20, 160, 128)
        events.append(("history", layer))

    stage.served = SimpleNamespace(window=lambda i, meta, ring: events.append(("snapshot", ring)), history=history)
    monkeypatch.setattr(S, "bfp4_round_trip", lambda x: ("bfp4", x))
    monkeypatch.setattr(S, "gather_projection", lambda x, rows, width: (x, rows, width))
    stage(None, None, on_ready=lambda *ids: events.append(("ack", *ids)))
    assert events == [(op, i) for i in range(20) for op in ("attention", "experts", "snapshot", "ack")] + [
        ("history", 20),
        ("ack", 20, tuple(range(21, 40))),
    ]


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("host,transport", [(True, "sink"), (False, "sink"), (False, "device"), (True, "none")])
def test_runtime_sequence(monkeypatch, traced, host, transport, expect_error):
    calls = []
    cache = SimpleNamespace(state=SlotState(2, 61440))

    class Model:
        served = cache

        def __call__(self, ids, record, on_ready):
            if transport == "none" or (traced and transport == "sink"):
                assert on_ready is None
                return
            for layer in range(20):
                on_ready(layer)
            on_ready(20, tuple(range(21, 40)))

    runtime = R.FlashRuntime(None, None, SimpleNamespace(use_trace=traced, forward_chunks=1))
    runtime.stage = Model()
    runtime.ids, runtime.records = SimpleNamespace(buffer_address=lambda: 1), [SimpleNamespace(device=lambda: None)]
    device_input = SimpleNamespace(buffer_address=lambda: 2)
    device_meta = object()
    monkeypatch.setattr(R.ttnn, "ReplicateTensorToMesh", lambda mesh: None)
    monkeypatch.setattr(R.ttnn, "is_tensor_storage_on_device", lambda src: src is device_input or src is device_meta)
    monkeypatch.setattr(R.ttnn, "from_device", lambda src: metadata)

    def copy(src, dst):
        if dst is runtime.records[0]:
            src = R.ttnn.to_torch(src).flatten().tolist()
        calls.append(("copy", src, dst))

    monkeypatch.setattr(R.ttnn, "copy_host_to_device_tensor", copy)
    monkeypatch.setattr(R.ttnn, "copy", copy)
    monkeypatch.setattr(R.ttnn, "synchronize_device", lambda mesh: calls.append("sync"))
    monkeypatch.setattr(R.ttnn, "execute_trace", lambda mesh, trace, **kwargs: calls.append(("trace", trace)))
    monkeypatch.setattr(
        R.ttnn.experimental.deepseek_prefill,
        "outbound_socket_service_sync",
        lambda service, metadata: calls.append(("device", service, metadata)),
    )
    service = object() if transport == "device" else None
    device_acks = [("device", service, runtime.records[0])] * 40 if service is not None else []
    if transport != "none":
        runtime.set_layer_completion_sink(
            SimpleNamespace(layers_completed=lambda i, j, s, a, b: calls.append((i, j, s, a, b)))
        )
    if traced:
        runtime.set_d2h_ack_service(service)
        monkeypatch.setattr(R.ttnn, "begin_trace_capture", lambda mesh, cq_id: 123)
        monkeypatch.setattr(R.ttnn, "end_trace_capture", lambda mesh, trace, cq_id: calls.append(("end", trace)))
        runtime.capture_trace(cache)
        assert runtime.warmup_ack_count() == len(device_acks)
        assert calls == [*device_acks, "sync", *device_acks, ("end", 123)]
    ids = object() if host else device_input
    for slot, start, end in [(0, 0, 5120), (1, 0, 2536), (1, 2496, 6072), (0, 5120, 10240), (1, 0, 31)]:
        calls.clear()
        if (slot, start) == (1, 2496):
            # Each conflicting record is independently valid on a populated slot.
            for wire in ([0, start, end], [1, start - 32, end], [1, start, end + 64]):
                metadata = R.ttnn.from_torch(torch.tensor(wire).view(1, 1, 1, 3), dtype=R.ttnn.uint32)
                with expect_error(ValueError, "metadata does not match"):
                    runtime.prefill_chunk(
                        ids,
                        cache,
                        slot_id=slot,
                        actual_start=start,
                        actual_end=end,
                        metadata_msg=metadata if host else device_meta,
                    )
                assert not calls
                assert cache.state.ends == [5120, 2496]
                assert cache.state.retained == [5120, 2528]
                assert cache.state.oldest == [0, 0]
        words = [slot, start, end]
        metadata = R.ttnn.from_torch(torch.tensor(words).view(1, 1, 1, 3), dtype=R.ttnn.uint32)
        runtime.prefill_chunk(
            ids,
            cache,
            slot_id=slot,
            actual_start=start,
            actual_end=end,
            metadata_msg=(metadata if host else device_meta) if start else None,
            d2h_service=service,
        )
        assert calls[:2] == [("copy", words, runtime.records[0]), ("copy", ids, runtime.ids)]
        expected = [(i, i + 1, slot, start, end) for i in range(40)] if transport == "sink" else []
        if traced:
            assert calls[2:] == [("trace", 123), "sync", *expected]
        elif transport == "sink":
            blocks = [entry for event in expected[:20] for entry in ("sync", event)]
            assert calls[2:] == [*blocks, "sync", *expected[20:], "sync"]
        else:
            assert calls[2:] == [*device_acks, "sync"]
        assert cache.state.ends[slot] == end // 64 * 64


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("cutoff", [None, 0, 1280])
def test_packed_requests(monkeypatch, expect_error, traced, cutoff):
    from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk, forward_metadata_words

    cache = SimpleNamespace(state=SlotState(2, 61440))
    calls = []
    commit = cache.state.commit

    def record_commit(chunk):
        commit(chunk)
        calls.append(("commit", chunk))

    monkeypatch.setattr(cache.state, "commit", record_commit)

    class Model:
        served = cache
        scratch = SimpleNamespace(dispatching=False)

        def __call__(self, ids, record, on_ready):
            assert on_ready is None
            calls.append(("stage", ids, record))

    runtime = R.FlashRuntime(None, None, SimpleNamespace(use_trace=traced, forward_chunks=2), dispatch_from=cutoff)
    runtime.stage = Model()
    runtime.ids = SimpleNamespace(buffer_address=lambda: 1, shape=(1, 1, 1280))
    runtime.records = [SimpleNamespace(device=lambda: None) for _ in range(2)]
    runtime.set_layer_completion_sink(SimpleNamespace(layers_completed=lambda *args: calls.append(args)))

    def segment(ids, start, end, *, memory_config):
        assert memory_config == R.ttnn.DRAM_MEMORY_CONFIG
        assert ids is runtime.ids
        assert start[:2] == [0, 0] and end[:2] == [1, 1]
        return (start[2], end[2])

    def copy(src, dst):
        calls.append(("record", R.ttnn.to_torch(src).flatten().tolist(), dst))

    monkeypatch.setattr(R.ttnn, "ReplicateTensorToMesh", lambda mesh: None)
    monkeypatch.setattr(R.ttnn, "is_tensor_storage_on_device", lambda src: src is runtime.ids)
    monkeypatch.setattr(R.ttnn, "copy_host_to_device_tensor", copy)
    monkeypatch.setattr(R.ttnn, "slice", segment)
    monkeypatch.setattr(R.ttnn, "synchronize_device", lambda mesh: calls.append("sync"))
    monkeypatch.setattr(R.ttnn, "execute_trace", lambda mesh, trace, **kwargs: calls.append(("trace", trace)))
    monkeypatch.setattr(R.ttnn, "release_trace", lambda mesh, trace: calls.append(("release", trace)))
    stages = [("stage", (i * 640, (i + 1) * 640), record) for i, record in enumerate(runtime.records)]
    if traced:
        modes = [False] if cutoff is None else [True] if cutoff == 0 else [False, True]
        handles = iter(11 * count + int(mode) for mode in modes for count in (1, 2))
        monkeypatch.setattr(R.ttnn, "begin_trace_capture", lambda mesh, cq_id: next(handles))
        monkeypatch.setattr(R.ttnn, "end_trace_capture", lambda mesh, trace, cq_id: calls.append(("end", trace)))
        region = SimpleNamespace(
            total_bytes_allocated_per_bank=0, largest_contiguous_bytes_free_per_bank=1, num_banks=8
        )
        monkeypatch.setattr(R.ttnn, "get_memory_view", lambda *args: region)
        runtime.capture_trace(cache)
        expected = [stages[0], *stages] * len(modes) + ["sync"]
        for mode in modes:
            expected.extend([stages[0], ("end", 11 + int(mode)), *stages, ("end", 22 + int(mode))])
        assert calls == expected
        calls.clear()

    def wire(chunks):
        return R.ttnn.from_torch(torch.tensor(forward_metadata_words(chunks, 2)).view(1, 1, 1, -1), dtype=R.ttnn.uint32)

    prefixes = [PrefillChunk(1, 0, 544), PrefillChunk(0, 0, 1280)]
    with expect_error(ValueError, "Missing window history"):
        runtime.prefill_forward(runtime.ids, cache, [prefixes[0], PrefillChunk(0, 1280, 1801)])
    with expect_error(ValueError, "metadata does not match"):
        runtime.prefill_forward(runtime.ids, cache, prefixes, metadata_msg=wire(prefixes[::-1]))
    assert not calls and cache.state.retained == [0, 0]

    for chunks in [
        prefixes,
        [PrefillChunk(1, 544, 5664), PrefillChunk(0, 1280, 1801)],
        [PrefillChunk(0, 1792, 1793), PrefillChunk(1, 0, 544)],
        [PrefillChunk(0, 1792, 1793), EMPTY_CHUNK],
        [PrefillChunk(1, 0, 5120), PrefillChunk(1, 5120, 5121)],
    ]:
        real = [c for c in chunks if not c.is_empty]
        runtime.prefill_forward(runtime.ids, cache, chunks, metadata_msg=wire(chunks))
        records = [("record", forward_metadata_words([c], 1), runtime.records[i]) for i, c in enumerate(real)]
        # The second forward reaches the exact cutoff on its second slot.
        dispatch = cutoff == 0 or (cutoff == 1280 and chunks != prefixes)
        assert runtime.stage.scratch.dispatching == dispatch
        compute = [("trace", 11 * len(real) + int(dispatch))] if traced else stages[: len(real)]
        acks = [(layer, layer + 1, c.slot_id, c.actual_start, c.actual_end) for layer in range(40) for c in real]
        assert calls == [*records, *compute, "sync", *(("commit", c) for c in real), *acks]
        calls.clear()
    assert cache.state.retained == [1792, 5120]
    if traced:
        runtime.release_trace()
        assert calls == ["sync", *(("release", 11 * count + int(mode)) for mode in modes for count in (1, 2))]


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("failure", ["eager", "trace", "fence"])
def test_failed_replacement_requires_fresh_prefix(monkeypatch, expect_error, width, failure):
    from models.demos.common.prefill.prefill_chunk import PrefillChunk

    cache = SimpleNamespace(state=SlotState(3, 10240))
    for slot in range(3):
        cache.state.commit(PrefillChunk(slot, 0, 128))
    runtime = R.FlashRuntime(None, None, SimpleNamespace(use_trace=failure == "trace", forward_chunks=width))
    runtime.stage = SimpleNamespace(served=cache)
    runtime.records = [object() for _ in range(width)]
    runtime.ids = object()
    monkeypatch.setattr(R, "fill_record", lambda *args: None)
    monkeypatch.setattr(runtime, "_stage_input", lambda *args: None)

    submitted = [PrefillChunk(0, 0, 64), PrefillChunk(1, 128, 192)][:width]
    writes = []
    inject = True

    def execute(*args, **kwargs):
        writes.append(submitted[0].slot_id)
        if inject and failure != "fence":
            raise RuntimeError("partial device write")

    def fence(mesh):
        if inject:
            raise RuntimeError("partial device write")

    monkeypatch.setattr(runtime, "_run", execute)
    runtime.traces[width, False] = SimpleNamespace(replay=execute)
    monkeypatch.setattr(R.ttnn, "synchronize_device", fence)
    with expect_error(RuntimeError, "partial device write"):
        runtime.prefill_forward(runtime.ids, cache, submitted)
    assert writes == [0]

    inject = False
    for index in range(width):
        continuation = submitted.copy()
        continuation[index] = PrefillChunk(index, 128, 192)
        with expect_error(ValueError, "Missing window history"):
            runtime.prefill_forward(runtime.ids, cache, continuation)
    assert writes == [0]
    cache.state.validate(PrefillChunk(2, 128, 192))
    restarted = [PrefillChunk(slot, 0, 64) for slot in range(width)]
    runtime.prefill_forward(runtime.ids, cache, restarted)
    runtime.prefill_forward(runtime.ids, cache, [PrefillChunk(slot, 64, 128) for slot in range(width)])
    assert cache.state.ends == [128, 128, 128]


@pytest.mark.parametrize("width", [1, 2])
def test_runner_selection(tmp_path, monkeypatch, expect_error, width):
    from contextlib import nullcontext
    from dataclasses import replace
    from unittest.mock import Mock

    monkeypatch.setenv("SC1_CACHE", str(tmp_path))
    monkeypatch.setenv("PREFILL_HF_MODEL", str(tmp_path))
    text = dict(
        model_type="deepseek_v41_text",
        num_hidden_layers=40,
        num_nextn_predict_layers=3,
        candidate_source_layer_id=20,
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        engram_layer_ids=[1, 14],
        hidden_size=5120,
        moe_intermediate_size=2304,
        n_routed_experts=384,
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"text_config": text}))
    # Exercise main's real manifest, rank slicing, parameter construction and
    # adapter dispatch without allocating model weights or opening a mesh.
    with flash_runner(width) as (runner, producer):
        adapter = runner.ADAPTER
        assert producer.ADAPTER.name == adapter.name == "deepseek_v41_flash_d_p"
        assert producer._completion_layers_per_chunk(None) == 40
        monkeypatch.setattr(runner, "signal", Mock())
        monkeypatch.setattr(runner, "install_crash_diagnostics", lambda: None)
        monkeypatch.setattr(runner, "_runner_mesh", lambda rank, size: nullcontext(None))
        monkeypatch.setattr(runner, "is_blackhole", lambda: True)
        monkeypatch.setattr(runner, "_with_warmup_timeout", lambda mesh: nullcontext())
        monkeypatch.setattr(runner.ttnn.device, "GetOperationTimeoutSeconds", lambda mesh: 0)
        monkeypatch.setattr(runner.ttnn, "distributed_context_is_initialized", lambda: True)
        monkeypatch.setattr(runner.ttnn, "distributed_context_get_rank", lambda: 0)
        monkeypatch.setattr(runner.ttnn, "distributed_context_get_size", lambda: 1)
        monkeypatch.setattr(runner.ttnn, "distributed_context_barrier", lambda: None)
        cache = object()
        monkeypatch.setattr(adapter, "allocate_kv_cache", lambda **kwargs: cache)
        compile_stage = Mock()
        monkeypatch.setattr(R.FlashRuntime, "compile", compile_stage)
        serve = Mock()
        monkeypatch.setattr(runner, "_serve_request", serve)
        runner.main()
        compile_stage.assert_called_once_with(cache)
        runtime, served, _, checkpoint, _, rank, first = serve.call_args.args
        assert served is cache and rank == 0 and first
        assert runtime.checkpoint is checkpoint
        assert runtime.dispatch_from == R.FlashConfig.sparse_kv_full_layers_from == 25 * 5120
        params = runtime.config
        assert (params.num_layers, params.num_users, params.max_seq_len) == (40, 2, 61440)
        assert params.use_trace and params.is_last_rank
        assert params.forward_chunks == runner.FORWARD_CHUNKS == producer.FORWARD_CHUNKS == width
        assert not runner.PER_CHUNK_FORWARDS
        assert runner._TRACE_REGION_SIZE == 512 << 20
        assert [role.layer_id for role in checkpoint.roles if not role.kv_only] == list(range(20))
        assert checkpoint.roles[-1].kv_only and checkpoint.roles[-1].layer_id == 20
    text["index_source_layer_ids"].pop()
    path.write_text(json.dumps({"text_config": text}))
    with expect_error(ValueError, "Unexpected Flash KV"):
        adapter.load_hf_config()
    assert runtime.config.weight_cache_path == checkpoint.root == tmp_path
    for bad in (dict(num_layers=21), dict(forward_chunks=3), dict(chunk_size=4096), dict(mesh_shape=(32, 1))):
        with expect_error(ValueError, "Flash SC1"):
            adapter.build_runtime(mesh_device=None, hf_config=None, params=replace(params, **bad))


def test_native_cache_comparison(expect_error):
    import os
    from pathlib import Path

    from safetensors import safe_open

    from models.demos.deepseek_v3_d_p.tests.flash41.records import comparison_errors, decode_record, final_digest

    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Requires s56320 reference")
    root = Path(os.environ["DSV41_GOLDEN_CHUNK"]).parent
    drift = json.loads((root / "drift-s56320.json").read_text())
    for layer in range(21):
        with safe_open(root / "kv_cache" / f"layer_{layer}.safetensors", framework="pt") as f:
            for kind in ("window_kv", "compress_kv", "index_k"):
                key = f"{kind}_cache_layer_{layer}"
                if key not in f.keys() or (layer == 20 and kind == "window_kv"):
                    continue
                n = 128 if kind == "window_kv" else 2560 if layer < 20 else 5120
                target = f.get_slice(key)[:n].float()
                end = 56320 if kind == "window_kv" else n
                if kind == "index_k":
                    scale = target.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448
                    fp8 = (target / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
                    raw = torch.zeros(n, 192, dtype=torch.uint8)
                    raw[:, :128] = fp8.view(torch.uint8)
                    raw[:, 128:132] = scale.view(torch.uint8)
                else:
                    raw = target.bfloat16().view(torch.uint8)
                got = decode_record(raw.numpy().tobytes(), kind == "index_k")
                assert not list(comparison_errors(root, drift, layer, kind, got, 0, end))
                assert len(list(comparison_errors(root, drift, layer, kind, -got, 0, end))) == 2
                scaled = list(comparison_errors(root, drift, layer, kind, 2 * got, 0, end))
                assert len(scaled) == 2 and all("NRMSE" in error for error in scaled)
                if kind == "compress_kv" and layer == 2:
                    # One doubled row still passes group PCC and NRMSE in both channel ranges.
                    damaged = got.clone()
                    damaged[64] *= 2
                    errors = list(comparison_errors(root, drift, layer, kind, damaged, 0, end))
                    assert len(errors) == 2 and all("row 64 NRMSE" in error for error in errors)
                if kind == "compress_kv" and layer == 20:
                    damaged = got.clone()
                    damaged[64].zero_()
                    errors = list(comparison_errors(root, drift, layer, kind, damaged, 0, end))
                    assert len(errors) == 2 and all("zeroed row 64" in error for error in errors)
                # Corrupt only the last row in each physical output format.
                if kind == "index_k":
                    raw[-1, 0] = 0x7F  # E4M3 NaN
                else:
                    raw.view(torch.bfloat16)[-1, -1] = torch.nan
                with expect_error(AssertionError, "Nonfinite final output"):
                    final_digest(raw.numpy().tobytes(), kind == "index_k", key)


def test_expert_cache_rejects_substitution(tmp_path, monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import expert_cache as experts

    def build(weights, local, mesh, dtype, cache, prefix):
        for i in range(local):
            for proj in ("gate", "up", "down"):
                (cache / f"{prefix}.local_{i}_{proj}_dtype_BFLOAT4_B_layout_TILE.tensorbin").write_bytes(b"data")

        last = cache / f"{prefix}.local_{local - 1}_down_dtype_BFLOAT4_B_layout_TILE.tensorbin"
        if missing == "partial":
            last.unlink()
        elif missing == "empty":
            last.write_bytes(b"")
        elif missing:
            last.rename(cache / f"{prefix}.local_{local - 1}_down_dtype_{missing}.tensorbin")

    monkeypatch.setattr(experts.TtRoutedExpert, "build_ttnn_cache", build)
    a, b = (SimpleNamespace(identity={"revision": r}) for r in ("a", "b"))
    mesh = SimpleNamespace(shape=(8, 4))
    for missing in ("partial", "empty", "BFLOAT8_B_layout_TILE", "BFLOAT4_B_layout_ROW_MAJOR"):
        with expect_error(ValueError, "Missing or empty routed expert file"):
            experts.pack_experts(a, tmp_path, 0, mesh)
        assert not list(tmp_path.iterdir())

    missing = None
    root = experts.pack_experts(a, tmp_path, 0, mesh)
    assert experts.expert_cache(a, tmp_path, 0) == root
    with expect_error(ValueError, "incompatible Flash"):
        experts.pack_experts(b, tmp_path, 0, mesh)
    target = next(root.glob("*.tensorbin"))
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"bad!")
    replacement.replace(target)
    with expect_error(ValueError, "incompatible Flash"):
        experts.expert_cache(a, tmp_path, 0)


@pytest.fixture
def engram_checkpoint(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    name = "layers.1.engram.embed"
    source = {
        name + ".weight": torch.ones(64, 256, dtype=torch.uint8),
        name + ".scale": torch.ones(64, 8, dtype=torch.uint8),
    }
    save_file(source, tmp_path / "table")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(source, "table")}))
    ck = SimpleNamespace(
        root=tmp_path, identity={"revision": "a"}, text={"engram_num_embeddings": [64], "engram_layer_ids": [1]}
    )
    monkeypatch.setattr(tables, "BLOCK_ROWS", 32)
    return ck


def test_engram_cache_resume(tmp_path, monkeypatch, engram_checkpoint, expect_error):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    ck = engram_checkpoint

    def interrupt(w, s, out, threads):
        if partial.exists() and partial.stat().st_size:
            raise RuntimeError("interrupted")
        out.fill(1)

    partial = tables.engram_artifact(ck, tmp_path, 1).path.with_suffix(".partial")
    monkeypatch.setattr(tables, "pack_into", interrupt)
    with expect_error(RuntimeError, "interrupted"):
        tables.prepare(ck, tmp_path, 1)
    ck.identity = {"revision": "b"}
    with expect_error(ValueError, "incompatible Flash"):
        tables.prepare(ck, tmp_path, 1)
    ck.identity = {"revision": "a"}
    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(2))
    path = tables.prepare(ck, tmp_path, 1)
    assert path.read_bytes() == bytes([1]) * (32 * 272) + bytes([2]) * (32 * 272)
    manifest = path.with_name(path.name + ".json")
    record = json.loads(manifest.read_text())
    for change in ({"layer": 14}, {"format": "old"}, {"shape": [32, 544]}):
        manifest.write_text(json.dumps(record | change))
        with expect_error(ValueError, "incompatible Flash"):
            tables.prepare(ck, tmp_path, 1)


def test_engram_retry_before_first_block(tmp_path, monkeypatch, engram_checkpoint, expect_error):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    def fail(*args):
        raise RuntimeError("before first block")

    ck = engram_checkpoint
    monkeypatch.setattr(tables, "pack_into", fail)
    with expect_error(RuntimeError, "before first block"):
        tables.prepare(ck, tmp_path, 1)
    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(3))
    path = tables.prepare(ck, tmp_path, 1)
    assert path.read_bytes() == bytes([3]) * (64 * 272)
    assert tables.engram_artifact(ck, tmp_path, 1).verify() == path


@pytest.mark.parametrize("block,short", [(1, False), (2, False), (1, True), (2, True)])
def test_engram_retry_unpublished_append(tmp_path, engram_checkpoint, monkeypatch, expect_error, block, short):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    ck = engram_checkpoint
    target = tables.engram_artifact(ck, tmp_path, 1).path
    partial = target.with_suffix(".partial")
    publish = tables.PackedArtifact.publish

    def interrupt(self):
        if self.path == partial and self.shape[0] == block * 32:
            if short:
                # Leave part of the last row in the newly appended block.
                with partial.open("r+b") as out:
                    out.truncate(block * 32 * 272 - 19)
            raise RuntimeError("lost progress")
        publish(self)

    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(7))
    with monkeypatch.context() as patch:
        patch.setattr(tables.PackedArtifact, "publish", interrupt)
        with expect_error(RuntimeError, "lost progress"):
            tables.prepare(ck, tmp_path, 1)
    assert not target.exists()
    assert partial.stat().st_size == block * 32 * 272 - (19 if short else 0)
    ck.identity = {"revision": "other"}
    with expect_error(ValueError, "incompatible Flash"):
        tables.prepare(ck, tmp_path, 1)
    ck.identity = {"revision": "a"}
    assert tables.prepare(ck, tmp_path, 1) == target
    assert target.read_bytes() == bytes([7]) * (64 * 272)
    assert tables.engram_artifact(ck, tmp_path, 1).verify() == target


@pytest.mark.parametrize("damage", ["replace", "overwrite"])
def test_engram_rejects_substituted_append(tmp_path, engram_checkpoint, monkeypatch, expect_error, damage):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    ck = engram_checkpoint
    target = tables.engram_artifact(ck, tmp_path, 1).path
    partial = target.with_suffix(".partial")

    def fail(w, s, out, threads):
        if partial.stat().st_size:
            raise RuntimeError("lost progress")
        out.fill(7)

    monkeypatch.setattr(tables, "pack_into", fail)
    with expect_error(RuntimeError, "lost progress"):
        tables.prepare(ck, tmp_path, 1)
    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(7))
    # A valid-looking partial second block must not hide a changed prefix.
    with partial.open("ab") as out:
        out.write(bytes([7]) * 100)
    if damage == "replace":
        other = tmp_path / "other"
        other.write_bytes(partial.read_bytes())
        other.replace(partial)
    else:
        with partial.open("r+b") as out:
            out.write(b"x")
    before = partial.read_bytes()
    with expect_error(ValueError, "incompatible Flash"):
        tables.prepare(ck, tmp_path, 1)
    assert partial.read_bytes() == before and not target.exists()


def test_engram_rejects_shared_partial(tmp_path, engram_checkpoint, expect_error):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    target = tables.engram_artifact(engram_checkpoint, tmp_path, 1).path
    partial = target.with_suffix(".partial")
    unrelated = tmp_path / "unrelated"
    unrelated.touch()
    partial.hardlink_to(unrelated)
    with expect_error(ValueError, "Invalid incomplete table"):
        tables.prepare(engram_checkpoint, tmp_path, 1)
    assert unrelated.read_bytes() == b""
    assert partial.samefile(unrelated) and not target.exists()


@pytest.mark.parametrize("damage", [None, "replace", "overwrite"])
def test_engram_retry_publication(tmp_path, monkeypatch, engram_checkpoint, expect_error, damage):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    ck = engram_checkpoint
    artifact = tables.engram_artifact(ck, tmp_path, 1)
    path = artifact.path
    publish = tables.PackedArtifact.publish

    def interrupt(self):
        if self.path == path:
            raise RuntimeError("before final manifest")
        publish(self)

    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(4))
    with monkeypatch.context() as patch:
        patch.setattr(tables.PackedArtifact, "publish", interrupt)
        with expect_error(RuntimeError, "before final manifest"):
            tables.prepare(ck, tmp_path, 1)
    assert path.is_file() and not artifact.manifest.exists()
    ck.identity = {"revision": "other"}
    with expect_error(ValueError, "incompatible Flash"):
        tables.prepare(ck, tmp_path, 1)
    ck.identity = artifact.source
    if damage == "replace":
        other = tmp_path / "replacement"
        other.write_bytes(path.read_bytes())
        other.replace(path)
    elif damage == "overwrite":
        path.write_bytes(bytes([6]) * (64 * 272))

    if damage:
        before = path.read_bytes()
        with expect_error(ValueError, "incompatible Flash"):
            tables.prepare(ck, tmp_path, 1)
        assert path.read_bytes() == before and not artifact.manifest.exists()
    else:
        assert tables.prepare(ck, tmp_path, 1) == artifact.verify()
        assert path.read_bytes() == bytes([4]) * (64 * 272)
        # A subsequent substitution must fail closed, even with the same size.
        path.write_bytes(bytes([5]) * (64 * 272))
        with expect_error(ValueError, "incompatible Flash"):
            tables.prepare(ck, tmp_path, 1)
        assert path.read_bytes() == bytes([5]) * (64 * 272)


@pytest.mark.parametrize("partial_slot,start,end", [(0, 1792, 1905), (1, 1280, 1801)])
@pytest.mark.parametrize("empty_tail", [False, True])
def test_poison_packed_padding(empty_tail, partial_slot, start, end):
    with flash_runner(2) as (_, producer):
        full_slot = 1 - partial_slot
        pushes = [producer.ChunkPush(partial_slot, 0, start, end, end)]
        if not empty_tail:
            # Submit the partial run first as in packed forward five.
            pushes.append(producer.ChunkPush(full_slot, 0, 544, 5664, 5664))
        pools = [list(range(6000)), list(range(6000, 12000))]
        rows, _, metadata = producer._forward_payload(pushes, pools.__getitem__)
        (result, _, wire), calls = forward_payload(producer, pushes, pools, poison=True)
        assert wire == metadata
        partial = pools[partial_slot][start:end] + [120000 + int(not empty_tail)] * (5120 - (end - start))
        if empty_tail:
            assert calls == [(partial_slot, start, end)]
            expected = producer._h2d_forward_rows([partial, [120001] * 5120], [start, 0])
        else:
            assert calls == [(full_slot, 544, 5664), (partial_slot, start, end)]
            expected = producer._h2d_forward_rows([pools[full_slot][544:5664], partial], [544, start])
        assert (result != rows).any()
        assert (result == expected).all()


@pytest.mark.parametrize("factor", [None, 16, 3], ids=["sliding", "compressed", "division-order"])
def test_flash_rotary_table(monkeypatch, factor):
    """Compare the pre-upload FP32 table to Flash's original angle-first pairing."""
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import rope

    theta = 10000 if factor is None else 160000
    capacity = 65537
    freq = 1.0 / (theta ** (torch.arange(32, dtype=torch.float32) / 32))
    scaling = None
    if factor is not None:
        scaling = dict(
            rope_type="yarn", beta_fast=32, beta_slow=1, original_max_position_embeddings=65536, factor=factor
        )
        # The correction range for this theta and beta pair rounds out to [15, 25].
        smooth = 1 - ((torch.arange(32, dtype=torch.float32) - 15) / 10).clamp(0, 1)
        freq = freq / factor * (1 - smooth) + freq * smooth

    monkeypatch.setattr(rope.ttnn, "from_torch", lambda tensor, **kwargs: tensor)
    actual = rope.FlashAngles(None, capacity, theta=theta, scaling=scaling).table
    angles = torch.outer(torch.arange(capacity, dtype=torch.float32), freq).repeat_interleave(2, dim=-1)
    expected = torch.cat((angles.cos(), angles.sin()), dim=-1)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_private_slot_storage(monkeypatch, expect_error):
    from unittest.mock import Mock

    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.attention import Window
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.history import History, HistoryScratch
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.input import FlashInput

    allocations = []

    def allocate(shape, *args, **kwargs):
        tensor = Mock(shape=shape)
        allocations.append(tensor)
        return tensor

    for op in ("allocate_tensor_on_device", "from_torch", "zeros"):
        monkeypatch.setattr(R.ttnn, op, allocate)
    mesh = SimpleNamespace(shape=(8, 4))
    cache = S.ServedCache(mesh, 2, 10240)
    exports = list(cache.buffers)
    storage = cache.bind(mesh)
    front = FlashInput(storage)
    windows = [Window(storage, layer) for layer in range(20)]
    workspace = HistoryScratch(storage)
    histories = {layer: History(storage, layer, workspace) for layer in (2, 8, 14)}
    with expect_error(ValueError, "pair history owner"):
        storage.history(20)
    with expect_error(RuntimeError, "already bound"):
        cache.bind(mesh)

    assert cache.storage is storage
    assert front.history is storage.tokens and front.committed is storage.committed
    private = {front.history, front.committed}
    scratch = {front.tokens, front.positions, front.preceding, front.compute_record, front.expert_span}
    for layer, window in enumerate(windows):
        assert window.cache is storage.ring(layer)
        private.add(window.cache)
        if layer < 2:
            scratch.add(window.indices)
        else:
            assert window.indices is None
    for layer, history in histories.items():
        assert (history.kv, history.keys) == storage.history(layer)
        assert history.capacity == 5120
        private.update((history.kv, history.keys))
        assert history.scratch is workspace
        assert history.kv.shape == (2, 1, 160, 512)
        assert history.keys.shape == (2, 1, 160, 128)
    scratch.update((workspace.kv_shard, workspace.key_shard, workspace.prefix, workspace.rank_length))
    scratch.add(workspace.kv_gather)
    for shard in [
        workspace.kv_shard,
        workspace.key_shard,
        *(h.kv for h in histories.values()),
        *(h.keys for h in histories.values()),
    ]:
        topology = shard.update_tensor_topology.call_args.args[0]
        assert tuple(topology.distribution_shape()) == mesh.shape
        assert [p.dim for p in topology.placements()] == [2, 2]
        assert [tuple(c) for c in topology.mesh_coords()] == [(r, c) for r in range(8) for c in range(4)]
    assert cache.buffers == exports and len(exports) == 5
    assert len(private) == 28 and len(scratch) == 12
    assert len(allocations) == len(set(exports) | private | scratch) == 45
    assert workspace.block_max is None
    large = SimpleNamespace(mesh=mesh, max_seq_len=1049600)
    assert HistoryScratch(large).block_max is None


@pytest.mark.parametrize("links", [1, 2])
def test_history_links_and_maxima(monkeypatch, links):
    from unittest.mock import Mock

    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import history as H
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import ring_score

    mesh = SimpleNamespace(shape=(8, 4))
    ccl = Mock()
    supported = Mock(return_value=True)
    gather, score = Mock(), Mock()
    for module in (H, ring_score):
        monkeypatch.setattr(module, "get_tt_ccl", lambda mesh: ccl)
    for op in ("zeros", "from_torch", "to_layout", "slice"):
        monkeypatch.setattr(R.ttnn, op, Mock())
    monkeypatch.setattr(R.ttnn, "allocate_tensor_on_device", lambda shape, *args: Mock(shape=shape))
    monkeypatch.setattr(R.ttnn.experimental, "is_sparse_kv_dispatch_supported", supported)
    monkeypatch.setattr(R.ttnn.experimental, "high_bw_all_gather", gather)
    monkeypatch.setattr(R.ttnn.experimental, "ring_indexer_score_dsa", score)
    scratch = H.HistoryScratch(SimpleNamespace(mesh=mesh, max_seq_len=1049600), dispatch_from=128000, num_links=links)
    supported.assert_called_once_with(mesh, 32, 16416 * 32, links)
    ccl.get_sparse_kv_dispatch_planner.assert_called_once_with(links)
    scratch.gather()
    assert gather.call_args.kwargs["num_links"] == links
    assert scratch.block_max is None
    scratch.dispatching = True
    assert tuple(scratch.block_max.shape) == (1, 1, 160, 16416)
    ring_score.RingScore(mesh, num_links=scratch.num_links)(
        None, scratch.key_shard, None, None, block_max=scratch.block_max
    )
    assert score.call_args.kwargs["num_links"] == links
    assert score.call_args.kwargs["block_max_output"] is scratch.dispatch_max
    scratch.dispatching = False
    assert scratch.block_max is None
    small = H.HistoryScratch(SimpleNamespace(mesh=mesh, max_seq_len=10240), dispatch_from=0, num_links=links)
    assert small.dispatching and small.block_max is None


@pytest.mark.parametrize("end", [32, 64])
def test_warmup_and_capture_require_fresh_cache(end, expect_error):
    from models.demos.common.prefill.prefill_chunk import PrefillChunk

    cache = SimpleNamespace(state=SlotState(2, 10240))
    cache.state.commit(PrefillChunk(1, 0, end))
    runtime = R.FlashRuntime(None, None, SimpleNamespace(use_trace=True))
    with expect_error(RuntimeError, "fresh Flash cache"):
        runtime.compile(cache)
    assert runtime.stage is None
    runtime.stage = SimpleNamespace(served=cache)
    with expect_error(RuntimeError, "fresh trace-enabled stage"):
        runtime.capture_trace(cache)
    assert cache.state.retained == [0, end]
    assert cache.state.ends == [0, end // 64 * 64]


@pytest.mark.parametrize("low_memory", [False, True])
def test_packed_capture_rollback(monkeypatch, expect_error, low_memory):
    cache = SimpleNamespace(state=SlotState(2, 10240))
    runtime = R.FlashRuntime(None, None, SimpleNamespace(use_trace=True, forward_chunks=2))
    runtime.stage = SimpleNamespace(served=cache)
    events = []
    region = SimpleNamespace(total_bytes_allocated_per_bank=0, largest_contiguous_bytes_free_per_bank=1, num_banks=8)
    handles = iter([11, 22])

    def begin(mesh, cq_id):
        handle = next(handles)
        events.append(("begin", handle))
        return handle

    def run(count, *, service):
        if events and events[-1] == ("begin", 22):
            assert count == 2
            raise KeyboardInterrupt("interrupted second capture")

    def memory(*args):
        if low_memory and events and events[-1] == ("end", 11):
            return SimpleNamespace(
                total_bytes_allocated_per_bank=1, largest_contiguous_bytes_free_per_bank=1, num_banks=8
            )
        return region

    monkeypatch.setattr(runtime, "_run", run)
    monkeypatch.setattr(R.ttnn, "get_memory_view", memory)
    monkeypatch.setattr(R.ttnn, "begin_trace_capture", begin)
    monkeypatch.setattr(R.ttnn, "end_trace_capture", lambda mesh, trace, cq_id: events.append(("end", trace)))
    monkeypatch.setattr(R.ttnn, "synchronize_device", lambda mesh: events.append("sync"))
    monkeypatch.setattr(R.ttnn, "release_trace", lambda mesh, trace: events.append(("release", trace)))
    error = (
        (RuntimeError, "Increase PREFILL_TRACE_REGION_SIZE") if low_memory else (KeyboardInterrupt, "second capture")
    )
    with expect_error(*error):
        runtime.capture_trace(cache)
    assert not runtime.traces
    runtime.release_trace()
    second = [] if low_memory else [("begin", 22), ("end", 22), ("release", 22)]
    assert events == ["sync", ("begin", 11), ("end", 11), *second, "sync", ("release", 11)]


@pytest.mark.parametrize(
    "cutoff,capacity,supported,override,modes,overlap",
    [
        (128000, 133120, True, None, (False, True), "auto"),
        (128000, 128000, True, None, (False,), "auto"),
        (128000, 1049600, False, "off", (False,), None),
        (128000, 1049600, True, "0", (False, True), None),
        (None, 1049600, True, "galaxy_rows1", (False,), "galaxy_rows1"),
        (0, 1049600, True, None, (True,), None),
    ],
)
def test_delivery_policy(monkeypatch, cutoff, capacity, supported, override, modes, overlap):
    from unittest.mock import Mock

    monkeypatch.delenv("TT_SPARSE_MLA_OVERLAP_PROFILE", raising=False)
    if override is not None:
        monkeypatch.setenv("TT_SPARSE_MLA_OVERLAP_PROFILE", override)
    config = SimpleNamespace(weight_cache_path=".", num_links=2, forward_chunks=2)
    cache = SimpleNamespace(state=SlotState(2, capacity), max_seq_len=capacity)
    runtime = R.FlashRuntime(None, None, config, dispatch_from=cutoff)
    maxima = object()
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.history import HistoryScratch

    scratch = HistoryScratch.__new__(HistoryScratch)
    scratch.dispatching = False
    scratch.enable_overlap = Mock()

    def stage(*args, dispatch_from, num_links):
        assert dispatch_from == (cutoff if True in modes else None)
        assert num_links == config.num_links
        scratch.dispatch_max = maxima if dispatch_from is not None else None
        return SimpleNamespace(scratch=scratch)

    monkeypatch.setattr(R.ttnn.experimental, "is_sparse_kv_dispatch_supported", lambda *args: supported)
    monkeypatch.setattr(R, "FlashStage", stage)
    monkeypatch.setattr(R, "_upload_ids", Mock())
    monkeypatch.setattr(R, "device_record", Mock())
    monkeypatch.setattr(R.ttnn, "synchronize_device", Mock())
    seen = []
    monkeypatch.setattr(runtime, "_run", lambda count: seen.append((scratch.dispatching, scratch.block_max)))
    runtime.compile(cache)
    assert seen == [(mode, maxima if mode else None) for mode in modes for _ in range(2)]
    if overlap:
        scratch.enable_overlap.assert_called_once_with(overlap)
    else:
        scratch.enable_overlap.assert_not_called()
    for starts in ([122880], [127968], [128000], [133120], [128000, 0], [0, 128000], [0]):
        dispatch = True in modes and max(starts) >= cutoff
        assert runtime._use_dispatch(starts) == dispatch
        runtime._set_delivery(dispatch)
        assert scratch.block_max is (maxima if dispatch else None)


@pytest.mark.parametrize("interrupted", [False, True])
def test_overlap_packed_capture(monkeypatch, expect_error, interrupted):
    """Every split is replayed and released under its owning manager, even on failed capture."""
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import history as H

    cache = SimpleNamespace(state=SlotState(2, 10240))
    active = []
    owners = {}
    released, replayed, cleanup = [], [], []
    mesh = SimpleNamespace(load_sub_device_manager=active.append, clear_loaded_sub_device_manager=active.pop)
    runtime = R.FlashRuntime(mesh, None, SimpleNamespace(use_trace=True, forward_chunks=2), dispatch_from=5120)
    scratch = runtime.overlap = H.HistoryScratch.__new__(H.HistoryScratch)
    runtime.stage = SimpleNamespace(served=cache, scratch=scratch)
    scratch.mesh = mesh
    scratch.rank_length = "rank length"
    scratch.num_links = 1
    scratch.prefix, scratch.kv_shard, scratch.kv_gather = "prefix", "shard", "gather"
    resources = SimpleNamespace(
        manager_id=41,
        topk_subdevice_id=0,
        gather_subdevice_id=1,
        topk_core_grid="bottom",
        gather_core_grid="top",
        ready_semaphore="ready",
        data_valid_semaphore="valid",
    )
    ccl = SimpleNamespace(
        get_sparse_mla_overlap_resources=lambda profile: resources,
        reset_sparse_mla_overlap_semaphores=lambda: cleanup.append(("reset", list(active))),
        release_sparse_mla_overlap_manager=lambda: cleanup.append(("remove", list(active))),
    )
    monkeypatch.setattr(H, "get_tt_ccl", lambda _: ccl)
    scratch.enable_overlap("auto")

    def rank(scores, rank_length, **options):
        assert rank_length == "rank length"
        assert active == [41]
        assert options == dict(subdevice_id=0, sub_core_grids="bottom", dram_read_noc=R.ttnn.NOC.NOC_0)
        return "ranked"

    def gather(shard, **options):
        assert active == [41] and shard == "shard"
        assert options["subdevice_id"] == 1 and options["sub_core_grids"] == "top"
        assert options["ready_semaphore"] == "ready" and options["data_valid_semaphore"] == "valid"
        assert options["output_tensor"] == "gather" and options["gathered_prefix_tensor"] == "prefix"
        assert options["gathered_slab_global"] == 1024
        assert options["num_links"] == 1
        if interrupted and len(owners) == 15:
            raise KeyboardInterrupt("second packed chunk")

    def run(count, *, service):
        if scratch.dispatching:
            assert not active
            return
        for _ in range(count * 3):
            assert scratch.rank_and_gather(None) == "ranked"
            assert not active

    def begin(mesh, cq_id):
        handle = len(owners)
        owners[handle] = list(active)
        return handle

    def check(handle, dst):
        assert owners[handle] == active
        dst.append(handle)

    region = SimpleNamespace(total_bytes_allocated_per_bank=0, largest_contiguous_bytes_free_per_bank=100, num_banks=8)
    monkeypatch.setattr(runtime, "_run", run)
    monkeypatch.setattr(H, "rank_pairs", rank)
    monkeypatch.setattr(R.ttnn.experimental, "high_bw_all_gather", gather)
    monkeypatch.setattr(R.ttnn, "get_memory_view", lambda *args: region)
    monkeypatch.setattr(R.ttnn, "begin_trace_capture", begin)
    monkeypatch.setattr(R.ttnn, "end_trace_capture", lambda *args, **kwargs: None)
    monkeypatch.setattr(R.ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(R.ttnn, "release_trace", lambda mesh, tid: check(tid, released))
    monkeypatch.setattr(R.ttnn, "execute_trace", lambda mesh, tid, **kwargs: check(tid, replayed))
    if interrupted:
        with expect_error(KeyboardInterrupt, "second packed chunk"):
            runtime.capture_trace(cache)
        assert cleanup == [("reset", []), ("remove", [])]
    else:
        runtime.capture_trace(cache)
        assert [program.num_segments for program in runtime.traces.values()] == [7, 13, 1, 1]
        for program in runtime.traces.values():
            program.replay(sync=False)
        assert replayed == list(owners)
        runtime.release_trace()
        assert cleanup == [("remove", [])]
    assert not active and not runtime.traces
    assert released == list(owners)


def test_dispatch_warmup_acks(monkeypatch):
    """Only one warmup sends ACKs. Both captured routes must still include them."""
    cache = SimpleNamespace(state=SlotState(2, 10240))
    runtime = R.FlashRuntime(None, None, SimpleNamespace(use_trace=True, forward_chunks=1), dispatch_from=5120)
    runtime.stage = SimpleNamespace(served=cache, scratch=SimpleNamespace())
    service = object()
    runtime.set_d2h_ack_service(service)
    calls = []
    region = SimpleNamespace(total_bytes_allocated_per_bank=0, largest_contiguous_bytes_free_per_bank=1, num_banks=8)
    monkeypatch.setattr(
        runtime, "_run", lambda count, service: calls.append((runtime.stage.scratch.dispatching, service))
    )
    monkeypatch.setattr(R.ttnn, "get_memory_view", lambda *args: region)
    monkeypatch.setattr(R.ttnn, "begin_trace_capture", lambda mesh, cq_id: len(calls))
    monkeypatch.setattr(R.ttnn, "end_trace_capture", lambda *args, **kwargs: None)
    monkeypatch.setattr(R.ttnn, "synchronize_device", lambda mesh: calls.append("sync"))
    monkeypatch.setattr(R.ttnn, "release_trace", lambda *args: None)
    runtime.capture_trace(cache)
    assert runtime.warmup_ack_count() == 40
    assert calls == [(False, service), (True, None), "sync", (False, service), (True, service)]
    runtime.release_trace()
