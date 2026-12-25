# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Single-request GLM-5.4 release prefill. The CPU products are generated before taking the mesh."""

import gc
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.common.prefill.runners.runner_utils import MTP_L1_SMALL_EXTRA_BYTES, MTP_PAD_TOKEN_ID, num_mtp_tokens
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import loop_schedule
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import Bar, check
from models.demos.deepseek_v3_d_p.tests.glm54.sliding_window_cache_test_utils import make_sliding_window_cache
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.golden import open_reference, products
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.score import MTP, TRUNK
from models.demos.deepseek_v3_d_p.tt.mla.indexer import rotate_index_keys
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_cache_host, rotated_chip_positions
from models.demos.deepseek_v3_d_p.tt.runners import output_check
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.runners.input_prep import prepare_prefill_input_tensor, prepare_prefill_mtp_tokens
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat
from models.demos.deepseek_v3_d_p.utils.test_utils import (
    packed_index_plane,
    preload_cache,
    tp_stripe_major_cache,
    write_scaled_fp8_cache_from_host,
)

CHUNK = 5120
MESH = (8, 4)
SLOTS = 5
MID15K = (2592, 1568, 5120, 800, 3360, 1920)

pytestmark = [
    pytest.mark.timeout(0),
    pytest.mark.parametrize(
        "mesh_device,device_params",
        [
            pytest.param(
                MESH,
                torus_xy_device_params(
                    fabric_payload_size=model_fabric_payload("glm_5_4"),
                    l1_small_size=GLM54Adapter.l1_small_size + MTP_L1_SMALL_EXTRA_BYTES,
                    trace_region_size=256 * 1024 * 1024,
                ),
                marks=pytest.mark.requires_mesh_topology(mesh_shape=MESH, topology="mesh-8x4"),
                id="torus-xy-8x4",
            )
        ],
        indirect=True,
    ),
]


def _prompt(n: int, *, held_out: bool) -> torch.Tensor:
    trace = Path(
        os.environ.get(
            "PREFILL_TRACE_DIR",
            "/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/glm53-1020k-last5120",
        )
    )
    ids = load_file(trace / "input/prompt_token_ids.safetensors")["prompt_token_ids"].flatten().long()
    ids = ids[-n:] if held_out else ids[:n]
    assert ids.numel() == n
    return ids


def _planes(config):
    for i in range(config.num_hidden_layers):
        yield f"L{i}", config.indexer_types[i] == "full"
    yield "mtp", True


def _seed(ref, config, mesh, caches, window_cache, prefix: int) -> None:
    """Seed slot 0, including the last W-1 pass-2 rows that each loop layer restores before the new chunk."""
    assert ref.identity["retain_prefix"]
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH, dims=(2, 1))
    for kind, storage, width in (
        ("kv", caches.kvpe.storage, config.kv_lora_rank + config.qk_rope_head_dim),
        ("index", caches.index, config.index_head_dim),
    ):
        seq = storage.shape[2] * 32
        labels = [label for label, indexer in _planes(config) if indexer or kind == "kv"]
        assert storage.shape[0] == SLOTS * len(labels)
        host = torch.zeros(storage.shape[0], 4, seq // 4, width, dtype=torch.bfloat16)
        for plane, label in enumerate(labels):
            data = ref.field(f"{label}.{kind}", 0, prefix)
            natural = torch.zeros((seq, width), dtype=torch.bfloat16)
            natural[:prefix] = rotate_index_keys(config, data.float()) if kind == "index" else data
            linear = blockcyclic_cache_host(natural, 32, CHUNK, seq, width)[0, 0]
            host[plane] = tp_stripe_major_cache(linear, 8, 4)
        if kind == "kv":
            write_scaled_fp8_cache_from_host(caches.kvpe, host, mesh, mapper)
        else:
            preload_cache(
                ttnn.from_torch(host, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper), storage
            )
        del host

    layout = window_cache.layout
    host = torch.zeros(32, layout.saved_rows, config.kv_lora_rank + config.qk_rope_head_dim, dtype=torch.bfloat16)
    start = prefix - config.loop_window_size + 1
    for layer in range(config.loop_first_layer, config.loop_last_layer + 1):
        owner, base = layout.entry(0, layer - config.loop_first_layer)
        carry = ref.field(f"L{layer}.window", start, prefix).bfloat16()
        host[owner, base + torch.arange(start, prefix) % layout.window] = carry
    saved = replace(caches.kvpe, storage=window_cache.saved_kv)
    write_scaled_fp8_cache_from_host(saved, tp_stripe_major_cache(host.flatten(0, 1), 8, 4)[None], mesh, mapper)


class _Completions:
    def __init__(self):
        self.events = []

    def layers_completed(self, start, end, slot, lo, hi):
        self.events.extend((i, slot, lo, hi) for i in range(start, end))


def _run_chunk(rt, mesh, caches, sink, ids, slot, start, end):
    k = rt.config.mtp_levels
    supplied = int(k > 0 and end < len(ids))
    stream = ids[start : end + supplied].tolist()
    stream += [MTP_PAD_TOKEN_ID] * (CHUNK + num_mtp_tokens(k) - len(stream))
    tokens = prepare_prefill_input_tensor(stream[:CHUNK], mesh, 8, False, MESH, 0, chunk_start=start)
    extra = (
        prepare_prefill_mtp_tokens(
            stream, mesh, 8, MESH, 0, num_mtp_tokens=num_mtp_tokens(k), num_levels=k, chunk_start=start, chunk_end=end
        )
        if k
        else None
    )
    msg = rt._meta_words_dev((slot, start, end)) if rt.config.use_trace else None
    sink.events.clear()
    rt.prefill_chunk(tokens, caches, slot, start, end, mtp_tokens=extra, provided_levels=supplied, metadata_msg=msg)
    ttnn.synchronize_device(mesh)
    for buf in (msg, tokens, extra):
        if buf is not None:
            ttnn.deallocate(buf)
    assert sink.events == [(i, slot, start, end) for i in range(106 + rt.config.mtp_ack_levels)]


def _snapshot(caches, mesh, slot):
    result = []
    for storage in (caches.kvpe.storage, caches.index):
        stride = storage.shape[0] // SLOTS
        for lo in (0, CHUNK):
            rows = output_check._striped_interval(storage, mesh, (slot + 1) * stride - 1, lo, lo + CHUNK, CHUNK, 0)
            result.append(rows.contiguous().view(torch.uint8).clone())
    return result


def _stored_history(caches, mesh, config):
    # Slot zero, one physical MTP plane after the trunk in each allocation.
    trunk = config.num_hidden_layers
    indexers = config.indexer_types[:trunk].count("full")
    assert caches.kvpe.storage.shape[0] == SLOTS * (trunk + 1)
    assert caches.index.shape[0] == SLOTS * (indexers + 1)
    kv = output_check._striped_interval(caches.kvpe.storage, mesh, trunk, 0, CHUNK, CHUNK, 0)
    return kv.contiguous().view(torch.uint8), packed_index_plane(caches.index, MESH, indexers)


def _single_decode_level(mesh, ids, params):
    """Capture the K=1, D=1 control on its own runtime and allocation before building D=4."""
    adapter = GLM54Adapter()
    config = adapter.config_builder(max_seq=params.max_seq_len)
    kwargs = dict(mesh_device=mesh, hf_config=config, params=replace(params, mtp_decode_levels=1))
    rt = adapter.build_runtime(**kwargs)
    caches = adapter.allocate_kv_cache(**kwargs)
    try:
        assert rt.config.mtp_ack_levels == 1
        rt.compile(caches)
        sink = _Completions()
        rt.set_layer_completion_sink(sink)
        rt.capture_trace(caches)
        _run_chunk(rt, mesh, caches, sink, ids, 0, 0, CHUNK)
        return _stored_history(caches, mesh, config)
    finally:
        rt.release_trace()
        rt.model.release_sub_device_managers()


def _replay(rt, mesh, caches, sink, ids):
    def run(slot, start, end, stream):
        _run_chunk(rt, mesh, caches, sink, stream, slot, start, end)
        return _snapshot(caches, mesh, slot)

    original = run(0, 0, CHUNK, ids)
    changed = ids.flip(0)
    poison = changed.repeat(2)
    run(1, 0, CHUNK, poison)
    other = run(1, CHUNK, 2 * CHUNK, poison)
    for i in (0, 2):
        assert not torch.equal(original[i], other[i])
    # Start and extent change. Rewind over data written by the other request.
    partial = run(1, 0, 3008, ids)
    split = run(1, 3008, CHUNK - 1, ids[: CHUNK - 1])
    assert all(torch.equal(a, b) for a, b in zip(original, _snapshot(caches, mesh, 0)))
    for i in (0, 2):
        assert torch.equal(split[i][:3008], partial[i][:3008])
        assert torch.equal(partial[i][3008:], other[i][3008:])
        assert torch.equal(split[i + 1], other[i + 1])
    for slot in (0, 1, 2):
        replay = run(slot, 0, CHUNK, ids)
        for i in (0, 2):
            assert torch.equal(replay[i], original[i])


def _compare_chunk(ref, config, mesh, caches, window_cache, start, end, mtp):
    failures = []
    for name, (_, width) in products(config, ref.rows).items():
        if not mtp and name.startswith("mtp."):
            continue
        lo = max(start, end - config.loop_window_size) if name.endswith("window") else start
        got = output_check.read_glm54_cache(
            caches,
            window_cache,
            mesh,
            config,
            slot=0,
            slots=SLOTS,
            chunk=CHUNK,
            sp_axis=0,
            name=name,
            start=lo,
            end=end,
            mtp_levels=int(mtp),
        )
        want = ref.field(name, lo, end)
        bar = MTP if name.startswith("mtp.") else TRUNK
        for cols in (
            (slice(None),)
            if width == config.index_head_dim
            else (slice(None, config.kv_lora_rank), slice(config.kv_lora_rank, None))
        ):
            metrics, errors = check(f"{name}[{lo}:{end}] {cols}", want[:, cols], got[:, cols], bar)
            print(name, lo, end, cols, metrics)
            failures.extend(errors)
    return failures


@pytest.mark.parametrize(
    "case,traced",
    [
        ("replay", True),
        ("sharing", True),
        ("trunk", False),
        ("heldout", True),
        ("mid15k", False),
        ("mid15k", True),
        ("warm", False),
        ("warm", True),
    ],
)
def test_glm54_mtp_chunks(mesh_device, device_params, case, traced, monkeypatch, tmp_path):
    assert os.environ.get("GLM54_HF_MODEL"), "release checkpoint required"
    mesh = mesh_device
    mesh.enable_program_cache()
    prefix = 51200 if case == "warm" else 0
    splits = MID15K if case == "mid15k" else (CHUNK,)
    n = prefix + sum(splits)
    ids = _prompt(n, held_out=case == "heldout")
    k = int(case != "trunk")
    adapter = GLM54Adapter()
    length = max(2 * CHUNK, n + CHUNK)
    config = adapter.config_builder(max_seq=length)
    cache_path = adapter.weight_cache_path(MESH)
    if case != "replay":
        golden_id = os.environ["PREFILL_GLM54_HELDOUT_ID" if case == "heldout" else f"PREFILL_GLM54_GOLDEN_{n}"]
        source = json.loads((cache_path / "source.json").read_text())
        ref = open_reference(golden_id, config, source, ids)
        if case in ("mid15k", "warm"):
            assert ref.identity.get("hidden_rows") == n - prefix and ref.identity["retain_prefix"]
    params = PrefillRunParams(
        mesh_shape=MESH,
        num_layers=78,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=length,
        chunk_size=CHUNK,
        num_users=SLOTS,
        capacity_factor=8,
        num_links=2,
        gate_mode_name="DEVICE_FP32",
        kv_only_last_layer=not k,
        weight_cache_path=cache_path,
        tp_shard_kv=True,
        sparse_kv_cache_format=MlaKvCacheFormat.SCALED_FP8,
        use_trace=traced,
        mtp_levels=k,
        mtp_decode_levels=4 * k,
        loop_passes=(1, 2),
    )
    if case == "sharing":
        single_kv, single_index = _single_decode_level(mesh, ids, params)
        gc.collect()
    kwargs = dict(mesh_device=mesh, hf_config=config, params=params)
    rt = adapter.build_runtime(**kwargs)
    caches = adapter.allocate_kv_cache(**kwargs)
    try:
        if k:
            output_check.observe_glm54_token(rt.model)
        rt.compile(caches)
        sink = _Completions()
        rt.set_layer_completion_sink(sink)
        if traced:
            rt.capture_trace(caches)
        if case == "replay":
            _replay(rt, mesh, caches, sink, ids)
            return
        if prefix:
            _seed(ref, config, mesh, caches, rt.model.sliding_window_cache, prefix)
        steps = [
            s
            for s in loop_schedule(
                config.num_hidden_layers, config.loop_first_layer, config.loop_last_layer, config.loop_count
            )
            if s.kind == "layer"
        ]
        # Finish the request and persist the rank verdict even if an intermediate comparison misses.
        failures = []
        start = prefix
        for count in splits:
            end = start + count
            seen = []
            if not traced and k:
                order = torch.tensor(rotated_chip_positions(start, 8, CHUNK // 8)).flatten().argsort()[:count]

                def tap(i, x):
                    step = steps[len(seen)]
                    assert step.layer == i
                    name = f"H{i}.pass{step.loop_pass}"
                    expected = ref.field(name, start, end)
                    host = ttnn.to_torch(
                        x, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, dims=(-2, -1), mesh_shape=MESH)
                    )
                    got = host.reshape(CHUNK, config.hidden_size)[order]
                    metrics, errors = check(name, expected, got, TRUNK)
                    print(name, start, end, metrics)
                    failures.extend(errors)
                    seen.append(name)

                rt._on_layer_hidden = tap
            _run_chunk(rt, mesh, caches, sink, ids, 0, start, end)
            if not traced and k:
                assert len(seen) == 106
            if case != "heldout":
                failures.extend(_compare_chunk(ref, config, mesh, caches, rt.model.sliding_window_cache, start, end, k))
            start = end
        if failures:
            print(f"{len(failures)} intermediate checks failed", failures[:10])
        if case == "sharing":
            assert rt.config.mtp_ack_levels == 4
            shared_kv, shared_index = _stored_history(caches, mesh, config)
            assert torch.equal(single_kv, shared_kv)
            assert torch.equal(single_index, shared_index)
        if k:
            monkeypatch.setenv("PREFILL_GLM54_GOLDEN_ID", golden_id)
            monkeypatch.setenv("PREFILL_GLM54_REPORT_DIR", str(tmp_path))
            output_check.check_glm54(0, rt, caches, mesh, config, {0: n}, 0)
        assert not failures, failures[:10]
    finally:
        rt.release_trace()
        rt.model.release_sub_device_managers()


def test_glm54_mtp_readback(mesh_device, device_params):
    """A production-stride slab larger than L1. Write recognizable rows into a nonzero slot."""
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache, init_mla_kv_cache

    mesh = mesh_device
    common = dict(
        mesh_device=mesh,
        seq_len=6 * CHUNK,
        mesh_shape=list(MESH),
        sp_axis=0,
        tp_axis=1,
        num_users=SLOTS,
        bank_aligned=False,
    )
    kv = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.SCALED_FP8,
        hf_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
        num_kvpe_cache_layers=79,
        **common,
    )
    index = init_kvpe_cache(kvpe_cache_head_dim=128, num_kvpe_cache_layers=22, dtype=ttnn.bfloat8_b, **common)
    slot = output_check._scalar(mesh, 2)
    start = output_check._scalar(mesh, CHUNK)
    mapper = ttnn.create_mesh_mapper(
        mesh, ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(2), ttnn.PlacementReplicate()])
    )
    for storage, stride in ((kv.storage, 79), (index, 22)):
        width = storage.shape[-1]
        data = (
            (torch.arange(CHUNK).reshape(1, 1, CHUNK, 1) % 13 + 1)
            .expand(1, 1, CHUNK, width)
            .to(torch.bfloat16)
            .contiguous()
        )
        rm = storage.layout == ttnn.ROW_MAJOR_LAYOUT
        source = ttnn.from_torch(
            data, device=mesh, layout=storage.layout, dtype=ttnn.bfloat16 if rm else storage.dtype, mesh_mapper=mapper
        )
        update = ttnn.typecast(source, storage.dtype) if rm else source
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            storage, update, slot, start, layer_idx=stride - 1, num_layers=stride, cluster_axis=0, tp_axis=1
        )
        rows = output_check._striped_interval(storage, mesh, 3 * stride - 1, CHUNK - 1, 2 * CHUNK - 1, CHUNK, 0)
        assert rows.shape == (CHUNK, width)
        assert torch.count_nonzero(rows[:1]) == 0
        got = rows[1:].view(torch.float8_e4m3fn) if rm else rows[1:]
        assert torch.equal(got.float(), data[0, 0, :-1].float())


def test_glm54_mtp_warm_seed(mesh_device, device_params):
    """Read the physical warm prefix independently of the following forward, including the window's wrap."""
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
        declared_seq_shard_factor,
        init_kvpe_cache,
        init_mla_kv_cache,
    )

    config = SimpleNamespace(
        num_hidden_layers=1,
        indexer_types=["full"],
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        loop_first_layer=0,
        loop_last_layer=0,
        loop_window_size=128,
    )
    prefix = 10 * CHUNK
    kwargs = dict(
        mesh_device=mesh_device,
        seq_len=prefix + 2 * CHUNK,
        mesh_shape=list(MESH),
        sp_axis=0,
        tp_axis=1,
        num_users=SLOTS,
        bank_aligned=False,
        num_kvpe_cache_layers=2,
    )
    caches = SimpleNamespace(
        kvpe=init_mla_kv_cache(cache_format=MlaKvCacheFormat.SCALED_FP8, hf_config=config, **kwargs),
        index=init_kvpe_cache(kvpe_cache_head_dim=128, dtype=ttnn.bfloat8_b, **kwargs),
    )

    class Seed:
        identity = {"retain_prefix": True}
        labels = ["L0.kv", "L0.index", "L0.window", "mtp.kv", "mtp.index"]
        manifest = {"products": labels}

        def field(self, label, start, end):
            width = 128 if label.endswith("index") else 576
            row = torch.arange(start, end, dtype=torch.int32)[:, None]
            col = torch.arange(width, dtype=torch.int32)
            return (((row * 17 + col + self.labels.index(label) * 7) % 31) - 15).double()

    ref = Seed()
    window_cache = make_sliding_window_cache(mesh_device, SLOTS)
    _seed(ref, config, mesh_device, caches, window_cache, prefix)
    for storage in (caches.kvpe.storage, caches.index):
        assert declared_seq_shard_factor(storage) == MESH[0] * MESH[1]
    for name in ref.labels:
        start = prefix - (127 if name.endswith("window") else CHUNK + 1)
        actual = output_check.read_glm54_cache(
            caches,
            window_cache,
            mesh_device,
            config,
            slot=0,
            slots=SLOTS,
            chunk=CHUNK,
            sp_axis=0,
            name=name,
            start=start,
            end=prefix,
        )
        expected = ref.field(name, start, prefix)
        metrics, errors = check(name, expected, actual, Bar(pcc=0.999, nrmse=0.04, gain=0.02))
        print(name, metrics)
        assert not errors, errors
