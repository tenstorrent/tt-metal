# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Single-Galaxy TT-DGen handoff. Set KVM_ROOT and KVM_BIN to a matching real-device build.
Start pytest via scripts/run_safe_pytest.sh with TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0
so that the KV Manager can acquire the DRISC service channels."""

import os
import runpy
import socket
import subprocess
import time
from contextlib import contextmanager
from itertools import count
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.common.prefill.runners.migration import setup_kv_chunk_table
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_shared_window import _bytes, _rows
from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_stage_device import (
    CHUNK,
    FORMAT,
    SEQ,
    _AckSink,
    _raw,
    _record,
    _token_rows,
)
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter

pytestmark = pytest.mark.skipif(not os.getenv("KVM_ROOT"), reason="requires TT-DGen KV Manager")
LAYERS = 106


def _port() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


@contextmanager
def _manager(directory, device_map, table):
    """One local KVM leader, one command socket. Only discovery is local. DRAM I/O uses DRISC."""
    root = Path(os.environ["KVM_ROOT"])
    client = runpy.run_path(str(root / "kv_manager/tools/kvm_client.py"))
    endpoint = f"ipc:///tmp/glm54-kvm-{os.getpid()}.sock"
    env = dict(
        os.environ,
        KVM_ID="prefill-0",
        ROLE="leader",
        KV_MANAGER_TABLE_HOST=socket.gethostname(),
        KV_MANAGER_ADVERTISE_HOST="127.0.0.1",
        KV_MANAGER_DISCOVERY_BACKEND="mock",
        KV_MANAGER_DEVICE_IO="dmk",
        KV_MANAGER_DEVICE_IDS=",".join(map(str, range(32))),
        KV_MANAGER_TRANSPORT_KIND="zmq",
        KV_MANAGER_TRANSPORT_ENDPOINT=endpoint,
        KV_MANAGER_TRANSFER_ENGINE_PROTOCOL="tcp",
        KV_MANAGER_KV_CHUNK_TABLE_PATHS=str(table),
        KV_MANAGER_DEVICE_MAP_PATH=str(device_map),
        KV_MANAGER_ADVERTISE_PORT=_port(),
        KV_MANAGER_HTTP_PORT=_port(),
        KV_MANAGER_MIGRATION_SLAB_COUNT="16",
        KV_MANAGER_MIGRATION_SLAB_BYTES=str(4 << 20),
        KV_MANAGER_TABLE_LOAD_MAX_RETRIES="2",
    )
    log = directory / "kv-manager.log"
    print(f"KV Manager log {log}", flush=True)
    binary = os.environ.get("KVM_BIN", str(root / "build-kv-manager/kv_manager"))
    with log.open("w") as out, subprocess.Popen([binary], env=env, stdout=out, stderr=subprocess.STDOUT) as proc:
        try:
            with client["Client"](endpoint) as connection:
                deadline = time.monotonic() + 90
                ids = count(1)
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(log.read_text()[-3000:])
                    try:
                        reply = connection.request(client["readiness"](request_id=next(ids)), timeout_s=2)
                    except TimeoutError:
                        continue
                    if reply["ready"]:
                        break
                    time.sleep(0.2)
                else:
                    raise TimeoutError(log.read_text()[-3000:])

                def copy(src, dst, length, first=0, end=LAYERS):
                    cmd = next(ids)
                    start = time.perf_counter()
                    reply = connection.request(
                        client["slot_copy"](
                            command_session_id=os.getpid(),
                            command_id=cmd,
                            migration_id=cmd,
                            layer_begin=first,
                            layer_end=end,
                            src_slot=src,
                            dst_slot=dst,
                            src_position_begin=0,
                            src_position_end=length,
                            dst_position_begin=0,
                            dst_position_end=length,
                        ),
                        timeout_s=120,
                    )
                    print(
                        f"KVM {src}->{dst} layers=[{first},{end}) length={length} elapsed={time.perf_counter()-start:.4f}s {reply}",
                        flush=True,
                    )
                    assert reply["status"] == "SUCCESSFUL" and reply["settled"] and reply["migration_id"] == cmd, reply

                yield copy
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            Path(endpoint.removeprefix("ipc://")).unlink(missing_ok=True)


def _model(mesh, monkeypatch):
    monkeypatch.setenv("PREFILL_MAX_SEQ_LEN", str(SEQ))
    monkeypatch.setenv("TT_GLM54_EXPERIMENTAL_SHARED_WINDOW", "1")
    adapter = GLM54Adapter()
    config = adapter.load_hf_config()
    params = PrefillRunParams(
        mesh_shape=tuple(mesh.shape),
        num_layers=78,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=SEQ,
        chunk_size=CHUNK,
        num_users=2,
        capacity_factor=8,
        num_links=2,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=False,
        weight_cache_path=adapter.weight_cache_path(tuple(mesh.shape), sp_axis=0),
        tp_shard_kv=True,
        sparse_kv_cache_format=FORMAT,
        use_trace=True,
        loop_passes=(1, 2),
    )
    return adapter, config, params


def _export(mesh, runtime, caches, tmp_path, monkeypatch):
    table = tmp_path / "glm54.pb"
    device_map = tmp_path / "devices.txt"
    monkeypatch.setenv("PREFILL_MIGRATION_EXPORT_TO_FILE", "1")
    monkeypatch.setenv("PREFILL_MIGRATION_TABLE_PATH", str(table))
    monkeypatch.setenv("PREFILL_MIGRATION_DEVICE_MAP_PATH", str(device_map))
    start = time.perf_counter()
    setup_kv_chunk_table(
        runtime, caches, mesh, tuple(mesh.shape), rank=0, num_ranks=1, first_layer_idx=0, num_my_layers=LAYERS
    )
    print(f"table export {time.perf_counter()-start:.3f}s {table.stat().st_size} bytes", flush=True)
    disagg = ttnn.experimental.disaggregation
    loaded = disagg.import_from_protobuf_file(str(table))
    assert [loaded.config_name(i) for i in range(loaded.num_configs())] == ["00", "01", "02"]
    assert [loaded.config(i).num_layers for i in range(3)] == [LAYERS] * 3
    assert loaded.config(2).tensor_type == disagg.KvChunkTensorType.Snapshot
    assert loaded.config(2).max_sequence_length == 128
    for layer in range(LAYERS):
        physical = layer if layer < 54 else layer - 28
        window = 54 <= layer < 82
        expected = [not window, not window and runtime.hf_config.indexer_types[physical] == "full", window]
        assert [bool(loaded.lookup(layer, 0, 0, i).size_bytes) for i in range(3)] == expected, layer
    return device_map, table


def _read_slot(mesh, runtime, caches, slot, length):
    """Read actual cache allocations in physical row order, independently of the exported table."""
    disagg = ttnn.experimental.disaggregation
    chips = []
    for i in range(32):
        fn = mesh.get_fabric_node_id(ttnn.MeshCoordinate(i // 4, i % 4))
        chips.append(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh, int(fn.mesh_id), int(fn.chip_id)))
    result = []
    for tensor in (caches.kvpe.storage, caches.index):
        rows = tensor.shape[-2]
        depth = tensor.shape[0] // 2
        size = (
            32 * tensor.buffer_aligned_page_size() if tensor.dtype == ttnn.fp8_e4m3 else (tensor.shape[-1] // 32) * 1088
        )
        pieces = []
        for layer in range(depth):
            for pos in range(0, length, 32):
                chunk, offset = divmod(pos, CHUNK)
                chip, local = divmod(offset, CHUNK // 32)
                tile = ((slot * depth + layer) * rows + chunk * (CHUNK // 32) + local) // 32
                address = (tile % 8 << 32) | (tensor.buffer_address() + tile // 8 * size)
                pieces.append((chips[chip], address, size))
        result.append(bytes(disagg.read_dram_umd_batch(*map(list, zip(*pieces)))))
    result.append(_history(runtime, slot).numpy().tobytes())
    return result


def _history(runtime, slot):
    window = runtime.model.shared_window
    raw = _bytes(window.history, runtime.mesh_device)
    rows = []
    for ordinal in range(28):
        owner, base = window.layout.entry(slot, ordinal)
        rows.append(raw[owner, base : base + 128])
    return torch.stack(rows)


def _compare(expected, actual):
    for label, a, b in zip(("MLA", "index", "window"), expected, actual, strict=True):
        if a != b:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            pytest.fail(f"{label} mismatch at byte {first} of {len(a)}")
    print(f"exact MLA/index/window bytes {list(map(len,actual))}", flush=True)


def _taps(runtime, caches, monkeypatch):
    """Device copies during replay. Both buffers are allocated and warmed before capture."""
    saved = {}

    def save(key, x):
        if key not in saved:
            saved[key] = ttnn.clone(x, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.copy(x, saved[key])

    mla = runtime.model.layers[26].mla
    forward = mla.forward
    binding = []

    def bound(x, rope, kvpe_cache, **kwargs):
        # ID 26 writes Bank A. ID 54 must address those same rows using the replay's slot scalar.
        assert kvpe_cache.storage.buffer_address() == caches.kvpe.storage.buffer_address()
        assert kwargs["cache_layer_idx"] == 26
        record = kwargs["metadata"]
        if kwargs.get("attention") is None:
            binding.append(record[0].buffer_address())
        else:
            assert binding.pop() == record[0].buffer_address()
        return forward(x, rope, kvpe_cache, **kwargs)

    monkeypatch.setattr(mla, "forward", bound)
    attention = mla.pass2_attention

    def tapped(*args, **kwargs):
        out = attention(*args, **kwargs)
        save("pass2", out)
        return out

    monkeypatch.setattr(mla, "pass2_attention", tapped)

    def hidden(layer, x):
        if layer == 77:
            save("hidden", x)

    monkeypatch.setattr(runtime, "_on_layer_hidden", hidden)
    return saved


def _step(mesh, rt, caches, sink, slot: int, start: int, ids: list[int]) -> None:
    end = start + len(ids)
    data = ids + [0] * (CHUNK - len(ids))
    sink.layers.clear()
    rt.prefill_chunk(
        rt.make_chunk_input(rotate_chunk_tokens(data, start, mesh.shape[0])),
        caches,
        None,
        None,
        None,
        metadata_msg=_record(rt, slot, start, end),
    )
    ttnn.synchronize_device(mesh)
    assert sink.layers == list(range(LAYERS)), sink.layers


def _exercise(mesh, rt, caches, sink, outputs, copy):
    tokens = torch.randint(0, 32000, (2, 2 * CHUNK), generator=torch.Generator().manual_seed(11)).tolist()

    def step(slot, start, end, pattern=0):
        _step(mesh, rt, caches, sink, slot, start, tokens[pattern][start:end])

    def prefill(slot, cut, pattern):
        for pos in range(0, cut, CHUNK):
            step(slot, pos, min(pos + CHUNK, cut), pattern)
            if pos == 0 and cut == 5216:
                older = _history(rt, slot)[:, 96:].clone()
        if cut == 5216:
            assert torch.equal(older, _history(rt, slot)[:, 96:])
        # Inspect the last layer against the workspace that produced it, including the wrap.
        window = rt.model.shared_window
        workspace = _bytes(window.workspace, mesh)
        positions = torch.arange(max(0, cut - 128), cut)
        assert torch.equal(
            _history(rt, slot)[-1, positions % 128], workspace[_rows((cut - 1) // CHUNK * CHUNK, positions)]
        )

    def resume(slot, cut, n):
        step(slot, cut, cut + n)
        assert set(outputs) == {"pass2", "hidden"}
        # Attention is head-sharded (or heads already concatenated). Preserve every head per token.
        heads = [part.transpose(1, 2).flatten(2).unsqueeze(1) for part in _raw(outputs["pass2"])]
        values = {
            "pass2": _token_rows(mesh, heads)[:n].clone(),
            "hidden": _token_rows(mesh, _raw(outputs["hidden"]))[:n].clone(),
        }
        for x in values.values():
            assert torch.isfinite(x).all() and x.count_nonzero()
        return values, _read_slot(mesh, rt, caches, slot, cut + n)

    for src, cut, n in ((0, 5216, 1), (1, 5216, 129), (0, 5120, 1), (1, 96, 129)):
        dst = 1 - src
        print(f"prefix={cut} continuation={n} source={src} destination={dst}", flush=True)
        prefill(src, cut, 0)
        expected, after = resume(src, cut, n)
        prefill(dst, cut, 1)
        prefill(src, cut, 0)
        before = _read_slot(mesh, rt, caches, src, cut)
        if cut < 128:
            assert not torch.frombuffer(bytearray(before[2]), dtype=torch.uint8).view(28, 128, 656)[:, cut:].any()
        copy(src, dst, cut)
        _compare(before, _read_slot(mesh, rt, caches, dst, cut))
        # Replace the old prompt with unrelated real activations, including scratch and top-k.
        prefill(src, cut, 1)
        actual, state = resume(dst, cut, n)
        for name, x in actual.items():
            torch.testing.assert_close(x, expected[name], atol=0, rtol=0)
        _compare(after, state)
        print(f"PASS prefix={cut} continuation={n} pass2 and final hidden states identical", flush=True)
        if cut == 5216 and n == 1:
            # Restore the cut. Replace only ID 54, with a snapshot from an unrelated prompt.
            prefill(src, cut, 0)
            copy(src, dst, cut)
            prefill(src, cut, 1)
            copy(src, dst, cut, 54, 55)
            damaged = _read_slot(mesh, rt, caches, dst, cut)
            assert damaged[:2] == before[:2]
            window = 128 * 656
            assert damaged[2][window:] == before[2][window:]
            assert damaged[2][:window] != before[2][:window]
            wrong, _ = resume(dst, cut, n)
            assert not torch.equal(wrong["pass2"], expected["pass2"])
            print("negative control detected corruption of layer 54 alone in pass-2 output", flush=True)


_mesh = pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                fabric_payload_size=model_fabric_payload("glm_5_4"),
                l1_small_size=GLM54Adapter.l1_small_size,
                trace_region_size=256 * 1024 * 1024,
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        )
    ],
    indirect=True,
)


@pytest.fixture
def migration(mesh_device, monkeypatch, tmp_path):
    """Real TT-DGen manager with the traced two-slot trunk and both output taps."""
    mesh_device.enable_program_cache()
    adapter, config, params = _model(mesh_device, monkeypatch)
    rt = adapter.build_runtime(mesh_device=mesh_device, hf_config=config, params=params)
    try:
        caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=config, params=params)
        outputs = _taps(rt, caches, monkeypatch)
        rt.compile(caches)
        sink = _AckSink()
        rt.set_layer_completion_sink(sink)
        paths = _export(mesh_device, rt, caches, tmp_path, monkeypatch)
        rt.capture_trace(caches)
        with _manager(tmp_path, *paths) as copy:
            yield rt, caches, sink, outputs, copy
    finally:
        rt.release_trace()
        rt.model.release_sub_device_managers()


@_mesh
@pytest.mark.timeout(0)
def test_glm54_slot_migration(mesh_device, device_params, migration) -> None:
    """One full model. Both passes use the same destination Bank A."""
    _exercise(mesh_device, *migration)


@_mesh
@pytest.mark.timeout(0)
def test_glm54_generation_after_migration(mesh_device, device_params, migration) -> None:
    """Greedy zero-shot questions via prefill, standalone and after a full window handoff.

    The adapter currently pairs a GLM-5.3 checkpoint with synthetic loop gates. Use the matching
    tokenizer and CPU output head, leaving the traced 106-pass device path unchanged.
    """
    from tokenizers import Tokenizer

    from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import load_tensors

    rt, caches, sink, outputs, copy = migration
    checkpoint = Path(GLM54Adapter().hf_model_path)
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    weights = load_tensors(checkpoint, {"norm": "model.norm.weight", "head": "lm_head.weight"})
    norm, head = weights["norm"].float(), weights["head"].float()

    # GLM-5.3 single-turn chat format with thinking closed. The FP8 checkpoint ships
    # tokenizer.json without a chat template. Neither prompt gives an example answer.
    context = (
        "The workshop opens at nine each morning. A wooden shelf by the door holds spare brushes, "
        "folded cloths, and a roll of masking tape. At the end of each session, everyone rinses the "
        "brushes and leaves them to dry on a rack beside the sink. The last person to leave checks "
        "that the windows are closed and the lights are off. On Friday afternoons, volunteers sort "
        "the remaining materials into labeled boxes and make a list of supplies for the following "
        "week. The list is kept in a notebook on the small table next to the front door.\n\n"
    )

    def prompt(country: str, background: str = "") -> list[int]:
        return tokenizer.encode(
            f"[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>{background}"
            f"What is the capital of {country}?<|assistant|><think></think>"
        ).ids

    cut = 128
    countries = {"France": "Paris", "Italy": "Rome"}
    prompts = {country: prompt(country, context) for country in countries}
    # Only the country differs. It must be in the transferred prefix, not in the replayed tail.
    assert all(len(ids) == cut + 4 for ids in prompts.values())
    assert [i for i, (a, b) in enumerate(zip(*prompts.values(), strict=True)) if a != b] == [cut - 1]

    stop_ids = {tokenizer.token_to_id(t) for t in ("<|endoftext|>", "<|user|>", "<|observation|>")}

    def generate(ids: list[int], start: int, overwrite: list[int] | None) -> list[int]:
        generated = []
        slot = 0 if overwrite is None else 1
        for _ in range(16):
            if start:
                # Replaying a growing tail at the same offset overwrites the circular history.
                # Both split paths start with the same pristine prefix for every token.
                _step(mesh_device, rt, caches, sink, 0, 0, ids[:start])
                if overwrite is not None:
                    copy(0, 1, start)
                    _step(mesh_device, rt, caches, sink, 0, 0, overwrite[:start])
            tail = ids[start:] + generated
            _step(mesh_device, rt, caches, sink, slot, start, tail)
            # Both the full prompt and the resumed tail fit in the first SP shard.
            row = _token_rows(mesh_device, _raw(outputs["hidden"]))[len(tail) - 1]
            hidden = torch.nn.functional.rms_norm(row, norm.shape, norm, rt.hf_config.rms_norm_eps)
            logits = head @ hidden
            assert torch.isfinite(logits).all()
            token = int(logits.argmax())
            generated.append(token)
            if token in stop_ids or tokenizer.decode(generated).rstrip().endswith((".", "!", "?")):
                break
        return generated

    results = {}
    for country, other in (("France", "Italy"), ("Italy", "France")):
        # A standalone question fits below the first 32-token resume boundary.
        short = prompt(country)
        assert len(short) < 32
        for case, ids, start, overwrite in (
            ("standalone", short, 0, None),
            ("full", prompts[country], 0, None),
            ("split", prompts[country], cut, None),
            ("migrated", prompts[country], cut, prompts[other]),
        ):
            tokens = generate(ids, start, overwrite)
            results[country, case] = tokens
            print(f"{country} {case} prompt={len(ids)} answer={tokenizer.decode(tokens)!r} ids={tokens}", flush=True)

    for country, answer in countries.items():
        # Isolate the copy: changing the prefill split alone can change greedy wording.
        assert results[country, "migrated"] == results[country, "split"], country
        for case in ("standalone", "full", "split", "migrated"):
            text = tokenizer.decode(results[country, case])
            assert [city for city in countries.values() if city in text] == [answer], (country, case, text)
