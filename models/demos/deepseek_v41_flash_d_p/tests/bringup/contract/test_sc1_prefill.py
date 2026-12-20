# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check SC1 serving against the complete terminal state of the 11-chunk Flash fixture.

The short reference mirror lacks most window tensors. The long reference saves
state at 51,200 and 56,320 tokens. Compressed histories cover the entire prompt.
Every layer still gets a completion, including layers with no writes.
"""

import hashlib
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.common.prefill.runners.layer_completion_ring_writer import LayerCompletionSink
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R

pytestmark = device_timeout(spec())


def _check_instance(runtime, layers):
    model = runtime.model
    assert model.serving_load == "prefill" and model.loaded_skip == "decode"
    assert layers == list(range(40)) and set(model.decoder) == set(range(20, 40))
    assert {i: b.part for i, b in model.blocks.items()} == {**dict.fromkeys(range(20), "full"), 20: "kv"}


@mesh_parametrize
def test_sc1_prefill(mesh_device, tmp_path, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import json

    import ttnn

    root = Path(R._spec().hf_dir)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    name = "layers.1.hc_attn_scale"
    with safe_open(root / index[name], framework="pt") as f:
        assert (
            hashlib.sha256(f.get_tensor(name).view(torch.uint8).numpy()).hexdigest()
            == "c64ba77478e3624fe91a69b078839ff2accb8e6b4abb2e843b82a8857a8f8ae9"
        )
    golden = Golden.for_rung(R._spec(), "s56320")
    ids = golden.tokens().numpy()
    assert len(ids) == 56320 and R.CHUNK == 5120
    # Ratio-two compression over 32 owners requires a multiple of 2048 tokens.
    # Reserve one extra chunk to give each owner whole 32-row tiles.
    monkeypatch.setattr(R, "MAX_SEQ", 61440)
    monkeypatch.setattr(R, "GOLDEN_RUNG", "s56320")
    _, kvc, _ = R.harness()
    threshold = R.state_threshold()
    layers = C.served_prefix()
    cfgs = C.served_configs(layers)
    _, runtime, kv = C.build(mesh_device, layers, 2)
    _check_instance(runtime, layers)
    path = C.export_table(runtime, kv, mesh_device, str(tmp_path / "sc1.pb"), 40)
    issues = C.table_rules(path, layers, 2)
    assert not issues, issues
    reader = C.TableReader(path, C.device_map(mesh_device, str(tmp_path / "devices.json")))
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    print(
        f"[SC1] 20 + KV, 2 x 61440 slots, {view.total_bytes_allocated_per_bank * view.num_banks} DRAM bytes per chip",
        flush=True,
    )
    received = []
    shipped = {}

    class Sink(LayerCompletionSink):
        def chunk_failed(self, slot_id, pos_start, pos_end):
            pytest.fail(f"Chunk failure in slot {slot_id} [{pos_start}, {pos_end})")

        def layers_completed(self, layer_start, layer_end, slot_id, pos_start, pos_end):
            for layer in range(layer_start, layer_end):
                received.append((layer, slot_id, pos_start, pos_end))
                for cfg in cfgs:
                    if layer in cfg["layers"] and not (cfg.get("snapshot") and layer >= 20):
                        key = (cfg["name"], layer)
                        shipped[key] = reader.records(key[0], slot_id, [layer], pos_start, pos_end)

    runtime.set_layer_completion_sink(Sink())
    # Interleave a different prompt and overwrite a fragment of its first turn.
    # Slot 0 must remain identical to the uninterrupted golden prompt.
    plan = [(0, 0, 5120), (1, 0, 2536), (0, 5120, 10240), (1, 2496, 6072)]
    plan.extend((0, a, a + 5120) for a in range(10240, len(ids), 5120))
    plan.extend([(1, 0, 31), (0, 51200, 56320)])
    other = ids[::-1].copy()
    prior = None
    for request, (slot, start, end) in enumerate(plan):
        received.clear()
        shipped.clear()
        prompt = other if slot else ids
        inp = C.payload_tensor(mesh_device, R.server_payload(prompt[start : start + 5120], start, end))
        runtime.prefill_chunk(
            inp,
            kv,
            slot_id=slot,
            actual_start=start,
            actual_end=end,
            request_id=request,
            last=False,
            global_write_start=start,
            d2h_service=None,
            metadata_msg=None,
        )
        ttnn.synchronize_device(mesh_device)
        assert received == [(layer, slot, start, end) for layer in layers]
        for (name, layer), sent in shipped.items():
            assert sent == reader.records(name, slot, [layer], start, end), (name, layer, slot, start, end)
        print(f"[SC1] slot {slot} [{start}, {end}) 40 ordered completions, stable cache bytes", flush=True)
        for cfg in cfgs:
            name = cfg["name"]
            for layer in cfg["layers"]:
                if cfg.get("snapshot") and layer >= 20:
                    continue
                recs = shipped[name, layer]
                if cfg.get("snapshot"):
                    if slot or end not in (51200, 56320):
                        continue
                    got = C.assemble(recs, cfg, layer, 0, C.SNAP)
                    want = golden.state(layer, at=end)["window_kv"].reshape(C.SNAP, -1)
                else:
                    cap = C.served_end(end)
                    if cap <= start:
                        continue
                    if cfg.get("fp8"):
                        raw, pad = C.valid_and_pad(recs, cfg, layer, start, cap, raw_rows=True)
                        issues.extend(C.fp8_row_failures(raw, pad, cfg, layer, f"slot {slot} end {end}"))
                    if slot:
                        continue
                    got, _ = C.valid_and_pad(recs, cfg, layer, start, cap)
                    a, b = C.rows_of(cfg, start, cap)
                    src = cfg.get("of", {}).get(layer, layer)
                    tensor = "compress_kv" if cfg["kind"] == "compress" else "index_k"
                    want = golden.state(src)[tensor][a:b]
                issues.extend(C.pcc_failures(kvc, cfg, got, want.float().numpy(), layer, threshold, f"end {end}"))
        if not slot and end == len(ids):
            if prior is not None:
                assert prior == shipped, "Repeated final chunk changed cache bytes"
            prior = shipped.copy()
    assert not reader.replica_mismatch, reader.replica_detail[:3]
    assert not issues, issues[:30]
