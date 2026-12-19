# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""NemoChonk-Flash-422B-A24B-Preview behind tt-metal's prefill runner (models/demos/common/prefill/adapter.py,
registered in ADAPTER_PATHS). Import-light: no device, reference or checkpoint import at module load.

    allocate_kv_cache   the served cache (tt/kv_cache.py): DSA key / value bfp8, index_key bf16, ND-sharded 32-token
                        records, KV_EXTENT / SP rows per chip (decode's context); GDP state fp32 / conv bf16 per slot
                        with two identical bf16 snapshot exports (decode's two copies)
    build_runtime       tt/runtime.py: one chunk at a time, one ack per served layer, the KV address table
    cache_kind          decode's P/D table (agentic-models #514): configs 0-7 key, 8-15 value (page config_id % 8:
                        tokens 4 j .. 4 j + 3 of each 32-token record, one face per token), 16 index, 17 gdp_state,
                        18 conv_state (tt/kv_layout.py)
    snapshot_state      host-only decoder of one slot's GDP state from its Snapshot records in decode's layout (S
                        per head in TILE order, conv record g x 11 + x; the first copy, the second must be
                        byte-identical)
    read_slot_kv_and_check_pcc   the producer's read-back of the DSA records vs a golden's kv_cache/ (its hook)
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from models.demos.common.prefill.adapter import PrefillModelAdapter

from .kv_layout import (
    BFP8_TILE_BYTES,
    GDP_COPIES,
    KINDS,
    KV_NAMES,
    RECORD,
    GdpGeometry,
    config_ids,
    decode_conv_state,
    decode_gdp_state,
    decode_kv_page,
    decode_kv_record,
)


class NemoChonkServiceConfig:
    NUM_LAYERS = 52
    FABRIC_PAYLOAD_SIZE = None  # the fabric's default packet payload (the bring-up's tests open the mesh with it)
    MESH_SHAPE = (8, 4)


class NemoChonkPrefillAdapter(PrefillModelAdapter):
    name = "nemochonk_flash_422b_a24b_preview"
    model_config = NemoChonkServiceConfig
    hf_model_default = "/home/nvukobrat/models/mistralai/NemoChonk-Flash-422B-A24B-Preview"
    ttnn_cache_default = ""
    prefill_trace_default = ""
    hf_repo_id = "mistralai/NemoChonk-Flash-422B-A24B-Preview"

    def load_hf_config(self):
        """config.json as attributes (the runner sets max_seq_len on it); ``raw`` is the dict the model reads."""
        path = Path(self.hf_model_path())
        raw = json.loads((path / "config.json").read_text())
        raw = raw.get("text_config", raw)
        return SimpleNamespace(**raw, raw=raw, path=str(path))

    def weight_cache_path(self, mesh_shape, sp_axis=0):
        """None: the weights are converted from the checkpoint at load (no TTNN weight cache)."""
        if sp_axis != 0:
            raise ValueError("NemoChonk prefill runs SP on mesh axis 0")
        return None

    def cache_kind(self, config_id: int) -> str:
        return KINDS[config_id]

    def _check(self, mesh_device, params) -> None:
        if tuple(params.mesh_shape) != tuple(mesh_device.shape) or params.sp_axis != 0:
            raise ValueError(f"mesh {tuple(mesh_device.shape)} with SP on axis 0, got {params.mesh_shape}")
        if params.first_layer_idx != 0 or not (params.is_first_rank and params.is_last_rank):
            raise ValueError("NemoChonk prefill serves layers 0 .. N-1 on one rank")

    def allocate_kv_cache(self, *, mesh_device, hf_config, params):
        self._check(mesh_device, params)
        from .kv_cache import allocate
        from .settings import settings

        return allocate(
            mesh_device,
            hf_config.raw,
            range(params.num_layers),
            params.chunk_size,
            params.max_seq_len,
            params.num_users,
            extent=int(settings.get("KV_EXTENT")),
        )

    def build_runtime(self, *, mesh_device, hf_config, params):
        self._check(mesh_device, params)
        from .runtime import NemoChonkPrefillRuntime

        return NemoChonkPrefillRuntime(mesh_device=mesh_device, hf_config=hf_config, params=params)

    # ---------------------------------------------------------------- host-side readers of the published table
    def snapshot_state(self, table, read, slot: int, layer: int) -> dict:
        """{gdp_state [40, 64, 128], conv_state [28160, 3]} bf16 of (slot, layer) from its Snapshot records (the first
        decode copy; the second must hold the same bytes); read(config_id, position) -> the record's bytes."""
        out = {}
        geo = None
        for kind in ("gdp_state", "conv_state"):
            (cid,) = config_ids(kind)
            cfg = table.config(cid)
            step = int(cfg.chunk_n_tokens)
            half = int(cfg.max_sequence_length) // step // GDP_COPIES
            if geo is None:
                groups = {int(table.lookup(layer, i * step, slot, cid).device_group_index) for i in range(half)}
                geo = GdpGeometry(self.load_hf_config().raw, len(groups))
            first = [read(cid, i * step) for i in range(half)]
            diff = [i for i in range(half) if read(cid, (half + i) * step) != first[i]]
            assert not diff, f"slot {slot} layer {layer} {kind}: segments {diff[:4]} differ between the two copies"
            decode = decode_gdp_state if kind == "gdp_state" else decode_conv_state
            out[kind] = decode(geo, lambda i, _f=first: _f[i])
        return out

    def read_slot_kv_and_check_pcc(self, table, device_map, slot_id, real_len, trace_dir, num_layers=None) -> dict:
        """The producer's read-back (its adapter hook): every DSA record of slot ``slot_id`` over [0, real_len), read
        over UMD through the table (key / value: config j's page holds tokens 4 j .. 4 j + 3), vs the golden
        ``trace_dir``/kv_cache/layer_<i>.safetensors (``<name>_cache_layer_<i>``); {key, value, index_key: min PCC
        over the layers}."""
        import torch
        from safetensors import safe_open

        import ttnn

        D = ttnn.experimental.disaggregation
        (first,) = config_ids("index")
        layers = range(num_layers if num_layers is not None else int(table.config(first).num_layers))

        def raw(layer, pos, cid):
            loc = table.lookup(layer, pos, slot_id, cid)
            uid = None
            for node in table.get_device_group(loc.device_group_index).fabric_node_ids:
                uid = device_map.get((int(node.mesh_id), int(node.chip_id)), uid)
            if uid is None:
                raise KeyError(f"layer {layer} pos {pos}: no chip of its device group in the device map")
            return bytes(D.read_dram_umd(uid, loc.noc_addr, loc.size_bytes))

        mins = {}
        for kind, name in KV_NAMES.items():
            ids = config_ids(kind)
            bf16 = name == "index_key"
            for layer in layers:
                if not int(table.lookup(layer, 0, slot_id, ids[0]).size_bytes):
                    continue  # not a DSA layer
                rows = []
                for pos in range(0, -(-real_len // RECORD) * RECORD, RECORD):
                    if bf16:
                        rec = raw(layer, pos, ids[0])
                        rows.append(decode_kv_record(rec, len(rec) // 2048 * 32, True))
                    else:
                        pages = [raw(layer, pos, c) for c in ids]
                        assert all(len(t) == BFP8_TILE_BYTES for t in pages)
                        rows.append(torch.cat([decode_kv_page(t) for t in pages]))  # [32, 256], token order
                dev = torch.cat(rows)[:real_len]
                with safe_open(str(Path(trace_dir) / "kv_cache" / f"layer_{layer}.safetensors"), framework="pt") as f:
                    gold = f.get_tensor(f"{name}_cache_layer_{layer}").float().reshape(-1, dev.shape[-1])[:real_len]
                p = float(torch.corrcoef(torch.stack([dev.flatten(), gold.flatten()]))[0, 1])
                mins[name] = min(mins.get(name, 1.0), p)
                print(f"[nemochonk read-back] slot {slot_id} layer {layer} {name} [0, {real_len}): pcc {p:.6f}")
        if not mins:
            raise RuntimeError(f"slot {slot_id}: no DSA layer in the table (nothing verified)")
        return mins
