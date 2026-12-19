# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""NemoChonk-Flash-422B-A24B-Preview behind tt-metal's prefill runner (models/demos/common/prefill/adapter.py,
registered in ADAPTER_PATHS). Import-light: no device, reference or checkpoint import at module load.

    allocate_kv_cache   the served cache (tt/kv_cache.py): DSA key / value bfp8, index_key bf16, ND-sharded 32-token
                        records; GDP state fp32 / conv bf16 per slot with their bf16 snapshot exports
    build_runtime       tt/runtime.py: one chunk at a time, one ack per served layer, the KV address table
    cache_kind          config 0 gdp_state, 1 conv_state (Snapshot), 2 key, 3 value, 4 index (Kv)
    snapshot_state      host-only decoder of one slot's GDP state from its Snapshot records
    read_slot_kv_and_check_pcc   the producer's read-back of the DSA records vs a golden's kv_cache/ (its hook)
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from models.demos.common.prefill.adapter import PrefillModelAdapter

from .kv_layout import CONFIGS, KV_NAMES, RECORD, GdpGeometry, decode_conv_state, decode_gdp_state, decode_kv_record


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
        return CONFIGS[config_id]

    def _check(self, mesh_device, params) -> None:
        if tuple(params.mesh_shape) != tuple(mesh_device.shape) or params.sp_axis != 0:
            raise ValueError(f"mesh {tuple(mesh_device.shape)} with SP on axis 0, got {params.mesh_shape}")
        if params.first_layer_idx != 0 or not (params.is_first_rank and params.is_last_rank):
            raise ValueError("NemoChonk prefill serves layers 0 .. N-1 on one rank")

    def allocate_kv_cache(self, *, mesh_device, hf_config, params):
        self._check(mesh_device, params)
        from .kv_cache import allocate

        return allocate(
            mesh_device,
            hf_config.raw,
            range(params.num_layers),
            params.chunk_size,
            params.max_seq_len,
            params.num_users,
        )

    def build_runtime(self, *, mesh_device, hf_config, params):
        self._check(mesh_device, params)
        from .runtime import NemoChonkPrefillRuntime

        return NemoChonkPrefillRuntime(mesh_device=mesh_device, hf_config=hf_config, params=params)

    # ---------------------------------------------------------------- host-side readers of the published table
    def snapshot_state(self, table, read, slot: int, layer: int) -> dict:
        """{gdp_state [40, 64, 128], conv_state [28160, 3]} bf16 of (slot, layer) from its Snapshot records;
        read(config_id, position) -> the record's bytes."""
        cfg = self.load_hf_config().raw
        ids = {k: CONFIGS.index(k) for k in ("gdp_state", "conv_state")}
        n = int(table.config(ids["conv_state"]).max_sequence_length) // RECORD
        tp = len({int(table.lookup(layer, s * RECORD, slot, ids["conv_state"]).device_group_index) for s in range(n)})
        geo = GdpGeometry(cfg, tp)
        return {
            "gdp_state": decode_gdp_state(geo, lambda s: read(ids["gdp_state"], s * RECORD)),
            "conv_state": decode_conv_state(geo, lambda s: read(ids["conv_state"], s * RECORD)),
        }

    def read_slot_kv_and_check_pcc(self, table, device_map, slot_id, real_len, trace_dir, num_layers=None) -> dict:
        """The producer's read-back (its adapter hook): every DSA record of slot ``slot_id`` over [0, real_len), read
        over UMD through the table, vs the golden ``trace_dir``/kv_cache/layer_<i>.safetensors (``<name>_cache_layer_
        <i>``); {key, value, index_key: min PCC over the layers}."""
        import torch
        from safetensors import safe_open

        import ttnn

        D = ttnn.experimental.disaggregation
        layers = range(num_layers if num_layers is not None else int(table.config(0).num_layers))
        mins = {}
        for kind, name in KV_NAMES.items():
            cid = CONFIGS.index(kind)
            cfg = table.config(cid)
            bf16 = name == "index_key"
            for layer in layers:
                if not int(table.lookup(layer, 0, slot_id, cid).size_bytes):
                    continue  # not a DSA layer
                rows = []
                for pos in range(0, -(-real_len // RECORD) * RECORD, RECORD):
                    loc = table.lookup(layer, pos, slot_id, cid)
                    uid = None
                    for node in table.get_device_group(loc.device_group_index).fabric_node_ids:
                        uid = device_map.get((int(node.mesh_id), int(node.chip_id)), uid)
                    if uid is None:
                        raise KeyError(f"layer {layer} pos {pos}: no chip of its device group in the device map")
                    raw = bytes(D.read_dram_umd(uid, loc.noc_addr, loc.size_bytes))
                    width = int(cfg.chunk_size_bytes) // (2048 if bf16 else 1088) * 32
                    rows.append(decode_kv_record(raw, width, bf16))
                dev = torch.cat(rows)[:real_len]
                with safe_open(str(Path(trace_dir) / "kv_cache" / f"layer_{layer}.safetensors"), framework="pt") as f:
                    gold = f.get_tensor(f"{name}_cache_layer_{layer}").float().reshape(-1, dev.shape[-1])[:real_len]
                p = float(torch.corrcoef(torch.stack([dev.flatten(), gold.flatten()]))[0, 1])
                mins[name] = min(mins.get(name, 1.0), p)
                print(f"[nemochonk read-back] slot {slot_id} layer {layer} {name} [0, {real_len}): pcc {p:.6f}")
        if not mins:
            raise RuntimeError(f"slot {slot_id}: no DSA layer in the table (nothing verified)")
        return mins
