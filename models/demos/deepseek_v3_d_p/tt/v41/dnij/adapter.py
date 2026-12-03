# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dnij port (DS41F-0183): the prefill adapter ``deepseek_v41_flash_dnij`` (``ADAPTER_PATHS``) -- THEIR DeepSeek-V4.1-Flash
model and runtime (``deepseek_v41_flash_d_p``: weights from the bring-up spec, BRINGUP_SPEC -> our 1017 checkpoint) behind
the shim runtime (``runtime.DnijPortRuntime``) that publishes OUR V41KvExport and its 3-config table.

Everything but the KV handle and the runtime is their adapter's: the mesh (FABRIC_PAYLOAD_SIZE, l1_small_size), the
checkpoint config, the routed experts' weight cache. Import-light: device / model imports happen inside the methods."""

from __future__ import annotations

from loguru import logger

from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import DS41PrefillAdapter, model_path


def v41_config():
    """OUR V41Config (the export's layer roles) of the checkpoint their model loads (the bring-up spec's)."""
    from models.demos.deepseek_v3_d_p.tt.v41.config import V41Config

    return V41Config.load(model_path())


def their_setting(name: str):
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    return settings.get(name)


class DS41DnijPortAdapter(DS41PrefillAdapter):
    """``deepseek_v41_flash_dnij``: their prefill, our contract (module docstring)."""

    name = "deepseek_v41_flash_dnij"

    def allocate_kv_cache(self, *, mesh_device, hf_config, params):
        from models.demos.deepseek_v3_d_p.tt.v41.kv_export import allocate_v41_kv_export

        from .runtime import DnijPortKv

        their = super().allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
        cfg = v41_config()
        # the decoder's windows are exported unless their model never runs it in prefill (DECODER_SKIP=decode: the ring
        # replays R >= 2541 and the table points the decoder windows at the zero block, as our default prefill)
        decoder = their_setting("DECODER_SKIP") != "decode"
        exp = allocate_v41_kv_export(
            mesh_device,
            cfg,
            max_seq_len=params.max_seq_len,
            num_users=params.num_users,
            mesh_shape=tuple(params.mesh_shape),
            sp_axis=params.sp_axis,
            decoder=decoder,
        )
        logger.info(
            f"[dnij port] their caches (private) + OUR export for max_seq_len {params.max_seq_len}, {params.num_users} "
            f"slot(s), decoder windows {decoder}"
        )
        return DnijPortKv(their=their, export=exp, cfg=cfg)

    def build_runtime(self, *, mesh_device, hf_config, params):
        from .runtime import DnijPortRuntime

        inner = super().build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)
        return DnijPortRuntime(inner, v41_config())

    def read_slot_kv_and_check_pcc(self, table, device_map, slot_id, real_len, trace_dir, num_layers):
        raise NotImplementedError(
            "dnij port: the table is OUR 3-config V41KvExport, not their 5-config contract; read it back with "
            "tt/v41/kv_export.read_back (tests/v41_dnij/test_dnij_port_device.py)"
        )
