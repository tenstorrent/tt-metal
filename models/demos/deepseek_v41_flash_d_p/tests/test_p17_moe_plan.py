# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P1.7 (MoE fork rebase onto main's experimental/moe_block): the routed experts' flat plan of the shipped
configuration on the model's mesh (resident runner, no model load, no program run): its routed-weight packing facts
(tt/moe_block_v2_adapter._ROUTED_PACKING: what the cached weight files' layout depends on), the cache keys the adapter
derives from it, and the core map of the plan (gate/up and down = the matmul cores, relays, injectors, free cores).
P17_PLAN_DUMP=<path>: write the facts as JSON (compare before / after the rebase: the weight cache stays valid only when
the packing facts are equal)."""

import json
import os

import pytest

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True

DIM, INTER, N_EXPERTS = 5120, 2304, 384  # DeepSeek-V4.1-Flash (hf/inference/config.json)


@mesh_parametrize(timeout_s=600)
def test_p17_moe_plan(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as ad
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_main_adapter import x_min_piece_bytes

    rows, cols = tuple(mesh_device.shape)
    epc = N_EXPERTS // (rows * cols)
    mb = ad._mb()
    out = {}
    for chunk in (8192, 5120):
        layout_kw = dict(weights_nk=True, x_min_piece_bytes=x_min_piece_bytes())
        layout_kw.update(ad.flat_layout_extra())
        lay = mb.flat_routed_expert_plan(
            mesh_device,
            DIM,
            INTER,
            epc,
            N_EXPERTS,
            max(chunk, 256),
            weights_bf8=False,
            pin=1,
            layout=mb.FlatLayoutOptions(**layout_kw),
        ).as_dict()
        full_key = ad.full_plan_key(lay, ttnn.bfloat4_b)
        pack_key = ad.packing_key(lay, ttnn.bfloat4_b)
        cores = {k: lay.get(k) for k in ("gate_up_cores", "down_cores", "relay_cores", "injector_cores") if k in lay}
        n_mm = len(lay.get("gate_up_cores") or []) + len(lay.get("down_cores") or [])
        print(
            f"P17 PLAN chunk {chunk}: full key {full_key}, packing key {pack_key}, matmul cores {n_mm} "
            f"(gate/up {len(lay.get('gate_up_cores') or [])}, down {len(lay.get('down_cores') or [])}), packing "
            f"{dict(ad._packing(lay))}",
            flush=True,
        )
        out[str(chunk)] = {
            "full_key": full_key,
            "packing_key": pack_key,
            "packing": dict(ad._packing(lay)),
            "matmul_cores": n_mm,
            "cores": {k: repr(v) for k, v in cores.items()},
            "plan": {k: repr(v) for k, v in lay.items()},
        }
        assert n_mm <= 110, f"routed experts: {n_mm} matmul cores > 110 (rule 18)"
    # the head's plan (the shared expert's matmul cores: engine_columns x engine_rows, left of the movers' column)
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_v2_adapter import block_dims, block_dtypes

    class _Cfg:  # (block_dims reads these)
        swiglu_limit, n_experts, topk_experts, dim, inter, route_scale = 10.0, N_EXPERTS, 6, DIM, INTER, 1.0

    dims, _ = block_dims(_Cfg)
    for chunk in (8192, 5120):
        for cols in (False, True):
            cfg = mb.MoEBlockConfig(chunk_tokens=chunk, num_links=ad.LINKS, persist_l1_small=True)
            cfg.combine_snap = ad.COMBINE_SNAP
            cfg.shared_scatter_columns = cols
            cfg.router_canonical_sum = cols
            res = mb.MoEBlockResources(mesh_device, dims, cfg, block_dtypes())
            try:
                fit = mb.plan_moe_head(res, block_dtypes(), 18)
                lays = [pl.layout for pl in fit.planned] if fit.ok else []
                lay = lays[0] if lays else None
                mm = max((x.engine_columns * x.engine_rows for x in lays), default=-1)
                print(
                    f"P17 HEAD chunk {chunk} columns={cols}: ok {fit.ok}, layout {lay!r}, row blocks {fit.row_blocks}, "
                    f"matmul (engine) cores {mm}, grid {mesh_device.compute_with_storage_grid_size()}",
                    flush=True,
                )
                out[f"head_{chunk}_{int(cols)}"] = {"layout": repr(lay), "matmul_cores": mm, "ok": bool(fit.ok)}
                assert mm <= 110, f"head: {mm} matmul cores > 110 (rule 18)"
            finally:
                res.release()
    dump = os.environ.get("P17_PLAN_DUMP")
    if dump:
        with open(dump, "w") as f:
            json.dump(out, f, indent=1, sort_keys=True)
