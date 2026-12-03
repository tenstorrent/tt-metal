# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""E3 probe (one chip, nothing launched): the real flat routed expert plans at a Galaxy stage's per-chip load (experts a
chip) on the 12 x 10 grid, and the chip's L1 bank, to feed the host-only combine planner (combine_plan_model.py).

The combine's own device-side plan (routed_experts_combine_l1_plan) needs MoEBlockResources, which need a 2D fabric,
which needs > 1 chip (fabric_firmware_initializer.cpp:336) - so it is not run here; its arithmetic is host-only
(mb.combine_auto) and mirrored in combine_plan_model.py.

    scripts/run_safe_pytest_fanout.sh --chip 3 --slow models/demos/moe_block/lab_ergo/test_e3_plan_probe.py -s
"""
import json
import os

import pytest
from loguru import logger

import ttnn

mb = ttnn.experimental.moe_block

# (name, H, I gated as the flat expert runs it): Ergo's up is H x 4096 (non-gated) -> gated I 2048 has its bytes (E1);
# gated I 4096 brackets it from above (h 4096 wide on the down cores, as Ergo's, but 2x the gate/up weights)
MODELS = [("ergo_i2048", 8192, 2048), ("ergo_i4096", 8192, 4096), ("glm53", 6144, 2048)]
EPC = [8, 16]  # experts a chip: Galaxy 8x4 / 4x4
OUT = os.path.join(os.path.dirname(__file__), "results", "e3_probe.json")


@pytest.mark.parametrize("device_params", [{"l1_small_size": 8192}], indirect=True)
def test_e3_plan_probe(mesh_device, device_params):
    g = mesh_device.compute_with_storage_grid_size()
    info = {"kind": "device", "grid": [g.x, g.y]}
    try:
        di = ttnn._ttnn.reports.get_device_info(mesh_device)
        for k in ("worker_l1_size", "l1_bank_size", "address_at_first_l1_bank", "address_at_first_l1_cb_buffer",
                  "total_l1_for_sharded_buffers", "cb_limit"):  # fmt: skip
            info[k] = int(getattr(di, k))
    except Exception as e:  # noqa: BLE001
        info["error"] = str(e)[:200]
    logger.info(f"E3PROBE {json.dumps(info)}")
    rows = [info]
    for name, H, I in MODELS:
        for E in EPC:
            for budget in (-1, 1300 * 1024, 1100 * 1024, 900 * 1024):
                rec = dict(kind="flat", model=name, H=H, I=I, E=E, budget=budget)
                try:
                    fp = mb.flat_routed_expert_plan(
                        mesh_device, H, I, E, 256, 5120, weights_bf8=False,
                        layout=mb.FlatLayoutOptions(arena_bytes=budget),
                    ).as_dict()  # fmt: skip
                    rec.update(
                        flat_arena=fp["arena_bytes"], n_gu=len(fp["gu"]), n_down=len(fp["down"]),
                        n_relays=len(fp["relays"]), hbuf=fp["hbuf"], mt=fp["mt"], pcds=fp["pcds"],
                        np=fp["np"], nu=fp["nu"], gu=fp["gu"], down=fp["down"], relays=fp["relays"],
                    )  # fmt: skip
                except Exception as e:  # noqa: BLE001
                    rec["error"] = str(e).strip().splitlines()[0][:400]
                short = {k: v for k, v in rec.items() if k not in ("gu", "down", "relays")}
                logger.info(f"E3PROBE {json.dumps(short)}")
                rows.append(rec)
    with open(OUT, "w") as f:
        json.dump(rows, f, indent=1)
