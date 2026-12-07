# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_triu vs stock ttnn.triu: device-kernel-time A/B (Refinement 4).

Profiling only. Run under `scripts/run_safe_pytest.sh --profile --no-py-zones` and reduce the CSV with
`python tests/ttnn/unit_tests/operations/g6_triu/ab_report.py <ops_perf_results.csv>`: each form is bracketed by
tracy signposts `stock:<form>` / `ours:<form>`, each side runs REPS launches in the same session, and the report
prints the median per-launch device kernel time (summed over every program one launch dispatches).
Every launch of ours is also checked equal to stock.
G6_AB_FORMS=comma list restricts the forms; G6_AB_SIDES=stock / ours restricts the side; G6_RM_TILIZE overrides
the RM tilize knob."""

import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_triu import g6_triu

try:
    from tracy import signpost
except ImportError:  # pragma: no cover

    def signpost(header, message=None):
        pass


REPS = int(os.environ.get("G6_AB_REPS", "11"))

T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


def _sharded(shape, strategy, grid):
    return ttnn.create_sharded_memory_config(
        shape,
        core_grid=ttnn.CoreGrid(y=grid[0], x=grid[1]),
        strategy=strategy,
        use_height_and_width_as_shard_shape=False,
    )


H, W, B = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK
S512 = (1, 1, 512, 512)

# form id -> (shape, dtype, layout, input memory_config, diagonal, kwargs-memory_config or "absent")
FORMS = {
    "c1_bf16_T": (S512, ttnn.bfloat16, T, None, 1, "absent"),
    "c4_bf16_T": (S512, ttnn.bfloat16, T, None, 0, "absent"),
    "c2_bf16_T": ((1, 1, 2048, 2048), ttnn.bfloat16, T, None, 1, "absent"),
    "c3_bf16_T": ((1, 1, 32, 32), ttnn.bfloat16, T, None, 0, "absent"),
    "batch_bf16_T": ((2, 3, 256, 256), ttnn.bfloat16, T, None, 0, "absent"),
    "rank3_bf16_T": ((8, 256, 256), ttnn.bfloat16, T, None, -3, "absent"),
    "rank2_bf16_T": ((1024, 1024), ttnn.bfloat16, T, None, 5, "absent"),
    "unal_bf16_T": ((1, 1, 500, 470), ttnn.bfloat16, T, None, 2, "absent"),
    "f32_T": (S512, ttnn.float32, T, None, 1, "absent"),
    "bf8b_T": (S512, ttnn.bfloat8_b, T, None, 1, "absent"),
    "bf4b_T": (S512, ttnn.bfloat4_b, T, None, 1, "absent"),
    "int32_T": (S512, ttnn.int32, T, None, 1, "absent"),
    "uint32_T": (S512, ttnn.uint32, T, None, 1, "absent"),
    "bf16_R": (S512, ttnn.bfloat16, R, None, 1, "absent"),
    "bf16_R_2048": ((1, 1, 2048, 2048), ttnn.bfloat16, R, None, 1, "absent"),
    "f32_R": (S512, ttnn.float32, R, None, 1, "absent"),
    "int32_R": (S512, ttnn.int32, R, None, 1, "absent"),
    "l1_bf16_T": (S512, ttnn.bfloat16, T, ttnn.L1_MEMORY_CONFIG, 1, "absent"),
    "dram_to_l1_bf16_T": (S512, ttnn.bfloat16, T, None, 1, ttnn.L1_MEMORY_CONFIG),
    "hs_bf16_T": (S512, ttnn.bfloat16, T, _sharded(S512, H, (2, 8)), 1, "absent"),
    "ws_bf16_T": (S512, ttnn.bfloat16, T, _sharded(S512, W, (2, 8)), 1, "absent"),
    "bs_bf16_T": (S512, ttnn.bfloat16, T, _sharded(S512, B, (4, 4)), 1, "absent"),
    "hs_bf16_R": (S512, ttnn.bfloat16, R, _sharded(S512, H, (2, 8)), 1, "absent"),
    "hs_to_dram_bf16_T": (S512, ttnn.bfloat16, T, _sharded(S512, H, (2, 8)), 1, ttnn.DRAM_MEMORY_CONFIG),
    "dram_to_hs_bf16_T": (S512, ttnn.bfloat16, T, None, 1, _sharded(S512, H, (2, 8))),
}


def _make(shape, dtype):
    if dtype in (ttnn.int32, ttnn.uint32):
        return torch.randint(0, 1 << 20, shape, dtype=torch.int32)
    return torch.randn(shape, dtype=torch.float32)


def _sel():
    sel = os.environ.get("G6_AB_FORMS")
    return [f for f in FORMS if not sel or f in sel.split(",")]


@pytest.mark.parametrize("form", _sel())
def test_ab(form, device, monkeypatch):
    from ttnn.operations.g6_triu import g6_triu_program_descriptor as pd

    if os.environ.get("G6_RM_TILIZE"):
        monkeypatch.setattr(pd, "RM_TILIZE", os.environ["G6_RM_TILIZE"])
    for key, val in os.environ.items():  # G6_PD_<KNOB>=<python literal> overrides any host knob
        if key.startswith("G6_PD_"):
            monkeypatch.setattr(pd, key[6:], eval(val))
    shape, dtype, layout, in_mc, d, out_mc = FORMS[form]
    torch.manual_seed(0)
    x = ttnn.from_torch(_make(shape, dtype), dtype=dtype, layout=layout, device=device, memory_config=in_mc)
    kw = {"diagonal": d}
    if out_mc != "absent":
        kw["memory_config"] = out_mc
    sides = os.environ.get("G6_AB_SIDES", "stock,ours").split(",")
    ref = ttnn.to_torch(ttnn.triu(x, **kw))
    ttnn.synchronize_device(device)
    for side in sides:
        fn = ttnn.triu if side == "stock" else g6_triu
        signpost(f"{side}:{form}")
        outs = [fn(x, **kw) for _ in range(REPS)]
        ttnn.synchronize_device(device)
        for o in outs:
            assert torch.equal(ttnn.to_torch(o), ref), f"{side}:{form} differs from stock"
            ttnn.deallocate(o)
    signpost("end")
