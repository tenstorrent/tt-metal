# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""perf experiment gather_tail: shorten each core's pipeline tail in blocks_rm_gather /
blocks_rm_bank_coalesced (kernel copies in ./kernels, see kernels/gt_tail.hpp).

Variants (env GT_VARIANTS, comma list):
  op      the real op's kernels (sanity)
  base    my kernel copies, no defines (honest baseline = the op's current approach)
  split   GT_SPLIT_TAIL: last block's gather split BRISC / NCRISC (50 % of the (unit, i) items to NCRISC)
  splitNN GT_SPLIT_TAIL with NN % of the items to NCRISC
  tN      GT_TAIL_UNITS=N: the core's last block holds at most N units
  split_tN both
  steal   GT_STEAL: two-ended work sharing of the final group's items left in the CB (BRISC front,
          NCRISC back after its last push); BRISC writes everything
  spliti  GT_SPLIT_I: split by i; NCRISC gathers and writes i >= I - I/2 of the last block (no done handshake)
Shapes (env GT_SHAPES): see SHAPES. GT_LAUNCHES launches per combo (default 1).
Run: scripts/run_safe_pytest.sh --profile --no-py-zones <this file>; parse with gt_parse.py.
"""

import importlib
import os

import pytest
import ttnn
from pathlib import Path

KDIR = Path(__file__).resolve().parent / "kernels"
op_mod = importlib.import_module("ttnn.operations.g6_permute.g6_permute")
blocks = importlib.import_module("ttnn.operations.g6_permute.g6_permute_blocks_rm_gather")

DIMS = (0, 1, 4, 2, 5, 3)
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
SHAPES = {
    "f74": ((1, 64, 128, 32, 2, 2), DRAM),
    "f73": ((1, 32, 64, 32, 2, 2), DRAM),
    "f74_l1": ((1, 64, 128, 32, 2, 2), L1),  # ungrouped writes (L1 output), 2048-page blocks
    "f73_l1": ((1, 32, 64, 32, 2, 2), L1),
    "h256": ((1, 64, 256, 32, 2, 2), DRAM),  # 2x units per core, groups close on h
    "w30": ((1, 32, 64, 30, 2, 2), DRAM),  # W % phase_w != 0: compact fallback, grouped writes
    "j3": ((1, 16, 64, 32, 2, 3), DRAM),  # J odd: compact fallback, ungrouped writes
    "i4": ((1, 16, 64, 32, 4, 2), DRAM),  # I = 4: direct gather, phase_w 2
    "small": ((1, 4, 16, 32, 2, 2), DRAM),  # < 1 unit per core on some cores
    # READ_MODE "gather" (regime blocks_rm_gather: one read per page, no coalescing)
    "f73_gather": ((1, 32, 64, 32, 2, 2), DRAM),
    "f73_l1_gather": ((1, 32, 64, 32, 2, 2), L1),
}
VARIANT_LIST = [v for v in os.environ.get("GT_VARIANTS", "base,split").split(",") if v]
SHAPE_LIST = [s for s in os.environ.get("GT_SHAPES", "f74").split(",") if s]
LAUNCHES = int(os.environ.get("GT_LAUNCHES", "1"))
COMBOS = [(sh, v) for sh in SHAPE_LIST for v in VARIANT_LIST]

CB_TAIL_GO = 3
CB_TAIL_DONE = 4


def _defines(variant, plan):
    """(kernel defines, add the tail CBs) of a variant."""
    defs = []
    split = variant.startswith(("split", "steal"))
    if split:
        pct = variant[5:7] if variant[5:7].isdigit() else "50"
        N, C, H, W, I, J = plan.shape
        defs += [
            ("GT_SPLIT_TAIL", "1"),
            ("GT_NC_SHARE_PCT", pct),
            ("GT_CB_TAIL_GO", str(CB_TAIL_GO)),
            ("GT_CB_TAIL_DONE", str(CB_TAIL_DONE)),
            ("GT_W", str(W)),
            ("GT_I", str(I)),
            ("GT_J", str(J)),
            ("GT_H", str(H)),
            ("GT_NUM_BANKS", str(plan.num_banks)),
            ("GT_PAGE_STRIDE", str(plan.page_stride)),
            ("GT_STAGE_REGION_BYTES", str(plan.staging_rounds * plan.slot_bytes)),
            ("GT_PAIR_BATCH", str(blocks.GATHER_PAIR_BATCH)),
            ("GT_DIRECT", str(int(plan.direct_gather))),
            ("GT_GROUPED", str(int(plan.write_group_units != 0))),
            ("GT_OUT_ROW_BYTES", str(plan.out_row_bytes)),
            ("GT_OUT_SLOT_BYTES", str(plan.out_slot_bytes)),
            ("GT_GROUP_SLOTS", str(max(plan.group_slots, 1))),
        ]
    if variant.startswith("spliti"):
        defs.append(("GT_SPLIT_I", "1"))
        if "n1" in variant and plan.read_alt_share != 0:
            defs.append(("GT_NC_OTHER_NOC", "1"))
    if variant.startswith("steal"):
        defs += [("GT_STEAL", "1"), ("GT_BLOCK_H", str(plan.block_h)), ("GT_INPUT_DEPTH", str(plan.input_depth))]
    if "_t" in variant or variant.startswith("t"):
        n = variant.split("t")[-1]
        defs.append(("GT_TAIL_UNITS", n))
    return defs, split


GRAD = Path(__file__).resolve().parent / "graduate" / "new"


def install_grad(monkeypatch):
    """The graduation candidate: graduate/new kernels + graduate/new's descriptor additions (TAIL_SPLIT)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ttnn.operations.g6_permute._gt_grad_blocks", GRAD / "g6_permute_blocks_rm_gather.py"
    )
    grad = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = grad  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(grad)
    real = blocks.create_program_descriptor

    def create(plan, input_tensor, output_tensor):
        desc = grad.create_program_descriptor(plan, input_tensor, output_tensor)
        for k in desc.kernels:
            # GT_GRAD_KDIR: a copy of graduate/new/kernels at another path (the device profiler's 16-bit zone
            # source-location hashes collided for graduate/new/kernels in one profiled session).
            kdir = Path(os.environ.get("GT_GRAD_KDIR", str(GRAD / "kernels")))
            k.kernel_source = str(kdir / Path(k.kernel_source).name)
        return desc

    monkeypatch.setattr(blocks, "create_program_descriptor", create)


def install(monkeypatch, variant):
    if variant == "op":
        return
    if variant == "grad":
        install_grad(monkeypatch)
        return
    real = blocks.create_program_descriptor

    def create(plan, input_tensor, output_tensor):
        desc = real(plan, input_tensor, output_tensor)
        defs, split = _defines(variant, plan)
        kernels = list(desc.kernels)
        for k in kernels:
            name = Path(k.kernel_source).name
            k.kernel_source = str(KDIR / name)
            k.defines = defs
        if variant.startswith("spliti"):
            reader = kernels[blocks.READER_KERNEL_INDEX]
            reader.compile_time_args = list(reader.compile_time_args) + list(
                ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
            )
            reader.common_runtime_args = list(reader.common_runtime_args) + [output_tensor.buffer_address()]
        cbs = list(desc.cbs)
        if split:
            for idx in (CB_TAIL_GO, CB_TAIL_DONE):
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=64,
                        core_ranges=plan.all_cores,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=input_tensor.dtype, page_size=64)
                        ],
                    )
                )
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

    monkeypatch.setattr(blocks, "create_program_descriptor", create)


@pytest.mark.parametrize("shape_name,variant", COMBOS, ids=[f"{s}-{v}" for s, v in COMBOS])
def test_gather_tail(shape_name, variant, device, monkeypatch):
    import torch

    shape, mem = SHAPES[shape_name]
    op_mod._PROGRAM_CACHE.clear()
    install(monkeypatch, variant)
    if shape_name.endswith("_gather"):
        monkeypatch.setattr(blocks, "READ_MODE", "gather")
    torch.manual_seed(5)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem)
    expected = x.permute(DIMS).contiguous().view(torch.int16)
    exact = True
    for _ in range(LAUNCHES):
        # Fresh descriptor per launch: the op's cache-hit path rewrites the reader's common args to
        # [input address] only, which drops spliti's output address (common arg 1).
        op_mod._PROGRAM_CACHE.clear()
        y = op_mod.g6_permute(xt, DIMS)
        out = ttnn.to_torch(y)
        ok = bool(torch.equal(out.view(torch.int16), expected))
        if not ok and os.environ.get("GT_DEBUG"):
            bad = (out.view(torch.int16) != expected).nonzero()
            print(f"\nGT_MISMATCH n={bad.shape[0]} first={bad[:8].tolist()}")
            # bad rows (n, c, i, h, j): unique
            rows = sorted({tuple(r[:5]) for r in bad.tolist()})
            print(f"GT_BAD_ROWS {len(rows)} {rows[:40]}")
            o16, e16 = out.view(torch.int16), expected
            for r in rows[:4]:
                got = o16[r].tolist()
                hits = (e16 == o16[r]).all(-1).nonzero().tolist()
                print(f"GT_ROW {r} got={got[:6]} want={e16[r].tolist()[:6]} got_matches_expected_rows={hits[:4]}")
        exact = exact and ok
        ttnn.deallocate(y)
    plan = op_mod.g6_permute_plan(xt, DIMS)
    print(
        f"\nGT_COMBO {shape_name}-{variant} regime={plan.regime} direct={plan.direct_gather} "
        f"grouped={plan.write_group_units} block_h={plan.block_h} units/core={plan.units_per_core_g1}/"
        f"{plan.units_per_core_g2} cores={plan.num_cores} exact={exact}"
    )
    op_mod._PROGRAM_CACHE.clear()
    # Drain the device profiler buffers per combo (a combo's zones would otherwise crowd out later ones).
    try:
        ttnn.ReadDeviceProfiler(device)
    except Exception as err:  # not a profiled run
        print(f"GT_NOTE ReadDeviceProfiler: {err}")
    assert exact, f"{shape_name}-{variant}: not bit-exact"
