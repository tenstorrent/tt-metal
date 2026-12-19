# SPDX-License-Identifier: Apache-2.0
"""Compare a whole recurrent layer against saved carry-in and residuals."""

import argparse
import os
from itertools import product
from pathlib import Path

import torch

import ttnn

from ..reference.fp32 import Checkpoint, snapshot_path
from ..reference.value_columns import VALUE_SLOTS
from .check_dense import check, check_ffn_tp
from .dense import Exchange, flat, ring
from .gdp.cases import fixtures
from .gdp.op import tp_decode
from .mixer import GDP, Mixer
from .probe import traced_us


def snapshot(stage, normalized, update, output):
    result = {}
    for name, buf in (
        ("normalized", normalized),
        ("update", update),
        ("residual", output),
        ("history", stage.history),
        ("state", stage.state),
    ):
        for rank, t in enumerate(ttnn.get_device_tensors(buf)):
            # Preserve all bit patterns, including the sign of zeros.
            result[name, rank] = ttnn.to_torch(t).contiguous().view(torch.uint8).clone()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 7, 70])
    parser.add_argument("--positions", type=int, nargs="+", default=[0, 17, 235, 511])
    parser.add_argument("--readers", type=int, default=4)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--wide-fp32", action="store_true")
    parser.add_argument("--wide-retain", type=int, choices=(0, 1, 2, 4, 6, 7), default=0)
    parser.add_argument("--defer-w2", action="store_true")
    parser.add_argument("--gdp-readout", type=int, choices=range(4), default=0)
    parser.add_argument("--register-solve", action="store_true", help="Run each HiFi4 solve with DST feedback")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--early-gate", action="store_true")
    parser.add_argument("--pipelined", action="store_true")
    parser.add_argument("--inflight", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--pace-output", action="store_true")
    parser.add_argument(
        "--value-depth",
        type=int,
        choices=(4, 5, 8, 10),
        nargs="+",
        default=[None],
        help="BF16 W1 ring depth on protected layers",
    )
    parser.add_argument("--near-values", action="store_true")
    parser.add_argument("--split-values", action="store_true")
    parser.add_argument("--rebalance", action="store_true")
    parser.add_argument(
        "--mixed-replicas", action="store_true", help="Compare mixed W1 with and without replica columns"
    )
    parser.add_argument("--early-qk", type=int, choices=(1, 2), help="Split the B1 convolution around the W1 join")
    parser.add_argument("--parallel-gains", type=int, choices=(1, 2), default=0, help="Split the B1 TP residual")
    parser.add_argument("--bank-profile", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--control", action="store_true", help="Require bitwise agreement with compact GDP before early gates"
    )
    args = parser.parse_args()
    if args.value_depth != [None]:
        if args.split_values:
            parser.error("--value-depth is incompatible with --split-values")
        args.bank_profile = True
    if args.early_qk and not (
        args.mixed_replicas and args.gdp_readout == 3 and not (args.split_values or args.register_solve)
    ):
        parser.error("--early-qk requires --mixed-replicas --gdp-readout 3 and the standard solve")
    if args.parallel_gains and not (
        args.control and args.wide_fp32 and args.wide_retain == 6 and args.gdp_readout == 3 and not args.split_values
    ):
        parser.error("--parallel-gains requires --wide-fp32 --wide-retain 6 --control --gdp-readout 3")
    if args.register_solve and (args.gdp_readout != 3 or not args.control or GDP.round_compact):
        parser.error("--register-solve requires --gdp-readout 3 --control and standard sources")
    args.rebalance |= args.defer_w2
    GDP.rebalance = args.rebalance
    dtype = ttnn.float32 if args.wide_fp32 else ttnn.bfloat16
    args.pipelined |= args.rebalance or bool(args.gdp_readout)
    args.profile |= args.bank_profile
    args.pipelined |= args.pace_output or args.split_values or args.near_values or args.bank_profile
    args.early_gate |= args.pipelined
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    goldens = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    good = True
    try:
        b = Exchange(mesh)
        if args.mixed_replicas:
            assert args.control and args.pace_output and not (args.rebalance or args.split_values)
            assert GDP.shadow_v and GDP.bfp8_from is not None and min(args.layers) >= GDP.bfp8_from
        for i, value_depth, replicas in product(
            args.layers, args.value_depth, (False, True) if args.mixed_replicas else (False,)
        ):
            if args.mixed_replicas:
                print("mixed replicas", int(replicas), flush=True)
            gold = torch.load(goldens / f"layer_{i:02d}.pt", weights_only=True, mmap=True)
            print("Loading mixer", i)
            layer = Mixer(mesh, ckpt, i, readers=args.readers, rebalance=replicas)

            layer.stage.compact = args.compact or args.early_gate
            layer.stage.early_gate = args.early_gate
            layer.stage.pipelined = args.pipelined
            assert args.inflight == 2 or args.early_gate and args.depth >= args.inflight
            layer.stage.inflight = args.inflight
            assert layer.protect_v or not (args.pace_output or args.split_values or args.near_values)
            if value_depth is not None:
                assert layer.protect_v
                layer.stage.value_depth = value_depth
                print("protected BF16 W1 depth", value_depth, flush=True)
            layer.stage.pace_output = args.pace_output
            layer.stage.bank_profile = args.bank_profile
            layer.stage.split_values = args.split_values
            layer.stage.near_values = args.near_values
            if args.profile:
                timer = flat(mesh, 2)
                layer.wide.substep = timer.buffer_address()
            layer.stage.single_depth = args.depth

            def w(key):
                return ckpt(f"layers.{i}.attention." + key)

            _, h, s, _, _, _ = fixtures(w, gold["attention_input"], args.positions)
            for j, pos in enumerate(args.positions):
                print("mixer", i, "position", pos)
                layer.stage.reset(h[j], s[j])
                res = flat(mesh, 9, gold["input"][pos], dtype=dtype)
                out = flat(mesh, 9, dtype=dtype)
                if args.control:
                    assert layer.stage.compact
                    layer.wide.retain_mode = 0
                    layer.stage.defer_w2 = False
                    layer.stage.early_qk = 0
                    layer.stage.parallel_gains = 0
                    layer.stage.early_gate = layer.stage.pipelined = False
                    base, x0, y0 = layer.bind(b, 0, res, out)
                    base()
                    expected = snapshot(layer.stage, x0, y0, out)
                    layer.stage.reset(h[j], s[j])
                    layer.stage.early_gate = args.early_gate
                    layer.stage.pipelined = args.pipelined
                layer.wide.retain_mode = args.wide_retain
                layer.stage.parallel_gains = args.parallel_gains
                layer.stage.defer_w2 = args.defer_w2
                layer.stage.early_qk = args.early_qk if args.early_qk and replicas else 0
                layer.stage.readout_mode = args.gdp_readout | (4 if args.register_solve else 0)
                op, x, update = layer.bind(b, 0, res, out)
                op()
                if tp_decode():
                    check_ffn_tp(b.sites[0][0], update, 1, label="GDP")
                good &= bool(check("normalized", x, gold["attention_input"][pos]))
                good &= bool(check("update", update, gold["attention_output"][pos]))
                good &= bool(check("output", out, gold["post_attention"][pos]))
                if args.control:
                    actual = snapshot(layer.stage, x, update, out)
                    mismatches = {
                        key: int(torch.count_nonzero(actual[key] != v))
                        for key, v in expected.items()
                        if not torch.equal(actual[key], v)
                    }
                    print("differing bytes vs compact", mismatches, flush=True)
                    good &= not mismatches
                if not good:
                    break
            if not good:
                break
            other, _, _ = layer.bind(b, 1, res, out)
            us = traced_us(mesh, lambda: (op(), other()), group=8) / 2
            print(f"mixer {i} {us:.3f} us")
            if args.profile:
                for rank, t in enumerate(ttnn.get_device_tensors(timer)):
                    a = ring.tile_rows_to_flat(ttnn.to_torch(t), 2048).view(torch.int32)
                    print(
                        "rank",
                        rank,
                        "cumulative entry up GDP TP us",
                        [round(x, 3) for x in ((a[1:5] - a[0]).float() / 1350).tolist()],
                    )
                    print("rank", rank, "TP receipt to residual us", round(float(a[5] - a[4]) / 1350, 3))
                    if args.bank_profile:
                        n = 4 + int(args.split_values)
                        finishes = ((a[16 : 16 * (8 * n + 1) : 16] - a[0]).float() / 1350).view(8, n)
                        print("rank", rank, "last column per bank us", [round(float(t), 1) for t in finishes.amax(1)])
                        if layer.protect_v:
                            high = torch.arange(n)[None, :] == torch.tensor(VALUE_SLOTS)[:, None]
                            high[:, 4:] = True
                            print(
                                "  BF16 and BFP8_B min/max us",
                                [
                                    [round(float(v.min()), 1), round(float(v.max()), 1)]
                                    for v in (finishes[high], finishes[~high])
                                ],
                            )
    finally:
        ttnn.close_mesh_device(mesh)
    assert good


if __name__ == "__main__":
    main()
