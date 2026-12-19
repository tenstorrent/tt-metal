# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device-only MoE diagnostic for the FP32 outer-factor and two-term input experiments."""

import argparse
import itertools
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ..platform_probe import traced_us
from ..roofline import VISITS
from .dot_probe import describe
from .probe import cpu_packed, program, stats, upload, validate_grid
from .program import pack
from .scaled import factor_tile, inner_weights


def scaled_pack(ckpt, index):
    prefix = f"layers.{index}.mlp."
    w = {"mlp.gate." + k: ckpt.tensor(prefix + "gate." + k) for k in ("weight", "bias")}
    weights, factors = inner_weights(ckpt, index)
    w.update(weights)
    return [pack(w, r) for r in range(4)], factors


def phase_times(timing, flags):
    # Each rank has a single clock. Refer to the last worker entering
    # this stage so the independent upload of X is excluded.
    delta = ((timing - timing[:, :1, :1] + 2**31) % 2**32 - 2**31).float() / 1350
    delta -= delta[:, :, 0].amax(1).view(-1, 1, 1)
    last = delta.amax(1).median(0).values
    coordinator = delta[:, 0].median(0).values
    route = coordinator[4] - coordinator[3]
    prefix = delta[:, :, 7].amin(1).median()
    if {"TANDEM", "TWIN"}.intersection(flags):
        split_end = 45 if "TWIN" in flags else 36
        parts = delta[:, 27:split_end, [128, 65, 6, 66]].amax(1).median(0).values
        print(f"split us gate {parts[0]:.2f} up {parts[1]:.2f} SiTU {parts[2]:.2f} W2 {parts[3]:.2f}", flush=True)
        last[65] = max(parts[0], last[65])
    if "FOLD_BOTH" in flags:
        first = 27 if "FOLD_BLEND" in flags else 0
        last[65] = torch.maximum(delta[:, :, 65].amax(1), delta[:, first:, 128].amax(1)).median()
    if "PUSH" in flags:
        dispatched = [0, 1, 2, 6, 7, 5] if "SIX" in flags else [0, 1, 2, 6, 7]
        workers = [i for i in range(72) if i // 9 in dispatched]
        elapsed = delta[:, workers, 56] - delta[:, workers, 6]
        tail = delta[:, :, 8] - delta[:, :, 57]
        print(
            f"exchange us send median {elapsed.median():.2f} max {elapsed.max():.2f}"
            f" tail median {tail.median():.2f} max {tail.max():.2f}",
            flush=True,
        )
    print(
        f"last arrivals us top8 duration {route:.2f} scheduled {last[5]:.2f} W13 {last[65]:.2f}"
        f" SiTU {last[6]:.2f} W2 {last[66]:.2f} prefix {prefix:.2f} gate ready {last[8]:.2f} result {last[55]:.2f}",
        flush=True,
    )


def wave_times(timing, selected, flags):
    # All participating workers use the same timestamp counter per rank.
    delta = ((timing - timing[:, :1, :1] + 2**31) % 2**32 - 2**31).float() / 1350
    delta -= delta[:, :, 0].amax(1).view(-1, 1, 1)
    start = delta[:, :, 5].amax(1)
    waves = []
    for i in range((selected + 7) // 8):
        active = 9 * min(8, selected - 8 * i)
        gate = delta[:, :active, 65 + 3 * i].amax(1)
        if active > 27 and {"TANDEM", "TWIN"}.intersection(flags):
            split_end = min(active, 45 if "TWIN" in flags else 36)
            gate = torch.maximum(gate, delta[:, 27:split_end, 128 + i].amax(1))
        if "FOLD_BOTH" in flags:
            first = 27 if "FOLD_BLEND" in flags else 0
            if active > first:
                gate = torch.maximum(gate, delta[:, first:active, 128 + i].amax(1))
        ready = delta[:, :, 6 + 3 * i].amax(1)
        barrier = delta[:, :, 7 + 3 * i].amax(1)
        done = delta[:, :, 8 + 3 * i].amax(1)
        down = delta[:, :, 66 + 3 * i].amax(1)
        waves.append(torch.stack((gate - start, ready - gate, barrier - ready, done - barrier, down - start)))
        start = done
    mean = torch.stack(waves).mean(0).median(1).values.tolist()
    result = delta[:, :, 55].amax(1).median().item()
    print(
        f"experts {selected} waves {len(waves)} mean us W13 {mean[0]:.2f} SiTU {mean[1]:.2f}"
        f" barrier {mean[2]:.2f} gather {mean[3]:.2f} W2 from start {mean[4]:.2f} result {result:.2f}",
        flush=True,
    )


def sign_w13(tiles):
    """Negate the second and fourth 576-channel quarters before upload."""
    assert tiles.shape[-2:] == (2304, 32)
    tiles.view(-1, 4, 576, 32)[:, 1::2].neg_()


def offset_ppm(values, reference):
    diff = values.double() - reference.double()
    return float(1e6 * diff.mean() / reference.double().square().mean().sqrt())


def check(
    mesh,
    root,
    ckpt,
    visit,
    modes,
    variants,
    precise_situ=False,
    precise_norm=False,
    batches=(1, 16),
    planes=1,
    route_planes=1,
    fine_a=False,
    route_sum=False,
    expert_sum=0,
    mask_low=False,
    parts=(),
    signed_w13=False,
    fold=False,
    signed_down=False,
):
    g = torch.load(root / f"layer_{visit:02d}.pt", weights_only=True)
    packed, factors = scaled_pack(ckpt, VISITS[visit])
    router, bias = packed[0][:2]
    coeff = factor_tile(factors)
    packed_router = router
    if route_planes == 8:
        from .planes import expand

        packed_router = expand(router.transpose(-1, -2).reshape(128, 2304), route_planes)
    weights = [upload(mesh, packed_router), upload(mesh, bias)]
    for column in (2, 3):
        values = torch.cat([p[column] for p in packed])
        if signed_w13 and column == 2:
            sign_w13(values)
        if signed_down and column == 3:
            values.view(4, -1)[1::2].neg_()
        weights.append(upload(mesh, values, shard=True))
    weights.append(upload(mesh, coeff))
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([144, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    x = g["mlp_input"][:16]
    hi = x.bfloat16().float()
    lo = (x - hi).bfloat16().float()

    sweep = [(code.startswith("F"), int(code[-1])) for code in parts] or [(fine_a, expert_sum)]
    for mode, (fine_a, expert_sum) in itertools.product(modes, sweep):
        if planes == 8:
            print("precision", int(fine_a), expert_sum, flush=True)
        low_x = "X" in mode
        packed_x = torch.cat([hi, lo if low_x else torch.zeros_like(hi)]).bfloat16()
        tensors = [upload(mesh, packed_x), *weights, out]
        true_x = hi + lo if low_x else hi
        scores = (true_x @ router.float()).transpose(0, 1).flatten(1).sigmoid()
        ids = (scores + bias[:, 0].flatten()).topk(8).indices
        assert torch.equal(ids.sort(1).values, g["router_ids"][:16].sort(1).values)
        scale = scores.gather(1, ids)
        scale = scale / scale.sum(1, keepdim=True) * 8
        expected = cpu_packed(packed, true_x, ids, scale, factors=factors, low_a="A" in mode, fine_a=fine_a)
        previous = {}
        for rows in batches:
            baseline = None
            for version in variants:
                flags = () if version == "base" else tuple(version.split("+"))
                if fold:
                    flags = (*flags, "FOLD")
                if signed_w13:
                    flags = (*flags, "SIGNED_W13")
                if precise_situ:
                    flags = (*flags, "SITU")
                if precise_norm:
                    flags = (*flags, "NORM")
                print("visit", visit, "mode", mode, "rows", rows, "version", version, flush=True)
                desc = program(
                    tensors,
                    rows,
                    3,
                    early=len(variants) > 1,
                    precision=mode.replace("S", ""),
                    diagnostic=flags,
                    planes=planes,
                    fine_a=fine_a,
                    route_sum=route_sum,
                    expert_sum=expert_sum,
                    mask_low=mask_low,
                )
                us = traced_us(mesh, lambda: ttnn.generic_op(tensors, desc), repeats=16)
                data = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
                partials = data[:, :72].transpose(1, 2).reshape(4, 32, 2304)[:, :rows]
                if signed_down:
                    # Undo each odd rank's sign before applying the same
                    # comparisons. Negation preserves payload equality
                    # even for the sign bit of zero.
                    partials[1::2].neg_()
                records = data[:, 72:].reshape(4, 72, 2, 16, 2, 16).transpose(3, 4).reshape(4, 72, 64, 16)
                record = records[:, 0, 16 : 16 + rows]
                timing = records.flatten(2).view(torch.int32)[:, :, 768:].long()
                spent = ((timing[:, :, 55] - timing[:, :, 0]) % 2**32).median().item() / 1350
                dev_ids = record[:, :, :8].view(torch.int32).long()
                dev_scale = record[:, :, 8:]
                delta = float((dev_scale - scale[:rows]).abs().max())
                result = (partials[0] + partials[1]) + (partials[2] + partials[3])
                err, gain = stats(result, g["moe"][:rows])
                rank, _ = stats(partials, expected[:, :rows])
                print(
                    f"trace {us:.2f} us stage {spent:.2f} us rel {err:.7g} gain {gain:.7g} rank {rank:.7g} route {delta:.7g}",
                    flush=True,
                )
                assert torch.equal(dev_ids, ids[:rows].expand_as(dev_ids))
                assert delta < 0.005
                assert err < 0.015 and abs(gain - 1) < 0.005 and rank < 0.007
                if baseline is None and planes == 8:
                    matched = cpu_packed(
                        packed, true_x[:rows], dev_ids[0], dev_scale[0], factors=factors, low_a=True, fine_a=fine_a
                    )
                    isolated, isolated_gain = stats(partials, matched)
                    print(f"device-route rank {isolated:.7g} gain {isolated_gain:.7g}", flush=True)
                    print(
                        "mean/RMS ppm",
                        offset_ppm(result, g["moe"][:rows]),
                        "device-route",
                        offset_ppm(partials, matched),
                        flush=True,
                    )
                    print(
                        "ppm relative/gain/orthogonal",
                        describe(result, g["moe"][:rows].double()),
                        "device-route",
                        describe(partials, matched.double()),
                        flush=True,
                    )
                if rows == 1:
                    phase_times(timing, flags)
                else:
                    if fold:
                        slots = int(((dev_ids[0].flatten().bincount() + 2) // 3).sum())
                    else:
                        slots = dev_ids[0].unique().numel()
                    wave_times(timing, slots, flags)
                if baseline is None:
                    baseline = (partials, record)
                else:
                    # Compare raw FP32 payloads, including the sign of zeros.
                    assert torch.equal(partials.view(torch.int32), baseline[0].view(torch.int32))
                    assert torch.equal(record.view(torch.int32), baseline[1].view(torch.int32))
                if version in previous:
                    first, old_partial, old_record = previous[version]
                    torch.testing.assert_close(first, result[:1], rtol=0, atol=0)
                    overlap = min(rows, old_partial.shape[1])
                    assert torch.equal(
                        old_partial[:, :overlap].view(torch.int32), partials[:, :overlap].view(torch.int32)
                    )
                    assert torch.equal(old_record[:, :overlap].view(torch.int32), record[:, :overlap].view(torch.int32))
                previous[version] = result[:1], partials, record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visits", nargs="+", type=int, default=[0, 5, 18, 23, 47])
    ap.add_argument("--batches", nargs="+", type=int, choices=range(1, 17), default=[1, 16])
    ap.add_argument("--planes", type=int, choices=(1, 8), default=1)
    ap.add_argument("--route-planes", type=int, choices=(1, 8), default=1)
    ap.add_argument("--fine-a", action="store_true")
    ap.add_argument("--route-sum", action="store_true")
    ap.add_argument("--mask-low", action="store_true")
    ap.add_argument("--expert-sum", type=int, choices=(0, 1, 2, 3), default=0)
    ap.add_argument(
        "--parts",
        nargs="+",
        choices=("0", "1", "2", "3", "F0", "F1", "F2", "F3"),
        default=(),
        help="Sweep expert sum modes on the same weights, prefix F for --fine-a",
    )
    ap.add_argument("--precise-situ", action="store_true")
    ap.add_argument("--precise-norm", action="store_true")
    ap.add_argument("--modes", nargs="+", choices=["S", "A", "X", "XA"], default=["S", "A", "X", "XA"])
    ap.add_argument(
        "--compare",
        nargs="+",
        default=[],
        help="Compare + separated diagnostics to the early dual-reader baseline, e.g. PUSH PUSH+ROUTE",
    )
    ap.add_argument("--signed-w13", action="store_true")
    ap.add_argument("--fold", action="store_true")
    ap.add_argument("--also-cache", action="store_true", help="Check cached B1 pairs and 128-byte lines")
    ap.add_argument(
        "--signed-down", action="store_true", help="Negate W2 and invert partials on odd tensor-parallel ranks"
    )
    ap.add_argument("--also-pairs", action="store_true", help="Compare the ordered gate pairs and row transfers too")
    ap.add_argument(
        "--also-ordered",
        action="store_true",
        help="Measure independent ordered expert controls before each folded visit",
    )
    args = ap.parse_args()
    if args.fold and (args.planes != 8 or args.mask_low or args.parts or args.fine_a or args.expert_sum):
        ap.error("--fold requires ordinary high-only expert masks")
    if args.also_cache and (not args.also_ordered or set(args.batches) != {1}):
        ap.error("--also-cache requires --also-ordered --batches 1")
    if args.also_pairs and not args.also_ordered:
        ap.error("--also-pairs requires --also-ordered")
    if args.also_ordered and not (
        args.fold
        and args.precise_situ
        and args.precise_norm
        and args.route_sum
        and args.route_planes == 8
        and args.modes == ["XA"]
    ):
        ap.error("--also-ordered needs folded XA with corrected SiTU, norm, eight router planes and four router sums")
    if args.signed_w13 and not all(int(v[-1]) in (2, 3) for v in args.parts or (str(args.expert_sum),)):
        ap.error("--signed-w13 requires W13 quarters in sum mode 2 or 3")
    if args.parts and (args.expert_sum or args.fine_a or args.planes != 8 or args.modes != ["XA"]):
        ap.error("Use --parts with --planes 8 --modes XA and omit --fine-a and --expert-sum")
    for version in args.compare:
        flags = set(version.split("+"))
        if {"FOLD_PAIR", "FOLD_ACT"}.intersection(flags) and not args.fold:
            ap.error("FOLD_PAIR and FOLD_ACT require --fold")
        allowed = {"ROUTE", "SINGLE", "BLOCK", "GROUP", "FOLD_PAIR", "FOLD_ACT"}
        if "FOLD_BOTH" in flags:
            if not (args.fold and "FOLD_PAIR" in flags) or {"FOLD_BURST", "FOLD_PUSH"}.intersection(flags):
                ap.error("FOLD_BOTH requires folded pairs without FOLD_BURST or FOLD_PUSH")
            allowed.update({"FOLD_BOTH", "FOLD_BLEND"})
        if {"FOLD_ONE", "ONE_SEND", "ONE_SPLIT"}.intersection(flags):
            need = {"FOLD_PAIR", "FOLD_ACT", "FOLD_ONE", "SINGLE"}
            blocked = {"PUSH", "ROWSEND", "FORWARD", "RELAY", "ROWCAST", "COLUMNSEND", "FOLD_LINE", "FOLD_FAN"}
            if (
                set(args.batches) != {1}
                or not args.fold
                or not need.issubset(flags)
                or blocked.intersection(flags)
                or {"ONE_SPLIT", "ONE_SEND"}.issubset(flags)
            ):
                ap.error("FOLD_ONE needs direct B1 exchange and FOLD_ACT")
            allowed.update({"FOLD_ONE", "ONE_SEND", "ONE_SPLIT"})
        if {"FOLD_KEEP", "FOLD_MATES"}.intersection(flags):
            need = {"FOLD_PAIR", "FOLD_ACT", "ROWSEND", "SINGLE", "BLOCK", "GROUP"}
            unsafe = {"FOLD_BOTH", "FOLD_BURST", "W2", "PUSH", "FORWARD", "RELAY", "ROWCAST", "COLUMNSEND"}
            if not args.fold or not need.issubset(flags) or unsafe.intersection(flags):
                ap.error("Repeated expert weights require the ordinary grouped row-send path")
            allowed.update({"FOLD_KEEP", "FOLD_MATES"})
        if "FOLD_JOIN" in flags:
            if not args.fold or "FOLD_PAIR" not in flags or "PUSH" in flags:
                ap.error("FOLD_JOIN needs complete folded waves")
            allowed.update({"FOLD_JOIN", "FOLD_OVERLAP"})
        if "FOLD_OVERLAP" in flags and "FOLD_JOIN" not in flags:
            ap.error("FOLD_OVERLAP requires FOLD_JOIN")
        if "FOLD_BLEND" in flags and "FOLD_BOTH" not in flags:
            ap.error("FOLD_BLEND requires FOLD_BOTH")
        if "FOLD_SHORT" in flags:
            if not (args.fold and args.precise_situ and "SINGLE" in flags):
                ap.error("FOLD_SHORT requires --fold, SINGLE and --precise-situ")
            allowed.update({"FOLD_SHORT", "FOLD_GLU"})
        if "FOLD_GLU" in flags and "FOLD_SHORT" not in flags:
            ap.error("FOLD_GLU requires FOLD_SHORT")
        if "FOLD_LINE" in flags:
            if (
                not args.fold
                or "FOLD_PAIR" not in flags
                or flags.intersection({"FOLD_ACT", "FORWARD", "ROWCAST", "RELAY", "PACKET"})
                or {"FOLD_PUSH", "ROWSEND"}.issubset(flags)
            ):
                ap.error("FOLD_LINE requires unexpanded folded pairs with direct or row unicast")
            if "FOLD_FAN" in flags and {"PUSH", "ROWSEND"}.intersection(flags):
                ap.error("FOLD_FAN cannot be combined with PUSH or ROWSEND")
            allowed.update({"FOLD_LINE", "ROWSEND", "FOLD_SLOT", "FOLD_FAN"})
        if {"FOLD_SLOT", "FOLD_FAN"}.intersection(flags) and "FOLD_LINE" not in flags:
            ap.error("FOLD_SLOT and FOLD_FAN require FOLD_LINE")
        if "FOLD_BURST" in flags and not (args.fold and "FOLD_PAIR" in flags):
            ap.error("FOLD_BURST needs --fold and FOLD_PAIR")
        if "FOLD_ROLL" in flags and "FOLD_BURST" not in flags:
            ap.error("FOLD_ROLL needs FOLD_BURST")
        if "FOLD_PAIR" in flags:
            allowed.update({"FOLD_BURST", "FOLD_ROLL", "W2"})
        if "FOLD_PUSH" in flags:
            if (
                not args.fold
                or set(args.batches) != {1}
                or not {"PUSH", "FOLD_PAIR"}.issubset(flags)
                or "FOLD_ACT" in flags
            ):
                ap.error("FOLD_PUSH requires --fold --batches 1 and PUSH+FOLD_PAIR without FOLD_ACT")
            allowed.update({"PUSH", "FOLD_PUSH", "SPLIT", "SIX", "SEVEN", "PACKET"})
        if {"FOLD_ACT", "FOLD_PAIR"}.issubset(flags):
            allowed.update({"ROWCAST", "ROWSEND", "RELAY"})
        if args.fold and flags - allowed:
            ap.error("Folded projections require a supported ordered exchange")
        if "GROUP" in flags and not (args.route_sum and args.route_planes == 8 and "BLOCK" in flags):
            ap.error("GROUP needs BLOCK, --route-sum and --route-planes 8")
        modifiers = flags & {"SIX", "SPLIT", "SEVEN"}
        if "PACKET" in flags and "PUSH" not in flags:
            ap.error("PACKET requires PUSH")
        if modifiers and ("PUSH" not in flags or len(modifiers) > 1):
            ap.error("SIX, SPLIT and SEVEN each require PUSH and are mutually exclusive")
        if "SINGLE" in flags and not args.precise_situ:
            ap.error("SINGLE requires --precise-situ")
        exchanges = {"RELAY", "ROWCAST", "ROWSEND"}
        if len(flags & exchanges) > 1:
            ap.error("Select only one of RELAY, ROWCAST and ROWSEND")
        if "FORWARD" in flags and not flags.intersection({"ROWCAST", "ROWSEND"}):
            ap.error("FORWARD requires either ROWCAST or ROWSEND")
        if "COLUMNSEND" in flags and "FORWARD" not in flags:
            ap.error("COLUMNSEND requires FORWARD")
        exchanges.update({"FORWARD", "COLUMNSEND"})
        if {"AHEAD", "CACHE"}.intersection(flags) and args.planes != 8:
            ap.error("AHEAD and CACHE require --planes 8")
        if {"MASK_BATCH", "WIDE_LOAD"}.intersection(flags) and "WEIGHT_MASK" not in flags:
            ap.error("MASK_BATCH and WIDE_LOAD require WEIGHT_MASK")
        if "DIRECT_LOW" in flags and (
            "WEIGHT_MASK" not in flags or args.mask_low or "SEPARATE_LOW" in flags or args.expert_sum or args.parts
        ):
            ap.error("DIRECT_LOW needs ordinary high masks and four free matrix destinations")
        if "FIRST_LOW" in flags and "SEPARATE_LOW" not in flags:
            ap.error("FIRST_LOW requires SEPARATE_LOW")
        if "SEPARATE_LOW" in flags and ("WEIGHT_MASK" not in flags or args.mask_low):
            ap.error("SEPARATE_LOW requires WEIGHT_MASK with high masks only")
        if "WEIGHT_MASK" in flags and (
            not (args.mask_low or "SEPARATE_LOW" in flags or "DIRECT_LOW" in flags)
            or args.planes != 8
            or args.fine_a
            or any(v.startswith("F") for v in args.parts)
            or not {"CACHE", "AHEAD"}.issubset(flags)
        ):
            ap.error("WEIGHT_MASK requires --planes 8, CACHE+AHEAD, and --mask-low, SEPARATE_LOW or DIRECT_LOW")
        if "ORDER_PAIR" in flags and (
            not {"FIRST_LOW", "DIRECT_LOW"}.intersection(flags)
            or "WIDE_LOAD" not in flags
            or {"MASK_BATCH", "W13", "PUSH"}.intersection(flags)
            or args.parts
            or args.expert_sum
            or args.fold
        ):
            ap.error("ORDER_PAIR needs direct or first low terms with wide loads")
        readers = {"TANDEM", "TWIN"}
        if len(flags & readers) > 1:
            ap.error("Select only one of TANDEM and TWIN")
        if (
            flags
            - exchanges
            - readers
            - {
                "WEIGHT_MASK",
                "MASK_BATCH",
                "WIDE_LOAD",
                "FOLD_PAIR",
                "FOLD_ACT",
                "FOLD_PUSH",
                "FOLD_BURST",
                "FOLD_ROLL",
                "FOLD_BOTH",
                "FOLD_BLEND",
                "FOLD_JOIN",
                "FOLD_OVERLAP",
                "FOLD_ONE",
                "ONE_SEND",
                "ONE_SPLIT",
                "FOLD_KEEP",
                "FOLD_MATES",
                "FOLD_LINE",
                "FOLD_FAN",
                "FOLD_SLOT",
                "FOLD_SHORT",
                "FOLD_GLU",
                "SEPARATE_LOW",
                "FIRST_LOW",
                "DIRECT_LOW",
                "ORDER_PAIR",
            }
            - {
                "AHEAD",
                "CACHE",
                "PUSH",
                "SIX",
                "SPLIT",
                "SEVEN",
                "PACKET",
                "ROUTE",
                "BLOCK",
                "SINGLE",
                "W13",
                "W2",
                "GROUP",
            }
        ):
            ap.error(f"Unknown diagnostic {version}")
    root = Path(os.environ["TT_METAL_HOME"])
    golden = root / "models/autoports/thinkingmachines_inkling_2_mini/reference/artifacts/micro_fp32"
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), worker_l1_size=1368 * 1024, l1_small_size=24576, trace_region_size=33554432
    )
    try:
        validate_grid(mesh, root)
        prefix = "ROUTE+SINGLE+BLOCK+GROUP+CACHE+AHEAD"
        wide = prefix + "+WEIGHT_MASK+WIDE_LOAD+"
        controls = ["base", prefix, wide + "SEPARATE_LOW", wide + "DIRECT_LOW", wide + "SEPARATE_LOW+FIRST_LOW"]
        if args.also_pairs:
            controls.append(wide + "SEPARATE_LOW+ROWSEND")
            for method in ("DIRECT_LOW", "SEPARATE_LOW+FIRST_LOW"):
                send = wide + method + "+ROWSEND"
                controls.extend((send, send + "+ORDER_PAIR", send + "+ORDER_PAIR+W2"))
        if args.also_cache:
            for term in ("", "+CACHE_PAIR"):
                controls.extend(
                    prefix + term + choice
                    for choice in ("+PUSH", "+CACHE_LINE", "+CACHE_LINE+PUSH", "+CACHE_LINE+PUSH+SPLIT")
                )
            controls.append(prefix + "+CACHE_PAIR")
        print("signed down", args.signed_down, flush=True)
        for visit in args.visits:
            if args.also_ordered:
                # Each arithmetic order has its own bit-exact baseline.
                # Compare every variant, batch prefix, rank and route.
                print("ordered visit", visit, flush=True)
                check(
                    mesh,
                    golden,
                    ckpt,
                    visit,
                    args.modes,
                    controls,
                    signed_down=args.signed_down,
                    precise_situ=True,
                    precise_norm=True,
                    batches=args.batches,
                    planes=8,
                    route_planes=8,
                    route_sum=True,
                )
                print("folded visit", visit, flush=True)
            check(
                mesh,
                golden,
                ckpt,
                visit,
                args.modes,
                ["base", *args.compare],
                args.precise_situ,
                args.precise_norm,
                args.batches,
                args.planes,
                args.route_planes,
                args.fine_a,
                args.route_sum,
                args.expert_sum,
                args.mask_low,
                args.parts,
                args.signed_w13,
                args.fold,
                args.signed_down,
            )
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
