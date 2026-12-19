# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Feed independent fp32 visit inputs to the complete fused decoder on TP4."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ..fabric import Fabric
from ..platform_probe import traced_us
from ..roofline import VISITS
from .program import descriptor
from .variants import cache_planes, float_history, paired_visits, worker_l1_bytes
from .weights import load, put


def allocate(mesh, shape, dtype=ttnn.float32, tile=False):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT if tile else ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )


def stripe_timeline(stats, visit, batch, blocks, variant):
    marks = ttnn.to_torch(ttnn.get_device_tensors(stats)[0]).long()
    ctrl = 18 <= visit < 42
    if ctrl and "INK_CTRL_STAGE" in variant:
        elapsed = ((marks[:, 704:708] - marks[0, 672] + 2**31) % 2**32 - 2**31).float() / 1350
        owners = elapsed.reshape(3, 24, 4)[:, :8, :]
        print(
            "stripe reader",
            visit,
            batch,
            "start/down/ctrl/qkv",
            round(elapsed[:, 0].max().item(), 3),
            round(owners[:, :, 1].max().item(), 3),
            round(elapsed[:, 2].max().item(), 3),
            round(elapsed[:70, 3].max().item(), 3),
        )
    for mlp in (False, True):
        n = blocks + int(mlp and VISITS[visit] % 6 == 0)
        separate = not mlp and (ctrl or VISITS[visit] % 6 == 5)
        split = "INK_STRIPE_ROWS" in variant and not separate and batch >= 8
        groups = 3 if separate or split else 1
        indices = [0, 1, 2, 3] + ([4, 5] if n > 1 else [])
        indices += (list(range(6, 12)) if ctrl else []) + [12, 13, 14, 15]
        ticks = marks[:, 672 + 16 * mlp : 688 + 16 * mlp].reshape(3, 24, 16)
        elapsed = ((ticks - ticks[0, 0, 0] + 2**31) % 2**32 - 2**31).float() / 1350
        latest = []
        for i in indices:
            active = elapsed[:groups, : 8 if i in (7, 8) else 24, i] if i < 14 else elapsed[:, :, i]
            latest.append(active.max().item())
        times = dict(zip(indices[1:], (round(b - a, 3) for a, b in zip(latest, latest[1:]))))
        print("stripe phases", visit, batch, "mlp" if mlp else "front", round(latest[-1] - latest[0], 3), times)
        if "INK_STRIPE_CLOCK" in variant and ctrl:
            pack = marks[:, 708 + 16 * mlp : 722 + 16 * mlp].reshape(3, 24, 14)[:groups]
            elapsed = ((pack - ticks[0, 0, 0] + 2**31) % 2**32 - 2**31).float() / 1350
            latest = elapsed.amax(dim=(0, 1))
            times = [round(t, 3) for t in latest.diff().tolist()]
            print("stripe pack", visit, batch, "mlp" if mlp else "front", times)


def decode_words(words, visit, variant):
    # Each worker records its own stripe, two FP32 terms, final QKV
    # and pre-TP WO. The first 24 also export one context tile each.
    groups = 3 if 18 <= visit < 42 or VISITS[visit] % 6 == 5 else 1
    stripe = words[:, : 24 * groups, 1024:1120].contiguous().view(torch.int16)
    qkv = words[:, :70, 1120:1152].view(torch.float32)
    raw = words[:, :70, 1152:1408].view(torch.float32).reshape(4, 70, 4, 4, 16)
    if "INK_FOLD_QKV" in variant:
        a, b, c, d = raw.unbind(3)
        pair = torch.sub if "INK_QKV_SIGNS" in variant else torch.add
        terms = pair(a, b) + pair(c, d)
    else:
        terms = raw[:, :, :, 0]
    high, low = terms.reshape(4, 70, 2, 32).unbind(2)
    if "INK_HALF_QKV" in variant:
        high = high * 2**-21
        low = low * (2**-28 if "INK_SIX_QKV" in variant else 2**-31)
    context = words[:, :24, 1408:1472].reshape(4, 24, 4, 16)[..., :8].contiguous().view(torch.int16)
    wo = words[:, :, 1472:1504].view(torch.float32)
    return dict(stripe=stripe, high=high, low=low, qkv=qkv, context=context, wo=wo)


def compare_words(reference, current, visit):
    if not reference:
        reference.update(current)
    for name, tensor in current.items():
        original = reference[name]
        changed = tensor != original
        if tensor.is_floating_point():
            changed = tensor.view(torch.int32) != original.view(torch.int32)
        counts = changed.flatten(1).sum(1).tolist()
        locations = changed.nonzero()[:3].tolist()
        print("qkv_words", visit, name, "changed per rank", counts, "first", locations, flush=True)
    torch.testing.assert_close(current["high"] + current["low"], current["qkv"], atol=0, rtol=0)
    for name, tensor in current.items():
        torch.testing.assert_close(tensor, reference[name], atol=0, rtol=0, msg=lambda err: f"{name} {err}")


def check(fabric, weights, golden, visit, variant=(), *, stripe_profile=False, qkv_words=None):
    mesh = fabric.mesh
    batch = fabric.valid_rows
    chunk = batch > 1

    def oracle(v):
        return torch.load(golden / f"layer_{v:02d}.pt", weights_only=True, map_location="cpu")

    d = oracle(visit)
    states = [put(mesh, t[:batch]) for t in (*d["blocks"].unbind(1), d["input"])]
    prior = []
    if 18 <= visit < 42:
        prev = oracle(17 if visit < 30 else 29)
        prior = [put(mesh, t[:batch]) for t in (prev["blocks"][:, -1], prev["output"])]
    pos = torch.full((1, 16), -1, dtype=torch.int32)
    pos[0, :batch] = torch.arange(batch)
    positions = put(mesh, pos)
    pages = put(mesh, torch.zeros(1, 16, dtype=torch.int32))
    cache = [
        allocate(mesh, [12, 128], ttnn.float32 if float_history(variant) else ttnn.bfloat16),
        allocate(mesh, [cache_planes(variant, visit), 128, 128], ttnn.bfloat16, True),
        allocate(mesh, [3, 2304]),
        allocate(mesh, [3, 2304]),
    ]
    residual = allocate(mesh, [batch, 2304])
    output = allocate(mesh, [batch, 2304])
    tensors, program = descriptor(
        fabric, visit, weights, states, prior, positions, pages, cache, residual, output, chunk=chunk, variant=variant
    )
    print("launch", visit, batch)

    def run():
        return ttnn.generic_op(tensors, program)

    run()
    ttnn.synchronize_device(mesh)
    print("finished", visit, batch)
    if qkv_words is not None:
        required = {
            "INK_STRIPE",
            "INK_PULL_STRIPES",
            "INK_STRIPE_LINEAR",
            "INK_LOCAL_QKV",
            "INK_LOW_QKV",
            "INKLING_LOW_WO",
        }
        if batch != 1 or not required.issubset(variant):
            raise ValueError("Word capture requires B1 linear, pulled stripes and corrected local QKV and WO")
        initial = [torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(dev)]) for dev in (residual, output)]
        stats = allocate(mesh, [72, 2048], ttnn.uint32)
        traced, measured = descriptor(
            fabric,
            visit,
            weights,
            states,
            prior,
            positions,
            pages,
            cache,
            residual,
            output,
            chunk=chunk,
            stats=stats,
            variant=(*variant, "INK_QKV_WORDS"),
        )
        ttnn.generic_op(traced, measured)
        ttnn.synchronize_device(mesh)
        words = torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(stats)])
        compare_words(qkv_words, decode_words(words, visit, variant), visit)
        for dev, first in zip((residual, output), initial):
            for t, expected in zip(ttnn.get_device_tensors(dev), first):
                torch.testing.assert_close(ttnn.to_torch(t), expected, atol=0, rtol=0)
    samples = []
    for name, dev in (("residual", residual), ("output", output)):
        expect = d[name][:batch]
        actual = torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(dev)])
        samples.append(actual[0])
        err = (actual - expect).norm(dim=(1, 2)) / expect.norm()
        gain = (actual * expect).sum(dim=(1, 2)) / expect.square().sum()
        print(
            name,
            "relative",
            err.tolist(),
            "gain",
            gain.tolist(),
            "first",
            actual[0, 0, :4].tolist(),
            expect[0, :4].tolist(),
        )
        assert torch.equal(actual, actual[:1].expand_as(actual))
        assert err.max() < (0.02 if name == "residual" else 0.1)
    us = traced_us(mesh, run, repeats=16)
    print("timing", visit, batch, us)
    for name, dev, first in zip(("residual", "output"), (residual, output), samples):
        for t in ttnn.get_device_tensors(dev):
            torch.testing.assert_close(ttnn.to_torch(t), first, atol=0, rtol=0)
    if stripe_profile:
        if "INK_STRIPE" not in variant:
            raise ValueError("Stripe profiling requires INK_STRIPE")
        stats = allocate(mesh, [72, 1024], ttnn.uint32)
        traced, measured = descriptor(
            fabric,
            visit,
            weights,
            states,
            prior,
            positions,
            pages,
            cache,
            residual,
            output,
            chunk=chunk,
            stats=stats,
            variant=(*variant, "INK_STRIPE_PROFILE"),
        )
        ttnn.generic_op(traced, measured)
        ttnn.synchronize_device(mesh)
        for dev, first in zip((residual, output), samples):
            for t in ttnn.get_device_tensors(dev):
                torch.testing.assert_close(ttnn.to_torch(t), first, atol=0, rtol=0)
        stripe_timeline(stats, visit, batch, len(states), variant)
    return samples


def comparisons(args):
    trials = [(candidate, ()) for candidate in args.compare]
    if args.controller_replay:
        # A different inlining decision in attention can change the
        # compiler's choice of SFPU replay slots before the second gate.
        # Exercise both the silent drift and stuck matmul configurations.
        required = {
            "INK_CTRL_SFPU",
            "INK_CTRL_SHORT",
            "INK_LOCAL_CTRL",
            "INK_FOLD_QKV",
            "INK_HEAD_CACHE",
            "INK_TINY_HEADS",
        }
        if (
            not required.issubset(args.variant)
            or args.batches != [1]
            or 18 not in args.visits
            or "INK_CTRL_UP_INPUT" in args.variant
            or not args.qkv_words
        ):
            raise ValueError(
                "Controller replay needs B1 visit 18, word capture, folded QKV, SFPU gates, cached tiny heads and local weight masks"
            )
        trials.extend(
            [
                (("INK_CTRL_UP_INPUT",), ()),
                ((), ("INK_HEAD_CACHE", "INK_PREFETCH_HEAD_PLANES")),
                (
                    (),
                    (
                        "INK_FOLD_QKV",
                        "INK_QKV_PIPE",
                        "INK_QKV_LOAD",
                        "INK_QKV_PAIR",
                        "INK_EXPAND_UNROLL",
                        "INK_EXPAND_MASK",
                        "INK_EXPAND_LOOP",
                    ),
                ),
            ]
        )
    return trials


def probe_variant(args, visit, batch, candidate=(), omit=()):
    trial = (*(k for k in args.variant if k not in omit), *candidate)
    if args.scheduled or args.half_qkv:
        from .variants import schedule, visit_schedule

        # Width-specific options can be added by either --variant or
        # --compare. Apply the graph schedule to their complete union.
        return visit_schedule(schedule(trial, batch), visit)
    return trial


if __name__ == "__main__":
    from .variants import VARIANTS

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variant",
        nargs="+",
        choices=VARIANTS,
        default=(),
    )
    ap.add_argument(
        "--compare",
        action="append",
        nargs="+",
        choices=VARIANTS,
        default=[],
        help="Repeat to verify several sets of additional options against the same baseline",
    )
    ap.add_argument("--visits", nargs="+", type=int, default=[0, 5, 18, 23, 47])
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 16])
    ap.add_argument("--route-planes", type=int, choices=(1, 2, 4, 8), default=1)
    ap.add_argument("--dense-planes", type=int, choices=(1, 2, 4, 8), default=1)
    ap.add_argument("--half-wo", action="store_true", help="Upload the scaled binary16 WO bank")
    ap.add_argument("--half-qkv", action="store_true", help="Upload scaled QKV and apply the graph schedule")
    ap.add_argument("--scheduled", action="store_true", help="Apply the graph schedule to each batch and visit")
    ap.add_argument(
        "--controller-replay",
        action="store_true",
        help="Regress SFPU gate replay with and without cached tiny heads at B1",
    )
    ap.add_argument("--qkv-words", action="store_true", help="Compare B1 stripes, QKV terms, context and pre-TP WO")
    ap.add_argument("--stripe-profile", action="store_true", help="Check an extra replay with per-stripe phase marks")
    ap.add_argument(
        "--stripe-profile-space",
        action="store_true",
        help="Reserve another 16 KiB for code in unpaired, fixed, resident stripe profiles",
    )
    args = ap.parse_args()
    if args.half_qkv and "INK_HALF_QKV" not in args.variant:
        args.variant = (*args.variant, "INK_HALF_QKV")
    if args.half_wo:
        if "INK_HALF_WO" not in args.variant:
            args.variant = (*args.variant, "INK_HALF_WO")
        from .variants import schedule

        # The isolated probe passes options directly to descriptor.
        # Verify the same weight and activation constraints as the graph.
        for batch in args.batches:
            schedule(args.variant, batch)
    if args.stripe_profile_space and (
        not args.stripe_profile
        or not {"INK_STRIPE", "INK_RESIDENT", "INKLING_FIXED_SPLITS"}.issubset(args.variant)
        or paired_visits(args.variant)
        or float_history(args.variant)
    ):
        ap.error("Extra profile space requires fixed resident stripes and the unpaired history layout")
    trials = comparisons(args)
    torch.set_num_threads(8)
    ckpt = Checkpoint(
        next(
            (Path(os.environ["TT_METAL_HOME"]).parent / "hf/hub").glob(
                "models--thinkingmachines--Inkling-2-Mini/snapshots/*"
            )
        )
    )
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        worker_l1_size=1352 * 1024 if args.stripe_profile_space else worker_l1_bytes(args.variant),
        trace_region_size=33554432,
    )
    try:
        fabrics = [Fabric(mesh, rows) for rows in args.batches]
        for visit in args.visits:
            print("loading", visit)
            weights = load(
                mesh,
                ckpt,
                VISITS[visit],
                scaled="INK_MOE_OUTER" in args.variant,
                paired="INK_LOW_REL" in args.variant,
                signs="INK_TP_SIGNS" in args.variant,
            )
            if args.half_qkv or "INK_QKV_SIGNS" in args.variant:
                from ..packing import projection
                from .planes import half_weights, signed_projection

                params = ckpt.layer(VISITS[visit], experts=None)
                banks = [projection(params, rank) for rank in range(4)]
                if "INK_QKV_SIGNS" in args.variant:
                    banks = [signed_projection(bank) for bank in banks]
                    weights["qkv_signs"] = True
                if args.half_qkv:
                    banks = [half_weights(bank) for bank in banks]
                    weights["half_qkv"] = True
                weights["qkv"] = put(mesh, banks, tile=True)
                if not 6 <= VISITS[visit] < 18:
                    weights["controllers"] = weights["qkv"]
            if args.half_wo:
                from .planes import configure_output_layer

                configure_output_layer(
                    mesh, ckpt.layer(VISITS[visit], experts=None), weights, signs="INK_TP_SIGNS" in args.variant
                )
            if args.route_planes != 1:
                from ..moe.planes import expand

                matrix = ckpt.tensor(f"layers.{VISITS[visit]}.mlp.gate.weight")
                weights["router"] = put(mesh, expand(matrix, args.route_planes), tile=True)
                weights["route_planes"] = args.route_planes
            if args.dense_planes != 1:
                from ..controller.planes import configure_layer

                configure_layer(mesh, ckpt, VISITS[visit], weights, args.dense_planes)
            ttnn.synchronize_device(mesh)
            print("loaded", visit)
            qkv_words = {} if args.qkv_words else None
            samples = [
                check(
                    fabric,
                    weights,
                    golden,
                    visit,
                    probe_variant(args, visit, fabric.valid_rows),
                    stripe_profile=args.stripe_profile,
                    qkv_words=qkv_words,
                )
                for fabric in fabrics
            ]
            for a, b in zip(samples[0], samples[-1]):
                torch.testing.assert_close(a[0], b[0], atol=0, rtol=0)
            for sample in samples[:-1]:
                for left, right in zip(sample, samples[-1]):
                    common = min(len(left), len(right))
                    torch.testing.assert_close(left[:common], right[:common], atol=0, rtol=0)
            for candidate, omit in trials:
                for fabric, original in zip(fabrics, samples):
                    if omit:
                        print("omitting", omit, flush=True)
                    print("comparing", candidate, flush=True)
                    result = check(
                        fabric,
                        weights,
                        golden,
                        visit,
                        probe_variant(args, visit, fabric.valid_rows, candidate, omit),
                        stripe_profile=args.stripe_profile,
                        qkv_words=qkv_words,
                    )
                    for a, b in zip(original, result):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                    print("identical", visit, fabric.valid_rows)
            del weights
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
