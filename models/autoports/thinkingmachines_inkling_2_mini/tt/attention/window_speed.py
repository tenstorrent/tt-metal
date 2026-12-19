# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare K/V expansion by 256-page window with a complete paired control."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from .check_bytes import OPTIONS
from .check_prefill import check
from .control_speed import CONTROL

TILED = (*OPTIONS, "tile", "bias", "fold", "cross")


def compare(mesh, checkpoint, gold, workspace, options, start, valid, *, physical=False, verify_stages=False, visit=5):
    print("window check", start, valid, "physical", physical, options, flush=True)
    args = mesh, checkpoint, gold, visit, start, valid
    common = dict(
        **CONTROL, **options, precise_tau=True, tail=physical, correction_physical=physical, profile=True, repeats=8
    )
    expected = {}
    baseline = check(*args, **common, byte_reference=True, cache_capture=expected)
    if verify_stages:
        reference = {}
        unmodified = dict(common, float_options=TILED, profile=False)
        first = check(*args, **unmodified, byte_reference=True, cache_capture=reference)
        torch.testing.assert_close(baseline, first, rtol=0, atol=0)
        torch.testing.assert_close(expected["cache"], reference["cache"], rtol=0, atol=0)
        print("stages exact", start, valid, physical, flush=True)
    observed = {}
    actual = check(
        *args, **common, byte_kv=True, byte_options=("wide", "pipe"), byte_workspace=workspace, cache_capture=observed
    )
    torch.testing.assert_close(observed["cache"], expected["cache"], rtol=0, atol=0)
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    print("window exact", start, valid, physical, flush=True)


def packed(mesh, checkpoint, gold, workspace, options, *, visit=5):
    from ..wide.segments import controls
    from . import packing
    from .check_prefill import host, upload
    from .prefill import run

    # Sixteen cold segments use identical projection words and distinct
    # final lengths. Every unwritten KV row must retain its poison.
    print("window packed check", flush=True)
    expected = {}
    solo = check(
        mesh,
        checkpoint,
        gold,
        visit,
        0,
        128,
        **CONTROL,
        **options,
        precise_tau=True,
        byte_reference=True,
        cache_capture=expected,
    )
    lengths = (1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128)
    ids = torch.arange(16, 0, -1, dtype=torch.int32)
    metadata = torch.nn.functional.pad(ids, (0, 16))[None]
    metadata[0, -8:-3] = controls(lengths, 2048, ids)
    metadata[0, -1] = 2048
    page = upload(mesh, metadata, ttnn.int32)
    weights = checkpoint.layer(visit, experts=None)

    def block(rank):
        chunks = [
            packing.injected_projections(gold, weights, rank, list(range(i, i + 32))).transpose(0, 1).reshape(32, -1)
            for i in range(0, 128, 32)
        ]
        return torch.cat(chunks).repeat(16, 1)

    x = upload(mesh, [block(rank) for rank in range(4)], ttnn.float32, ttnn.TILE_LAYOUT)
    coeff = upload(mesh, [packing.coefficients(weights, r, fold=False) for r in range(4)])
    profiles = upload(
        mesh, packing.relative_bank(weights["attn.rel_logits_proj.proj"], paired=True), layout=ttnn.TILE_LAYOUT
    )
    raw = upload(mesh, torch.zeros(17 * 12, 128), ttnn.float32)
    opts = {k: options[k] for k in ("ninth_bit", "offset_kv")}
    poisoned = packing.paged_kv(gold, 0, [0], ids[None], 17, True, True, float_attn=True, byte_kv=True, **opts)
    kv = upload(mesh, poisoned, layout=ttnn.TILE_LAYOUT)

    def output():
        return upload(mesh, torch.full((2048, 768), torch.nan, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)

    out, low = output(), output()
    # The standalone comparator takes an explicit switch. The operator
    # infers the ring format directly from the buffer dtype.
    config = {key: value for key, value in CONTROL.items() if key != "float_ring"}
    assert CONTROL["float_ring"] and raw.dtype == ttnn.float32
    config["low_wo"] = low
    run(
        mesh,
        x,
        coeff,
        raw,
        page,
        kv,
        profiles,
        out,
        start=0,
        valid_rows=2048,
        full=visit % 6 == 5,
        packed=True,
        byte_kv=True,
        byte_workspace=workspace,
        byte_options=("wide", "pipe"),
        precise_tau=True,
        **config,
        **options,
    )
    ttnn.synchronize_device(mesh)
    result = (host(out) + host(low)).transpose(0, 1).reshape(16, 128, -1)
    words = torch.stack(
        [packing.decompress(ttnn.to_torch(shard).contiguous(), **opts) for shard in ttnn.get_device_tensors(kv)]
    )
    assert torch.isnan(words[:, 0]).all()
    for i, n in enumerate(lengths):
        torch.testing.assert_close(result[i, :n], solo[:n], atol=0, rtol=0)
        part = words[:, int(ids[i])]
        torch.testing.assert_close(part[:, :, :n].view(torch.int16), expected["cache"][:, 7, :, :n], atol=0, rtol=0)
        assert torch.isnan(part[:, :, n:]).all()
    print("window packed exact", lengths, flush=True)


def suffixes(mesh, checkpoint, directory, options, failures):
    from . import check_tau

    short = directory.parent / "short"
    gold = torch.load(short / "layer_05.pt", weights_only=True, mmap=True, map_location="cpu")
    for pages in (64, 65, 128, 256, check_tau.edge.PAGES):
        try:
            check_tau.compare(mesh, checkpoint, short, gold, pages, options)
        except AssertionError as failure:
            failures.append(("position", pages, str(failure)))
            print("failed position", pages, str(failure), flush=True)
    for visit in (5, 0):
        data = torch.load(directory / f"layer_{visit:02d}.pt", weights_only=True, mmap=True, map_location="cpu")
        try:
            check_tau.resumed(mesh, checkpoint, data, visit, options, True)
        except AssertionError as failure:
            failures.append(("resumed", visit, str(failure)))
            print("failed resumed", visit, str(failure), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signed", action="store_true")
    parser.add_argument("--eight", action="store_true")
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--physical", action="store_true")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=(
            "row",
            "defer",
            "staged",
            "native",
            "scaled",
            "coeff",
            "keep",
            "ahead_pv",
            "word4",
            "word8",
            "lane4",
            "three",
            "edge",
            "edge4",
            "mass",
            "vector_update",
            "once",
            "share",
            "cache_rows",
            "cache_triples",
            "early_query",
            "early_gate",
        ),
    )
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--sparse", action="store_true")
    parser.add_argument("--finish", action="store_true")
    parser.add_argument("--sliding", action="store_true")
    parser.add_argument("--resumed", action="store_true")
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--verify-stages", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path(os.environ["TT_METAL_HOME"])
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/prefill_34816"
    gold = torch.load(directory / "layer_05.pt", weights_only=True, mmap=True, map_location="cpu")
    options = dict(ninth_bit=not args.eight, offset_kv=not args.signed, float_options=TILED + tuple(args.stages or ()))
    if args.update and "defer" not in options["float_options"]:
        parser.error("--update requires --stages row defer")
    if args.sliding and "once" not in options["float_options"]:
        parser.error("--sliding requires --stages once and a complete tiled path")
    if args.sparse and (
        not args.stages
        or not {"ahead_pv", "defer"}.issubset(args.stages)
        or {"staged", "edge", "three", "edge4"}.intersection(args.stages)
    ):
        parser.error("--sparse starts from separate conversion, ahead_pv and defer")
    if args.finish and (not args.stages or not {"row", "defer"}.issubset(args.stages)):
        parser.error("--finish requires --stages with row, defer")
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    failures = []
    try:
        workspace = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1024, 128, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        if args.update:
            from .control_speed import compare as update_speed

            for visit in (5, 0):
                data = torch.load(directory / f"layer_{visit:02d}.pt", weights_only=True, mmap=True, map_location="cpu")
                update_speed(mesh, ckpt, data, visit, 32768, failures, None, None, update=options["float_options"])
        if args.resumed:
            suffixes(mesh, ckpt, directory, options["float_options"], failures)
        if args.controls:
            from .check_bytes import validate
            from .decode_speed import ALIGNED

            for ninth, offset in ((True, True), (True, False), (False, False)):
                for visit in (5, 0):
                    print("window control", visit, ninth, offset, flush=True)
                    validate(mesh, ckpt, directory.parent, visit, TILED, ALIGNED, failures, False, ninth, offset, True)
        if args.packed:
            try:
                packed(mesh, ckpt, gold, workspace, options)
            except AssertionError as failure:
                failures.append(("packed", str(failure)))
                print("window packed failure", str(failure), flush=True)
            options["packed_trace"] = True
        cases = [(0, 512, False), (32768, 512, False), (32765, 2039, False), (32768, 2048, False)]
        if args.sliding:
            # Exercise cache publication, partial ends and page-index wrap.
            data = torch.load(directory / "layer_00.pt", weights_only=True, mmap=True, map_location="cpu")
            if args.packed:
                try:
                    local = {k: v for k, v in options.items() if k != "packed_trace"}
                    packed(mesh, ckpt, data, workspace, local, visit=0)
                except AssertionError as failure:
                    failures.append(("sliding packed", str(failure)))
                    print("sliding packed failure", str(failure), flush=True)
            for start, valid in ((0, 512), (0, 2048), (32765, 2039), (32768, 2048)):
                try:
                    compare(
                        mesh, ckpt, data, workspace, options, start, valid, verify_stages=args.verify_stages, visit=0
                    )
                except AssertionError as failure:
                    failures.append(("sliding", start, valid, str(failure)))
                    print("sliding failure", start, valid, str(failure), flush=True)
            cases.extend(((0, 2048, False), (30720, 2048, False)))
        if args.physical:
            cases.append((128, 512, True))
        for start, valid, physical in cases:
            try:
                compare(
                    mesh,
                    ckpt,
                    gold,
                    workspace,
                    options,
                    start,
                    valid,
                    physical=physical,
                    verify_stages=args.verify_stages,
                )
            except AssertionError as failure:
                failures.append((start, valid, physical, str(failure)))
                print("window failure", start, valid, physical, str(failure), flush=True)
        if args.sweep or args.sparse or args.finish:
            from .control_speed import compare as compare_speed

            for visit in (5, 0):
                data = torch.load(directory / f"layer_{visit:02d}.pt", weights_only=True, mmap=True, map_location="cpu")
                if args.sweep:
                    compare_speed(mesh, ckpt, data, visit, 32768, failures, None, None, stages=True)
                if args.finish:
                    compare_speed(mesh, ckpt, data, visit, 32768, failures, None, None, finish=options["float_options"])
                if args.sparse:
                    compare_speed(mesh, ckpt, data, visit, 32768, failures, None, None, sparse=options["float_options"])
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    if failures:
        raise AssertionError(failures)


if __name__ == "__main__":
    main()
