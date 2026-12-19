# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Contiguous prefill test at short, unaligned, and long local-window positions."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import torch

import ttnn

from ...reference.model import clip, self_attention
from ...reference.weights import Checkpoint
from ..platform_probe import traced_us
from . import edge, packing, spread
from .packing import coefficients, decode_half, decode_history, history, injected_projections, paged_kv, relative_bank
from .prefill import run
from .work import costs


def upload(mesh, data, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT):
    if isinstance(data, list):
        mapper = ttnn.ShardTensorToMesh(mesh, dim=0)
        data = torch.cat(data)
    else:
        mapper = ttnn.ReplicateTensorToMesh(mesh)
    host = ttnn.from_torch(data.contiguous(), dtype=dtype, layout=layout, mesh_mapper=mapper)
    return ttnn.to_device(host, mesh)


def host(t):
    return torch.stack([ttnn.to_torch(a).float() for a in ttnn.get_device_tensors(t)])


def check(
    mesh,
    checkpoint,
    g,
    visit,
    start,
    valid,
    wide=False,
    audit=False,
    grouped=False,
    profile=False,
    repeats=8,
    fixed=False,
    dynamic=False,
    poly_exp=False,
    low_wo=False,
    low_gate=False,
    fp16_kv=False,
    low_rel=False,
    paired=False,
    precise_history=False,
    float_ring=False,
    dense=False,
    sfpu_exp=False,
    sfpu_cast=False,
    sfpu_shift=False,
    sfpu_accum=False,
    sfpu_masked=False,
    resident=False,
    shared_pages=False,
    fused_exp=False,
    native_pack=False,
    stable_pv=False,
    row_softmax=False,
    twin_pv=False,
    wide_four=False,
    wide_block_k=False,
    split_pages=False,
    fresh=False,
    bias_tiles=False,
    last_position=False,
    edge_pages=edge.PAGES,
    tail=False,
    physical_kv=False,
    correction_physical=False,
    float_attn=False,
    contexts=None,
    direct=(),
    float_options=(),
    precise_tau=False,
    byte_kv=False,
    byte_reference=False,
    ninth_bit=False,
    offset_kv=False,
    byte_options=(),
    byte_workspace=None,
    packed_trace=False,
    cache_capture=None,
):
    print("wide prefill", visit, start, valid, "grouped", grouped, flush=True)
    full = visit % 6 == 5
    w = checkpoint.layer(visit, experts=None)
    if edge_pages != edge.PAGES and not last_position:
        raise ValueError("Shorter aliased prefixes require the final-row fixture")
    if correction_physical:
        assert tail and paired and dynamic and not physical_kv and (byte_kv or byte_reference)
    if last_position:
        assert dynamic and start == edge.ROW and valid == 1
        g = edge.reference(g, w, full, pages=edge_pages)
    length = start + valid
    ids = torch.arange(length) % len(g["q"])
    if length > len(g["q"]) or (tail and not {"rel", "sink"}.issubset(g)):
        # Use a repeated input only when needed. The prefill fixture omits
        # relative and sink projections used by the absolute suffix oracle.
        # Recompute the full physical input, including convolution and masks.
        inputs = [g[k + "_input"][ids] for k in "qkv"]
        g = {}
        self_attention(inputs, w, SimpleNamespace(**checkpoint.config), not full, g)

    measured_start = edge_pages * 128 - 1 if last_position else start
    if tail:
        assert dynamic and full and start == 128 and not last_position
        measured_start = edge.PAGES * 128 - valid
        g = edge.suffix_reference(g, w, valid)
        print("aliased prefix at", measured_start, flush=True)

    def columns(rank):
        tiles = []
        for row in range(start, length, 32):
            rows = list(range(row, min(length, row + 32)))
            tiles.append(injected_projections(g, w, rank, rows).transpose(0, 1).reshape(32, -1))
        return torch.cat(tiles, dim=0)

    rows = ((valid + 31) // 32) * 32
    n_pages = (length + 1023) // 1024 * 8
    page_ids = torch.arange(n_pages, dtype=torch.int32).flip(0)[None]
    projections = [columns(r) for r in range(4)]
    x = upload(mesh, projections, ttnn.float32, ttnn.TILE_LAYOUT)
    coeff = upload(mesh, [coefficients(w, r, fold=not precise_history) for r in range(4)])
    raw = upload(
        mesh,
        [history(g, r, [start], page_ids, n_pages, precise_history, float_ring) for r in range(4)],
        ttnn.float32 if float_ring else ttnn.bfloat16,
    )
    controls = page_ids
    if dynamic:
        logical = edge.page_table(page_ids, pages=edge_pages) if last_position else page_ids
        if tail:
            logical = edge.page_table(page_ids, valid // 128)
        if physical_kv:
            assert tail and not paired
            logical, total = edge.physical_table(page_ids, n_pages, valid // 128)
            print("physical KV pages", logical.unique().numel(), flush=True)
        if correction_physical:
            logical, total = edge.physical_table(page_ids, n_pages, valid // 128)
            print("physical correction pages", logical.unique().numel(), flush=True)
        controls = torch.nn.functional.pad(logical, (0, 16))
        controls[0, -2:] = torch.tensor([measured_start, valid])
    table = upload(mesh, controls, ttnn.int32)
    kv = upload(
        mesh,
        [
            paged_kv(
                g,
                r,
                [start],
                page_ids,
                n_pages,
                fp16_kv,
                paired,
                float_attn=float_attn,
                byte_kv=byte_kv,
                byte_reference=byte_reference,
                ninth_bit=ninth_bit,
                offset_kv=offset_kv,
            )
            for r in range(4)
        ],
        layout=ttnn.TILE_LAYOUT,
    )
    compact = kv
    if physical_kv:
        kv = spread.expand(mesh, compact, n_pages, total, int(page_ids[0, 0]))
    if correction_physical:
        kv = spread.expand(mesh, compact, n_pages, total, int(page_ids[0, 0]), paired=True, byte_kv=byte_kv)
    profiles = upload(mesh, relative_bank(w["attn.rel_logits_proj.proj"], paired=low_rel), layout=ttnn.TILE_LAYOUT)
    out = upload(
        mesh, torch.zeros(rows * (2 if audit or profile else 1), 768, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT
    )

    low_out = (
        upload(mesh, torch.full(tuple(out.shape), torch.nan, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)
        if low_wo
        else None
    )

    capture = None
    if contexts is not None:
        capture = upload(mesh, torch.zeros(rows, 768), ttnn.float32, ttnn.TILE_LAYOUT)

    def launch():
        return run(
            mesh,
            x,
            coeff,
            raw,
            table,
            kv,
            profiles,
            out,
            start=0 if dynamic else start,
            valid_rows=rows if dynamic else valid,
            dynamic=dynamic,
            poly_exp=poly_exp,
            low_wo=low_out,
            low_gate=low_gate,
            fp16_kv=fp16_kv,
            low_rel=low_rel,
            paired=paired,
            float_attn=float_attn,
            capture=capture,
            direct=direct,
            float_options=float_options,
            precise_tau=precise_tau,
            byte_kv=byte_kv,
            byte_reference=byte_reference,
            ninth_bit=ninth_bit,
            offset_kv=offset_kv,
            byte_options=byte_options,
            byte_workspace=byte_workspace,
            packed=packed_trace,
            precise_history=precise_history,
            dense=dense,
            sfpu_exp=sfpu_exp,
            sfpu_cast=sfpu_cast,
            sfpu_shift=sfpu_shift,
            sfpu_accum=sfpu_accum,
            sfpu_masked=sfpu_masked,
            resident=resident,
            shared_pages=shared_pages,
            fused_exp=fused_exp,
            native_pack=native_pack,
            stable_pv=stable_pv,
            row_softmax=row_softmax,
            twin_pv=twin_pv,
            wide_four=wide_four,
            wide_block_k=wide_block_k,
            split_pages=split_pages,
            fresh=fresh,
            bias_tiles=bias_tiles,
            full=full,
            wide=wide,
            audit=audit,
            grouped=grouped,
            profile=profile,
            fixed=fixed,
        )

    launch()
    ttnn.synchronize_device(mesh)
    output = host(out)
    if capture is not None:
        contexts[direct] = host(capture).transpose(0, 1).reshape(rows, -1)
    result = output[:, :rows].transpose(0, 1).reshape(rows, -1)
    if low_wo:
        low = host(low_out)[:, :rows]
        assert torch.count_nonzero(low[:, valid:]) == 0
        assert torch.count_nonzero(low[:, :valid]) > 0
        assert (low.abs() <= output[:, :rows].abs() * (2.0**-8)).all()
        result = result + low.transpose(0, 1).reshape(rows, -1)
    ref = g["context"][start:length].flatten(1) * g["gate"][start:length]
    rel = (result[:valid] - ref).norm(dim=-1) / ref.norm(dim=-1)
    gain = (result[:valid] * ref).sum() / ref.square().sum()
    print("relative mean", rel.mean().item(), "max", rel.max().item(), "gain", gain.item(), flush=True)
    if profile:
        labels = ("cache", "input", "normalize", "project", "shift", "qk", "softmax", "pv", "combine", "finish")
        blocks = rows // 32
        slots = output[:, rows:].reshape(4, blocks, 32, 6, 4, 32)
        packed = slots[:, :, :10, :, 2, :4].transpose(2, 3).bfloat16().view(torch.int16).long() - 0x3F00
        assert packed.min() >= 0 and packed.max() <= 255
        ticks = (packed << (torch.arange(4) * 8)).sum(-1)
        order = torch.tensor([i // 2 if i % 2 == 0 else blocks - 1 - i // 2 for i in range(blocks)])
        by_worker = torch.zeros(4, 96, 10, dtype=torch.long)
        by_worker.index_add_(1, torch.arange(6 * blocks) % 96, ticks[:, order].reshape(4, -1, 10))
        totals = by_worker.sum(2)
        slowest = by_worker.reshape(-1, 10)[totals.argmax()]
        print("pack wall ticks", int(totals.max()), dict(zip(labels, slowest.tolist(), strict=True)), flush=True)
        if "clocks" in float_options:
            labels = (
                "qk",
                "prev",
                "scale",
                "exp",
                "qkwait",
                "qkpack",
                "split",
                "pv",
                "stats",
                "update",
                "pvwait",
                "pvpack",
            )
            for risc, offset in zip(("unpack", "math", "pack"), (4, 8, 12), strict=True):
                packed = (
                    slots[:, :, :12, :, 2, offset : offset + 4].transpose(2, 3).bfloat16().view(torch.int16).long()
                    - 0x3F00
                )
                assert packed.min() >= 0 and packed.max() <= 255
                stages = (packed << (torch.arange(4) * 8)).sum(-1)
                by_worker = torch.zeros(4, 96, 12, dtype=torch.long)
                by_worker.index_add_(1, torch.arange(6 * blocks) % 96, stages[:, order].reshape(4, -1, 12))
                slowest = by_worker.reshape(-1, 12)[totals.argmax()]
                print("inner", risc, int(slowest.sum()), dict(zip(labels, slowest.tolist(), strict=True)), flush=True)
    if audit:
        stats = output[:, rows:].reshape(4, rows // 32, 32, 6, 4, 32).permute(1, 2, 0, 3, 4, 5).reshape(rows, 24, 4, 32)
        for row in range(0, valid, 32):
            print("group", row, "mean", rel[row : row + 32].mean().item(), "max", rel[row : row + 32].max().item())
        row = int(rel.argmax())
        head = int((result[row] - ref[row]).reshape(24, 128).norm(dim=-1).argmax())
        pos = start + row
        first = 0 if full else max(0, (start + (row // 32) * 32 - 1023) // 128)
        print("worst", row, head, pos)
        for page in range(first, min(first + 32, pos // 128 + 1)):
            idx = torch.arange(max(first * 128, 0 if full else pos - 1023), min(page * 128 + 128, pos + 1))
            if idx.numel():
                expected = g["k"][idx, head // 3] @ g["q"][pos, head] * 128**-0.5
                if "rel" in g:
                    relative = g["rel"][pos, head]
                else:
                    cfg = checkpoint.config
                    r = (w["attn.wr_du.weight"] @ g["q_input"][pos]).reshape(24, 16)
                    relative = clip(r * w["attn.rel_l2_clip.scale"], cfg["rel_l2_clip_threshold"])[head]
                    if full:
                        relative *= (
                            1
                            + cfg["log_scaling_alpha"]
                            * torch.tensor((pos + 1) / cfg["log_scaling_n_floor"]).clamp_min(1).log()
                        )
                bias = relative @ w["attn.rel_logits_proj.proj"]
                valid_bias = pos - idx < 1024
                expected[valid_bias] += bias[pos - idx[valid_bias]]
                print(
                    "page",
                    page,
                    "peak/mass",
                    stats[row, head, :2, page - first].tolist(),
                    "expected",
                    expected.max().item(),
                    (expected - expected.max()).exp().sum().item(),
                )

    assert torch.count_nonzero(result[valid:]) == 0
    if physical_kv:
        spread.transfer(kv, compact, n_pages, n_pages)
    if correction_physical:
        spread.transfer(kv, compact, n_pages, n_pages, paired=True, byte_kv=byte_kv)
    if byte_kv:
        cached = torch.stack(
            [
                packing.decompress(ttnn.to_torch(a).contiguous(), ninth_bit=ninth_bit, offset_kv=offset_kv)
                for a in ttnn.get_device_tensors(compact)
            ]
        ).float()
    else:
        cached = host(compact).reshape(4, n_pages, 8 if paired else 4, 128, 128)
    if cache_capture is not None:
        cache_capture["cache"] = cached.bfloat16().view(torch.int16)
    ring = host(raw).reshape(4, n_pages, 4, 3, 128)
    for pos in range(start, length):
        physical = int(page_ids[0, pos // 128])
        for first, key in ((0, "k"), (2, "v")):
            v = cached[:, physical, first : first + 2, pos % 128].reshape(-1)
            if paired:
                kv_low = cached[:, physical, first + 4 : first + 6, pos % 128].reshape(-1)
                if float_attn:
                    v, kv_low = decode_half(v), decode_half(kv_low)
                assert (kv_low.abs() <= v.abs() * 2.0**-8).all()
                assert torch.count_nonzero(kv_low) > 0
                v = v + kv_low
            elif fp16_kv:
                v = decode_half(v)
            ideal = g[key][pos].flatten()
            assert (v - ideal).norm() / ideal.norm() < 0.015
            if pos + 3 >= length or pos // 128 != (pos + 3) // 128:
                v = ring[:, physical, first : first + 2, (pos % 128) % 3].reshape(-1)
                if float_ring:
                    column = 32 * (52 if key == "k" else 61)
                    source = torch.cat([r[pos - start, column : column + 256] for r in projections])
                    torch.testing.assert_close(v, source, atol=0, rtol=0)
                elif precise_history:
                    v = decode_history(v)
                ideal = g[key + "_raw"][pos].flatten()
                assert (v - ideal).norm() / ideal.norm() < 0.005
    if not (rel.max() < 0.04 and abs(gain - 1) < 0.015):
        difference = (result[:valid] - ref).view(valid, 24, 128)
        print(
            "per head relative",
            (difference.norm(dim=(0, 2)) / ref.view(valid, 24, 128).norm(dim=(0, 2))).tolist(),
            flush=True,
        )
        print("first block errors", rel[:32].tolist(), flush=True)
    assert rel.max() < 0.04 and abs(gain - 1) < 0.015
    if start % 128 == 0:
        if wide:
            print(
                "wide costs",
                costs(
                    measured_start,
                    valid,
                    full,
                    grouped or shared_pages,
                    paired=paired,
                    float_attn=float_attn,
                    byte_kv=byte_kv,
                    window=byte_workspace is not None,
                    once="once" in float_options,
                    share="share" in float_options,
                    low_wo=low_wo,
                    float_ring=float_ring,
                    dynamic=dynamic,
                    profile=profile,
                ),
                flush=True,
            )
        print(
            "traced prefill", visit, measured_start, valid, traced_us(mesh, launch, repeats=repeats), "us", flush=True
        )
    if dynamic and start == 0 and valid == 128:
        # Change the live tail after capture and require exact zeros on newly padded rows.
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            launch()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        try:
            controls[0, -1] = 113
            data = ttnn.from_torch(
                controls, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
            )
            ttnn.copy_host_to_device_tensor(data, table)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            updated = host(out)
            torch.testing.assert_close(updated[:, :113], output[:, :113], atol=0, rtol=0)
            assert torch.count_nonzero(updated[:, 113:128]) == 0
            if low_wo:
                replayed = host(low_out)[:, :rows]
                torch.testing.assert_close(replayed[:, :113], low[:, :113], atol=0, rtol=0)
                assert torch.count_nonzero(replayed[:, 113:]) == 0
            print("replayed valid rows 128 -> 113", flush=True)
        finally:
            ttnn.release_trace(mesh, trace)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--grouped", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--poly-exp", action="store_true")
    parser.add_argument("--low-wo", action="store_true")
    parser.add_argument("--low-gate", action="store_true")
    parser.add_argument("--fp16-kv", action="store_true")
    parser.add_argument("--low-rel", action="store_true")
    parser.add_argument("--precise-tau", action="store_true")
    parser.add_argument(
        "--float-options",
        nargs="+",
        choices=(
            "cache",
            "aligned",
            "exp8",
            "store",
            "cast",
            "rel",
            "mop",
            "ahead",
            "double",
            "tile",
            "bias",
            "fold",
            "merge32",
            "merge64",
            "row",
        ),
        default=(),
    )
    parser.add_argument("--float-attn", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--precise-history", action="store_true")
    parser.add_argument("--float-ring", action="store_true")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--sfpu-exp", action="store_true")
    parser.add_argument("--sfpu-cast", action="store_true")
    parser.add_argument("--sfpu-shift", action="store_true")
    parser.add_argument("--sfpu-accum", action="store_true")
    parser.add_argument("--sfpu-masked", action="store_true")
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--shared-pages", action="store_true")
    parser.add_argument("--fused-exp", action="store_true")
    parser.add_argument("--native-pack", action="store_true")
    parser.add_argument("--stable-pv", action="store_true")
    parser.add_argument("--row-softmax", action="store_true")
    parser.add_argument("--twin-pv", action="store_true")
    parser.add_argument("--wide-four", action="store_true")
    parser.add_argument("--wide-block-k", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--bias-tiles", action="store_true")
    parser.add_argument("--split-pages", action="store_true")
    parser.add_argument("--orders", action="store_true")
    parser.add_argument("--edge", action="store_true")
    parser.add_argument("--packed-trace", action="store_true")
    parser.add_argument("--tail", action="store_true")
    parser.add_argument("--tail-rows", type=int, choices=(128, 512, 2048))
    parser.add_argument("--physical-kv", action="store_true")
    parser.add_argument("--repeats", type=int, choices=(8, 16, 32, 64, 128), default=8)
    args = parser.parse_args()
    if (args.compare or args.audit or args.grouped or args.profile or args.orders) and not args.wide:
        parser.error("These options require --wide")
    if args.dynamic and (not args.fixed or not args.wide or args.compare or args.grouped):
        parser.error("--dynamic requires --fixed --wide without grouping")
    if args.tail_rows and not args.tail:
        parser.error("--tail-rows requires --tail")
    if args.physical_kv and (not args.tail or args.paired):
        parser.error("--physical-kv requires an unpaired --tail run")
    if args.tail and (not args.dynamic or args.edge or args.long or args.orders or args.audit):
        parser.error("--tail requires --dynamic without --edge, --long, --orders or --audit")
    if args.edge and (not args.dynamic or args.long or args.orders):
        parser.error("--edge runs its own decode comparison and requires --dynamic without --long or --orders")
    torch.set_num_threads(1)
    root = Path(os.environ["TT_METAL_HOME"])
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short"
    cases = ((0, 128), (125, 47), (1015, 512), (0, 512), (0, 2048))
    if args.tail:
        cases = ((128, args.tail_rows or 512),)
    if args.edge:
        cases = ((edge.ROW, 1),)
    if args.long:
        directory = directory.parent / "prefill_34816"
        cases = ((0, 4096), (4096, 2048), (32768, 2048))
        if args.resident or args.shared_pages:
            cases += ((32765, 2039),)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        for visit in (5,) if args.tail else (0, 5):
            g = torch.load(directory / f"layer_{visit:02d}.pt", weights_only=True)
            for start, valid in cases:
                opts = dict(
                    wide=args.wide,
                    audit=args.audit,
                    profile=args.profile,
                    repeats=args.repeats,
                    fixed=args.fixed,
                    dynamic=args.dynamic,
                    last_position=args.edge,
                    tail=args.tail,
                    physical_kv=args.physical_kv,
                    packed_trace=args.packed_trace,
                    poly_exp=args.poly_exp,
                    low_wo=args.low_wo,
                    low_gate=args.low_gate,
                    fp16_kv=args.fp16_kv,
                    low_rel=args.low_rel,
                    paired=args.paired,
                    float_attn=args.float_attn,
                    precise_history=args.precise_history,
                    float_ring=args.float_ring,
                    precise_tau=args.precise_tau,
                )
                result = check(
                    mesh,
                    ckpt,
                    g,
                    visit,
                    start,
                    valid,
                    grouped=args.grouped and not args.compare,
                    dense=args.dense,
                    float_options=args.float_options,
                    sfpu_exp=args.sfpu_exp,
                    sfpu_cast=args.sfpu_cast,
                    sfpu_shift=args.sfpu_shift,
                    sfpu_accum=args.sfpu_accum,
                    sfpu_masked=args.sfpu_masked,
                    resident=args.resident,
                    shared_pages=args.shared_pages,
                    fused_exp=args.fused_exp,
                    native_pack=args.native_pack,
                    stable_pv=args.stable_pv,
                    row_softmax=args.row_softmax,
                    twin_pv=args.twin_pv,
                    wide_four=args.wide_four,
                    wide_block_k=args.wide_block_k,
                    split_pages=args.split_pages,
                    fresh=args.fresh,
                    bias_tiles=args.bias_tiles,
                    **opts,
                )
                if (
                    args.tail
                    or args.float_options
                    or args.stable_pv
                    or args.row_softmax
                    or args.twin_pv
                    or args.wide_four
                    or args.wide_block_k
                    or args.native_pack
                    or args.shared_pages
                    or args.sfpu_masked
                    or (args.dense and visit == 5 and start + valid > 4096)
                ):
                    original = check(
                        mesh, ckpt, g, visit, start, valid, grouped=args.grouped and not args.compare, **opts
                    )
                    torch.testing.assert_close(result, original, rtol=0, atol=0)
                    print("dense pages identical", visit, start, valid, flush=True)
                if args.edge:
                    from .probe import check as decode_check

                    for n in (1, 16):
                        _, decoded = decode_check(
                            mesh,
                            ckpt,
                            directory,
                            visit,
                            [edge.ROW] * n,
                            True,
                            fixed=True,
                            poly_exp=args.poly_exp,
                            low_wo=args.low_wo,
                            low_gate=args.low_gate,
                            fp16_kv=args.fp16_kv,
                            low_rel=args.low_rel,
                            paired=args.paired,
                            float_attn=args.float_attn,
                            precise_history=args.precise_history,
                            float_ring=args.float_ring,
                            last_position=True,
                            extra=("INK_PRECISE_TAU",) if args.precise_tau else (),
                        )
                        torch.testing.assert_close(decoded, result[:1].expand_as(decoded), rtol=0, atol=0)
                        print("identical last-position attention", visit, n, edge.POSITION, flush=True)
                if args.compare:
                    grouped = check(mesh, ckpt, g, visit, start, valid, grouped=True, **opts)
                    torch.testing.assert_close(grouped, result, atol=0, rtol=0)
                if args.orders:
                    serial = check(
                        mesh,
                        ckpt,
                        g,
                        visit,
                        start,
                        valid,
                        fixed=args.fixed,
                        poly_exp=args.poly_exp,
                        low_wo=args.low_wo,
                        low_gate=args.low_gate,
                        fp16_kv=args.fp16_kv,
                        low_rel=args.low_rel,
                        paired=args.paired,
                        float_attn=args.float_attn,
                        precise_history=args.precise_history,
                        float_ring=args.float_ring,
                        precise_tau=args.precise_tau,
                    )
                    delta = (serial[:valid] - result[:valid]).norm(dim=-1) / serial[:valid].norm(dim=-1)
                    print(
                        "16-row vs 32-row mean/max",
                        float(delta.mean()),
                        float(delta.max()),
                        "differences",
                        int((serial != result).sum()),
                        flush=True,
                    )
                    if args.fixed:
                        torch.testing.assert_close(result, serial, atol=0, rtol=0)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
