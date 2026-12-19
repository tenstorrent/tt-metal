# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Single-step attention diagnostic from FP32 layer inputs, with a populated history ring."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ..layer import buffer, kernel, workers
from ..platform_probe import traced_us
from ..rectangles import cover
from . import edge, packing, spread
from .buffers import attention_buffers
from .packing import coefficients, decode_half, decode_history, history, injected_projections, paged_kv, relative_bank


def build(
    mesh,
    batch,
    full,
    x,
    coeff,
    raw,
    pos,
    pages,
    kv,
    out,
    profiles,
    gated,
    sdpa,
    timing=False,
    contiguous=False,
    fixed=False,
    fast=False,
    poly_exp=False,
    teams=False,
    pipeline=False,
    dual=False,
    low_wo=False,
    grouped_prologue=False,
    low_gate=False,
    fp16_kv=False,
    low_rel=False,
    paired=False,
    precise_history=False,
    float_ring=False,
    extra=(),
    clocks=False,
    key_mode=None,
    witness=None,
):
    coords, cores = workers(72)
    physical = [mesh.worker_core_from_logical_core(c) for c in coords]
    xy = [p.x | (p.y << 8) for p in physical]
    compute = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4)
    compute.enable_trisc2_rvv = True

    flags = (
        ([("INKLING_SDPA", "1")] if sdpa else [])
        + ([("INKLING_TIMING", "1")] if timing else [])
        + ([("INKLING_CHUNK", "1")] if contiguous else [])
        + ([("INKLING_FIXED_SPLITS", "1")] if fixed else [])
        + ([("INKLING_FAST_DECODE", "1")] if fast else [])
        + ([("INKLING_POLY_EXP", "1")] if poly_exp else [])
        + ([("INKLING_TEAM_REDUCE", "1")] if teams and fixed else [])
        + ([("INKLING_PIPELINED_QK", "1")] if pipeline and fixed else [])
        + ([("INKLING_DUAL_KV", "1")] if dual and fixed else [])
        + ([("INKLING_LOW_WO", "1")] if low_wo else [])
        + ([("INKLING_PROLOGUE_GROUPS", "1")] if grouped_prologue and fixed else [])
        + ([("INKLING_LOW_GATE", "1")] if low_gate else [])
        + ([("INK_LOW_REL", "1")] if low_rel else [])
        + ([("INK_PAIRED_ATTN", "1")] if paired else [])
        + ([("INK_PRECISE_HISTORY", "1")] if precise_history else [])
        + ([("INK_FLOAT_RING", "1")] if float_ring else [])
        + ([("INKLING_FP16_KV", "1")] if fp16_kv else [])
        + [(key, "1") for key in extra]
        + ([("INK_ATTN_CLOCKS", "1")] if clocks else [])
    )
    buffers = attention_buffers(
        cores,
        fixed=fixed,
        low_gate=low_gate,
        paired=paired,
        float_ring=float_ring,
        tiny_heads="INK_TINY_HEADS" in extra,
        cache_heads="INK_HEAD_CACHE" in extra,
        prefetch_heads="INK_PREFETCH_HEAD_PLANES" in extra,
    )
    scope, sem_count, helpers = cores, 2, []
    if key_mode is not None:
        from .key_support import setup

        if not (full and sdpa and fixed and dual and fast) or contiguous:
            raise ValueError("Key helpers support only global fixed-split dual-reader decode")
        flags.append(("INK_PROBE_KEY_HELPER", "1"))
        scope, helper_xy, helpers = setup(mesh, cores, xy, batch, key_mode, flags, pos, pages, kv, witness, buffers)
        sem_count = 4

    def stage(name, cfg, tensors):
        args = [t.buffer_address() for t in tensors]
        if name != "compute":
            args.extend(xy)
            if name == "writer":
                routes = cover([(n & 255, n >> 8) for n in xy])
                args.append(len(routes))
                args.extend(int.from_bytes(bytes(r), "little") for r in routes)
        runtime = [(c, [i, batch, int(full), *args]) for i, c in enumerate(coords)]
        if key_mode is not None and name != "writer":
            for i, (_, row) in enumerate(runtime):
                row.append(int(key_mode))
                if name == "reader":
                    row.append(helper_xy[(i // 32) * 16 + i % 16] if i < 64 else 0)
        return kernel(
            f"../attention/probe_{name}.cpp",
            cores,
            tensors,
            cfg,
            runtime,
            defines=flags,
        )

    return ttnn.ProgramDescriptor(
        kernels=[
            stage("reader", ttnn.ReaderConfigDescriptor(), [x, coeff, raw, pos, pages, kv, profiles]),
            stage("writer", ttnn.WriterConfigDescriptor(), [raw, kv, out, gated]),
            stage("compute", compute, []),
            *helpers,
        ],
        cbs=[
            buffer(cores, 16, ttnn.float32, 1),
            buffer(cores, 3, ttnn.bfloat16, 24),
            *buffers,
            *([buffer(cores, 29, ttnn.uint32, 1)] if clocks else []),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, scope, 0) for i in range(sem_count)],
    )


def stretch(g, w, p, full):
    """Repeat the short KV data to isolate attention at an absolute position p."""
    period = len(g["q"])
    ids = (torch.arange(p + 1) - p + 31) % period
    for name in ("k", "v", "k_raw", "v_raw", "q_input", "k_input", "v_input", "q", "rel", "context", "gate"):
        g[name] = g[name][ids]
    tau = 1 + 0.1 * torch.tensor((p + 1) / 8192).clamp_min(1).log() if full else 1.0
    g["q"][-1] *= tau
    g["rel"][-1] *= tau
    n = p + 1 if full else min(p + 1, 1024)
    k = g["k"][-n:].repeat_interleave(3, 1)
    v = g["v"][-n:].repeat_interleave(3, 1)
    score = (k * g["q"][-1]).sum(-1) * 128**-0.5
    bias = g["rel"][-1] @ w["attn.rel_logits_proj.proj"]
    score[-min(n, 1024) :] += bias[:, :n].flip(-1).T
    prob = torch.cat((score, g["sink"][31:32])).softmax(0)[:-1]
    g["context"][-1] = (v * prob[..., None]).sum(0)


def check(
    mesh,
    checkpoint,
    directory,
    visit,
    tokens,
    sdpa,
    timing=False,
    contiguous=False,
    fixed=False,
    repeated=False,
    fast=False,
    poly_exp=False,
    teams=False,
    pipeline=False,
    dual=False,
    low_wo=False,
    grouped_prologue=False,
    low_gate=False,
    fp16_kv=False,
    low_rel=False,
    paired=False,
    precise_history=False,
    float_ring=False,
    extra=(),
    clocks=False,
    last_position=False,
    edge_pages=edge.PAGES,
    final_page_start=False,
    physical_kv=False,
    paired_physical=False,
    correction_physical=False,
    float_attn=False,
    byte_kv=False,
    byte_reference=False,
    ninth_bit=False,
    offset_kv=False,
    cache_capture=None,
    key_mode=None,
):
    if key_mode is not None and not (
        byte_kv and ninth_bit and offset_kv and cache_capture is not None and cache_capture.get("words")
    ):
        raise ValueError("Key helper diagnostics require packed SAT words and an exact capture")
    if (ninth_bit or offset_kv) and not (byte_kv or byte_reference):
        raise ValueError("The selected correction format requires a byte cache or its expanded reference")
    if byte_kv or byte_reference:
        if not float_attn or (byte_kv and byte_reference) or paired_physical:
            raise ValueError("The compact cache and its expanded control require the paired precision kernel")
        extra = (*extra, "INK_BYTE_KV" if byte_kv else "INK_BYTE_REFERENCE")
    if offset_kv:
        extra = (*extra, "INK_OFFSET_KV")
    if ninth_bit:
        extra = (*extra, "INK_NINTH_BIT")
    if float_attn:
        if not all((fixed, paired, fp16_kv, precise_history, float_ring, low_rel, low_gate, low_wo, poly_exp)):
            raise ValueError("Precision control requires paired scaled half inputs, full history and all low terms")
        extra = (*extra, "INK_FLOAT_ATTN")
    g = torch.load(directory / f"layer_{visit:02d}.pt", weights_only=True, map_location="cpu")
    w = checkpoint.layer(g["layer"], experts=None)
    full = "attn.k_sconv.static_w" in w
    batch = 16 if contiguous else len(tokens)
    supplied = len(tokens)
    print("probe", visit, "positions", tokens, flush=True)
    positions = torch.full((1, 16), -1, dtype=torch.int32)
    positions[0, :supplied] = torch.tensor(tokens)
    rows = [i for i, pos in enumerate(tokens) if pos >= 0]
    padded = [max(0, t) for t in tokens]
    tokens = [tokens[u] for u in rows]
    active = len(rows)
    synthetic = timing or max(padded) >= len(g["q"])
    measured_position = tokens[0] if tokens else 0
    if edge_pages != edge.PAGES and not last_position:
        raise ValueError("Shorter aliased prefixes require the final-row fixture")
    if final_page_start:
        assert timing and tokens == [128] and full and not last_position and not contiguous
        measured_position = (edge.PAGES - 1) * 128
        g = edge.reference(g, w, full, row=128)
        positions[0, 0] = measured_position
        print("aliased prefix at", measured_position, flush=True)
    elif synthetic:
        stretch(g, w, tokens[0], full)
    width = (max(padded) // 128 // 8 + 1) * 8
    # Identical benchmark sequences may share the immutable prefix. Keep their last pages distinct.
    if synthetic:
        pages = torch.arange(width, dtype=torch.int32).expand(batch, -1).clone()
        pages[:, tokens[0] // 128] = torch.arange(batch) + width
        n_pages = width + batch
    elif contiguous:
        n_pages = width
        pages = torch.arange(width, dtype=torch.int32).flip(0).view(1, width)
    else:
        n_pages = batch * width
        pages = torch.arange(n_pages, dtype=torch.int32).flip(0).view(batch, width)

    def upload(values, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT):
        if isinstance(values, list):
            mapper = ttnn.ShardTensorToMesh(mesh, dim=0)
            values = torch.cat(values)
        else:
            mapper = ttnn.ReplicateTensorToMesh(mesh)
        return ttnn.to_device(
            ttnn.from_torch(values.contiguous(), dtype=dtype, layout=layout, mesh_mapper=mapper), mesh
        )

    if last_position:
        assert not synthetic and not contiguous and tokens == [edge.ROW] * batch
        g = edge.reference(g, w, full, pages=edge_pages)
        positions[0, :batch] = edge_pages * 128 - 1
        print("physical row", edge.ROW, "at", edge_pages * 128 - 1, flush=True)
    projection_rows = [tokens[0]] * 16 if repeated else padded

    def projection(rank):
        if last_position:
            # Use the same one-row CPU GEMV as the wide probe. Batch-dependent
            # BLAS rounding must not contaminate comparisons between workers.
            tile = injected_projections(g, w, rank, [edge.ROW])
            tile[:, :batch] = tile[:, :1].clone().expand(-1, batch, -1)
            return tile
        return injected_projections(g, w, rank, projection_rows)

    projections = [projection(r) for r in range(4)]
    x = upload(projections, ttnn.float32, ttnn.TILE_LAYOUT)
    coeff = upload([coefficients(w, r, fold=not precise_history) for r in range(4)])
    prefix = tokens[:1] if contiguous else padded
    rings = [history(g, r, prefix, pages, n_pages, precise_history, float_ring) for r in range(4)]
    raw = upload(rings, ttnn.float32 if float_ring else ttnn.bfloat16)
    pos = upload(positions, ttnn.int32)
    logical = edge.page_table(pages, pages=edge_pages) if last_position or final_page_start else pages
    if physical_kv:
        assert final_page_start and batch == 1 and not paired
        logical, total = edge.physical_table(pages, n_pages)
        print("physical KV pages", logical.unique().numel(), flush=True)
    if paired_physical:
        assert final_page_start and batch == 1 and paired and not physical_kv
        logical, total = edge.physical_table(pages, n_pages)
        print("physical paired KV pages", logical.unique().numel(), flush=True)
    if correction_physical:
        assert final_page_start and batch == 1 and paired and not paired_physical and not physical_kv
        assert byte_kv or byte_reference
        logical, total = edge.physical_table(pages, n_pages)
        print("physical correction pages", logical.unique().numel(), flush=True)
    table = upload(logical, ttnn.int32)
    kv = upload(
        [
            paged_kv(
                g,
                r,
                prefix,
                pages,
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
        kv = spread.expand(mesh, compact, n_pages, total, int(pages[0, 0]))
    if paired_physical:
        kv = spread.expand(mesh, compact, n_pages, total, int(pages[0, 0]), paired=True)
    if correction_physical:
        kv = spread.expand(mesh, compact, n_pages, total, int(pages[0, 0]), paired=True, byte_kv=byte_kv)
    profiles = upload(relative_bank(w["attn.rel_logits_proj.proj"], paired=low_rel), layout=ttnn.TILE_LAYOUT)
    gated = upload(torch.zeros(72 * 24, 32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)
    out = upload(torch.zeros(22 * batch + (72 if clocks else 0), 128, dtype=torch.bfloat16))
    tensors = [x, coeff, raw, pos, table, kv, out, profiles, gated]
    diagnostic = tensors.copy()
    witness = None
    if key_mode is not None:
        witness = upload(torch.zeros(64 * 2 * 32, 32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)
        diagnostic.append(witness)
    desc = build(
        mesh,
        batch,
        full,
        *tensors,
        sdpa,
        contiguous=contiguous,
        fixed=fixed,
        fast=fast,
        poly_exp=poly_exp,
        teams=teams,
        pipeline=pipeline,
        dual=dual,
        low_wo=low_wo,
        grouped_prologue=grouped_prologue,
        low_gate=low_gate,
        fp16_kv=fp16_kv,
        low_rel=low_rel,
        paired=paired,
        precise_history=precise_history,
        float_ring=float_ring,
        extra=extra,
        key_mode=key_mode,
        witness=witness,
    )
    ttnn.generic_op(diagnostic, desc)
    ttnn.synchronize_device(mesh)

    def host(t):
        return torch.stack([ttnn.to_torch(a).float() for a in ttnn.get_device_tensors(t)])

    values = host(out)[:, : 22 * batch].reshape(4, 22, batch, 128)
    if physical_kv:
        spread.transfer(kv, compact, n_pages, n_pages)
    if paired_physical:
        spread.transfer(kv, compact, n_pages, n_pages, paired=True)
    if correction_physical:
        spread.transfer(kv, compact, n_pages, n_pages, paired=True, byte_kv=byte_kv)
    exact_words = cache_capture is not None and cache_capture.get("words", False)
    if byte_kv:
        # Compare the packed high words before stripping their metadata
        # for the numeric checks and comparison with the expanded control.
        if ninth_bit:
            physical_words = []
            for rank, tensor in enumerate(ttnn.get_device_tensors(compact)):
                physical_cache = ttnn.to_torch(tensor).contiguous().view(n_pages, 6, 128, 128)
                if exact_words:
                    physical_words.append(physical_cache.view(torch.int16))
                for u, p in zip(rows, tokens, strict=True):
                    page = int(pages[0 if contiguous else u, p // 128])
                    packed = physical_cache[page, :4, p % 128].view(torch.int16)
                    raw_words = values[rank, 12:16, u].bfloat16().view(torch.int16)
                    torch.testing.assert_close(raw_words, packed, atol=0, rtol=0)
            if exact_words:
                cache_capture["packed"] = torch.stack(physical_words)
            # Even the diagnostic rows for inactive users can contain
            # metadata. Keep all those rows in the control comparison.
            words = values[:, 12:16].bfloat16().view(torch.int16)
            values[:, 12:16] = (words & -2).view(torch.bfloat16).float()
        # Preserve every code bit, including BF16 NaN payloads.
        cached = torch.stack(
            [
                packing.decompress(ttnn.to_torch(a).contiguous(), ninth_bit=ninth_bit, offset_kv=offset_kv)
                for a in ttnn.get_device_tensors(compact)
            ]
        ).float()
    else:
        cached = host(compact).view(4, n_pages, 8 if paired else 4, 128, 128)
    if cache_capture is not None:
        cache_capture["cache"] = cached.bfloat16().view(torch.int16)
    updated = host(raw).view(4, n_pages, 4, 3, 128)
    if exact_words:
        cache_capture["history"] = updated.view(torch.int32)
    if witness is not None:
        from .key_support import check_samples

        lookup = edge.page_table(pages) if correction_physical else logical
        check_samples(witness, cache_capture["packed"], lookup, positions, batch, key_mode, extra)
    inactive = [i for i in range(batch) if i not in rows]
    if not contiguous:
        for u in inactive:
            assert torch.isnan(cached[:, pages[u].long()]).all()
            assert torch.count_nonzero(updated[:, pages[u].long()]) == 0
    for name, start, count, width in [
        ("q", 0, 6, 128),
        ("rel", 6, 6, 16),
        ("k", 12, 2, 128),
        ("v", 14, 2, 128),
        ("gate", 16, 6, 128),
    ]:
        if not active:
            continue
        result = values[:, start : start + count, rows, :width].permute(2, 0, 1, 3).reshape(active, -1)
        if fp16_kv and (not paired or float_attn) and name in ("q", "k", "v"):
            result = decode_half(result)
        expected = g[name][tokens].reshape(active, -1)
        relative = ((result - expected).norm() / expected.norm()).item()
        gain = ((result * expected).sum() / expected.square().sum()).item()
        print(name, "relative", relative, "gain", gain, flush=True)
        assert relative < 0.015 and abs(gain - 1) < 0.006
        if low_rel and name == "rel":
            remainder = (
                values[:, start : start + count, rows, width : 2 * width].permute(2, 0, 1, 3).reshape(active, -1)
            )
            assert (remainder.abs() <= result.abs() * 2.0**-8).all()
            assert torch.count_nonzero(remainder) > 0
            err = ((result + remainder - expected).norm() / expected.norm()).item()
            print("paired relative query", err, flush=True)
            assert err < 0.0001
    for u, p in zip(rows, tokens, strict=True):
        physical = int(pages[0 if contiguous else u, p // 128])
        torch.testing.assert_close(cached[:, physical, :4, p % 128], values[:, 12:16, u], atol=0, rtol=0)
        if paired:
            high, low = cached[:, physical, :, p % 128].split(4, dim=1)
            if float_attn:
                high, low = decode_half(high), decode_half(low)
            assert (low.abs() <= high.abs() * 2.0**-8).all()
            assert torch.count_nonzero(low) > 0
            for h, kind in ((0, "k"), (2, "v")):
                both = (high + low)[:, h : h + 2].reshape(-1)
                target = g[kind][p].flatten()
                pair_err = (both - target).norm() / target.norm()
                if float_attn:
                    print("paired half", kind, p, float(pair_err), flush=True)
                assert pair_err < 0.015
        if contiguous and u + 3 < active and tokens[u + 3] // 128 == p // 128:
            # Validate each resident slot using its final writer.
            continue
        for start, kind in [(0, "k"), (2, "v")]:
            actual = updated[:, physical, start : start + 2, (p % 128) % 3].reshape(-1)
            if float_ring:
                column = 52 if kind == "k" else 61
                source = torch.cat([r[column : column + 8, u].flatten() for r in projections])
                torch.testing.assert_close(actual, source, atol=0, rtol=0)
            elif precise_history:
                actual = decode_history(actual)
            expected = g[kind + "_raw"][p].flatten()
            assert (actual - expected).norm() / expected.norm() < 0.005

    if sdpa:
        outputs = host(gated).view(4, 72, 24, 32, 32)
        torch.testing.assert_close(outputs, outputs[:, :1].expand_as(outputs), rtol=0, atol=0)
        if exact_words:
            cache_capture["gated"] = outputs[:, 0].bfloat16().view(torch.int16)
        assert torch.count_nonzero(outputs[:, 0, :, inactive]) == 0
        if low_wo:
            high, low = outputs[:, 0].split(16, dim=2)
            assert torch.count_nonzero(high[:, :, batch:]) == 0
            assert torch.count_nonzero(low[:, :, batch:]) == 0
            assert torch.count_nonzero(low[:, :, inactive]) == 0
            assert (low.abs() <= high.abs() * (2.0**-8)).all()
            if active:
                assert torch.count_nonzero(low[:, :, rows]) > 0
        else:
            assert torch.count_nonzero(outputs[:, 0, :, batch:]) == 0
        if not active:
            return
        result = outputs[:, 0, :, rows].permute(2, 0, 1, 3).reshape(active, -1)
        if low_wo:
            result = result + low[:, :, rows].permute(2, 0, 1, 3).reshape(active, -1)
        expected = g["context"][tokens].flatten(1) * g["gate"][tokens]
        relative = ((result - expected).norm() / expected.norm()).item()
        gain = ((result * expected).sum() / expected.square().sum()).item()
        print("gated context", relative, gain, flush=True)
        assert relative < 0.04 and abs(gain - 1) < 0.015
    if timing:
        # The current position is the first on its page. Replays always read the previous page's ring.
        assert tokens[0] % 128 == 0
        timed_options = dict(
            key_mode=key_mode,
            extra=extra,
            timing=True,
            fixed=fixed,
            fast=fast,
            poly_exp=poly_exp,
            teams=teams,
            pipeline=pipeline,
            dual=dual,
            low_wo=low_wo,
            grouped_prologue=grouped_prologue,
            low_gate=low_gate,
            fp16_kv=fp16_kv,
            low_rel=low_rel,
            paired=paired,
            precise_history=precise_history,
            float_ring=float_ring,
        )
        timed = build(mesh, batch, full, *tensors, sdpa, **timed_options)
        us = traced_us(mesh, lambda: ttnn.generic_op(tensors, timed), repeats=16)
        if exact_words:
            cache_capture["us"] = us
            # Re-enter after timed trace replays to check all credits and
            # the output words after multiple launches on the same page.
            ttnn.generic_op(diagnostic, desc)
            ttnn.synchronize_device(mesh)
            replay = host(gated).view_as(outputs)
            torch.testing.assert_close(replay.view(torch.int32), outputs.view(torch.int32), rtol=0, atol=0)
            torch.testing.assert_close(
                host(raw).view_as(updated).view(torch.int32), cache_capture["history"], rtol=0, atol=0
            )
        floor = (
            batch
            * (measured_position if full else min(measured_position, 1023))
            * (1536 if byte_kv else 2048 if paired else 1024)
            / 512000
        )
        print("timing", visit, batch, measured_position, us, "us", floor, "us useful KV floor", flush=True)
        if float_attn and not {"INK_HEAD_WORKERS", "INK_HEAD_SHORT", "INK_TINY_HEADS"}.intersection(extra):
            from .work import decode_costs

            print("decode costs", decode_costs(measured_position, batch, full, byte_kv=byte_kv), flush=True)
        if clocks:
            clocked = build(mesh, batch, full, *tensors, sdpa, clocks=True, **timed_options)
            ttnn.generic_op(tensors, clocked)
            ttnn.synchronize_device(mesh)
            report_timing(host(out)[:, 22 * batch :, :64])

    if sdpa:
        # Include the optional remainder in the bitwise cross-batch check.
        channels = 32 if low_rel else 16
        stages = torch.cat((values[:, :6], values[:, 12:]), dim=1)
        vectors = torch.cat(
            (stages.transpose(1, 2).flatten(2), values[:, 6:12, :, :channels].transpose(1, 2).flatten(2)), dim=-1
        )
        if cache_capture is not None:
            cache_capture["projections"] = vectors.bfloat16().view(torch.int16)
        return vectors[:, rows].clone(), result.clone()


def report_timing(data):
    packed = data.bfloat16().view(torch.int16).long().reshape(4, 72, 16, 4) - 0x3F00
    assert packed.min() >= 0 and packed.max() <= 255
    stamps = (packed << (torch.arange(4) * 8)).sum(-1)
    # Keep TRISC and DMA stamps on their shared wall-time axis. Some pack
    # loops can run ahead of unpack until a destination or a tile is needed.
    zero = stamps[:, :1, 12:13]
    marks = ((stamps - zero + (1 << 31)) % (1 << 32) - (1 << 31)).double() / 1350
    columns = (
        ("entry", 12),
        ("prologue", 1),
        ("kv", 13),
        ("metadata", 2),
        ("query", 3),
        ("qk", 4),
        ("prob", 5),
        ("pv", 6),
        ("acc", 7),
        ("partial", 8),
        ("gather", 9),
        ("combine", 10),
        ("v", 14),
        ("send", 15),
    )
    for rank in range(4):
        active = (stamps[rank, :64, 7] != 0).nonzero().flatten()
        assert len(active)
        critical = int(active[marks[rank, active, 7].argmax()])
        publisher = 64 + int(marks[rank, 64:70, 10].argmax())
        if rank == 0:
            for worker in sorted({0, critical, publisher}):
                row = {key: round(float(marks[rank, worker, i]), 3) for key, i in columns if stamps[rank, worker, i]}
                print("clock us", rank, worker, row, flush=True)
    print("clock us slowest writer", round(float(marks[:, :, 15].max()), 3), flush=True)


def latency(mesh, checkpoint, directory):
    """Compare local prefetch and narrowing against an otherwise identical schedule."""
    shared = ("INK_NEW_PARTIAL", "INK_COMBINE_FOUR", "INK_CONTEXT_RNE", "INK_EARLY_PAD")
    modes = ((), ("INK_PREFETCH_LOCAL",), ("INK_PREFETCH_LOCAL", "INK_HALF_RNE"))
    for pos in (128, 32768, 0, 1, 15, 16, 31, 32, 63, 64, 126, 127, 129, 578, 1025, 1151):
        control = None
        timing = pos in (128, 32768)
        for mode in modes if timing else (modes[0], modes[-1]):
            print("latency schedule", pos, mode, flush=True)
            observed = check(
                mesh,
                checkpoint,
                directory,
                0,
                [pos],
                True,
                timing=timing,
                repeated=True,
                fixed=True,
                fast=True,
                poly_exp=True,
                teams=True,
                pipeline=True,
                dual=True,
                low_wo=True,
                grouped_prologue=True,
                low_gate=True,
                fp16_kv=True,
                low_rel=True,
                extra=shared + mode,
                clocks=timing,
            )
            if control is None:
                control = observed
            else:
                for value, golden in zip(observed, control, strict=True):
                    torch.testing.assert_close(value, golden, rtol=0, atol=0)
        print("identical local schedules", pos, flush=True)


def long_latency(mesh, checkpoint, directory, *, stream=False, tagged=False, physical_kv=False):
    """Compare global B1 timing at 32K separately allocated tokens and a repeated prefix at 1M-128."""
    shared = ("INK_NEW_PARTIAL", "INK_COMBINE_FOUR", "INK_CONTEXT_RNE", "INK_EARLY_PAD")
    dense = ("INK_HALF_RNE", "INK_DENSE_DECODE")
    failures = []
    for pos, aliased in ((32768, False), (128, True)):
        control = None
        modes = (
            (),
            ("INK_BURST_KV",),
            ("INK_ROTATE_KV",),
            ("INK_ROTATE_KV", "INK_BURST_KV"),
            ("INK_DENSE_DECODE",),
            ("INK_HALF_RNE",),
            dense,
            dense + ("INK_ROTATE_KV",),
            dense + ("INK_BURST_KV",),
            dense + ("INK_ROTATE_KV", "INK_BURST_KV"),
        )
        if stream:
            modes = (
                (),
                ("INK_STREAM_QK",),
                ("INK_STREAM_QK", "INK_BURST_KV"),
                ("INK_STREAM_QK", "INK_ROTATE_KV", "INK_BURST_KV"),
            )
        if tagged:
            prefix = ("INK_STREAM_QK",) if stream else ()
            modes = (
                (),
                prefix + ("INK_TAGGED_KV",),
                prefix + ("INK_TAGGED_KV", "INK_BURST_KV"),
                prefix + ("INK_TAGGED_KV", "INK_ROTATE_KV", "INK_BURST_KV"),
            )
        for mode in modes:
            print("global schedule", pos, aliased, mode, flush=True)
            observed = check(
                mesh,
                checkpoint,
                directory,
                5,
                [pos],
                True,
                timing=True,
                repeated=True,
                fixed=True,
                fast=True,
                poly_exp=True,
                teams=True,
                pipeline=True,
                dual=True,
                low_wo=True,
                grouped_prologue=True,
                low_gate=True,
                fp16_kv=True,
                low_rel=True,
                extra=shared + mode,
                clocks=True,
                final_page_start=aliased,
                physical_kv=physical_kv and aliased,
            )
            if control is None:
                control = observed
            else:
                try:
                    for value, golden in zip(observed, control, strict=True):
                        torch.testing.assert_close(value, golden, rtol=0, atol=0)
                    print("exact global schedule", pos, aliased, mode, flush=True)
                except AssertionError as error:
                    print("global difference", pos, aliased, mode, str(error), flush=True)
                    failures.append((pos, aliased, mode, str(error)))
        if not any(prefix == pos for prefix, *_ in failures):
            print("identical global schedules", pos, aliased, flush=True)
    if failures:
        raise AssertionError(failures)


def deterministic(
    mesh,
    checkpoint,
    directory,
    fast,
    poly_exp,
    teams,
    pipeline,
    dual,
    low_wo,
    grouped_prologue,
    low_gate,
    fp16_kv,
    low_rel,
    paired,
    precise_history,
    float_ring,
):
    differences = 0
    for visit in (0, 5):
        for pos in (127, 128, 255, 256, 257, 384, 578, 1024, 4096, 32768):

            def test(n, fixed):
                return check(
                    mesh,
                    checkpoint,
                    directory,
                    visit,
                    [pos] * n,
                    True,
                    timing=pos == 32768 and n in (1, 16),
                    fixed=fixed,
                    repeated=True,
                    fast=fast and fixed,
                    poly_exp=poly_exp,
                    teams=teams,
                    pipeline=pipeline,
                    dual=dual,
                    low_wo=low_wo,
                    grouped_prologue=grouped_prologue,
                    low_gate=low_gate,
                    fp16_kv=fp16_kv,
                    low_rel=low_rel,
                    paired=paired,
                    precise_history=precise_history,
                    float_ring=float_ring,
                )

            base, solo = test(1, False)
            old, out = test(16, False)
            torch.testing.assert_close(old, base.expand_as(old), rtol=0, atol=0)
            error = (out - solo).abs()
            print("original", visit, pos, int(error.count_nonzero()), float(error.max()), flush=True)
            differences += int(error.count_nonzero())
            batches = range(1, 17) if pos == 578 else (1, 3, 16)
            for n in batches:
                stages, candidate = test(n, True)
                torch.testing.assert_close(stages, base.expand_as(stages), rtol=0, atol=0)
                torch.testing.assert_close(candidate, solo.expand_as(candidate), rtol=0, atol=0)
            print("identical", visit, pos, flush=True)
    print("original differences", differences, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sdpa", action="store_true")
    p.add_argument("--determinism", action="store_true")
    p.add_argument("--latency", action="store_true")
    p.add_argument("--long-latency", action="store_true")
    p.add_argument("--stream-latency", action="store_true")
    p.add_argument("--tagged-latency", action="store_true")
    p.add_argument("--physical-kv", action="store_true")
    p.add_argument("--burst-kv", action="store_true")
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--poly-exp", action="store_true")
    p.add_argument("--teams", action="store_true")
    p.add_argument("--pipeline", action="store_true")
    p.add_argument("--dual", action="store_true")
    p.add_argument("--grouped-prologue", action="store_true")
    p.add_argument("--low-wo", action="store_true")
    p.add_argument("--low-gate", action="store_true")
    p.add_argument("--fp16-kv", action="store_true")
    p.add_argument("--low-rel", action="store_true")
    p.add_argument("--float-attn", action="store_true")
    p.add_argument("--paired", action="store_true")
    p.add_argument("--precise-history", action="store_true")
    p.add_argument("--float-ring", action="store_true")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--chunk", action="store_true")
    p.add_argument("--coverage", action="store_true")
    args = p.parse_args()
    if args.float_attn and (
        args.determinism or args.latency or args.stream_latency or args.tagged_latency or args.long_latency
    ):
        p.error("--float-attn requires coverage, timing, chunk or a single step")
    if args.physical_kv and not (args.stream_latency or args.long_latency or args.tagged_latency):
        p.error("--physical-kv requires --stream-latency, --long-latency or --tagged-latency")
    if (args.stream_latency or args.tagged_latency) and (
        args.burst_kv or args.paired or args.latency or args.long_latency or args.determinism
    ):
        p.error("--stream-latency and --tagged-latency run their own unpaired transfer and matmul comparisons")
    if args.burst_kv and (args.paired or args.latency or args.long_latency or args.determinism):
        p.error("--burst-kv requires an unpaired coverage, timing, chunk or single-step probe")
    extra = ("INK_BURST_KV",) if args.burst_kv else ()
    sdpa = args.sdpa
    torch.set_num_threads(1)
    root = Path(os.environ["TT_METAL_HOME"])
    checkpoint = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        if args.long_latency or args.stream_latency or args.tagged_latency:
            long_latency(
                mesh,
                checkpoint,
                directory,
                stream=args.stream_latency,
                tagged=args.tagged_latency,
                physical_kv=args.physical_kv,
            )
            return
        if args.latency:
            latency(mesh, checkpoint, directory)
            return
        if args.determinism:
            deterministic(
                mesh,
                checkpoint,
                directory,
                args.fast,
                args.poly_exp,
                args.teams,
                args.pipeline,
                args.dual,
                args.low_wo,
                args.grouped_prologue,
                args.low_gate,
                args.fp16_kv,
                args.low_rel,
                args.paired,
                args.precise_history,
                args.float_ring,
            )
            return
        if args.coverage:
            boundaries = [127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 513, 0, 1, 2, 578]
            for visit in (0, 5):
                for batch in range(1, 17):
                    check(
                        mesh,
                        checkpoint,
                        directory,
                        visit,
                        boundaries[:batch],
                        True,
                        fixed=args.fixed,
                        fast=args.fast,
                        poly_exp=args.poly_exp,
                        teams=args.teams,
                        pipeline=args.pipeline,
                        dual=args.dual,
                        low_wo=args.low_wo,
                        grouped_prologue=args.grouped_prologue,
                        low_gate=args.low_gate,
                        fp16_kv=args.fp16_kv,
                        low_rel=args.low_rel,
                        paired=args.paired,
                        float_attn=args.float_attn,
                        precise_history=args.precise_history,
                        float_ring=args.float_ring,
                        extra=extra,
                    )
                for mask in ([1, 7, 15], [0, 2, 8, 14], [0], []):
                    tokens = [p if i in mask else -1 for i, p in enumerate(boundaries)]
                    check(
                        mesh,
                        checkpoint,
                        directory,
                        visit,
                        tokens,
                        True,
                        fixed=args.fixed,
                        fast=args.fast,
                        poly_exp=args.poly_exp,
                        teams=args.teams,
                        pipeline=args.pipeline,
                        dual=args.dual,
                        low_wo=args.low_wo,
                        grouped_prologue=args.grouped_prologue,
                        low_gate=args.low_gate,
                        fp16_kv=args.fp16_kv,
                        low_rel=args.low_rel,
                        paired=args.paired,
                        float_attn=args.float_attn,
                        precise_history=args.precise_history,
                        float_ring=args.float_ring,
                        extra=extra,
                    )
            return
        if args.chunk:
            for visit in (0, 5, 18, 23, 47):
                for p, n in ((0, 16), (123, 16), (255, 9), (511, 2)):
                    check(
                        mesh,
                        checkpoint,
                        directory,
                        visit,
                        list(range(p, p + n)),
                        True,
                        contiguous=True,
                        fixed=args.fixed,
                        fast=args.fast,
                        poly_exp=args.poly_exp,
                        teams=args.teams,
                        pipeline=args.pipeline,
                        dual=args.dual,
                        low_wo=args.low_wo,
                        grouped_prologue=args.grouped_prologue,
                        low_gate=args.low_gate,
                        fp16_kv=args.fp16_kv,
                        low_rel=args.low_rel,
                        paired=args.paired,
                        float_attn=args.float_attn,
                        precise_history=args.precise_history,
                        float_ring=args.float_ring,
                        extra=extra,
                    )
            return
        if args.timing:
            for visit in (0, 5):
                for batch in (1, 16):
                    check(
                        mesh,
                        checkpoint,
                        directory,
                        visit,
                        [32768] * batch,
                        True,
                        timing=True,
                        fixed=args.fixed,
                        fast=args.fast,
                        poly_exp=args.poly_exp,
                        teams=args.teams,
                        pipeline=args.pipeline,
                        dual=args.dual,
                        low_wo=args.low_wo,
                        grouped_prologue=args.grouped_prologue,
                        low_gate=args.low_gate,
                        fp16_kv=args.fp16_kv,
                        low_rel=args.low_rel,
                        paired=args.paired,
                        float_attn=args.float_attn,
                        precise_history=args.precise_history,
                        float_ring=args.float_ring,
                        extra=extra,
                    )
            return
        for visit in (0, 5, 18, 23, 47):
            check(
                mesh,
                checkpoint,
                directory,
                visit,
                [31],
                sdpa,
                fixed=args.fixed,
                fast=args.fast,
                poly_exp=args.poly_exp,
                teams=args.teams,
                pipeline=args.pipeline,
                dual=args.dual,
                low_wo=args.low_wo,
                grouped_prologue=args.grouped_prologue,
                low_gate=args.low_gate,
                fp16_kv=args.fp16_kv,
                low_rel=args.low_rel,
                paired=args.paired,
                float_attn=args.float_attn,
                precise_history=args.precise_history,
                float_ring=args.float_ring,
                extra=extra,
            )
            check(
                mesh,
                checkpoint,
                directory,
                visit,
                [0, 1, 2, 3, 4, 16, 31, 32, 127, 128, 129, 130, 131, 255, 256, 578],
                sdpa,
                fixed=args.fixed,
                fast=args.fast,
                poly_exp=args.poly_exp,
                teams=args.teams,
                pipeline=args.pipeline,
                dual=args.dual,
                low_wo=args.low_wo,
                grouped_prologue=args.grouped_prologue,
                low_gate=args.low_gate,
                fp16_kv=args.fp16_kv,
                low_rel=args.low_rel,
                paired=args.paired,
                float_attn=args.float_attn,
                precise_history=args.precise_history,
                float_ring=args.float_ring,
                extra=extra,
            )
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
