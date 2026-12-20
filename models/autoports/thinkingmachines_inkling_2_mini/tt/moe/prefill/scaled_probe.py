# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare grouped scaled prefill with the decoder at every position on the short golden."""

import argparse
import itertools
import os
from pathlib import Path

import torch

import ttnn

from ....reference.weights import Checkpoint
from ...platform_probe import traced_us
from ...roofline import VISITS
from ..dot_probe import describe
from ..precision_probe import scaled_pack, sign_w13
from ..probe import program as decoder_program
from ..probe import stats, upload, validate_grid
from ..scaled import factor_tile
from .program import launch, program


def decode(
    mesh,
    weights,
    hi,
    lo,
    mode,
    precise_situ=False,
    precise_norm=False,
    planes=1,
    fine_a=False,
    route_sum=False,
    expert_sum=0,
    mask_low=False,
    signed_w13=False,
    fold=False,
    schedule=(),
):
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([144, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    all_partials = []
    all_records = []
    elapsed = []
    for i in range(0, len(hi), 16):
        n = min(len(hi) - i, 16)
        packed = torch.zeros(32, 2304, dtype=torch.bfloat16)
        packed[:n] = hi[i : i + n]
        if "X" in mode:
            packed[16 : 16 + n] = lo[i : i + n]
        tensors = [upload(mesh, packed), *weights, out]
        flags = ("SITU",) if precise_situ else ()
        if fold:
            flags = (*flags, "FOLD")
        if signed_w13:
            flags = (*flags, "SIGNED_W13")
        if precise_norm:
            flags = (*flags, "NORM")
        ttnn.generic_op(
            tensors,
            decoder_program(
                tensors,
                n,
                3,
                precision=mode.replace("S", ""),
                diagnostic=(*flags, *schedule),
                early=bool(schedule),
                planes=planes,
                fine_a=fine_a,
                route_sum=route_sum,
                expert_sum=expert_sum,
                mask_low=mask_low,
            ),
        )
        data = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
        if schedule:
            timing = (
                data[:, 72:].reshape(4, 72, 2, 16, 2, 16).transpose(3, 4).reshape(4, 72, 1024).view(torch.int32).long()
            )
            elapsed.append(float(((timing[:, :, 823] - timing[:, :, 768]) % 2**32).median()) / 1350)
        all_partials.append(data[:, :72].transpose(1, 2).reshape(4, 32, 2304)[:, :n])
        records = data[:, 72].reshape(4, 2, 16, 2, 16).transpose(2, 3).reshape(4, 64, 16)
        all_records.append(records[:, 16 : 16 + n].view(torch.int32))
    if schedule:
        print(
            "decoder",
            "+".join(schedule),
            "length",
            len(hi),
            "calls",
            len(elapsed),
            "stage median us",
            round(float(torch.tensor(elapsed).median()), 2),
            flush=True,
        )
    return torch.cat(all_partials, 1), torch.cat(all_records, 1)


def report(profile, dual):
    # Reader fields are gate/up start and finish, down finish. Writer
    # fields are gather input, SiTU, row barrier, gather activation.
    raw = profile.reshape(4, 72, 2, 16, 2, 16).transpose(3, 4).reshape(4, 72, 1024).long()
    waves = int(raw[0, 0, 6])
    assert 1 <= waves <= 144 and (raw[:, :, 6] == waves).all()
    t = (raw - raw[:, :, [2]]) % 2**32 / 1350
    w = t[:, :, 16 : 16 + 7 * waves].reshape(4, 72, waves, 7)

    def tick(v):
        return round(float(v.median()), 2)

    latency = w[:, :, 1:, 6] - w[:, :, :-1, 6]
    input_start = torch.cat((t[:, :, [4]], w[:, :, :-1, 6]), dim=2)
    print(
        "timeline us",
        dict(
            waves=waves,
            routing=tick(t[:, :, 3].max(1).values),
            plan=tick(t[:, :, 4]),
            wave=tick(latency) if waves > 1 else 0,
            pair=tick(w[:, :, :, 1] - w[:, :, :, 0]),
            down=tick(w[:, :, :, 2] - w[:, :, :, 3 if dual else 1]),
            input=tick(w[:, :, :, 3] - input_start),
            situ=tick(w[:, :, :, 4] - w[:, :, :, 3]),
            barrier=tick(w[:, :, :, 5] - w[:, :, :, 4]),
            gather=tick(w[:, :, :, 6] - w[:, :, :, 5]),
            tail=tick(t[:, :, 5] - w[:, :, -1, 6]),
            total=tick(t[:, :, 5]),
        ),
    )


def resident_times(profile, experiment="", fold_clocks=False, fold_columns=0, fold_work=False, w13_rows=False):
    workers = profile.shape[1]
    raw = profile.reshape(4, workers, 2, 16, 2, 16).transpose(3, 4).reshape(4, workers, 1024).long()
    sizes = raw[:, :, 6]
    if fold_work and fold_columns:
        width = (108 - fold_columns) // 4
        assert workers == 108 and sizes.min() >= 1 and sizes.max() <= 116
        total = int(sizes[0, :width].sum())
        assert total % 12 == 0 and 24 <= total <= 1392
        assert (sizes[:, : 4 * width].reshape(4, 4, width) == sizes[0, :width]).all()
        assert (sizes[:, 4 * width :] == sizes[0, 4 * width :]).all()
        assert int(sizes[0, 4 * width :].sum()) == total
        waves = int(sizes.max())
    elif fold_columns:
        width = (108 - fold_columns) // 4
        assert workers == 108 and sizes.min() >= 1 and sizes.max() <= 116
        total = int(sizes[0, :width].sum())
        assert total % 12 == 0 and 24 <= total <= 1392
        expected = []
        for n in (width, width, width, width, fold_columns):
            expected += [total * (i + 1) // n - total * i // n for i in range(n)]
        assert (sizes == torch.tensor(expected)[None, :]).all()
        waves = int(sizes.max())
    elif "B" in experiment or fold_work or w13_rows:
        assert workers == 108 and sizes.min() >= 1 and sizes.max() <= 116
        assert (sizes.reshape(4, 12, 9) == sizes[0, ::9].reshape(1, 12, 1)).all()
        assert sizes[0, ::9].sum() % 12 == 0
        waves = int(sizes.max())
        print("resident spans", sizes[0, ::9].tolist(), flush=True)
        if w13_rows:
            products = raw[:, :, 15]
            assert (products.reshape(4, 12, 9) == products[0, ::9].reshape(1, 12, 1)).all()
            assert (products <= sizes).all() and (sizes <= 2 * products).all()
            print("W13 products", products[0, ::9].tolist(), flush=True)
    else:
        waves = int(raw[0, 0, 6])
        assert 1 <= waves <= 144 and (raw[:, :, 6] == waves).all()
    t = ((raw - raw[:, :1, [2]] + 2**31) % 2**32 - 2**31).float() / 1350
    last = t.amax(1)
    elapsed = last - t[:, :, 2].amin(1)[:, None]
    w = t[:, :, 16 : 16 + 6 * waves].reshape(4, workers, waves, 6)
    reserve, inputs, activated, sent = w[:, :, :, 2:].unbind(-1)
    loaded = w[:, :, :, 1] - w[:, :, :, 0]
    mask = torch.arange(waves)[None, None, :] < sizes[:, :, None]
    activation_gather = raw[:, :, 14].float() / 1350
    writer = {
        "reader": loaded[mask].median(),
        "inputs": (inputs - reserve)[mask].median(),
        "produce": (activated - inputs)[mask].median(),
        "store": (sent - activated)[mask].median(),
        "all W2 gathers": activation_gather.median(),
        "latest worker gathers": activation_gather.amax(1).median(),
    }
    ahead = 2 if workers == 108 else 1
    if w13_rows:
        # The partner starts gathering before the first slot's input
        # is ready. Only compare wait times across product boundaries.
        gap = reserve[:, :, 1:] - inputs[:, :, :-1]
        boundary = mask[:, :, 1:] & (gap > 0)
        assert torch.equal(boundary.sum(2) + 1, products)
        if boundary.any():
            writer["between products"] = gap[boundary].median()
            writer["wait issued"] = (activated[:, :, :-1] - inputs[:, :, 1:])[boundary].median()
    elif waves > ahead:
        writer["wait input space"] = (reserve[:, :, 1:] - inputs[:, :, :-1])[mask[:, :, 1:]].median()
        writer["wait issued"] = (activated[:, :, :-ahead] - inputs[:, :, ahead:])[mask[:, :, ahead:]].median()
    if fold_clocks:
        names = (
            "input",
            "restore",
            "finish",
            "W13 launch",
            "W13 capture+reduce",
            "W2 setup",
            "W2 launch",
            "W2 capture",
            "W2 reduce",
            "close",
        )
        clocks = raw[:, :, 721:731].float() / 1350

        def measured(values):
            return {name: round(float(values[:, i].median()), 2) for i, name in enumerate(names)}

        ranks = torch.arange(4)
        print("folded PACK median us", measured(clocks.flatten(0, 1)), flush=True)
        print("folded PACK tail us", measured(clocks[ranks, clocks.sum(-1).argmax(1)]), flush=True)
    if "I" in experiment:
        names = [
            "tilize",
            "issue",
            "finish",
            "prepare",
            "restore",
            "launch",
            "dest",
            "pack",
            "scatter",
            "retire",
            "combine",
        ]
        durations = raw[:, :, 721:732].float() / 1350
        stats = {name: round(float(durations[:, :, i].median()), 2) for i, name in enumerate(names)}
        print("resident PACK us", stats, flush=True)
        costs = t[:, :, 9] - t[:, :, 7]
        print(
            "resident W13 tail us",
            [round(float(v), 2) for v in costs.reshape(4, 12, 9).amax(2).median(0).values],
            flush=True,
        )
    print("resident stages us", {name: round(float(v), 2) for name, v in writer.items()}, flush=True)
    tags = {
        3: "routing",
        4: "schedule",
        7: "compact",
        8: "last W13 read",
        9: "activations",
        10: "W13 fence",
        13: "W2 clear",
        11: "last W2 read",
        12: "last gather",
        5: "result",
    }
    times = {name: round(float(elapsed[:, i].median()), 2) for i, name in tags.items()}
    print("resident blocks per row", waves, "last arrivals us", times, flush=True)
    if w13_rows:
        times["slots"] = int(sizes[0, ::9].sum())
        times["peak products"] = int(products.max())
    elif workers == 108 and not (fold_columns or fold_work or "B" in experiment):
        times["slots"] = waves * 12
        times["peak products"] = waves
    return times


def check(
    mesh,
    root,
    visit,
    sizes,
    modes,
    share,
    long,
    reuse,
    dual,
    spread,
    sweep,
    exchanges,
    parallel,
    fast,
    precise_situ=False,
    precise_norm=False,
    resident=False,
    experiments=("",),
    planes=1,
    route_planes=1,
    fine_a=False,
    route_sum=False,
    expert_sum=0,
    mask_low=False,
    weight_mask=False,
    separate_low=False,
    first_low=False,
    direct_low=False,
    mask_batch=False,
    wide_load=False,
    mask_bench=False,
    signed_w13=False,
    fold=False,
    compare_decode=False,
    signs=False,
    group=False,
    fold_schedules=("triples",),
    w2_modes=(0,),
    fold_clocks=False,
    router_copies=(0,),
    router_short=False,
    router_block=False,
    compare_w13_rows=False,
):
    golden = root / "models/autoports/thinkingmachines_inkling_2_mini/reference/artifacts/short"
    if long:
        golden = Path(os.environ["INKLING_LOCAL"]) / "moe_2048"
    g = torch.load(golden / f"layer_{visit:02d}.pt", weights_only=True)
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    packed, factors = scaled_pack(ckpt, VISITS[visit])
    router = packed[0][0]
    if route_planes == 8:
        from ..planes import expand

        router = expand(router.transpose(-1, -2).reshape(128, 2304), route_planes)
    weights = [upload(mesh, router), upload(mesh, packed[0][1])]
    for c in (2, 3):
        values = torch.cat([p[c] for p in packed])
        if signed_w13 and c == 2:
            sign_w13(values)
        if signs and c == 3:
            values.view(4, -1)[1::2].neg_()
        weights.append(upload(mesh, values, shard=True))
    weights.append(upload(mesh, factor_tile(factors)))
    del packed
    x = g["mlp_input"][: max(sizes)]
    hi = x.bfloat16()
    lo = (x - hi.float()).bfloat16()
    configured = (dual, reuse, share, spread)
    mask_schedules = [(mask_batch, wide_load)] if not mask_bench else list(itertools.product((False, True), repeat=2))
    for mode in modes:
        print("visit", visit, "mode", mode, flush=True)
        expected, reference = decode(
            mesh,
            weights,
            hi,
            lo,
            mode,
            precise_situ,
            precise_norm,
            planes,
            fine_a,
            route_sum,
            expert_sum,
            mask_low,
            signed_w13,
            fold,
        )
        assert torch.equal(reference, reference[0].expand_as(reference))
        if compare_decode:
            for batched, wide in mask_schedules:
                schedule = ("ROUTE", "SINGLE", "BLOCK")
                if group:
                    schedule += ("GROUP",)
                if fold:
                    schedule += ("FOLD_PAIR",)
                else:
                    schedule += ("PUSH", "CACHE", "AHEAD", "WEIGHT_MASK")
                    if separate_low:
                        schedule += ("SEPARATE_LOW",)
                    if direct_low:
                        schedule += ("DIRECT_LOW",)
                    if first_low:
                        schedule += ("FIRST_LOW",)
                    if batched:
                        schedule += ("MASK_BATCH",)
                    if wide:
                        schedule += ("WIDE_LOAD",)
                for length in sorted({min(k, len(hi)) for k in (1, 3, 7, 15, len(hi))}):
                    alt, record = decode(
                        mesh,
                        weights,
                        hi[:length],
                        lo[:length],
                        mode,
                        precise_situ,
                        precise_norm,
                        planes,
                        fine_a,
                        route_sum,
                        expert_sum,
                        mask_low,
                        signed_w13,
                        fold,
                        (*schedule, "FOLD_ACT") if fold and length > 1 else schedule,
                    )
                    assert torch.equal(record, reference[:, :length])
                    torch.testing.assert_close(alt, expected[:, :length], rtol=0, atol=0)
                    assert torch.equal(alt.view(torch.int32), expected[:, :length].view(torch.int32))
        variants = [configured]
        if sweep and mode == "S":
            variants = [
                (False, "", False, False),
                (True, "", False, False),
                (True, "", False, True),
                (True, "down", False, True),
                (True, "both", False, True),
            ]
        elif sweep and mode == "XA":
            variants = [(False, "", False, False), (False, "", True, False), (False, "both", True, False)]
        for (
            (dual, reuse, share, spread),
            exchange,
            run_id,
            (mask_batch, wide_load),
            fold_schedule,
            fold_w2,
            copies,
        ) in itertools.product(
            variants, exchanges, range(len(experiments)), mask_schedules, fold_schedules, w2_modes, router_copies
        ):
            if copies or len(router_copies) > 1:
                print("router replicas", copies, flush=True)
            if fold:
                key = fold_schedule + ("-w" + str(fold_w2) if fold_w2 else "")
                print("fold schedule", key, flush=True)
            # Keep the base schedule unchanged for each control. Only the
            # individual pack, burst and router switches differ.
            method, _, extra_mode = fold_schedule.partition("+")
            fold_pack = {
                "": 0,
                "slots": 1,
                "bursts": 2,
                "slots-bursts": 3,
                "stagger": 4,
                "slots-bursts-stagger": 7,
                "lead": 8,
                "slots-bursts-lead": 11,
                "all": 15,
            }[extra_mode]
            fold_stream = method.endswith("-stream")
            method = method.removesuffix("-stream")
            fold_overlap = method.endswith("-lag")
            method = method.removesuffix("-lag")
            fold_work = method.endswith("-work")
            method = method.removesuffix("-work")
            fold_publish = method if method in ("write", "cast") else ""
            fold_order = {"lead24": 3, "lead": 7, "lead48": 15, "alternate": 21, "tail": 56}.get(method, 0)
            fold_coop = 2 if fold_order else {"solo": 1, "duo": 2, "trio": 3}.get(method, 0)
            base_method, _, assist_mode = method.partition("-")
            fold_assist = {"front": 7, "three": 73, "four": 85, "five": 341}.get(assist_mode, 0)
            fold_columns = {"columns16": 16, "columns20": 20, "columns24": 24}.get(base_method, 0)
            if fold_columns:
                fold_coop = 1
            if fold_publish or fold_coop:
                method = "teams"
            fold_width = 4 if method in ("quads", "sparse4") else 3
            sparse_rows = method in ("sparse", "sparse4")
            fold_grid = method in ("grid", "both", "early", "issue", "teams")
            fold_local = method in ("local", "both", "split", "issue", "teams", "down")
            fold_issue = method in ("early", "split", "issue", "teams", "down")
            fold_teams = method in ("teams", "down")
            experiment = experiments[run_id]
            if weight_mask:
                print("mask batch", int(mask_batch), "wide loads", int(wide_load), flush=True)
            workers = 108 if "T" in experiment else 72
            print("variant", dual, reuse, share, spread, exchange, experiment, flush=True)
            for rows, w13_rows in itertools.product(sizes, (False, True) if compare_w13_rows else (False,)):
                if compare_w13_rows:
                    print("ordered W13", "paired" if w13_rows else "direct", flush=True)
                padded = (rows + 31) // 32 * 32
                select = torch.arange(rows) % len(x)

                def input_rows(src):
                    dense = torch.zeros(padded, 2304, dtype=torch.bfloat16)
                    dense[:rows] = src[select]
                    return ttnn.to_device(
                        ttnn.from_torch(
                            dense,
                            dtype=ttnn.bfloat16,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                        ),
                        mesh,
                    )

                inputs = input_rows(hi)
                out = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([padded, 2304]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
                )
                records = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([padded // 32 + workers, 32, 32]),
                    ttnn.uint32,
                    ttnn.TILE_LAYOUT,
                    mesh,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
                residual = input_rows(lo) if "X" in mode else None
                extra = [] if residual is None else [residual]
                if fast and run_id == 0:

                    def run():
                        launch(
                            inputs,
                            weights,
                            out,
                            rows,
                            low_x=residual,
                            low_a="A" in mode,
                            fast=fast,
                            team_mesh=mesh,
                            planes=planes,
                            fine_a=fine_a,
                            route_sum=route_sum,
                            expert_sum=expert_sum,
                            mask_low=mask_low,
                            weight_mask=weight_mask,
                            separate_low=separate_low,
                            first_low=first_low,
                            direct_low=direct_low,
                            w13_rows=w13_rows,
                            mask_batch=mask_batch,
                            wide_load=wide_load,
                            signed_w13=signed_w13,
                            fold=fold,
                            fold_width=fold_width,
                            sparse_rows=sparse_rows,
                            fold_grid=fold_grid,
                            fold_local=fold_local,
                            fold_issue=fold_issue,
                            fold_teams=fold_teams,
                            fold_stream=fold_stream,
                            fold_publish=fold_publish,
                            fold_coop=fold_coop,
                            fold_order=fold_order,
                            fold_columns=fold_columns,
                            fold_assist=fold_assist,
                            fold_work=fold_work,
                            fold_overlap=fold_overlap,
                            fold_w2=fold_w2,
                            fold_pack=fold_pack,
                            router_copies=copies,
                            router_short=router_short,
                            router_block=router_block,
                            mask_cache=planes == 8 and "8" in experiment,
                            mask_ahead=planes == 8 and "9" in experiment,
                            paired_gate=planes == 8 and "O" in experiment,
                            precise_situ=precise_situ,
                            precise_norm=precise_norm,
                        )

                    us = traced_us(mesh, run, repeats=8)
                    partials = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
                    torch.testing.assert_close(partials[:, :rows], expected[:, select], rtol=0, atol=0)
                    assert torch.equal(partials[:, :rows].view(torch.int32), expected[:, select].view(torch.int32))
                    assert not torch.count_nonzero(partials[:, rows:])
                    print(f"fast rows {rows} trace {us:.2f} us delta 0", flush=True)
                    if compare_w13_rows:
                        fast_us = us
                desc = program(
                    inputs,
                    weights,
                    out,
                    rows,
                    records=records,
                    exact=True,
                    low_x=residual,
                    low_a="A" in mode,
                    share=share,
                    reuse=reuse,
                    dual=dual,
                    spread=spread,
                    exchange=exchange,
                    parallel=parallel,
                    precise_situ=precise_situ,
                    precise_norm=precise_norm,
                    resident=resident,
                    experiment=experiment,
                    team_mesh=mesh,
                    planes=planes,
                    fine_a=fine_a,
                    route_sum=route_sum,
                    expert_sum=expert_sum,
                    mask_low=mask_low,
                    weight_mask=weight_mask,
                    separate_low=separate_low,
                    first_low=first_low,
                    direct_low=direct_low,
                    w13_rows=w13_rows,
                    mask_batch=mask_batch,
                    wide_load=wide_load,
                    signed_w13=signed_w13,
                    fold=fold,
                    fold_width=fold_width,
                    sparse_rows=sparse_rows,
                    fold_grid=fold_grid,
                    fold_local=fold_local,
                    fold_issue=fold_issue,
                    fold_teams=fold_teams,
                    fold_stream=fold_stream,
                    fold_publish=fold_publish,
                    fold_coop=fold_coop,
                    fold_order=fold_order,
                    fold_columns=fold_columns,
                    fold_assist=fold_assist,
                    fold_work=fold_work,
                    fold_overlap=fold_overlap,
                    fold_w2=fold_w2,
                    fold_pack=fold_pack,
                    fold_clocks=fold_clocks,
                    router_copies=copies,
                    router_short=router_short,
                    router_block=router_block,
                )
                tensors = [inputs, *weights, *extra, records, out]
                us = traced_us(mesh, lambda: ttnn.generic_op(tensors, desc), repeats=8)
                partials = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
                routes = torch.stack([ttnn.to_torch(t).view(torch.int32) for t in ttnn.get_device_tensors(records)])
                if resident:
                    stages = resident_times(
                        routes[:, -workers:], experiment, fold_clocks, fold_columns, fold_work, w13_rows
                    )
                else:
                    report(routes[:, -workers:], dual)
                routes = routes[:, :-workers]
                actual = (
                    routes.reshape(4, -1, 2, 16, 2, 16)
                    .transpose(3, 4)
                    .reshape(4, -1, 64, 16)[:, :, :32]
                    .reshape(4, -1, 16)[:, :rows]
                )
                assert torch.equal(actual, reference[:, select])
                assert not torch.count_nonzero(partials[:, rows:])
                data = partials[:, :rows]
                changes = (actual[0, :, :8].sort(1).values != g["router_ids"][select].sort(1).values).any(1)
                if signs:
                    result = (data[0] - data[1]) + (data[2] - data[3])
                else:
                    result = (data[0] + data[1]) + (data[2] + data[3])
                err, gain = stats(result, g["moe"][select])
                aligned = stats(result[~changes], g["moe"][select][~changes])[0]
                delta = float((data - expected[:, select]).abs().max())
                print(
                    f"rows {rows} trace {us:.2f} us delta {delta:.6g} route changes {int(changes.sum())} FP32 {err:.6g} gain {gain:.7g} same-route {aligned:.6g}",
                    flush=True,
                )
                torch.testing.assert_close(data, expected[:, select], rtol=0, atol=0)
                assert torch.equal(data.view(torch.int32), expected[:, select].view(torch.int32))
                assert aligned < 0.015
                if compare_w13_rows:
                    # Both launches already matched the same narrow raw
                    # bits independently. Check recorded control vs paired
                    # again, including every route and scale before timing.
                    times = {
                        "fast": fast_us,
                        "recorded": us,
                        "compact": stages["compact"],
                        "W13": stages["W13 fence"] - stages["compact"],
                        "W2": stages["result"] - stages["W13 fence"],
                    }
                    assert all(times[key] > 0 for key in ("fast", "recorded", "W13", "W2"))
                    if w13_rows:
                        assert stages["slots"] == slots
                        assert torch.equal(data.view(torch.int32), control)
                        assert torch.equal(actual, control_routes)
                        saved = {k: round(baseline[k] - v, 2) for k, v in times.items()}
                        print("W13 comparison", rows, "delta 0 saved us", saved, flush=True)
                    else:
                        control = data.view(torch.int32).clone()
                        control_routes = actual.clone()
                        slots = stages["slots"]
                        baseline = times
                if planes == 8:
                    print(
                        "same-route ppm relative/gain/orthogonal",
                        describe(result[~changes], g["moe"][select][~changes].double()),
                        flush=True,
                    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visits", nargs="+", type=int, default=[0, 5, 18, 23, 47])
    ap.add_argument("--rows", nargs="+", type=int, default=[17, 128, 512, 579, 2048])
    ap.add_argument("--modes", nargs="+", choices=["S", "X", "A", "XA"], default=["S"])
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--reuse", choices=["down", "pair", "both"], default="")
    ap.add_argument("--dual", action="store_true")
    ap.add_argument("--spread", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--exchanges", nargs="+", choices=["full", "compact", "columns"], default=["full"])
    ap.add_argument("--parallel", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--fast2", action="store_true")
    ap.add_argument("--fast3", action="store_true")
    ap.add_argument("--fast4", action="store_true")
    ap.add_argument("--fast5", action="store_true")
    ap.add_argument("--planes", type=int, choices=(1, 8), default=1)
    ap.add_argument("--route-planes", type=int, choices=(1, 8), default=1)
    ap.add_argument("--fine-a", action="store_true")
    ap.add_argument("--route-sum", action="store_true")
    ap.add_argument("--mask-low", action="store_true")
    ap.add_argument("--weight-mask", action="store_true")
    ap.add_argument("--separate-low", action="store_true")
    ap.add_argument("--direct-low", action="store_true")
    ap.add_argument(
        "--compare-w13-rows",
        action="store_true",
        help="Compare direct and paired ordered W13 in both fast and instrumented prefill",
    )
    ap.add_argument(
        "--compare-ordered-low",
        action="store_true",
        help="Compare SEPARATE_LOW, DIRECT_LOW and FIRST_LOW with ordinary ordered contractions",
    )
    ap.add_argument("--small-reserve", type=int, choices=(4096, 8192, 24576), default=24576)
    ap.add_argument(
        "--first-low",
        action="store_true",
        help="Use lane zero with the low product, or additionally compare it with --both-terms",
    )
    ap.add_argument("--mask-batch", action="store_true")
    ap.add_argument("--wide-load", action="store_true")
    ap.add_argument("--mask-bench", action="store_true")
    ap.add_argument("--signed-w13", action="store_true")
    ap.add_argument("--expert-sum", type=int, choices=(0, 1, 2, 3), default=0)
    ap.add_argument("--precise-situ", action="store_true")
    ap.add_argument("--precise-norm", action="store_true")
    ap.add_argument("--resident", action="store_true")
    ap.add_argument("--wide-grid", action="store_true")
    ap.add_argument("--tight", action="store_true", help="Use the FP32-history decoder's 1328 KiB worker region")
    ap.add_argument(
        "--experiments",
        nargs="+",
        default=["base"],
        help="Resident P M X A T U C D V G R B I J K E H, or short XA F L Z Q without --resident",
    )
    ap.add_argument("--router-short", action="store_true")
    ap.add_argument("--router-block", action="store_true")
    ap.add_argument("--router-copies", type=int, choices=(0, 1, 2, 4), nargs="+", default=(0,))
    ap.add_argument("--fold", action="store_true")
    ap.add_argument("--fold-clocks", action="store_true")
    ap.add_argument("--fold-w2", type=int, choices=(0, 1, 2), nargs="+", default=(0,))
    ap.add_argument(
        "--fold-schedules",
        nargs="+",
        choices=(
            "triples",
            "quads",
            "sparse",
            "sparse4",
            "grid",
            "local",
            "both",
            "early",
            "split",
            "issue",
            "teams",
            "down",
            "triples-stream",
            "split-stream",
            "early-stream",
            "issue-stream",
            "teams-stream",
            "down-stream",
            "write",
            "write-stream",
            "cast",
            "cast-stream",
            "solo",
            "duo",
            "trio",
            "solo-stream",
            "duo-stream",
            "trio-stream",
            "lead24",
            "lead24-stream",
            "lead",
            "lead-stream",
            "lead48",
            "lead48-stream",
            "alternate",
            "alternate-stream",
            "tail",
            "tail-stream",
            "columns16",
            "columns20",
            "columns24",
            "duo-work",
            "duo-work-stream",
            "lead-work",
            "alternate-work",
            "columns16-work",
            "columns20-work",
            "columns24-work",
            "duo-lag",
            "duo-work-lag",
            "lead-lag",
            "lead-work-lag",
            "alternate-lag",
            "alternate-work-lag",
            "columns16-lag",
            "columns20-lag",
            "columns24-lag",
            "columns16-work-lag",
            "columns20-work-lag",
            "columns16-four-work",
            "columns20-front-work",
            "columns20-three-work",
            "columns20-four-work",
            "columns20-five-work",
            "columns24-four-work",
            "columns16-four-work-lag",
            "columns20-three-work-lag",
            "columns20-four-work-lag",
            "columns20-four-work-lag+slots",
            "columns20-four-work-lag+bursts",
            "columns20-four-work-lag+slots-bursts",
            "columns20-four-work-lag+stagger",
            "columns20-four-work-lag+slots-bursts-stagger",
            "columns20-four-work-lag+lead",
            "columns20-four-work-lag+slots-bursts-lead",
            "columns20-four-work-lag+all",
            "columns20-five-work-lag",
            "columns24-four-work-lag",
            "columns24-work-lag",
        ),
    )
    ap.add_argument("--group", action="store_true", help="Use the 16-worker router in the optimized decode comparison")
    ap.add_argument("--both-signs", action="store_true", help="Compare both ordinary and signed TP weights")
    ap.add_argument(
        "--compare-decode",
        action="store_true",
        help="Match optimized decode at four short lengths and over the complete input",
    )
    ap.add_argument(
        "--both-terms",
        action="store_true",
        help="Compare high-only and fully masked schedules against their separate references",
    )
    args = ap.parse_args()
    if args.small_reserve != 24576 and not args.tight:
        ap.error("Shared L1 reserve settings require the tight worker region")
    if args.compare_ordered_low and not (
        args.weight_mask
        and args.separate_low
        and not args.both_terms
        and not args.first_low
        and not args.fold
        and args.compare_decode
        and args.planes == 8
        and not args.expert_sum
        and args.wide_load
        and args.modes == ["XA"]
        and args.precise_situ
        and args.precise_norm
    ):
        ap.error(
            "Ordered low comparison requires optimized XA controls with --weight-mask --separate-low --wide-load --compare-decode"
        )
    if args.compare_w13_rows and not (
        args.direct_low
        and args.wide_load
        and args.compare_decode
        and args.fast5
        and args.resident
        and args.experiments == ["TMXACDO89"]
        and args.modes == ["XA"]
        and args.planes == 8
        and args.route_planes == 8
        and args.route_sum
        and args.precise_situ
        and args.precise_norm
        and not (args.sweep or args.mask_bench or args.mask_batch or args.fold)
    ):
        ap.error("W13 row pairing needs fast5, resident TMXACDO89, precise XA, direct low and decoder checks")
    if args.fold_schedules and not args.fold:
        ap.error("--fold-schedules requires --fold")
    if args.direct_low and (not args.weight_mask or args.mask_low or args.separate_low or args.expert_sum):
        ap.error("--direct-low requires high-only --weight-mask and ungrouped matrix destinations")
    if args.compare_decode and not (
        args.fold or (args.weight_mask and (args.mask_low != (args.separate_low or args.direct_low)))
    ):
        ap.error("--compare-decode needs either folded rows or sparse masked weights")
    if args.group and not (args.compare_decode and args.route_sum and args.route_planes == 8):
        ap.error("--group requires --compare-decode --route-sum --route-planes 8")
    if args.first_low and not args.separate_low:
        ap.error("--first-low requires --separate-low")
    if args.both_terms and (not args.weight_mask or not args.separate_low or args.mask_low):
        ap.error("--both-terms requires --weight-mask --separate-low without --mask-low")
    if args.mask_bench and (args.mask_batch or args.wide_load or not args.weight_mask):
        ap.error("--mask-bench compares all mask schedules with --weight-mask")
    if args.signed_w13 and args.expert_sum not in (2, 3):
        ap.error("--signed-w13 requires W13 quarters")
    if args.long and any(visit not in (0, 5) for visit in args.visits):
        ap.error("Long MoE goldens cover visits 0 and 5")
    torch.set_num_threads(4)
    root = Path(os.environ["TT_METAL_HOME"])
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=args.small_reserve,
        worker_l1_size=(1328 if args.tight else 1368) * 1024,
        trace_region_size=33554432,
    )
    try:
        extended = args.wide_grid or args.fast5 or any("T" in code for code in args.experiments)
        validate_grid(mesh, root, extended=extended)
        terms = [(False, args.first_low)]
        if args.both_terms:
            terms = [(False, False), (True, False)]
            if args.first_low:
                terms.append((False, True))
        forms = ("separate", "direct", "first") if args.compare_ordered_low else (None,)
        for form, visit, (masked, first), signs in itertools.product(
            forms, args.visits, terms, (False, True) if args.both_signs else (False,)
        ):
            direct = args.direct_low
            if args.compare_ordered_low:
                direct = form == "direct"
                first = form == "first"
                print("ordered low", form, flush=True)
            if args.both_signs:
                print("TP signs", int(signs), flush=True)
            if args.both_terms:
                print("low product", "masked" if masked else "first" if first else "separate", flush=True)
            check(
                mesh,
                root,
                visit,
                args.rows,
                args.modes,
                args.share,
                args.long,
                args.reuse,
                args.dual,
                args.spread,
                args.sweep,
                args.exchanges,
                args.parallel,
                5 if args.fast5 else 4 if args.fast4 else 3 if args.fast3 else 2 if args.fast2 else args.fast,
                args.precise_situ,
                args.precise_norm,
                args.resident,
                ["" if v == "base" else v for v in args.experiments],
                args.planes,
                args.route_planes,
                args.fine_a,
                args.route_sum,
                args.expert_sum,
                args.mask_low or masked,
                args.weight_mask,
                args.separate_low and not masked and not direct,
                first,
                direct,
                args.mask_batch,
                args.wide_load,
                args.mask_bench,
                args.signed_w13,
                args.fold,
                args.compare_decode,
                signs,
                args.group,
                args.fold_schedules or ("triples",),
                args.fold_w2,
                args.fold_clocks,
                args.router_copies,
                args.router_short,
                args.router_block,
                args.compare_w13_rows,
            )
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
