# SPDX-License-Identifier: Apache-2.0
"""Validate the complete routed TP4 prompt sublayer against teacher activations."""

import argparse
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch

import ttnn

from ....reference.fp32 import Checkpoint, snapshot_path
from ... import read_channels
from ...dispatch import DEFAULT_RING_KIB, worker_l1_size
from ...gdp.check_connection import upload
from ...gdp.connection import Exchange
from ...gdp.mixer import allocate
from ...probe import traced_us
from ...runtime import Runtime
from ...store_trials import controls
from .. import MoE
from . import pipeline_cases
from .front import Prompt
from .grouped import Pipeline


def host(t):
    values = [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]
    for v in values[1:]:
        diff = v.view(torch.int16) != values[0].view(torch.int16)
        if diff.any():
            print("unequal", diff.sum(), diff.nonzero()[:6], flush=True)
    assert all(torch.equal(v.view(torch.int16), values[0].view(torch.int16)) for v in values)
    return values[0]


def run(mesh, layer, b, gold, bias, n, w, profile):
    if n > len(gold["input"]):
        # Replay real rows to exercise rolling windows beyond the short teacher.
        take = torch.arange(n) % len(gold["input"])
        gold = {
            k: t[take] if isinstance(t, torch.Tensor) and t.ndim and len(t) == len(gold["input"]) else t
            for k, t in gold.items()
        }
    old = upload(mesh, gold["input"][:n].reshape(-1, 3072))
    res = upload(mesh, gold["post_attention"][:n].reshape(-1, 3072))
    out = allocate(mesh, n * 3, 3072)
    # Lines 56 and 57 are reserved for shortcut and separate W2.
    lines = 128 if Prompt.profile_stalls else 64
    timeline = allocate(mesh, 8, lines * 64) if profile else None
    prompt = Prompt(layer, b, old, res, out, n)
    if prompt.expanded_l1:
        op, view = prompt.bind(capture_routed=True)
    else:
        op, view = prompt.bind(timeline)
    # Seed inactive rows on every rank and check that the program leaves them alone.
    rt = Runtime(mesh, sampler=False)
    for t in view.values():
        rt.put(t, torch.full(tuple(t.shape), -1.125, dtype=torch.bfloat16))
    print("launch", n, flush=True)
    op()
    ttnn.synchronize_device(mesh)
    print("complete", flush=True)
    for key, t in view.items():
        if key != "output":
            for rank in ttnn.get_device_tensors(t):
                assert (ttnn.to_torch(rank)[n:] == -1.125).all(), key
    record = host(view["selected"])[:n]
    ids = record.view(torch.int32)[:, :10].long()
    scores = host(view["scores"])[:n].view(torch.float32)
    if layer.dual:
        counts = torch.bincount(ids.flatten().long(), minlength=512)
        print("dual 32-row expert groups", int(((counts + 31) // 32).sum()), flush=True)
    expected = gold["expert_ids"][:n]
    print("ids", ids[0].tolist(), "expected", expected[0].tolist(), "scores", scores[0, :6].tolist())
    same = (ids.sort(-1).values == expected.sort(-1).values).all(1)
    print("sets", same.sum().item(), n, flush=True)
    missed = torch.nonzero(~same, as_tuple=True)[0]
    if len(missed):
        true_scores = (gold["shortcut"][missed] @ w("gate.weight").T).sigmoid() + bias
        choices = (scores[missed] + bias).topk(11)
        truth = true_scores.topk(11)
        print(
            "miss rows",
            missed[:16].tolist(),
            "TT boundary",
            choices.indices[:16, 9:].tolist(),
            "fp32 boundary",
            truth.indices[:16, 9:].tolist(),
            "fp32 margin",
            (truth.values[:16, 9] - truth.values[:16, 10]).tolist(),
            flush=True,
        )
    good = torch.equal(ids.sort(-1).values, (scores + bias).topk(10).indices.sort(-1).values)
    if good:
        prob = scores.gather(1, ids)
        good &= torch.allclose(
            prob / prob.sum(-1, keepdim=True) * 3.16, record.view(torch.float32)[:, 16:26], rtol=0.0005, atol=0.0001
        )
    shortcut = host(view["shortcut"])[:n].float()
    for k, pred, expected in (
        ("scores", scores, torch.nn.functional.linear(shortcut, w("gate.weight")).sigmoid()),
        (
            "latent",
            host(view["latent"])[:n].float(),
            torch.nn.functional.linear(shortcut, w("routed_expert_down_proj.weight")),
        ),
        (
            "shared",
            sum(ttnn.to_torch(t)[:n, :3072].float() for t in ttnn.get_device_tensors(view["shared"])),
            gold["shared_output"][:n],
        ),
    ):
        err = (pred - expected).norm() / expected.norm()
        print(k, "rel", err.item(), "first", pred[0, :4].tolist(), expected[0, :4].tolist(), flush=True)
        good &= bool(err < 0.02)
    snapshots = dict(scores=scores, ids=ids, latent=host(view["latent"])[:n])
    if n == 128:
        snapshots["selected_weights"] = record.view(torch.int32)[:, 16:26]
    old_out = None
    for key in ("shortcut", "ffn_input", "routed_output", "ffn_output", "output"):
        ref = gold[key][:n].reshape(n, -1)
        pred = host(view[key]).float().reshape(-1, ref.shape[-1])[:n]
        error = (pred - ref).norm() / ref.norm()
        corr = torch.corrcoef(torch.stack([pred.flatten(), ref.flatten()]))[0, 1]
        print(
            key,
            "rel",
            error.item(),
            "pcc",
            corr.item(),
            "first",
            pred[0, :5].tolist(),
            "ref",
            ref[0, :5].tolist(),
            flush=True,
        )
        good &= bool(error < 0.04 and corr > 0.999)
        snapshots[key] = pred
        if key == "routed_output":
            contributions = (pred - ref).norm(dim=1) / ref.norm()
            largest = contributions.topk(min(8, n))
            print(
                "routed error contribution",
                largest.indices.tolist(),
                largest.values.tolist(),
                "same-set contribution",
                contributions[same].norm().item(),
                flush=True,
            )
        if key == "output":
            old_out = pred
    assert good
    if prompt.expanded_l1:
        # Time the production path without the routed-output mirror.
        # Clear the validated result before testing traced output equality.
        rt.put(out, torch.full(tuple(out.shape), -1.125, dtype=torch.bfloat16))
        op, _ = prompt.bind(timeline)
    us = traced_us(mesh, op, group=2)
    if profile:
        ticks = torch.stack(
            [ttnn.to_torch(t)[0].view(torch.int32).reshape(lines, 32) for t in ttnn.get_device_tensors(timeline)]
        )
        if Prompt.guard_projection:
            for rank, g in enumerate(ticks[:, 4]):
                print(
                    "projection guard rank",
                    rank,
                    "CB25-29",
                    g[7:12].tolist(),
                    "first,last,word,count per pass",
                    g[12:24].reshape(3, 4).tolist(),
                    flush=True,
                )
            assert (ticks[:, 4, 11] >= ticks[:, 4, 10] + 8192).all(), "shared output overlaps timestamp buffer"
            assert (ticks[:, 4, 15:24:4] == 0).all(), "shared timestamp guard modified"
        rank_times = (ticks - ticks[:, 0, 0][:, None, None]) / 1350
        if prompt.profile_sender:
            data = ticks[:, 112:128].reshape(len(ticks), 2, 32, 8)
            start = data[..., 0] - ticks[:, 0, 0][:, None, None]
            values = data[..., 1:]
            assert (values >= 0).all() and (values[..., 1:3] > 0).all()
            assert (values[..., :-1].sum(-1) <= values[..., -1]).all()
            assert (start[..., 1:] >= start[..., :-1] + values[:, :, :-1, -1]).all()
            for link in range(2):
                samples = torch.cat((start[:, link, :, None], values[:, link]), dim=-1)
                print("sender ns by rank", link, "start credit heartbeat0 heartbeat1 pull0 pull1 fence elapsed")
                print((samples / 1.35).round().int().tolist(), flush=True)
        times = rank_times.median(0).values
        if prompt.side or prompt.paired_shared == 2:
            times[0, 1] = times[56, 1]
        if prompt.split_shared or prompt.packed_split:
            times[4, 3:5] = times[57, 3:5]
        if prompt.shared_prefix:
            print(
                "shared us shortcut, prefix complete, suffix ready",
                [round(float(t), 2) for t in (times[56, 0], times[4, 7], times[4, 24])],
                flush=True,
            )
        if Prompt.profile_stalls:
            if prompt.front_probe:
                # The slot-zero shortcut marker precedes W1 staging. Only
                # lane two of the tilers has a corresponding weight reader.
                shortcut = rank_times[:, 56, [2, 3, 0, 1]]
                assert (shortcut[:, 1:] > shortcut[:, :-1]).all()
                print("front us shortcut first/mid/end/staged", shortcut.median(0).values.round().tolist())
                up_marks = rank_times[:, 64:88, :16].reshape(len(ticks), 8, 3, 16)
                for label, marks in (
                    ("tiler-lane2", up_marks[:, :, 2]),
                    ("gate", up_marks[:, :, :2].flatten(1, 2)),
                    ("latent", rank_times[:, 88:112, :16]),
                ):
                    assert (marks[:, :, 1:] > marks[:, :, :-1]).all()
                    latest = marks.amax(1)
                    assert (latest[:, -1] < rank_times[:, 1, 3]).all()
                    print("front us latest", label, latest.median(0).values.round().tolist(), flush=True)
            if prompt.lane_tilers or prompt.cast_lag:
                # The lane writer uses the first three idle lines
                # between the shared stamps and the 48 weight records.
                tiler_marks = ticks[:, 58:61]
                assert torch.equal(tiler_marks[:, :, 30], ticks[:, 8:11, 30])
                assert (tiler_marks[:, :, 30] > 0).all() and (tiler_marks[:, :, 24:30] >= 0).all()
                costs = tiler_marks[:, :, 24:30].float() / tiler_marks[:, :, 30:31] / 1350
                print("tiler us/group credit, wait, issue, fence, notify, drain", costs.mean(0).tolist(), flush=True)
            if prompt.lane_reuse:
                hits = pipeline_cases.reuse_hits(
                    ids.flatten().tolist(),
                    prompt.lane_reuse,
                    prompt.lane_bias,
                    prompt.prefer_lane,
                    prompt.lane_drain,
                    3 if prompt.triple_queue else 2,
                )
                actual = ticks[:, 64:112, 31].reshape(len(ticks), 2, 8, 3)
                assert (actual == torch.tensor(hits)).all(), (actual, hits)
                print("weight reuse by lane", hits, "groups", sum(hits), flush=True)
            times_us = ticks[:, 1, 24:30].float().median(0).values / 1350
            print(
                "planner us first/waits/issue/read/build/clear",
                times_us.tolist(),
                "groups",
                ticks[:, 1, 30].tolist(),
                flush=True,
            )
        for i, (name, count) in enumerate(
            [("wide", 8 if Prompt.parallel else 10), ("planner", 4), ("up", 8), ("down", 8), ("shared", 7)]
        ):
            if (
                name == "wide"
                and Prompt.overlap_sum
                and Pipeline.partition
                and (n > 512 or (n >= 128 and Pipeline.small_groups))
            ):
                times[i, 4] = times[5, 4]
                print("events", n, "sum tiler start/first/last", times[5, 3:6].tolist(), flush=True)
            print("events", n, name, " ".join(f"{x:.2f}" for x in times[i, :count]), flush=True)
        if (
            Prompt.overlap_sum
            and Pipeline.partition
            and (n > 512 or (n >= 128 and Pipeline.small_groups))
            and not Prompt.guard_projection
        ):
            if Pipeline.partition:
                up, down = prompt.up, prompt.down
                print("W1 placement", [(c.x, c.y) for i, c in enumerate(up) if i % 4 < 3])
                print("W2 placement", [(c.x, c.y) for c in down])
                for lane in range(3):
                    samples = 4 if n == 128 and prompt.window == 32 else min(16, (n + 127) // 128)
                    lane_times = times[8 + lane : 32 : 3, 8 : 8 + samples]
                    if Prompt.profile_stalls:
                        for start, label in [(32, "W1"), (8, "W2")]:
                            data = ticks[:, start + lane : start + 24 : 3, 24:31].float()
                            assert (data[:, :, 6] > 0).all()
                            rates = data[:, :, :6] / data[:, :, 6:] / 1350
                            first = 64 if label == "W1" else 88
                            before, current, after, expected = ticks[:, first + lane : first + 24 : 3, 20:24].unbind(-1)
                            channels = (current >> 13) & 3
                            m = Pipeline.small_groups if n <= 512 else Pipeline.group_rows
                            vc = prompt.expert_channel or Pipeline.channel_mode(n, m, True)
                            if vc != "inherit":
                                assert torch.equal(channels, expected) and torch.equal(before, after)
                                if vc == "one":
                                    assert (channels == 1).all()
                            else:
                                assert (expected == 4).all()
                            print(
                                "channels", label, lane, "in,active", ((before >> 13) & 3).tolist(), channels.tolist()
                            )
                            w = ticks[:, first + lane : first + 24 : 3, 24:31].float()
                            assert torch.equal(w[:, :, 6], data[:, :, 6])
                            cost = w[:, :, :3] / w[:, :, 6:] / 1350
                            print("weights", label, lane, "us/group credit, issue, barrier", cost.mean((0, 1)).tolist())
                            print("weights", label, lane, "ns/group by rank bank", (cost * 1000).round().int().tolist())
                            if prompt.short_route >= 3:
                                indices = slice(first + lane, first + 24, 3)
                                stamps = rank_times[:, indices, :3]
                                prefix = ticks[:, indices, 3]
                                # Four rows cannot fill a 32-row group. Each distinct ID
                                # has contributed exactly one entry at the early release.
                                early = ids[:4].unique().numel()
                                entries = min(prompt.short_route, (early + 2 - lane) // 3)
                                assert entries >= 3 and (prefix == entries).all()
                                assert (ticks[:, indices, 4] == 0).all()
                                assert (stamps[:, :, 1:] >= stamps[:, :, :-1]).all()
                                print(
                                    "early weights",
                                    label,
                                    lane,
                                    "groups",
                                    prefix[:, 0].tolist(),
                                    "start/highs ready/list seen us mean and latest",
                                    stamps.mean((0, 1)).tolist(),
                                    stamps.amax((0, 1)).tolist(),
                                )
                            if prompt.peer_reads and prompt.peer_reads[int(label == "W2")]:
                                # Separate the activation side of the weight reader.
                                # Only the tagged version has an independent fence.
                                routed = [c for j, c in enumerate(up) if j % 4 < 3]
                                src, dst = (down, routed) if label == "W1" else (routed, down)
                                limit = prompt.peer_reads[int(label == "W2")]
                                masks = prompt.peer_masks[int(label == "W2")]
                                orders = pipeline_cases.peer_orders(src, dst, limit, prompt.peer_guard, masks)
                                active = torch.tensor([v[0] > 1 for v in orders[lane::3]])
                                peer = w[:, :, 3:6] / w[:, :, 6:] / 1350
                                assert ((peer[:, :, 1] > 0) == active).all()
                                assert ((peer[:, :, 2] > 0) == (active & (prompt.peer_reads[2] == 2))).all()
                                print(
                                    "peer reads",
                                    label,
                                    lane,
                                    "mean us/group request, issue, fence",
                                    peer.mean((0, 1)).tolist(),
                                )
                                print(
                                    "peers", label, lane, "ns/group by rank bank", (peer * 1000).round().int().tolist()
                                )
                            print(
                                "transfer", label, lane, "ns/group by rank bank", (rates * 1000).round().int().tolist()
                            )
                            print(
                                "stalls",
                                label,
                                lane,
                                (
                                    "mean us/group reserve, arrivals, push, credits, compute, send"
                                    if prompt.cast_lag
                                    else "mean us/group reserve, issue, read, reorder, compute, send"
                                ),
                                rates.mean((0, 1)).tolist(),
                                flush=True,
                            )
                    print("W2 panels earliest", lane, lane_times.amin(0).round().tolist())
                    print("W2 panels latest", lane, lane_times.amax(0).round().tolist())
                    print("W2 finish by bank", lane, lane_times[:, -1].round().tolist(), flush=True)
            # The W2 bank and lane streams are independent. Only the
            # final one can release the sum, so reduce before taking the
            # median across ranks. Line 3 is just one representative.
            interval = 256 if n > 2048 else 128
            if n == 128 and prompt.window == 32:
                interval = 32
            panels = (n + interval - 1) // interval
            scatter = rank_times[:, 8:32, 8 : 8 + panels].amax(1)
            if prompt.fourth_start:
                assert not Prompt.profile_stalls
                peers = ticks[:, 32:48, 24:30]
                assert (peers[:, :, :3] == peers[:, :1, :3]).all()
                assert (peers[:, 8:, 3:5] == peers[:, 8:9, 3:5]).all()
                assert (peers[:, :8, 3:5] == 0).all()
                assert (peers[:, 8:, 3:5] > 0).all()
                assert (peers[:, :, 5] == peers[:, :1, 5]).all() and (peers[:, :, 5] > 0).all()
                assert (peers[:, :, 1] - peers[:, :, 0] == 120896).all()
                assert (peers[:, :, 2] - peers[:, :, 0] == 426176).all()
                print("fourth offsets plan/count/ring/lo/hi/groups", peers[:, 8, :].tolist())
                for offset, stage in [(32, "W1"), (40, "W2")]:
                    latest = rank_times[:, offset : offset + 8, 2:7].amax(1).median(0).values
                    print("fourth", stage, "staged/plan/start/half/end", latest.round().tolist())
                fourth = rank_times[:, 40:48, 8 : 8 + panels].amax(1)
                print("fourth W2 latest", fourth.median(0).values.round().tolist())
                scatter = torch.maximum(scatter, fourth)
            tail = rank_times[:, 5, 8 : 8 + panels] - scatter
            print("windows", n, "all_scattered", " ".join(f"{x:.1f}" for x in scatter.median(0).values))
            print("sum after scatter by rank", tail[:, -1].tolist(), flush=True)
            # One representative worker per stage. Additional clock reads
            # on helpers 1 and 2 avoid any new CB allocations.
            for idx, label in [
                (3, "scatter"),
                (5, "sum"),
                (0, "receive"),
                (6, "normalized"),
                (4, "expanded"),
                (7, "combined"),
            ]:
                print(
                    "windows",
                    n,
                    label,
                    " ".join(f"{x:.1f}" for x in times[idx, 8 : 8 + panels]),
                    flush=True,
                )
    assert torch.equal(host(out).reshape(n, -1), old_out)
    print(f"fused prompt MoE {n} rows, {ids.unique().numel()} experts, {us:.3f} us, {us/n:.3f} us/row", flush=True)
    return snapshots


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--rows", type=int, nargs="+")
    p.add_argument(
        "--compare-wide", action="store_true", help="Check T8192 against two repetitions of every T4096 layer snapshot"
    )
    p.add_argument(
        "--dual", action="store_true", default=MoE.dual, help="split BFP4_B + BFP2_B routed weights on 32-row groups"
    )
    p.add_argument(
        "--input-groups",
        action=argparse.BooleanOptionalAction,
        default=MoE.input_groups,
        help="Use the original 32-value MXFP4 input groups in BFP8_B tiles",
    )
    p.add_argument("--fast-dual", nargs="+", type=int, choices=(0, 1), default=[int(Pipeline.fast_dual)])
    p.add_argument(
        "--phases",
        nargs="+",
        type=int,
        choices=(4, 3, 2),
        default=[4],
        help="Input-group expert matmul passes. Start with 4 as control. Two passes use phases 0 and 2.",
    )
    p.add_argument("--layers", type=int, nargs="+", default=[5])
    p.add_argument("--expert-vc", nargs="+", choices=Pipeline.vc_modes, default=["inherit"])
    p.add_argument("--read-mode", type=int, nargs="+", choices=range(8), default=[Pipeline.read_mode])
    p.add_argument("--side-shortcut", type=int, nargs="+", choices=(0, 1), default=[int(Prompt.side_shortcut)])
    p.add_argument("--block", type=int, nargs="+", choices=range(16), default=[Pipeline.block])
    p.add_argument("--reader-mode", type=int, nargs="+", choices=range(8), default=[Pipeline.reader_mode])
    p.add_argument("--reader-store", type=int, nargs="+", choices=range(4), default=[0])
    p.add_argument("--early-column", type=int, nargs="+", choices=(0, 1), default=[0])
    p.add_argument("--row-gather", type=int, nargs="+", choices=range(5), default=[0])
    p.add_argument("--slot-reuse", type=int, nargs="+", choices=(0, 128, 256), default=[0])
    p.add_argument("--subpanels", type=int, nargs="+", choices=(0, 1), default=[0])
    p.add_argument("--half-sum", type=int, nargs="+", choices=(0, 1, 2), default=[Prompt.half_sum])
    p.add_argument("--paired-shared", type=int, nargs="+", choices=(0, 1, 2, 3), default=[Prompt.paired_shared])
    p.add_argument("--shared-network", type=int, nargs="+", choices=range(4), default=[Pipeline.shared_network])
    p.add_argument("--packet-tiles", type=int, nargs="+", choices=(2, 3, 4, 6, 8, 12), default=[Pipeline.packet_tiles])
    p.add_argument(
        "--projection-ahead", type=int, nargs="+", choices=(0, 1, 2, 4, 6, 8), default=[int(Prompt.projection_ahead)]
    )
    p.add_argument("--fourth-start", type=int, nargs="+", default=[0])
    p.add_argument("--sum-triplets", type=int, nargs="+", choices=(0, 1), default=[int(Prompt.sum_triplets)])
    p.add_argument("--sum-ahead", type=int, nargs="+", choices=range(4), default=[Prompt.sum_ahead])
    p.add_argument("--w1-pieces", type=int, nargs="+", choices=(0, 1, 2, 4), default=[Prompt.w1_pieces])
    p.add_argument(
        "--shared-ahead",
        type=int,
        nargs="+",
        choices=range(4),
        default=[Prompt.shared_ahead],
        help="Prefetch packed shared W2 (1), expansion (2), or both (3), with 0 as the comparison",
    )
    p.add_argument("--early-shared", type=int, nargs="+", choices=(0, 1, 2), default=[int(Prompt.early_shared)])
    p.add_argument("--packed-shared", type=int, nargs="+", choices=(0, 1), default=[Prompt.packed_shared])
    p.add_argument("--split-shared", type=int, nargs="+", choices=(0, 1, 2), default=[int(Prompt.split_shared)])
    p.add_argument("--pipeline-input", type=int, nargs="+", choices=(0, 1), default=[Prompt.pipeline_input])
    p.add_argument("--stage-shared", type=int, nargs="+", choices=(0, 1), default=[Prompt.stage_shared])
    p.add_argument("--feed", type=int, nargs="+", choices=(0, 2, 3, 4), default=[Prompt.feed])
    p.add_argument("--routing", type=int, nargs="+", choices=range(16), default=[Prompt.routing])
    p.add_argument("--diagonals", type=int, nargs="+", choices=range(4), default=[Prompt.diagonals])
    p.add_argument("--steady-projection", type=int, nargs="+", choices=range(4), default=[Prompt.steady_projection])
    p.add_argument("--projection-lead", type=int, nargs="+", choices=range(4), default=[Prompt.projection_lead])
    p.add_argument("--gate-readers", type=int, nargs="+", choices=(0, 1, 2), default=[Prompt.gate_readers])
    p.add_argument("--lane-bias", type=int, nargs="+", choices=(0, *range(7, 17)), default=[0])
    p.add_argument("--lane-plan", type=int, nargs="+", choices=range(4), default=[Prompt.lane_plan])
    p.add_argument("--planner", type=int, nargs="+", choices=range(5), default=[Prompt.planner])
    p.add_argument("--route-rows", type=int, nargs="+", choices=(224, 168, 112, 280), default=[Prompt.route_rows])
    p.add_argument("--defer-scatter", type=int, nargs="+", choices=(0, 1), default=[int(Pipeline.defer_scatter)])
    p.add_argument("--async-notify", type=int, nargs="+", choices=range(4), default=[Pipeline.async_notify])
    p.add_argument("--w1-lag", type=int, nargs="+", choices=range(4), default=[Pipeline.w1_lag])
    p.add_argument("--compare-prompt", action="store_true")
    p.add_argument("--small-groups", type=int, nargs="+", choices=(0, 16, 32), default=[Pipeline.small_groups])
    p.add_argument("--fused-mix", type=int, nargs="+", choices=range(5), default=[Prompt.fused_mix])
    p.add_argument("--stage-mix", type=int, nargs="+", choices=range(8), default=[Prompt.stage_mix])
    p.add_argument(
        "--prompt-activation", type=int, nargs="+", choices=(0, 1, 2, 3), default=[int(Pipeline.prompt_activation)]
    )
    p.add_argument("--lane-pairing", nargs="+", type=int, choices=range(11), default=[Pipeline.lane_pairing])
    p.add_argument("--move-readers", nargs="+", type=int, choices=range(64), default=[Pipeline.move_readers])
    p.add_argument("--lane-networks", nargs="+", type=int, choices=range(8), default=[Pipeline.lane_networks])
    p.add_argument("--bank-networks", type=int, nargs="+", default=[Pipeline.bank_networks])
    p.add_argument("--asymmetric", nargs="+", type=int, choices=range(1024), default=[Pipeline.asymmetric])
    p.add_argument(
        "--column-reads", nargs="+", type=int, choices=(0, 1, 2, 3, 5, 6, 7), default=[Pipeline.column_reads]
    )
    p.add_argument("--networks", type=int, nargs="+", choices=range(4), default=[Pipeline.networks])
    p.add_argument("--balance", type=int, nargs="+", choices=range(17), default=[Pipeline.balance])
    p.add_argument("--tiled-hidden", type=int, nargs="+", choices=(0, 1), default=[int(Prompt.tiled_hidden)])
    p.add_argument(
        "--dram-reorder",
        nargs="+",
        type=int,
        choices=range(4),
        default=[0],
        help="Read expert inputs from DRAM. 1 first half, 2 second, 3 all",
    )
    p.add_argument(
        "--tail-plan",
        nargs="+",
        type=int,
        choices=range(6),
        help="T4096 local plans, 128/64/32 normalized rows, optionally return half-panel credits",
    )
    p.add_argument("--normalize-half", type=int, nargs="+", choices=(0, 1), default=[int(Prompt.normalize_half)])
    p.add_argument("--expand-rows", type=int, nargs="+", choices=(0, 32, 64), default=[Prompt.expand_rows])
    p.add_argument("--pair-tail", type=int, choices=(0, 1), nargs="+", default=[int(Prompt.pair_tail)])
    p.add_argument("--pack-activation", type=int, nargs="+", choices=range(3), default=[Pipeline.pack_activation])
    p.add_argument("--dual-rows", type=int, nargs="+", choices=range(4), default=[Pipeline.dual_rows])
    p.add_argument("--w2-quarters", type=int, nargs="+", choices=(0, 1), default=[int(Prompt.w2_quarters)])
    p.add_argument("--publish-rows", type=int, nargs="+", choices=(1, 2, 4, 8), default=[Prompt.publish_rows])
    p.add_argument("--pull-rows", type=int, nargs="+", choices=(1, 2, 4, 8, 16), default=[Prompt.pull_rows])
    p.add_argument("--stalls", action="store_true")
    p.add_argument("--sender-stalls", action="store_true", help="Profile both links during the T4096 pipeline sweep")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--guard-projection", action="store_true")
    p.add_argument("--parallel", action="store_true", default=Prompt.parallel)
    p.add_argument("--fast-projection", action="store_true", default=Prompt.fast_projection)
    p.add_argument("--panel-projection", action="store_true", default=Prompt.panel_projection)
    p.add_argument("--l1-projection", action="store_true", default=Prompt.l1_projection)
    p.add_argument("--window", type=int, choices=(64, 128, 256), default=Prompt.window)
    p.add_argument(
        "--short-fourth", action="store_true", help="Compare T128 fourth-lane cuts against the normal three streams"
    )
    p.add_argument(
        "--short-pipeline",
        nargs="+",
        choices=pipeline_cases.short_schedules(),
        help="Compare T128 input, gather and split DMA schedules against the three-lane control",
    )
    p.add_argument(
        "--medium-pipeline",
        nargs="+",
        choices=read_channels.medium_schedules(),
        help="Compare T1024 or T2048 local schedules against the ordinary medium path",
    )
    p.add_argument("--late-vc", nargs="+", choices=read_channels.CHANNELS)
    p.add_argument(
        "--expert-pipeline",
        nargs="+",
        choices=pipeline_cases.schedules(),
        help="Compare packed split, latent tilization and local slot reuse on the all_late2 schedule",
    )
    p.add_argument("--precise-scale", action="store_true", help="Keep the FP32 reciprocal like the serving profiles")
    a = p.parse_args()
    if a.sender_stalls and not (a.expert_pipeline and a.profile and a.stalls):
        p.error("--sender-stalls requires --expert-pipeline with --profile --stalls")
    if a.medium_pipeline:
        # Require a clean baseline. controls() inserts the inherited
        # four-phase pass before the two-phase comparison.
        options = {
            "folder",
            "cache",
            "rows",
            "layers",
            "dual",
            "phases",
            "balance",
            "fast_dual",
            "expert_vc",
            "medium_pipeline",
            "profile",
            "stalls",
            "precise_scale",
        }
        if not (
            a.dual
            and a.rows in ([1024], [2048])
            and a.phases == [2]
            and a.balance == [0]
            and a.fast_dual == [1]
            and a.expert_vc == ["one"]
            and (a.profile or not a.stalls)
            and all(v == p.get_default(k) for k, v in vars(a).items() if k not in options)
        ):
            p.error(
                "Use --medium-pipeline with --dual --rows 1024 or 2048 "
                "--phases 2 --balance 0 --fast-dual 1 --expert-vc one"
            )
    if a.short_pipeline and not (
        a.dual
        and a.rows == [128]
        and a.phases == [2]
        and a.balance == [0]
        and a.fast_dual == [1]
        and a.expert_vc == ["inherit"]
        and a.prompt_activation == [1]
        and not (a.short_fourth or a.compare_prompt or any(a.dual_rows + a.pack_activation))
        and (a.profile or not a.stalls)
    ):
        p.error("Use --short-pipeline with --dual --rows 128 --phases 2 --balance 0 --fast-dual 1")
    if a.expert_pipeline and (
        a.expert_pipeline[0] != "all_late2"
        or a.tail_plan != [0]
        or a.compare_wide
        or a.late_vc
        or any(a.lane_bias + a.dram_reorder + a.pack_activation + a.dual_rows + a.split_shared)
        or a.prompt_activation != [1]
        or a.guard_projection
        or (a.stalls and not a.profile)
    ):
        p.error("Use --expert-pipeline all_late2 ... with a clean --tail-plan 0 baseline and --profile for --stalls")
    if a.late_vc and (a.tail_plan != [0] or a.compare_wide or any(a.lane_bias) or any(a.dram_reorder)):
        p.error("--late-vc requires a clean --tail-plan 0 baseline")
    if a.short_fourth and not (
        a.dual
        and a.rows == [128]
        and a.phases == [2]
        and a.balance == [0]
        and a.fast_dual == [1]
        and not a.stalls
        and not a.compare_prompt
    ):
        p.error("--short-fourth needs --dual --rows 128 --phases 2 --balance 0 --fast-dual 1 without stall probes")
    if a.compare_wide and (a.tail_plan != [0] or any(a.dram_reorder) or a.stalls):
        p.error("--compare-wide requires --tail-plan 0 without gather or stall probes")
    if a.tail_plan is not None and (
        a.tail_plan[0] != 0
        or a.rows != [4096]
        or not a.dual
        or a.phases != [2]
        or a.balance != [0]
        or a.fast_dual != [1]
        or a.expert_vc != ["one"]
        or any(a.normalize_half)
        or any(a.lane_plan)
        or a.compare_prompt
        or any(a.slot_reuse)
        or any(a.reader_store)
    ):
        p.error("Use --tail-plan 0 N with --rows 4096 --dual --phases 2 --balance 0 --expert-vc one --fast-dual 1")
    if any(a.dram_reorder) and (a.tail_plan != [0] or a.dram_reorder[0]):
        p.error("Use --dram-reorder 0 N with --tail-plan 0")
    if any(a.lane_bias) and (a.tail_plan != [0] or a.lane_bias[0] or a.compare_wide or any(a.dram_reorder)):
        p.error("Use --lane-bias 0 N with --tail-plan 0 on local plans")
    experiments = [
        (case, plan, dram, bias)
        for case in controls(a)
        for plan in (a.tail_plan if a.tail_plan and case[1] == 2 else [None])
        for dram in (a.dram_reorder if plan is not None else [0])
        for bias in (a.lane_bias if plan is not None else [0])
    ]
    if a.rows is None:
        a.rows = [128] if a.dual or min(a.phases) < 4 else [16, 128]
    if any(a.early_column) and (a.early_column[0] or a.rows != [4096]):
        p.error("Start with --early-column 0 for a 4096-row projection control")
    if any(a.lane_plan) and (a.lane_plan[0] or not a.dual or a.balance != [0] or a.rows != [4096]):
        p.error("Use --lane-plan 0 N with --dual --balance 0 --rows 4096")
    if any(a.pack_activation) and (
        a.pack_activation[0] or not a.dual or 2 not in a.phases or a.fast_dual != [1] or a.prompt_activation != [1]
    ):
        p.error("Use --pack-activation 0 1 2 with --dual --phases 2 --fast-dual 1 --prompt-activation 1")
    if any(a.dual_rows) and (a.dual_rows[0] or not a.dual or 2 not in a.phases or a.fast_dual != [1]):
        p.error("Use --dual-rows 0 1 2 3 with --dual --phases 2 --fast-dual 1")
    if any(a.fourth_start) and (
        a.fourth_start[0]
        or a.rows != [4096]
        or not a.dual
        or 2 not in a.phases
        or a.balance != [0]
        or a.fast_dual != [1]
    ):
        p.error("Use --fourth-start 0 384 with --rows 4096 --dual --fast-dual 1 --phases 2 --balance 0")
    if any(a.w2_quarters) or a.publish_rows != [1]:
        if a.w2_quarters[0] or a.publish_rows[0] != 1 or set(a.rows) - {2048, 4096} or a.compare_prompt:
            p.error("Use --w2-quarters 0 1 and --publish-rows 1 4 only on full 2048/4096 windows")
    if any(a.tiled_hidden) and (a.tiled_hidden[0] or set(a.rows) - {2048, 4096} or a.compare_prompt):
        p.error("Use --tiled-hidden 0 1 for staged shared W1 and packed W2")
    if any(a.normalize_half) and (a.normalize_half[0] or set(a.rows) - {2048, 4096} or a.compare_prompt):
        p.error("Use --normalize-half 0 1 on complete 2048 or 4096 row windows")
    if any(a.shared_ahead) and (a.shared_ahead[0] or set(a.rows) - {2048, 4096} or a.compare_prompt):
        p.error("Use --shared-ahead 0 1 2 3 with packed shared projections at 2048 or 4096 rows")
    if a.expert_vc != ["inherit"] and (a.expert_vc[0] != "inherit" or min(a.rows) < 512 or any(a.read_mode)):
        p.error("Start with --expert-vc inherit at 512 rows or more with --read-mode 0")
    reduced = min(a.phases) < 4
    if a.phases[0] != 4 or (reduced and not (a.dual or a.input_groups)):
        p.error("Use --input-groups or --dual with --phases 4 3 2 for paired checks against HiFi4")
    if any(a.fast_dual) and not a.dual:
        p.error("--fast-dual 1 requires --dual")
    if a.dual or reduced:
        if min(a.rows) < 128 or a.compare_prompt or (min(a.rows) <= 512 and set(a.small_groups) != {32}):
            p.error("Split weights and reduced phases require the M32 partitioned prompt path from 128 rows")
    MoE.dual = a.dual
    MoE.input_groups = a.input_groups
    Prompt.profile_stalls = a.stalls
    Prompt.window = a.window
    Prompt.l1_projection = a.l1_projection
    Prompt.panel_projection = a.panel_projection
    Prompt.fast_projection = a.fast_projection
    Prompt.parallel = a.parallel
    Prompt.guard_projection = a.guard_projection
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=64000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        b = Exchange(mesh, links=2).reserve(max(a.rows))
        for i in a.layers:
            gold = torch.load(a.folder / f"layer_{i:02d}.pt", weights_only=True, mmap=True)
            layer = MoE(mesh, ckpt, i, a.cache)
            if a.precise_scale:
                layer.wide.scalar_mode = "both"
            for n in a.rows:
                control = None
                modes = product(
                    a.pull_rows, a.pair_tail, a.balance, a.small_groups, a.stage_mix, a.networks, a.prompt_activation
                )
                if a.compare_prompt:
                    assert n in (128, 512, 2048)
                    modes = [(8, 0, 0, 0, 0, 0, 0)]
                    if n == 128:
                        modes += [(8, 0, 0, m, 4, 0, 1) for m in (16, 32)]
                    elif n == 512:
                        modes += [(8, 0, 0, 32, 4, 0, 1)]
                    else:
                        modes += [(8, 0, 0, 0, 4, 0, 0)]
                for (
                    (burst, pair, balance, small, stage, networks, activation),
                    ahead,
                    lag,
                    defer_scatter,
                    notify,
                    route_rows,
                    sum_ahead,
                    triplets,
                    fourth_start,
                    w1_pieces,
                    packed_shared,
                    shared_ahead,
                    early_shared,
                    split_shared,
                    stage_shared,
                    pipeline_input,
                    feed,
                    routing,
                    diagonals,
                    expand_rows,
                    dual_rows,
                    pack_activation,
                    w2_quarters,
                    publish_rows,
                    tiled_hidden,
                    normalize_half,
                    gate_readers,
                    projection_lead,
                    planner,
                    lane_plan,
                    packet_tiles,
                    mode,
                    ((expert_vc, phases, slot_reuse, reader_store), tail_plan, dram, lane_bias),
                    side,
                    network,
                    half,
                    readers,
                    block,
                    paired_shared,
                    lane_networks,
                    asymmetric,
                    bank_networks,
                    column_reads,
                    lane_pairing,
                    move_readers,
                    fast_dual,
                    early_column,
                    row_gather,
                    subpanels,
                    fused_mix,
                    steady_projection,
                ) in product(
                    modes,
                    a.projection_ahead,
                    a.w1_lag,
                    a.defer_scatter,
                    a.async_notify,
                    a.route_rows,
                    a.sum_ahead,
                    a.sum_triplets,
                    a.fourth_start,
                    a.w1_pieces,
                    a.packed_shared,
                    a.shared_ahead,
                    a.early_shared,
                    a.split_shared,
                    a.stage_shared,
                    a.pipeline_input,
                    a.feed,
                    a.routing,
                    a.diagonals,
                    a.expand_rows,
                    a.dual_rows,
                    a.pack_activation,
                    a.w2_quarters,
                    a.publish_rows,
                    a.tiled_hidden,
                    a.normalize_half,
                    a.gate_readers,
                    a.projection_lead,
                    a.planner,
                    a.lane_plan,
                    a.packet_tiles,
                    a.read_mode,
                    experiments,
                    a.side_shortcut,
                    a.shared_network,
                    a.half_sum,
                    a.reader_mode,
                    a.block,
                    a.paired_shared,
                    a.lane_networks,
                    a.asymmetric,
                    a.bank_networks,
                    a.column_reads,
                    a.lane_pairing,
                    a.move_readers,
                    a.fast_dual,
                    a.early_column,
                    a.row_gather,
                    a.subpanels,
                    a.fused_mix,
                    a.steady_projection,
                ):
                    Prompt.reader_store = reader_store
                    print("reader store", reader_store, flush=True)
                    Prompt.early_column = bool(early_column)
                    if any(a.early_column):
                        print("early column", early_column, flush=True)
                    Prompt.row_gather = row_gather
                    print("row gather", row_gather, flush=True)
                    Prompt.slot_reuse = slot_reuse
                    print("slot reuse", slot_reuse, flush=True)
                    Prompt.subpanels = subpanels
                    print("subpanels", subpanels, flush=True)
                    Prompt.steady_projection = steady_projection
                    if any(a.steady_projection):
                        print("steady projection", steady_projection, flush=True)
                    Prompt.fused_mix = fused_mix
                    print("fused mix", fused_mix, flush=True)
                    if a.dual or a.input_groups:
                        Pipeline.fast_dual = bool(fast_dual)
                        Pipeline.phases = phases
                        print("dual" if a.dual else "input groups", "fast", fast_dual, "phases", phases, flush=True)
                    Prompt.paired_shared = paired_shared
                    print("paired shared", paired_shared, flush=True)
                    Pipeline.block = block
                    print("block", block, flush=True)
                    Pipeline.reader_mode = readers
                    print("reader mode", readers, flush=True)
                    Prompt.half_sum = None if half is None else bool(half)
                    Prompt.window = 64 if half == 2 else a.window
                    print("half sum", half, flush=True)
                    Pipeline.shared_network = network
                    print("shared network", network, flush=True)
                    Prompt.side_shortcut = bool(side)
                    print("side shortcut", side, flush=True)
                    Pipeline.read_mode = mode
                    Pipeline.expert_vc = expert_vc
                    print("expert VC", expert_vc, flush=True)
                    print("read mode", mode, flush=True)
                    Pipeline.packet_tiles = packet_tiles
                    print("packet tiles", packet_tiles, flush=True)
                    Prompt.projection_ahead = ahead
                    Prompt.route_rows = route_rows
                    Prompt.sum_triplets = bool(triplets)
                    Prompt.fourth_start = fourth_start if phases == 2 else 0
                    if any(a.fourth_start):
                        print("fourth start", Prompt.fourth_start, flush=True)
                    print("sum triplets", triplets, flush=True)
                    Prompt.sum_ahead = sum_ahead
                    print("sum ahead", sum_ahead, flush=True)
                    Prompt.w1_pieces = w1_pieces
                    print("W1 pieces", w1_pieces, flush=True)
                    Prompt.packed_shared = None if packed_shared is None else bool(packed_shared)
                    print("packed shared", packed_shared, flush=True)
                    Prompt.shared_ahead = shared_ahead
                    print("shared ahead", shared_ahead, flush=True)
                    Prompt.split_shared = split_shared
                    print("split shared", split_shared, flush=True)
                    Prompt.pipeline_input = pipeline_input
                    print("pipeline input", pipeline_input, flush=True)
                    Prompt.early_shared = early_shared
                    print("early shared", early_shared, flush=True)
                    Prompt.stage_shared = stage_shared
                    print("stage shared", stage_shared, flush=True)
                    Prompt.feed = feed
                    print("feed", feed, flush=True)
                    Prompt.routing = routing
                    print("routing", routing, flush=True)
                    Prompt.diagonals = diagonals
                    print("diagonals", diagonals, flush=True)
                    Pipeline.pack_activation = pack_activation if phases == 2 else 0
                    if any(a.pack_activation):
                        print("pack activation", Pipeline.pack_activation, flush=True)
                    Pipeline.dual_rows = dual_rows if phases == 2 else 0
                    if any(a.dual_rows):
                        print("dual rows", Pipeline.dual_rows, flush=True)
                    Prompt.w2_quarters = bool(w2_quarters)
                    Prompt.publish_rows = publish_rows
                    if any(a.w2_quarters) or a.publish_rows != [1]:
                        print("W2 quarters", w2_quarters, "publish rows", publish_rows, flush=True)
                    Prompt.tiled_hidden = bool(tiled_hidden)
                    if any(a.tiled_hidden):
                        print("tiled hidden", tiled_hidden, flush=True)
                    Prompt.normalize_half = bool(normalize_half)
                    print("normalize half", normalize_half, flush=True)
                    Prompt.expand_rows = expand_rows
                    print("expand rows", expand_rows, flush=True)
                    Prompt.projection_lead = projection_lead
                    print("projection lead", projection_lead, flush=True)
                    Prompt.gate_readers = gate_readers
                    print("gate readers", gate_readers, flush=True)
                    Prompt.lane_plan = lane_plan
                    print("lane plan", lane_plan, flush=True)
                    Prompt.planner = planner
                    print("planner", planner, flush=True)
                    print("route rows", route_rows, flush=True)
                    Pipeline.defer_scatter = bool(defer_scatter)
                    print("defer scatter", defer_scatter, flush=True)
                    Pipeline.async_notify = notify
                    print("async notify", notify, flush=True)
                    Pipeline.w1_lag = lag
                    print("W1 lag", lag, flush=True)
                    print("projection ahead", ahead, flush=True)
                    print("compare", i, n, small, stage, activation, flush=True)
                    Prompt.stage_mix = stage
                    Pipeline.prompt_activation = activation
                    print("activation", activation, flush=True)
                    Pipeline.networks = networks
                    Pipeline.lane_networks = lane_networks
                    Pipeline.asymmetric = asymmetric
                    Pipeline.bank_networks = bank_networks
                    print("bank networks", bank_networks, flush=True)
                    Pipeline.column_reads = column_reads
                    Pipeline.lane_pairing = lane_pairing
                    Pipeline.move_readers = move_readers
                    print("lane pairing", lane_pairing, flush=True)
                    print("move readers", move_readers, flush=True)
                    print("lane networks", lane_networks, flush=True)
                    print("asymmetric", asymmetric, flush=True)
                    print("column reads", column_reads, flush=True)
                    print("stage mix", stage, "networks", networks, flush=True)
                    print("small groups", small, flush=True)
                    Pipeline.small_groups = small
                    Pipeline.balance = balance
                    print("balance", balance, flush=True)
                    print("paired tail", pair, flush=True)
                    Prompt.pair_tail = bool(pair)
                    print("pull rows", burst, flush=True)
                    Prompt.pull_rows = burst
                    Prompt.local_plans = tail_plan is not None
                    Prompt.lane_bias = lane_bias
                    if any(a.lane_bias):
                        print("lane bias", lane_bias, flush=True)
                    Prompt.dram_reorder = dram
                    if any(a.dram_reorder):
                        print("DRAM reorder", dram, flush=True)
                    if tail_plan is not None:
                        Prompt.first_norm_rows = (128, 64, 32)[tail_plan % 3]
                        Prompt.normalize_half = Prompt.first_norm_rows < 128
                        Prompt.half_credit = tail_plan >= 3
                        print(
                            "tail plan",
                            tail_plan,
                            "first norm",
                            Prompt.first_norm_rows,
                            "half credit",
                            Prompt.half_credit,
                            flush=True,
                        )
                    output = run(
                        mesh,
                        layer,
                        b,
                        gold,
                        ckpt(f"layers.{i}.router_biases"),
                        n,
                        lambda key: ckpt(f"layers.{i}." + key),
                        a.profile,
                    )
                    if control is None:
                        assert expert_vc == "inherit" and phases == 4
                        if a.dual:
                            assert slot_reuse == reader_store == 0
                        control = output
                    else:
                        assert control.keys() == output.keys()
                        for key in control:
                            assert torch.equal(control[key], output[key]), (i, n, burst, key, fast_dual, phases)
                        if a.dual or a.input_groups:
                            mode = "dual" if a.dual else "input groups"
                            print(mode, "snapshots exact", i, n, fast_dual, phases, flush=True)
                    medium = a.medium_pipeline and phases == 2
                    if (a.expert_pipeline and tail_plan == 0) or medium:
                        assert phases == 2 and expert_vc == "one"
                        base = read_channels.channel_schedules()["all_late2"]
                        for name in a.medium_pipeline or a.expert_pipeline:
                            if medium:
                                assert n in (1024, 2048) and tail_plan is None and not a.expert_pipeline
                                settings = dict(local_plans=True, medium_reads=name)
                                pack, first = 0, 128
                            else:
                                options, pack, first = pipeline_cases.schedules()[name]
                                settings = dict(
                                    local_reads={**base, **options},
                                    first_norm_rows=first,
                                    normalize_half=first < 128,
                                    profile_sender=a.sender_stalls,
                                )
                            with patch.multiple(Prompt, **settings), patch.object(Pipeline, "pack_activation", pack):
                                reads = read_channels.medium_schedules()[name] if medium else Prompt.local_reads
                                print("expert pipeline", name, reads, pack, first, flush=True)
                                candidate = run(
                                    mesh,
                                    layer,
                                    b,
                                    gold,
                                    ckpt(f"layers.{i}.router_biases"),
                                    n,
                                    lambda key: ckpt(f"layers.{i}." + key),
                                    a.profile,
                                )
                                assert candidate.keys() == control.keys()
                                for key in control:
                                    assert torch.equal(control[key], candidate[key]), (i, name, key)
                                    assert torch.equal(
                                        control[key].contiguous().view(torch.uint8),
                                        candidate[key].contiguous().view(torch.uint8),
                                    ), (i, name, key)
                                print("expert pipeline snapshots exact", i, name, flush=True)
                    if a.late_vc and tail_plan == 0:
                        assert phases == 2 and expert_vc == "one"
                        for vc in a.late_vc:
                            with patch.object(Pipeline, "expert_vc", vc):
                                print("late VC", vc, flush=True)
                                candidate = run(
                                    mesh,
                                    layer,
                                    b,
                                    gold,
                                    ckpt(f"layers.{i}.router_biases"),
                                    n,
                                    lambda key: ckpt(f"layers.{i}." + key),
                                    a.profile,
                                )
                                assert candidate.keys() == control.keys()
                                for key in control:
                                    assert torch.equal(control[key], candidate[key]), (i, vc, key)
                                print("late snapshots exact", i, vc, flush=True)
                    if a.short_pipeline and phases == 2:
                        for name in a.short_pipeline:
                            opts = pipeline_cases.short_schedules()[name]
                            with patch.object(Prompt, "short_reads", opts):
                                print("short pipeline", name, opts, flush=True)
                                candidate = run(
                                    mesh,
                                    layer,
                                    b,
                                    gold,
                                    ckpt(f"layers.{i}.router_biases"),
                                    n,
                                    lambda key: ckpt(f"layers.{i}." + key),
                                    a.profile,
                                )
                                assert control.keys() == candidate.keys()
                                for key in control:
                                    assert torch.equal(control[key], candidate[key]), (i, name, key)
                                    assert torch.equal(
                                        control[key].contiguous().view(torch.uint8),
                                        candidate[key].contiguous().view(torch.uint8),
                                    ), (i, name, key)
                                print("short pipeline snapshots exact", i, name, flush=True)
                    if a.short_fourth and phases == 2:
                        for cut in (3, 24, 48, 96):
                            with patch.object(Prompt, "short_fourth", cut):
                                print("T128 fourth lane cut", cut, flush=True)
                                candidate = run(
                                    mesh,
                                    layer,
                                    b,
                                    gold,
                                    ckpt(f"layers.{i}.router_biases"),
                                    n,
                                    lambda key: ckpt(f"layers.{i}." + key),
                                    False,
                                )
                                assert control.keys() == candidate.keys()
                                for key in control:
                                    assert torch.equal(control[key], candidate[key]), (i, cut, key)
                                print("short fourth snapshots exact", i, cut, flush=True)
                    if a.compare_wide and tail_plan == 0:
                        assert n == 4096 and len(gold["input"]) == n
                        with patch.object(Prompt, "dram_reorder", 2):
                            longer = Exchange(mesh, links=2).reserve(8192)
                            for use_dram in (2, 3):
                                Prompt.dram_reorder = use_dram
                                print("wide plan DRAM", use_dram, flush=True)
                                extended = run(
                                    mesh,
                                    layer,
                                    longer,
                                    gold,
                                    ckpt(f"layers.{i}.router_biases"),
                                    8192,
                                    lambda key: ckpt(f"layers.{i}." + key),
                                    False,
                                )
                                assert control.keys() == extended.keys()
                                for key in control:
                                    first, last = extended[key].chunk(2)
                                    assert torch.equal(first, control[key]) and torch.equal(last, control[key]), (
                                        i,
                                        use_dram,
                                        key,
                                    )
                                print("wide snapshots exact", i, use_dram, flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
