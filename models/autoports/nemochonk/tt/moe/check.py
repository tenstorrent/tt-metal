# SPDX-License-Identifier: Apache-2.0
"""Exercise routing, rank exchange and residual updates on real fp32 trajectories."""

import argparse
from copy import copy
from itertools import product
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, rms, snapshot_path
from ..check_dense import check, check_ffn_tp
from ..dense import flat, ring
from ..probe import traced_us
from . import MoE, MoeExchange, layout


def unpack(tensor):
    return ring.tile_rows_to_flat(ttnn.to_torch(ttnn.get_device_tensors(tensor)[0]), 1024)


def verify_shared_w1(layer, ckpt, index):
    from ...reference.bfp import rounded

    expected = rounded(ckpt(f"layers.{index}.shared_experts.w1.weight"))
    assert layer.short_w1 is not None
    for rank, device in enumerate(ttnn.get_device_tensors(layer.short_w1)):
        actual = ttnn.to_torch(device).float().reshape(4, 3072, 8, 32)
        actual = actual.permute(2, 0, 3, 1).reshape(1024, 3072)
        target = expected.chunk(4)[rank]
        assert torch.equal(actual, target), (rank, index, (actual - target).abs().max().item())
        print("native W1 exact", index, rank, target.numel(), flush=True)


def verify_expert_storage(layer, ckpt, index):
    """Reassemble selected checkpoint matrices from the actual per-bank device contents."""
    assert layer.input_groups
    for matrix, chunks in enumerate((layer.up, layer.down), 1):
        width = 24 if matrix == 1 else 32
        # Inspect the first and last groups, with the first and last ID
        # inside each. The TP shards cover complementary axes in W1/W2.
        for chunk in (0, len(chunks) - 1):
            actual = []
            for rank in ttnn.get_device_tensors(chunks[chunk]):
                if layer.dual:
                    from ...encoding.pack import decode_rank

                    actual.append(decode_rank(ttnn.to_torch(rank), matrix - 1, [0, -1]))
                    continue
                tiles = ttnn.to_torch(rank).reshape(layout.GROUP, 96, 32, 8, 32)
                rows = tiles[[0, -1]].permute(0, 3, 1, 2, 4)
                w = rows.reshape(2, -1, width, 32, 32).transpose(2, 3).reshape(2, -1, width * 32)
                actual.append(w.float())
            joined = torch.cat(actual, dim=matrix)
            for n, expert in enumerate((chunk * layout.GROUP, (chunk + 1) * layout.GROUP - 1)):
                ref = ckpt(f"layers.{index}.experts.{expert}.w{matrix}.weight")
                assert torch.equal(joined[n], ref), (index, expert, matrix, (joined[n] - ref).abs().max().item())
                print("exact weight", index, expert, matrix, ref.numel(), flush=True)


def check_projection(layer, bind, gold, pos, ckpt, index):
    """Keep the actual router live in both runs. Compare before scratch is reused."""

    reference = gold["shortcut"][pos].reshape(-1, 3072)
    batch = len(reference)
    target = reference @ ckpt(f"layers.{index}.routed_expert_down_proj.weight").T

    def capture(model):
        op, view = bind(model)
        op()

        def read(name, pages=1):
            rows = []
            for tensor in ttnn.get_device_tensors(view[name]):
                raw = ring.tile_rows_to_flat(ttnn.to_torch(tensor), batch * pages * 1024)
                rows.append(raw.reshape(batch, -1).clone())
            assert len(rows) == 4
            return torch.stack(rows)

        scores = read("scores").view(torch.int32)
        selection = read("selected").view(torch.int32)
        route = torch.cat((scores, selection[..., :10], selection[..., 16:26]), -1)
        if model.routed_precision & 4:
            # Inspect the actual 4 x 4-page receive buffers before reuse.
            tail = read("tp_recv", 16).reshape(4, batch, 4, 4096)[..., 3072:].view(torch.int16)
            assert torch.equal(tail, tail[0].expand_as(tail)), "TP payload differs across replicas"
            assert not tail[..., 768:].any(), "TP padding changed"
            bits = tail[0, ..., :768]
            magnitude = bits.int() & 0x7FFF
            assert ((magnitude >= 128) & (magnitude < 0x7C80)).all(), "Invalid TP code"
            a, b, c, d = ((bits - 128).view(torch.float16).float() * 8).unbind(1)
            reduced = (a + b) + (c + d)
            gamma = ckpt(f"layers.{index}.routed_expert_norm.weight")
            expected = rms(reduced, gamma)
            actual = read("normalized").float()[..., :768]
            assert torch.equal(actual, actual[0].expand_as(actual)), "Normalized TP sum differs across replicas"
            rel = (actual[0] - expected).norm() / expected.norm()
            assert rel < 0.01, (index, batch, rel)
            print(f"L{index} B{batch} TP normalize rel {rel.item():.8g}")
        raw = read("latent", model.latent_pages)
        value = raw.view(torch.float32) if model.latent_pages == 2 else raw.float()
        value = value[..., :768]
        assert torch.isfinite(value).all()
        if model.latent_pages == 2:
            assert not (value.view(torch.int32) & 0x1FFF).any(), "Expected ten-bit fraction"
        assert torch.equal(value, value[0].expand_as(value)), "Latent differs across TP replicas"
        error = (value[0] - target).norm() / target.norm()
        assert error < 0.01, (index, batch, error)
        return op, view, route, error.item()

    control = copy(layer)
    control.routed_precision = 0
    control.shared_tp = False
    _, _, before, base = capture(control)
    op, view, after, trial = capture(layer)
    assert torch.equal(before, after), "Gate scores, expert IDs or mixture weights changed"
    assert torch.equal(after, after[0].expand_as(after)), "Gate differs across TP replicas"
    print(f"paired L{index} B{batch} mode {layer.routed_precision} gate exact latent rel {base:.8g} -> {trial:.8g}")
    return op, view


def validate(view, gold, pos, ckpt, index):
    selected = unpack(view["selected"])
    ids = selected.view(torch.int32)[:10].long()
    weights = selected.view(torch.float32)[16:26]
    expected = gold["expert_ids"][pos]
    print("ids", ids.tolist(), "reference", expected.tolist())
    print("weights", weights.tolist(), "reference", gold["expert_weights"][pos].tolist())
    print("scores", unpack(view["scores"]).view(torch.float32)[:10].tolist())
    latent = unpack(view["latent"])
    if MoE.routed_precision & 2:
        latent = latent.view(torch.float32)
    print("latent", latent[:10].tolist(), "normalized", unpack(view["normalized"])[:10].tolist())
    good = torch.equal(ids.sort().values, expected.sort().values)
    x = ring.tile_rows_to_flat(ttnn.to_torch(ttnn.get_device_tensors(view["shortcut"])[0]), 3072).float()
    bias = ckpt(f"layers.{index}.router_biases")
    gate = ckpt(f"layers.{index}.gate.weight")
    gamma = ckpt(f"layers.{index}.shortcut_moe_pre_norm.weight")
    gains = ckpt(f"layers.{index}.shortcut_moe_reader.read_logit").sigmoid()
    source = gold["input"][pos].bfloat16().float()
    cpu = rms((source * gains[:, None]).sum(0), gamma)
    cpu_gate = ((gate @ cpu).sigmoid() + bias).topk(10).indices
    rounded = cpu.bfloat16().float()
    rounded_gate = ((gate @ rounded).sigmoid() + bias).topk(10).indices
    print(
        "readout",
        index,
        pos,
        "input_only",
        torch.equal(cpu_gate.sort().values, expected.sort().values),
        "rounded",
        torch.equal(rounded_gate.sort().values, expected.sort().values),
        "bf16_differences",
        int((rounded != x).sum()),
        "gain",
        float(torch.dot(cpu, x) / cpu.square().sum()),
    )
    if MoE.correction:
        xx = ring.tile_rows_to_flat(
            ttnn.to_torch(ttnn.get_device_tensors(view["shortcut"])[0]), 9216 if MoE.gate_fraction else 6144
        ).float()[-6144:]
        x = xx[:3072] + xx[3072:]
        print(
            "corrected input relative",
            float((x - gold["shortcut"][pos]).norm() / gold["shortcut"][pos].norm()),
            "low",
            float(xx[3072:].norm()),
        )
    logits = (gate @ x).sigmoid()
    device = unpack(view["scores"]).view(torch.float32)
    ref = (gate @ gold["shortcut"][pos]).sigmoid() + bias
    ref_cut = ref.topk(11).values
    local = (logits + bias).topk(10).indices
    print(
        f"route layer={index} position={pos} exact={good} fp32_margin={ref_cut[9]-ref_cut[10]:.8f} local_match={torch.equal(ids.sort().values,local.sort().values)} max_sigmoid_error={(logits-device).abs().max():.8f}"
    )
    good &= torch.equal(ids.sort().values, (device + bias).topk(10).indices.sort().values)
    if good:
        good &= torch.allclose(
            weights[ids.argsort()], gold["expert_weights"][pos][expected.argsort()], rtol=0.04, atol=0.003
        )
    for key in ("shortcut", "ffn_input", "routed_output", "ffn_output", "output"):
        good &= bool(check(key, view[key], gold[key][pos]))
    return good


def snapshot(views, *, gate=False):
    result = []
    fields = ("ffn_input", "normalized", "routed_output", "ffn_output", "output")
    if gate:
        fields += ("shortcut", "scores")
    for field in fields:
        ranks = ttnn.get_device_tensors(views[field])
        assert len(ranks) == 4
        result.extend(ttnn.to_torch(t).contiguous().view(torch.int16).clone() for t in ranks)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("goldens", type=Path)
    p.add_argument("--verify-expert-storage", action="store_true")
    p.add_argument("--cache", type=Path)
    p.add_argument("--layers", nargs="+", type=int, default=[5])
    p.add_argument("--positions", nargs="+", type=int, default=[0, 17, 235, 511])
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-workers", action="store_true")
    p.add_argument("--compare-input", type=int, choices=(1, 2, 3), help="Compare B1 input and router schedules")
    p.add_argument("--compare-tail", action="store_true", help="Compare all four residual shards with three helpers")
    p.add_argument("--single-readers", type=int, choices=range(32), nargs="+", default=[MoE.single_readers])
    p.add_argument("--weight-vc", nargs="+", type=int, choices=range(10), default=[MoE.weight_vc])
    p.add_argument("--schedules", nargs="+", type=int, default=[MoE.schedule])
    p.add_argument("--precise", action="store_true", default=MoE.precise)
    p.add_argument("--wide-fp32", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--correction", action=argparse.BooleanOptionalAction, default=MoE.correction)
    p.add_argument("--row-activation", type=int, nargs="+", choices=(0, 1), default=[int(MoE.row_activation)])
    p.add_argument("--retain", type=int, nargs="+", choices=(0, 1, 2, 3, 5), default=[None])
    p.add_argument("--fast-dual", nargs="+", type=int, choices=(0, 1), default=[int(MoE.fast_dual)])
    p.add_argument("--stripe-unpack", nargs="+", type=int, choices=range(4), default=[MoE.stripe_unpack])
    p.add_argument("--dual-phases", nargs="+", type=int, choices=(2, 3, 4), default=[MoE.dual_phases])
    p.add_argument("--compare-input-passes", action="store_true", help="Exact input-group BFP8_B: four vs two phases")
    a = p.parse_args()
    if a.compare_input and (MoE.gate_fraction != 3 or not a.precise or not a.correction):
        p.error("--compare-input requires a precise three-bit split gate")
    if a.compare_tail and (a.retain != [5] or not a.wide_fp32 or MoE.shared_tp):
        p.error("--compare-tail requires --retain 5, FP32 residuals and BF16 shared rank outputs")
    if a.compare_input_passes and (MoE.dual or not MoE.input_groups or MoE.half_row or a.dual_phases != [4]):
        p.error("Comparing BFP8_B phases requires single-stream full-row input groups")
    if a.dual_phases != [4] and not MoE.dual:
        p.error("Reducing phases requires split expert operands")
    if any(a.fast_dual) and not MoE.dual:
        p.error("Source-only changes require split expert operands")
    dtype = ttnn.float32 if a.wide_fp32 else ttnn.bfloat16
    MoE.precise = a.precise
    MoE.correction = a.correction
    MoE.profile_workers = a.profile_workers
    a.profile |= a.profile_workers
    torch.set_num_threads(8)
    ckpt = Checkpoint(snapshot_path())
    if a.cache:
        a.cache.mkdir(exist_ok=True, parents=True)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    good = True
    try:
        b = MoeExchange(mesh)
        for index in a.layers:
            gold = torch.load(a.goldens / f"layer_{index:02d}.pt", weights_only=True, map_location="cpu", mmap=True)
            print("loading", index)
            layer = MoE(mesh, ckpt, index, a.cache)
            if layer.bfp8_w1:
                verify_shared_w1(layer, ckpt, index)
            if a.verify_expert_storage:
                verify_expert_storage(layer, ckpt, index)
            baseline = {}
            for schedule, activation, readers, retain, fast_dual, phases, weight_vc, stripe_unpack in product(
                a.schedules,
                a.row_activation,
                a.single_readers,
                a.retain,
                a.fast_dual,
                ([4, 2] if a.compare_input_passes else a.dual_phases),
                a.weight_vc,
                a.stripe_unpack,
            ):
                if retain is not None:
                    layer.wide.moe_retain_mode = retain
                print("MoE retain", layer.wide.moe_retain_mode, flush=True)
                layer.weight_vc = weight_vc
                print("weight vc", weight_vc, flush=True)
                if a.compare_input_passes:
                    layer.input_phases = phases
                    print("input phases", phases, flush=True)
                else:
                    layer.dual_phases = phases
                    print("dual phases", phases, flush=True)
                layer.fast_dual = bool(fast_dual)
                layer.stripe_unpack = stripe_unpack
                print("stripe unpack", stripe_unpack, flush=True)
                print("fast_dual", fast_dual, flush=True)
                layer.assign_readers(readers)
                print("single readers", readers, flush=True)
                suffix = f"_r{readers}" if len(a.single_readers) > 1 else ""
                if len(a.weight_vc) > 1:
                    suffix += f"_vc{weight_vc}"
                if len(a.fast_dual) > 1:
                    suffix += f"_d{fast_dual}"
                if len(a.dual_phases) > 1 or a.compare_input_passes:
                    suffix += f"_p{phases}"
                if len(a.stripe_unpack) > 1:
                    suffix += f"_u{stripe_unpack}"
                if len(a.retain) > 1:
                    suffix += f"_t{retain}"
                layer.row_activation = bool(activation)
                print("row_activation", activation, flush=True)
                print("schedule", schedule, flush=True)
                layer.schedule = schedule
                for pos in a.positions:
                    old = flat(mesh, 9, gold["input"][pos], dtype=dtype)
                    res = flat(mesh, 9, gold["post_attention"][pos], dtype=dtype)
                    out = flat(mesh, 9, dtype=dtype)
                    print("layer", index, "position", pos)
                    if a.compare_tail or a.compare_input:
                        control = copy(layer)
                        control.wide = copy(layer.wide)
                        control.wide.b1_input = 0
                        control.parallel_tail = 0
                        control_out = flat(mesh, 9, dtype=dtype)
                        before, base_view = control.bind(b, 0, old, res, control_out, profile=a.profile)
                        before()

                        reference = snapshot(base_view, gate=a.compare_input)
                        layer.parallel_tail = 100 if a.compare_tail else 0
                        layer.wide.b1_input = a.compare_input or 0
                    if layer.routed_precision or layer.shared_tp:
                        op, view = check_projection(
                            layer, lambda m: m.bind(b, 0, old, res, out, profile=a.profile), gold, pos, ckpt, index
                        )
                    else:
                        op, view = layer.bind(b, 0, old, res, out, profile=a.profile)
                        op()
                    if a.compare_tail or a.compare_input:
                        result = snapshot(view, gate=a.compare_input)
                        for i, (x, y) in enumerate(zip(reference, result, strict=True)):
                            assert torch.equal(x, y), (index, pos, i)
                        print(f"expert tail exact L{index} P{pos} {len(reference)} shards", flush=True)
                    if layer.shared_tp:
                        check_ffn_tp(b.sites[0][0], view["ffn_output"], 1, view["routed_output"])
                    actual = ttnn.to_torch(ttnn.get_device_tensors(view["output"])[0]).clone()
                    selected = unpack(view["selected"]).view(torch.int32)
                    for key, value in (("output", actual), ("expert_ids", selected[:10]), ("mixture", selected[16:26])):
                        assert torch.equal(baseline.setdefault((pos, key), value.clone()), value), (index, pos, key)
                    good &= validate(view, gold, pos, ckpt, index)
                op2, _ = layer.bind(b, 1, old, res, out)
                us = traced_us(mesh, lambda: (op(), op2()), group=8) / 2
                print(f"layer {index} {us:.3f} us")
                good &= validate(view, gold, pos, ckpt, index)
                if a.profile:
                    for rank, t in enumerate(ttnn.get_device_tensors(view["selected"])):
                        if a.profile_workers:
                            marks = (
                                ring.tile_rows_to_flat(ttnn.to_torch(t), 10240)
                                .view(torch.int32)[32 : 32 + 9 * 32 * 16]
                                .reshape(9, 32, 16)
                            )
                            clock = (marks - marks[8, 0, 0]) / 1350
                            torch.save(clock, f"workers_{index}_{schedule}_{rank}{suffix}.pt")
                            for i, n in enumerate([32, 16, 24, 32] * 2 + [1]):
                                finish = clock[i, :n, 15]
                                print(
                                    "skew",
                                    rank,
                                    i,
                                    [
                                        round(f, 2)
                                        for f in (finish.min().item(), finish.median().item(), finish.max().item())
                                    ],
                                    "slow",
                                    int(finish.argmax()),
                                )
                            continue
                        marks = (
                            ring.tile_rows_to_flat(ttnn.to_torch(t), 1024)
                            .view(torch.int32)[32 : 32 + 9 * 16]
                            .reshape(9, 16)
                        )
                        times = (marks - marks[8, 0]) / 1350
                        for label, line in zip(
                            [
                                "shared_w",
                                "gate_w",
                                "latent_w",
                                "expert_w",
                                "shared",
                                "gate",
                                "latent",
                                "expert",
                                "route",
                            ],
                            times,
                        ):
                            print("events", rank, label, " ".join(f"{t:.2f}" if abs(t) < 500 else "-" for t in line))
    finally:
        ttnn.close_mesh_device(mesh)
    assert good


if __name__ == "__main__":
    main()
