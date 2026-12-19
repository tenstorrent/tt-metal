# SPDX-License-Identifier: Apache-2.0
"""In-process prompt schedule comparisons with identical residuals, exchanges and weights."""

import json
import time
from contextlib import ExitStack
from unittest.mock import patch

import torch

from .read_channels import channel_schedules, local_schedules


def paired_experts(prompt, model, p, name):
    from .read_channels import available

    assert prompt.local_plans and prompt.local_reads and p.sizes[-1] == 4096
    candidate = available()[name]
    if candidate == prompt.local_reads:
        raise ValueError("Expert schedules must differ")
    primary = p.bindings[4096].programs
    result = list(primary)
    with patch.object(prompt, "local_reads", candidate):
        for index, kind in enumerate(model.pattern):
            if kind == "E":
                assert model.layers[index].dual
                result[index + 1] = bind_schedule(prompt, p, model.layers[index], index, {})
    assert sum(a is not b for a, b in zip(primary, result, strict=True)) == 28
    return tuple(result)


def uninterrupted(prompt, rows, request, verify, pairs):
    """Keep both full traces live. Alternate the first trace of each timed pair."""
    if pairs < 2 or pairs % 2:
        raise ValueError("Expected a positive even number of paired trials")
    rt = prompt.rt
    control = prompt.traces[rows]

    def run():
        for op in prompt.alternate:
            op()

    candidate = rt.capture(run)
    times = []
    try:
        # One warm pair and a final pair with complete state readback.
        for i in range(pairs + 2):
            elapsed = [None, None]
            for which in (0, 1) if i % 2 else (1, 0):
                prompt.traces[rows] = (control, candidate)[which]
                rt.sync()
                start = time.perf_counter()
                actual = request()
                rt.sync()
                elapsed[which] = time.perf_counter() - start
                verify(actual, i == pairs + 1)
            if 1 <= i <= pairs:
                times.append(elapsed)
                print("paired cold seconds", i, *elapsed, flush=True)
    finally:
        prompt.traces[rows] = control
        rt.release(candidate)
    return times


def schedules():
    reuse = dict(slot_reuse=256, shared_ahead=1)
    publish = dict(w2_quarters=True, publish_rows=4)
    return {
        "prefetch": dict(shared_ahead=1),
        "reuse": reuse,
        "publish": dict(**reuse, **publish),
        "planner": dict(**reuse, **publish, planner=4),
        "lag": dict(lane_plan=3, planner=4, shared_ahead=1, **publish),
    }


def compare(rt, trace, build, read, repeats, index, plan=None):
    def run(name, target):
        rt.replay(target)
        rt.sync()
        start = time.perf_counter()
        for _ in range(repeats):
            rt.replay(target)
        rt.sync()
        elapsed = (time.perf_counter() - start) / repeats
        values = read()
        if len(values) != 4:
            raise ValueError(f"Expected 4 ranks in {name} on layer {index}")
        for r, (a, b) in enumerate(zip(expected, values, strict=True)):
            if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                raise ValueError(f"Output mismatch in {name} on layer {index}, rank {r}")
        return elapsed

    expected = read()
    results = dict(first=run("first", trace))
    choices = list((schedules() if plan is None else plan).items())
    if index % 4 >= 2:
        choices.reverse()
    for name, settings in choices:
        op = build(settings)
        op()
        rt.sync()
        trial = rt.capture(op)
        try:
            results[name] = run(name, trial)
        finally:
            rt.release(trial)
    results["last"] = run("last", trace)
    print("expert comparison", index, json.dumps(results), flush=True)
    return results


def bind_schedule(prompt, p, layer, index, settings, rows=4096):
    x = p.residuals
    with ExitStack() as stack:
        for key, value in settings.items():
            if key == "pack_activation":
                from .moe.prompt.grouped import Pipeline

                stack.enter_context(patch.object(Pipeline, key, value))
            else:
                stack.enter_context(patch.object(prompt, key, value))
        op, _ = prompt(layer, p.exchange, x[(index - 1) % 3], x[index % 3], x[(index + 1) % 3], rows).bind()
        return op


def prepare_experts(p, model, *, channels=False, pipeline=False, short=False, hidden=False, medium=0):
    from .moe.prompt.front import Prompt
    from .moe.prompt.grouped import Pipeline

    rows = medium or (128 if short else 4096)
    if rows not in p.sizes or p.sizes[-1] != 4096:
        raise ValueError("Comparisons require T4096")
    # Populate every additional program cache entry before the first
    # trace. Use ordinary one-token warmup data and valid layer inputs.
    p.expert_trials = {}
    # Slot reuse uses the original global plan and is incompatible
    # with the lane-local records. Compare against the active control.
    p.expert_schedules = local_schedules() if Prompt.local_plans else schedules()
    if medium:
        from .read_channels import medium_schedules

        assert medium in (1024, 2048) and not (pipeline or channels or short or hidden)
        assert Prompt.local_plans and Prompt.medium_reads is None and Pipeline.expert_vc == "one"
        p.expert_schedules = {k: dict(medium_reads=k) for k in medium_schedules()}
    if short:
        from .read_channels import active_schedules, short_panels, short_schedules

        assert not (pipeline or channels or Prompt.short_reads or Prompt.short_fourth)
        variants = short_schedules()
        if short == "packets":
            from .read_channels import short_carry, short_packets

            control = variants["carry-low"]
            variants = {
                "carry-low": control,
                "hold-early": variants["hold-early"],
                "flow-16": variants["flow-16"],
                "carry-full": short_carry()["carry-full"],
                **short_packets(),
                "low_repeat": control.copy(),
            }
        if short == "carry":
            from .read_channels import short_carry, short_hold

            control = short_hold()["hold-early"]
            variants = {
                "dot-five-all": variants["dot-five-all"],
                "hold-early": control,
                **short_carry(),
                "early_repeat": control.copy(),
            }
        if short == "planes":
            from .read_channels import short_hold, short_planes

            control = short_hold()["hold-early"]
            variants = {
                "dot-five-all": variants["dot-five-all"],
                "hold-early": control,
                **short_planes(),
                "early_repeat": control.copy(),
            }
        if short == "pulse":
            from .read_channels import short_hold, short_pulse

            control = short_hold()["hold-early"]
            variants = {
                "dot-five-all": variants["dot-five-all"],
                "hold-early": control,
                **short_pulse(),
                "early_repeat": control.copy(),
            }
        if short == "flow":
            from .read_channels import short_flow, short_hold

            control = short_hold()["hold-early"]
            variants = {
                "dot-five-all": variants["dot-five-all"],
                "hold-early": control,
                **short_flow(),
                "early_repeat": control.copy(),
            }
        if short == "hold":
            from .read_channels import short_hold, short_scores

            control = short_scores()["split-rows32"]
            variants = {
                "dot-five-all": variants["dot-five-all"],
                "split-rows32": control,
                **short_hold(),
                "split_repeat": control.copy(),
            }
        if short == "scores":
            from .read_channels import short_delivery, short_scores

            control = short_delivery()["local-routes"]
            variants = {
                "dot-five-all": variants["dot-five-all"],
                "local-routes": control,
                **short_scores(),
                "local_repeat": control.copy(),
            }
        if short == "delivery":
            from .read_channels import short_delivery

            variants = {
                "dot-five-all": variants["dot-five-all"],
                **short_delivery(),
                "dot_repeat": variants["dot-five-all"].copy(),
            }
        if short == "active":
            variants = {
                "full64_late2": variants["full64_late2"],
                "tail16-third": variants["tail16-third"],
                **active_schedules(),
                "tail_repeat": variants["tail16-third"].copy(),
            }
        if short == "panels":
            variants = {"full64_late2": variants["full64_late2"], **short_panels()}
        if short == "channels":
            keys = ("lag", "lag_gate64_late2", "gate64_one", "gate64_late2", "full64_one", "full64_late2")
            variants = {k: variants[k] for k in keys}
        p.expert_schedules = {k: dict(short_reads=v) for k, v in variants.items()}
    if pipeline:
        from .read_channels import pipeline_schedules

        assert Prompt.local_plans and Pipeline.expert_vc == "one"
        p.expert_schedules = pipeline_schedules()
        for name in ("split_tilize", "reuse96"):
            p.expert_schedules[name + "_pack"] = dict(p.expert_schedules[name], pack_activation=2)
    if hidden:
        from .read_channels import hidden_schedules

        assert not (pipeline or short or channels)
        assert Prompt.local_plans and Pipeline.expert_vc == "one"
        variants = hidden_schedules()
        if hidden == "tagged":
            from .read_channels import tagged_schedules

            p.expert_schedules = tagged_schedules()
        elif hidden == "columns":
            from .read_channels import column_schedules

            p.expert_schedules = column_schedules()
        elif hidden == "cast":
            from .read_channels import cast_schedules

            p.expert_schedules = cast_schedules()
        elif hidden == "paths":
            from .read_channels import path_schedules

            p.expert_schedules = path_schedules()
        elif hidden == "ready":
            from .read_channels import ready_schedules

            p.expert_schedules = ready_schedules()
        elif hidden == "low":
            from .read_channels import low_schedules

            p.expert_schedules = low_schedules()
        elif hidden == "team":
            from .read_channels import team_schedules

            p.expert_schedules = team_schedules()
        elif hidden == "window":
            from .read_channels import window_schedules

            p.expert_schedules = window_schedules()
        elif hidden == "planes":
            from .read_channels import plane_schedules

            p.expert_schedules = plane_schedules()
        elif hidden == "rank":
            from .read_channels import rank_schedules

            p.expert_schedules = rank_schedules()
        elif hidden == "partial":
            from .read_channels import partial_schedules

            p.expert_schedules = partial_schedules()
        elif hidden == "triple":
            from .read_channels import triple_schedules

            p.expert_schedules = triple_schedules()
        elif hidden == "half":
            from .read_channels import half_schedules

            p.expert_schedules = half_schedules()
        elif hidden == "residual":
            from .read_channels import residual_schedules

            p.expert_schedules = residual_schedules()
        elif hidden == "tiler":
            from .read_channels import tiler_schedules

            p.expert_schedules = tiler_schedules()
        elif hidden == "fanout":
            from .read_channels import fanout_schedules

            p.expert_schedules = fanout_schedules()
        elif hidden == "sum":
            from .read_channels import sum_schedules

            p.expert_schedules = sum_schedules()
        elif hidden == "product":
            from .read_channels import product_schedules

            p.expert_schedules = product_schedules()
        elif hidden == "gather":
            from .read_channels import gather_schedules

            p.expert_schedules = gather_schedules()
        elif hidden == "stream":
            from .read_channels import stream_schedules

            p.expert_schedules = stream_schedules()
        elif hidden == "peers":
            from .read_channels import peer_schedules

            p.expert_schedules = peer_schedules()
        elif hidden == "replica":
            from .read_channels import replica_schedules

            p.expert_schedules = replica_schedules()
        elif hidden == "odd":
            from .read_channels import odd_schedules

            p.expert_schedules = odd_schedules()
        elif hidden == "drain":
            from .read_channels import drain_schedules

            p.expert_schedules = drain_schedules()
        elif hidden == "join":
            from .read_channels import split_expansion_schedules

            p.expert_schedules = split_expansion_schedules()
        elif hidden == "prefix":
            from .read_channels import prefix_schedules

            p.expert_schedules = prefix_schedules()
        elif hidden == "transfer":
            p.expert_schedules = {k: v for k, v in variants.items() if k.startswith("hidden4") and v.get("local_pack")}
        else:
            p.expert_schedules = {
                k: v
                for k, v in variants.items()
                if not (v.get("hidden_reader") or v.get("expanded_l1") or v.get("combine_gains"))
            }
    if channels:
        assert Prompt.local_plans and Pipeline.expert_vc == "one"
        p.expert_schedules = channel_schedules()
    if Prompt.local_plans and not short:
        assert Prompt.dram_reorder == 0 and Prompt.lane_bias == 0 and not Prompt.local_reads
    p.inputs([1], 0, 0)
    for index, (kind, op) in enumerate(zip("I" + model.pattern, p.bindings[rows].programs, strict=True), -1):
        op()
        if kind != "E":
            continue
        layer = model.layers[index]
        if not layer.dual:
            raise ValueError("Comparisons require split weights")
        trials = p.expert_trials[index] = {}
        for name, settings in p.expert_schedules.items():
            trial = bind_schedule(Prompt, p, layer, index, settings, rows)
            trial()
            trials[name] = trial
        op()
    p.rt.sync()
    assert len(p.expert_trials) == 28


def check(p, model, index, trace, repeats):
    import ttnn

    assert model.pattern[index] == "E"
    dst = p.residuals[(index + 1) % 3]

    def build(name):
        return p.expert_trials[index][name]

    def read():
        return [ttnn.to_torch(t).contiguous().clone() for t in ttnn.get_device_tensors(dst)]

    return compare(p.rt, trace, build, read, repeats, index, {key: key for key in p.expert_schedules})
