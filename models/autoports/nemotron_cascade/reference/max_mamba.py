# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Localize million-token Mamba and MoE errors with device states as inputs."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.nemotron_h import modeling_nemotron_h as hf

from .goldens import Checkpoint
from .streaming import chunk_scan, streamed_block


def unpack(pair):
    history, tiles = pair
    t = history.float().view(4, 48, 3, 32).transpose(2, 3).reshape(4, 1536, 3)
    conv = torch.cat([v.reshape(1, -1, 3) for v in t.split((1024, 256, 256), dim=1)], 1)
    state = tiles.float().view(4, 32, 4, 2, 2, 16, 16).permute(0, 1, 3, 5, 2, 4, 6).reshape(1, 64, 64, 128)
    return conv, state


def rel(delta, ref):
    return float(delta.norm() / ref.norm().clamp_min(1e-20))


def stats(delta, ref):
    r = delta.norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-20)
    return dict(
        rel=rel(delta, ref),
        p95=float(r.quantile(0.95)),
        peak=float(r.max()),
        where=int(r.argmax()) - len(ref),
    )


def bf(x):
    return x.bfloat16().float()


def calculate(layer, x, pair, rounded=False, *, boundary=None):
    return propagate(layer, x, *unpack(pair), rounded=rounded, boundary=boundary)


def propagate(layer, x, history, state, *, rounded=False, boundary=None):
    index = layer.mixer.layer_idx
    cache = DynamicCache(config=layer.config)
    cache.update_conv_state(history, index, conv_kernel_size=4)
    cache.update_recurrent_state(state, index)
    decay = []

    def scan(x, raw_dt, A, B, C, **kw):
        dt = F.softplus(raw_dt + kw["dt_bias"])
        decay.append((dt * A)[0].clone())
        return chunk_scan(x, raw_dt, A, B, C, **kw)

    with ExitStack() as hooks:
        if rounded:
            for mod in (layer.norm, layer.mixer.in_proj):
                hooks.enter_context(mod.register_forward_hook(lambda m, args, output: bf(output)))
        hooks.enter_context(patch.object(hf, "mamba2_chunk_scan", scan))
        outputs = []
        left = x
        if boundary:
            count, directory = boundary
            left, right = x[:-count], x[-count:]
            if len(left) < 2 or len(right) < 2:
                raise ValueError("Invalid boundary")
        outputs.extend(layer(part[None], past_key_values=cache)[0] for part in left.split(2048))
        if boundary:
            path = directory / f"boundary-{index}.pt"
            if path.exists():
                raise FileExistsError(path)
            torch.save(
                dict(
                    count=count,
                    history=cache.layers[index].conv_states[0][:, :, -3:].clone(),
                    state=cache.layers[index].recurrent_states[0].clone(),
                ),
                path,
            )
            outputs.extend(layer(part[None], past_key_values=cache)[0] for part in right.split(2048))
        y = torch.cat(outputs)
    return (
        y,
        cache.layers[index].conv_states[0][:, :, -3:],
        cache.layers[index].recurrent_states[0],
        torch.cat(decay),
    )


def check_mamba(layer, x, actual, before, after, rounded, boundary=None):
    ref, history, state, da = calculate(layer, x, before, rounded, boundary=boundary)
    end_hist, end_state = unpack(after)
    record = dict(
        history=rel(end_hist - history, history),
        state=rel(end_state - state, state),
        state_change=rel(end_state - state, state - unpack(before)[1]),
        warm=stats((actual - ref)[:-384], (ref - x)[:-384]),
        decode=stats((actual - ref)[-384:], (ref - x)[-384:]),
    )
    # The SSD carry is updated per 32 rows during prefill, per step during decode.
    updates = torch.cat((da[:-384].reshape(-1, 32, 64).sum(1), da[-384:]), 0)
    keep = updates.exp()
    exact = updates.double().sum(0).exp()
    drift = keep.double().prod(0) - exact
    end = end_state.flatten(2)[0]
    diff = (end_state - state).flatten(2)[0]
    err = diff.norm(dim=1) / end.norm(dim=1).clamp_min(1e-20)
    record.update(
        max_carry_drift=float(drift.abs().max()),
        long=int((exact > 0.35).sum()),
        near_one=int((exact > 0.99).sum()),
        zeroed=int((keep == 0).sum()),
        rounded_one=int((keep == 1).sum()),
        peak_head=int(err.argmax()),
        peak_error=float(err.max()),
        slowest_head=int(exact.argmax()),
        slowest_tau=float(da.mean(0).neg().reciprocal().amax()),
        slowest_error=float(err[exact.argmax()]),
        slowest_drift=float(drift[exact.argmax()]),
    )
    return record


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    root = args.captures

    def load(stem):
        return torch.load(root / f"{stem}.pt", weights_only=True, mmap=True)

    boundary = None
    if args.save_boundary:
        if args.boundary_dir is None:
            raise ValueError("Set --boundary-dir for saved states")
        args.boundary_dir.mkdir(parents=True, exist_ok=False)
        boundary = (args.save_boundary, args.boundary_dir)
    model = Checkpoint(args.weights)
    golden = torch.load(args.golden, weights_only=True, mmap=True)
    ids = golden["tokens"]
    assert len(ids) >= args.count and (len(ids) - args.count) % 1024 == 0
    assert torch.equal(golden["positions"], torch.arange(len(ids) - 385, len(ids)))
    begin = time.monotonic()
    for i in args.layers or reversed(range(len(model.config.layers_block_type))):
        kind = model.config.layers_block_type[i]
        if kind == "full_attention" or (args.kind and kind != args.kind):
            continue
        layer = model.block(i)
        if i == 0:
            x = F.embedding(ids[-args.count :], model.weight("backbone.embeddings.weight"))
        else:
            x = load(f"residual-{i-1}")
        actual = load(f"residual-{i}")
        assert x.shape == actual.shape == (args.count, 2688)
        assert torch.isfinite(actual).all() and torch.isfinite(x).all()
        if kind == "linear_attention":
            before = load(f"state-{i}")
            after = load(f"end-{i}")
            record = check_mamba(layer, x, actual, before, after, args.rounded, boundary=boundary)
        else:
            x = x[-384:]
            actual = actual[-384:]
            ref = streamed_block(layer, x.clone())
            record = dict(decode=stats(actual - ref, ref - x))
        print(json.dumps(dict(layer=i, type=kind, elapsed=time.monotonic() - begin, **record)), flush=True)
        del layer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("golden", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("--count", type=int, default=16384, choices=(1408, 16384))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--kind", choices=("moe", "linear_attention"))
    p.add_argument("--save-boundary", type=int, choices=(1024,))
    p.add_argument("--boundary-dir", type=Path)
    p.add_argument("--rounded", action="store_true")
    run(p.parse_args())
