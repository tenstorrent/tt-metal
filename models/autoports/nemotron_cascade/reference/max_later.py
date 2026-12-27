# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Continue the middle FP32 trajectory with passive KV and Mamba observations."""

import argparse
import json
import resource
import shutil
import time
import traceback
from pathlib import Path

import torch

from .goldens import Checkpoint
from .max_mamba import propagate, rel
from .max_reconstruct import load
from .streaming import streamed_block

TOTAL = 1048576
ROWS = 1024
ATTENTION = (19, 26, 33, 42)
GIB = 1024**3
START = time.monotonic()


def emit(event, **data):
    usage = resource.getrusage(resource.RUSAGE_SELF)
    record = dict(
        event=event,
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed=time.monotonic() - START,
        rss_mib=usage.ru_maxrss // 1024,
        **data,
    )
    print(json.dumps(record), flush=True)


def save(directory, name, item):
    # The largest object in this study occupies just over 2 GiB.
    free = shutil.disk_usage(directory).free
    size = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())
    if free < 38 * GIB or size >= 17 * GIB:
        raise RuntimeError(f"Cannot preserve storage reserve, free={free}, study={size}")
    with (directory / f"{name}.pt").open("xb") as stream:
        torch.save(item, stream)


def valid(x):
    return all(torch.isfinite(part).all() for part in x.split(8192))


class ObserveKV:
    def __init__(self, output, layer):
        self.i = layer
        self.output = output
        self.pair = {name: torch.empty(TOTAL, 2, 128, dtype=torch.float32) for name in ("k", "v")}
        self.offsets = {"k": 0, "v": 0}

    def hook(self, name):
        def receive(module, args, result):
            assert result.shape == (8192, 256) and result.dtype == torch.float32
            offset = self.offsets[name]
            self.pair[name][offset : offset + 8192].copy_(result.reshape(8192, 2, 128))
            self.offsets[name] += 8192
            if all(rows == TOTAL for rows in self.offsets.values()):
                assert all(valid(t) for t in self.pair.values())
                save(self.output, f"kv-{self.i}", self.pair)
                self.pair.clear()
                emit("kv", layer=self.i, free_gib=shutil.disk_usage(self.output).free / GIB)

        return receive


def observe_attention(layer, x, i, output):
    obs = ObserveKV(output, i)
    a = layer.mixer
    with a.k_proj.register_forward_hook(obs.hook("k")), a.v_proj.register_forward_hook(obs.hook("v")):
        if i != 42:
            streamed_block(layer, x)
        else:
            # Original rolling checkpoint retained the full post-42 tensor.
            # Repeat the exact 8192-row projections from grouped_attention.
            for part in x.split(8192):
                y = layer.norm(part)
                a.k_proj(y)
                a.v_proj(y)
    assert obs.offsets == {"k": TOTAL, "v": TOTAL} and not obs.pair


def observe_recurrent(layer, x, i, output):
    # Observe the original 2048-row schedule at the penultimate block.
    # Compute the half-block boundary on a side branch after streaming.
    state = {}
    done = 0

    def record(module, args, kwargs, result):
        nonlocal done
        done += args[0].shape[1]
        if done == TOTAL - 2048:
            cache = kwargs["past_key_values"].layers[i]
            state["history"] = cache.conv_states[0][:, :, -3:].clone()
            state["state"] = cache.recurrent_states[0].clone()

    last = x[-2048:].clone()
    with layer.register_forward_hook(record, with_kwargs=True):
        streamed_block(layer, x)
    assert done == TOTAL and state["state"].shape == (1, 64, 64, 128)
    first, history, carry, _ = propagate(layer, last[:ROWS], **state)
    assert history.shape == (1, 6144, 3) and carry.shape == (1, 64, 64, 128)
    # Keep the propagated tensors independent from cache updates in the check.
    final, *_ = propagate(layer, last[ROWS:], history.clone(), carry.clone())
    truth = x[-2048:]
    error = rel(torch.cat((first, final)) - truth, truth)
    emit("carry", layer=i, half_block_error=error)
    if error >= 1e-5:
        raise ArithmeticError(f"Unexpected half-block reconstruction drift at {i}")
    save(output, f"boundary-{i}", dict(count=ROWS, history=history.clone(), state=carry.clone()))


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    a.output.mkdir(exist_ok=False)
    if shutil.disk_usage(a.output).free < 46 * GIB:
        raise RuntimeError("Insufficient room for the study and reserve")
    model = Checkpoint(a.weights)
    teacher = load(a.directory / "max.pt")
    endpoint = load(a.directory / "resume.pt")
    assert endpoint["resume"] == 43 and endpoint["snapshot"] == str(a.weights.resolve())
    assert torch.equal(endpoint["tokens"], teacher["tokens"]) and len(teacher["tokens"]) == TOTAL
    middle = a.directory / "max-diag" / "middle"
    original = load(middle / "full18.pt")
    assert original.dtype == torch.float32 and original.shape == (TOTAL, 2688)
    x = original.clone()
    del original
    assert torch.equal(x[-16384:], load(middle / "18.pt"))
    failures = []

    def probe(layers):
        if a.captures is None:
            return
        # Keep optional controls off the critical path for recovering
        # each teacher row. Report and fail any unsuccessful control
        # after preserving the full set of KV files.
        from .max_context import Inputs

        try:
            assert a.boundaries is not None
            Inputs(argparse.Namespace(**vars(a), later=a.output)).local(layers)
        except Exception:
            failures.append(layers)
            emit("control-failed", layers=layers, cause=traceback.format_exc())

    probe([18, 5, 12])
    for i in range(19, 43):
        kind = model.config.layers_block_type[i]
        layer = model.block(i)
        emit("begin", layer=i, kind=kind)
        if i in ATTENTION:
            assert kind == "full_attention"
            observe_attention(layer, x, i, a.output)
        elif kind == "linear_attention":
            observe_recurrent(layer, x, i, a.output)
        else:
            assert kind == "moe"
            streamed_block(layer, x)
        del layer
        if i != 42:
            assert valid(x)
            save(a.output, f"residual-{i}", x[-2048:].clone())
        emit("end", layer=i, kind=kind)
        if kind != "moe":
            probe([i])
    if failures:
        raise RuntimeError(f"Control failures, see log for details {failures}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path, help="Original maximum-length reference directory")
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    p.add_argument("--captures", type=Path, help="Interleave optional per-layer inherited-state controls")
    p.add_argument("--boundaries", type=Path, help="Captured starting states for local controls")
    run(p.parse_args())
