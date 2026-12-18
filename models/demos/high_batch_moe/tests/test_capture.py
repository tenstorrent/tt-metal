# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
# Capture every program the layer builds and launches, for an exact before/after comparison of a refactor.
# CAPTURE_OUT: output JSON path. Each record: the kernels (source file, compile-time args, defines, named args,
# per-core runtime args, common runtime args, cores, config), CBs and semaphores of every mesh program passed to
# generic_op, plus the io tensors' buffer addresses and a hash of every chip's output. Compare two captures with
# tests/compare_capture.py.
import hashlib
import json
import os
import time

import pytest
import torch

import ttnn
from models.demos.high_batch_moe import layer
from models.demos.high_batch_moe.tests import test_layer as ref

CASES = [
    ("WS", 4, 728, False),
    ("WS", 8, 728, False),
    ("WS", 4, 728, True),
    ("WS", 8, 728, True),
    ("EP4WS8", 4, 728, False),
    ("EP4WS8", 8, 728, False),
    ("EP8WS4", 4, 728, False),
    ("EP8WS4", 8, 728, False),
    ("EP32", 4, 728, False),
    ("EP32", 8, 728, False),
    ("EP32", 4, 1216, False),
    ("EP4WS8", 8, 31250, False),
    ("WS", 8, 31250, True),
    ("EP4WS8", 4, 13000, False),
]


def plain(v, depth=0):
    if depth > 6:
        return repr(v)
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [plain(x, depth + 1) for x in v]
    if hasattr(v, "to_list"):
        return plain(v.to_list(), depth + 1)
    # RuntimeArgsView and its columns: sequences without to_list
    if hasattr(v, "__len__") and hasattr(v, "__getitem__"):
        try:
            return [plain(v[i], depth + 1) for i in range(len(v))]
        except Exception:
            pass
    if hasattr(v, "__iter__"):
        try:
            return [plain(x, depth + 1) for x in v]
        except Exception:
            pass
    text = str(v)
    if " at 0x" in text:
        # An object we can't read: record its type and API instead of an address that differs every run.
        UNREADABLE.add((type(v).__name__, tuple(a for a in dir(v) if not a.startswith("_"))))
        return {"unreadable": type(v).__name__}
    return text


UNREADABLE = set()


def config(c):
    out = {"type": type(c).__name__}
    for a in dir(c):
        if a.startswith("_"):
            continue
        try:
            v = getattr(c, a)
        except Exception:
            continue
        if not callable(v):
            out[a] = str(v)
    return out


def data_format(f):
    # Some builds don't bind tt::DataFormat to Python; the page size still shows a format change.
    try:
        return str(f.data_format)
    except TypeError:
        return None


GRID = 16  # (core coordinates probed in x and y: covers Blackhole's logical worker grid)


def runtime_args(view):
    """{"x,y": args} of a RuntimeArgsView (only __len__ and [x][y]), hashed: the lists are big and only equality
    matters."""
    # (the view lists (core, args) pairs but can only be read by coordinate: probe the grid, and check that every
    # entry was found)
    used = {}
    for x in range(GRID):
        col = view[x]
        for y in range(GRID):
            try:
                used[f"{x},{y}"] = [int(a) for a in col[y]]
            except IndexError:
                pass
    assert len(used) == len(view), f"found {len(used)} of {len(view)} runtime-arg entries"
    text = json.dumps(used, sort_keys=True)
    return dict(cores=len(used), words=sum(map(len, used.values())), sha1=hashlib.sha1(text.encode()).hexdigest())


def kernel(k):
    return dict(
        src=os.path.basename(str(k.kernel_source)),
        ct=plain(k.compile_time_args),
        defines=plain(k.defines),
        named=plain(k.named_compile_time_args),
        rt=runtime_args(k.runtime_args),
        crt=plain(k.common_runtime_args),
        cores=str(k.core_ranges),
        config=config(k.config),
    )


def program(p):
    return dict(
        kernels=[kernel(k) for k in p.kernels],
        cbs=[
            dict(
                size=c.total_size,
                cores=str(c.core_ranges),
                formats=[(f.buffer_index, data_format(f), f.page_size) for f in c.format_descriptors],
            )
            for c in p.cbs
        ],
        sems=[(s.id, str(s.core_ranges), s.initial_value) for s in p.semaphores],
    )


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [dict(layer.device_params(), trace_region_size=256 << 20)], indirect=True)
def test_capture(mesh_device):
    torch.set_num_threads(8)
    log = []
    base = ttnn.MeshProgramDescriptor

    class Recording(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.recorded = []

        def __setitem__(self, key, prog):
            self.recorded.append((str(key), program(prog)))
            super().__setitem__(key, prog)

    orig = ttnn.generic_op

    def spy(io, mpd, *a, **k):
        log.append(
            dict(
                io=[t.buffer_address() if t.is_allocated() else None for t in io],
                programs=getattr(mpd, "recorded", "opaque"),
            )
        )
        return orig(io, mpd, *a, **k)

    ttnn.MeshProgramDescriptor = Recording
    ttnn.generic_op = spy
    out = {}
    try:
        only = os.environ.get("CAPTURE_CASES")  # (comma-separated tags, to run a few)
        for method, bits, n, striped in CASES:
            if only and f"{method}-{bits}-{n}{'-striped' if striped else ''}" not in only.split(","):
                continue
            tag = f"{method}-{bits}-{n}{'-striped' if striped else ''}"
            log.clear()
            start = time.time()
            plan = layer.MoE(mesh_device, n, method, bits, striped=striped)
            ref.make_case(plan, bits)
            x = ref.inputs(plan, 11)
            dev = ttnn.from_torch(
                x.flatten(0, 1),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
            )
            y = plan.forward(dev)
            ttnn.synchronize_device(mesh_device)
            plan.check_capacity()
            out[tag] = dict(
                launches=list(log),
                # (every chip's whole output, bit for bit)
                y=[
                    hashlib.sha1(ttnn.to_torch(t).contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
                    for t in ttnn.get_device_tensors(y)
                ],
            )
            print("CAPTURED", tag, len(log), f"{time.time() - start:.0f} s", flush=True)
            plan.release()
            ttnn.deallocate(dev)
    finally:
        ttnn.MeshProgramDescriptor = base
        ttnn.generic_op = orig
    out["_unreadable"] = sorted(map(list, UNREADABLE))
    print("UNREADABLE", out["_unreadable"], flush=True)
    with open(os.environ["CAPTURE_OUT"], "w") as f:
        json.dump(out, f)
