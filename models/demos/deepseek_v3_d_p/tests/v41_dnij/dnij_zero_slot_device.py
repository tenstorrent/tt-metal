# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DS41F-0178 (12-06) device check of the page-range slot zero (``V41_EXPORT_ZERO_SLOT=range``) on one Galaxy. Standalone
(opens its own 8x4 mesh, no fabric: the zero is chip-local), so it is not collected by pytest:

    cd $TT_METAL_HOME && python models/demos/deepseek_v3_d_p/tests/v41_dnij/dnij_zero_slot_device.py

1. Correctness at --seq (small): a two-user export in the runner's layout (decoder windows, ND-sharded DRAM), every tensor
   filled with non-zero data, then read back on --chips:
     a. zero_slot(1): slot 1's batches zero on every tensor but ``zero``, everything else unchanged;
     b. zero_slot(0) after it: the same program from the cache with another page_base -- slot 0 zero, slot 1 unchanged;
     c. zero_windows(1): only swa / win of slot 1 zero;
     d. range == loop, bit for bit, for zero_slot(1).
2. Timing at --time-seq (the runner's 1,044,480): host dispatch and dispatch + device sync of zero_slot, range vs loop.

Exit code 0 only when every check passes. The CPU half (stub ttnn): test_dnij_zero_slot_t0.py.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from types import SimpleNamespace

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41 import kv_export

CFG = SimpleNamespace(  # what allocate_v41_kv_export reads: the 1017 checkpoint's layer roles (sources 2 / 8 / 14)
    n_layers=40,
    first_decoder_layer=20,
    role=lambda L: SimpleNamespace(mode="full" if L in (2, 8, 14) else "other"),
)
TAG = "[zero-slot dev]"
FAILS = []


def say(msg):
    print(f"{TAG} {msg}", flush=True)


def check(ok, msg):
    say(("ok   " if ok else "FAIL ") + msg)
    if not ok:
        FAILS.append(msg)


def export(mesh, seq):
    return kv_export.allocate_v41_kv_export(
        mesh, CFG, max_seq_len=seq, num_users=2, mesh_shape=tuple(mesh.shape), sp_axis=0, decoder=True
    )


def fill(exp, mesh, seed):
    """Replace every export tensor by one of the same spec holding values in [0.5, 1.5) (never zero, even as bfp8)."""
    g = torch.Generator().manual_seed(seed)
    for name, t in exp.tensors().items():
        host = torch.rand(tuple(t.shape), generator=g) + 0.5
        kw = dict(dtype=t.dtype, layout=t.layout, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        try:
            new = ttnn.from_torch(host, memory_config=t.memory_config(), **kw)
        except Exception as e:  # (from_torch straight into an ND-sharded spec, if this build refuses it)
            say(f"   {name}: from_torch into its ND spec refused ({type(e).__name__}); via DRAM interleaved")
            tmp = ttnn.from_torch(host, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
            new = ttnn.to_memory_config(tmp, t.memory_config())
            ttnn.deallocate(tmp)
        assert new.memory_config() == t.memory_config() and new.buffer_num_pages() == t.buffer_num_pages(), name
        ttnn.deallocate(t)
        setattr(exp, name, new)
    ttnn.synchronize_device(mesh)


def read(exp, chips):
    out = {}
    for name, t in exp.tensors().items():
        dev = ttnn.get_device_tensors(t)
        out[name] = torch.stack([ttnn.to_torch(dev[c]).float() for c in chips])  # [chips, B, 1, R, W]
    return out


def slot_part(x, slot):
    per = x.shape[1] // 2
    return x[:, slot * per : (slot + 1) * per]


def expect(before, after, zeroed, label):
    """``zeroed``: {tensor name: slot} that must be all zero; every other (tensor, slot) unchanged bit for bit."""
    for name in before:
        if name == "zero":
            check(torch.equal(before[name], after[name]), f"{label}: zero (shared source) unchanged")
            continue
        for slot in (0, 1):
            b, a = slot_part(before[name], slot), slot_part(after[name], slot)
            if zeroed.get(name) == slot:
                check(float(a.abs().sum()) == 0 and float(b.abs().min()) > 0, f"{label}: {name} slot {slot} zero")
            else:
                check(torch.equal(a, b), f"{label}: {name} slot {slot} unchanged")


def correctness(mesh, seq, chips):
    say(f"correctness at max_seq_len {seq}, chips {chips}")
    os.environ["V41_EXPORT_ZERO_SLOT"] = "range"
    exp = export(mesh, seq)
    for name, t in exp.tensors().items():
        say(f"   {name} {tuple(t.shape)} {t.layout} {t.dtype}: {t.buffer_num_pages()} pages")
    all_names = [n for n in exp.tensors() if n != "zero"]

    fill(exp, mesh, 1)
    ref = read(exp, chips)
    exp.zero_slot(1)
    ttnn.synchronize_device(mesh)
    after1 = read(exp, chips)
    expect(ref, after1, {n: 1 for n in all_names}, "a zero_slot(1)")

    fill(exp, mesh, 1)
    exp.zero_slot(0)
    ttnn.synchronize_device(mesh)
    expect(ref, read(exp, chips), {n: 0 for n in all_names}, "b zero_slot(0) after (1)")

    fill(exp, mesh, 1)
    exp.zero_windows(1)
    ttnn.synchronize_device(mesh)
    expect(ref, read(exp, chips), {"swa": 1, "win": 1}, "c zero_windows(1)")

    os.environ["V41_EXPORT_ZERO_SLOT"] = "loop"
    fill(exp, mesh, 1)
    exp.zero_slot(1)
    ttnn.synchronize_device(mesh)
    loop1 = read(exp, chips)
    for name in ref:
        check(torch.equal(loop1[name], after1[name]), f"d range == loop: {name}")
    os.environ["V41_EXPORT_ZERO_SLOT"] = "range"
    for t in exp.tensors().values():
        ttnn.deallocate(t)


def timing(mesh, seq, reps):
    say(f"timing at max_seq_len {seq}")
    exp = export(mesh, seq)
    res = {}
    for mode, n in (("range", reps), ("loop", max(2, reps // 4))):
        os.environ["V41_EXPORT_ZERO_SLOT"] = mode
        for s in (0, 1):  # warm: program compiles / cache entries for both slots
            exp.zero_slot(s)
        ttnn.synchronize_device(mesh)
        issue, total = [], []
        for i in range(n):
            t0 = time.perf_counter()
            exp.zero_slot(i % 2)
            t1 = time.perf_counter()
            ttnn.synchronize_device(mesh)
            t2 = time.perf_counter()
            issue.append(t1 - t0)
            total.append(t2 - t0)
        issue.sort()
        total.sort()
        res[mode] = (issue[len(issue) // 2], total[len(total) // 2])
        say(
            f"   {mode:5s} zero_slot x{n}: issue median {issue[len(issue) // 2] * 1e3:7.1f} ms (min {issue[0] * 1e3:.1f}),"
            f" issue + sync median {total[len(total) // 2] * 1e3:7.1f} ms (min {total[0] * 1e3:.1f})"
        )
    os.environ["V41_EXPORT_ZERO_SLOT"] = "range"
    for t in exp.tensors().values():
        ttnn.deallocate(t)
    check(res["range"][1] < res["loop"][1], "range faster than loop (issue + sync)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=10240)
    ap.add_argument("--time-seq", type=int, default=1044480)
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--chips", default="0,7,19,31")
    a = ap.parse_args()
    chips = [int(c) for c in a.chips.split(",")]
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(8, 4))
    try:
        correctness(mesh, a.seq, chips)
        if a.time_seq:
            timing(mesh, a.time_seq, a.reps)
    finally:
        ttnn.close_mesh_device(mesh)
    say(f"{'PASS' if not FAILS else 'FAIL'}: {len(FAILS)} failed check(s)" + (f": {FAILS}" if FAILS else ""))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
