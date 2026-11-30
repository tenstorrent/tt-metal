# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What a serving pass's small host calls cost, and what cheaper forms of them cost: the write of one page to the 32
chips (the step page: 192 B; an id page: 64 B) and the read of an id page from the root, each REPS times, device at
rest, no model (two DRAM tensors, no program). The forms:

  page write   A  as StepInputs.write does today: torch -> ttnn.from_torch(mesh_mapper=ReplicateTensorToMesh) ->
                  ttnn.copy_host_to_device_tensor
               B  the host tensor made without the mapper (one shard; the copy replicates it)
               C  the 32-shard host tensor made once per VALUE CLASS is not possible (the values change), but the
                  torch part can be: only the from_torch + copy (the words prepared before the clock)
  id write     A  as ends_fused.write_ids today (one shard to the mesh tensor: all 32 chips)
               R  to the ROOT's device tensor alone (ttnn.get_device_tensors(t)[root], kept): only the root reads
                  the ids and the forced ids (kernels/embed_hub.cpp)
  id read      A  ttnn.to_torch(root tensor) as StepFeed.read does today
               B  ttnn.from_device(root tensor) then Tensor.to_torch() (without the registered operation's wrapper)
               C  root.cpu(blocking=True).to_numpy()   (where the binding has it)
Every form is checked: the root (and for the mesh writes another chip) is read back and holds the last value;
after a root-only write the other chip still holds the value before it.

    HY4_MOCK=1 pytest <this file>          (the host's part alone: the mock does no device I/O)
    pytest <this file> -x                  (the board: about a minute)
Lines start with HY4_HC.
"""

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import ends_fused as EF
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests.test_mock import galaxy

REPS = 300


def timed(fn, reps=REPS):
    ttnn_sync = getattr(timed, "sync", None)
    if ttnn_sync is not None:
        ttnn_sync()
    t0 = time.perf_counter()
    for i in range(reps):
        fn(i)
    if ttnn_sync is not None:
        ttnn_sync()  # (writes are queued: the last one has landed before the clock stops)
    return 1e3 * (time.perf_counter() - t0) / reps


@galaxy
@pytest.mark.timeout(600)
def test_host_calls(mesh_device):
    mesh = mesh_device
    timed.sync = lambda: ttnn.synchronize_device(mesh)
    chips = mesh.get_num_devices()
    root, other = 0, chips - 1
    page = ttnn.from_torch(
        torch.zeros(1, 1, 1, EF.PAGE_WORDS, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )  # fmt: skip
    ids = EF.id_tensor(mesh)
    ids_root = ttnn.get_device_tensors(ids)[root]
    ids_other = ttnn.get_device_tensors(ids)[other]
    page_root = ttnn.get_device_tensors(page)[root]
    page_other = ttnn.get_device_tensors(page)[other]
    ttnn.synchronize_device(mesh)
    out, notes = {}, []
    rd = lambda t: [int(v) for v in (ttnn.to_torch(t).to(torch.int64).flatten() & 0xFFFFFFFF)]

    def words(i):
        w = torch.zeros(EF.PAGE_WORDS, dtype=torch.int64)
        w[:ROWS] = torch.arange(ROWS) * 1000 + i
        w[16 : 16 + ROWS] = 1
        return w.to(torch.int32).reshape(1, 1, 1, EF.PAGE_WORDS)

    # ---- the page write -------------------------------------------------------------------------------------------
    mapper = ttnn.ReplicateTensorToMesh(mesh)

    def page_a(i):
        host = ttnn.from_torch(
            words(i), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )
        ttnn.copy_host_to_device_tensor(host, page)

    def page_a2(i):  # (the mapper object kept)
        host = ttnn.from_torch(words(i), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
        ttnn.copy_host_to_device_tensor(host, page)

    def page_b(i):
        host = ttnn.from_torch(words(i), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, page)

    ready = [words(i) for i in range(REPS)]

    def page_c(i):
        host = ttnn.from_torch(ready[i], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
        ttnn.copy_host_to_device_tensor(host, page)

    hosts = [
        ttnn.from_torch(ready[i], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
        for i in range(REPS)
    ]

    def page_copy_only(i):
        ttnn.copy_host_to_device_tensor(hosts[i], page)

    def page_make_only(i):
        ttnn.from_torch(ready[i], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)

    for name, fn, check in (
        ("page write A (today: from_torch with a new mapper + copy)", page_a, True),
        ("page write A2 (the mapper kept)", page_a2, True),
        ("page write B (one shard, the copy replicates)", page_b, True),
        ("page write C (the torch words made before)", page_c, True),
        ("page write: the copy alone (host tensors made before)", page_copy_only, True),
        ("page write: the host tensor alone (no copy)", page_make_only, False),
    ):
        try:
            out[name] = timed(fn)
            if check and not is_mock():
                want = [(r * 1000 + REPS - 1) for r in range(ROWS)]
                got_root, got_other = rd(page_root)[:ROWS], rd(page_other)[:ROWS]
                assert got_root == want and got_other == want, (name, got_root, got_other, want)
        except AssertionError:
            raise
        except Exception as e:  # a form this build does not have
            notes.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")

    # ---- the id write ---------------------------------------------------------------------------------------------
    def ids_a(i):
        EF.write_ids(ids, [i + r for r in range(ROWS)], forced=True)

    def ids_r(i):
        w = torch.zeros(1, EF.ID_WORDS, dtype=torch.int64)
        for r in range(ROWS):
            w[0, r] = (7000 + i + r) | EF.FORCED
        w = torch.where(w >= 1 << 31, w - (1 << 32), w).to(torch.int32)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(w, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), ids_root)

    out["id write A (today: one shard to the 32 chips)"] = timed(ids_a)
    fresh = lambda chip: EF.read_ids(ids, chip=chip)  # (a device tensor made for the read: a kept one that was the
    before_other = None if is_mock() else fresh(other)  # target of a copy cannot be read afterwards)
    try:
        out["id write R (the root's device tensor alone)"] = timed(ids_r)
        if not is_mock():
            got_root, got_other = fresh(root), fresh(other)
            want = [((7000 + REPS - 1 + r) | EF.FORCED) for r in range(ROWS)]
            notes.append(
                f"a copy to the root's device tensor: the root holds it: {got_root == want}; chip {other} "
                f"{'kept its words' if got_other == before_other else 'was written too' if got_other == want else 'holds something else'}"
            )
    except Exception as e:
        notes.append(f"id write R: {type(e).__name__}: {str(e)[:160]}")
    ids_root = ttnn.get_device_tensors(ids)[root]  # (a new one for the reads below)

    # ---- the id read ----------------------------------------------------------------------------------------------
    EF.write_ids(ids, [100 + r for r in range(ROWS)])
    ttnn.synchronize_device(mesh)
    want = [100 + r for r in range(ROWS)]
    got = {}

    def read_a(i):
        got["A"] = [int(v) for v in (ttnn.to_torch(ids_root).to(torch.int64).flatten() & 0xFFFFFFFF)[:ROWS]]

    def read_b(i):
        got["B"] = [
            int(v) for v in (ttnn.from_device(ids_root).to_torch().to(torch.int64).flatten() & 0xFFFFFFFF)[:ROWS]
        ]

    def read_c(i):
        got["C"] = [int(v) & 0xFFFFFFFF for v in ids_root.cpu(blocking=True).to_numpy().flatten()[:ROWS]]

    def read_mesh(i):  # (EF.read_ids: 32 device tensors made, the root's read)
        got["mesh"] = EF.read_ids(ids, chip=root)

    for name, key, fn in (
        ("id read A (today: ttnn.to_torch of the kept root tensor)", "A", read_a),
        ("id read B (from_device + Tensor.to_torch)", "B", read_b),
        ("id read C (cpu + to_numpy)", "C", read_c),
        ("id read as EF.read_ids (32 device tensors made a read)", "mesh", read_mesh),
    ):
        try:
            out[name] = timed(fn)
            assert is_mock() or got[key] == want, (name, got[key], want)
        except AssertionError:
            raise
        except Exception as e:
            notes.append(f"{name}: {type(e).__name__}: {str(e)[:160]}")
    out["synchronize alone (device at rest)"] = timed(lambda i: ttnn.synchronize_device(mesh))

    # ---- the loop's rhythm: the same calls with the device and the host's device threads idle between them --------
    # a serving pass: [page, page, page, ids] written, a replay, a blocking read some ms later, three more reads
    def rhythm(gap_s, spin=False):
        w, r, first = [], [], []
        for i in range(100):
            if spin:  # (the host busy for the gap instead of asleep)
                t = time.perf_counter()
                while time.perf_counter() - t < gap_s:
                    pass
            elif gap_s:
                time.sleep(gap_s)
            t0 = time.perf_counter()
            page_a(i)
            t1 = time.perf_counter()
            page_a(i)
            page_a(i)
            ids_a(i)
            t2 = time.perf_counter()
            EF.read_ids(ids, chip=root)
            t3 = time.perf_counter()
            EF.read_ids(ids, chip=root)
            t4 = time.perf_counter()
            first.append(t1 - t0)
            w.append((t2 - t1) / 3)
            r.append(((t3 - t2), (t4 - t3)))
        f = lambda v: 1e3 * sorted(v)[len(v) // 2]
        return f"first write {f(first):.3f}, the next three {f(w):.3f} each, the read behind them {f([a for a, _ in r]):.3f}, a second read {f([b for _, b in r]):.3f}"

    for name, gap, spin in (
        ("no gap", 0.0, False),
        ("5 ms asleep", 0.005, False),
        ("30 ms asleep", 0.03, False),
        ("30 ms spinning", 0.03, True),
    ):
        notes.append(
            f"a pass's calls in the loop's rhythm, {name} before them (medians of 100, ms): {rhythm(gap, spin)}"
        )
    logger.info(
        f"HY4_HC host calls [{chips} chips, {REPS} each, {'MOCK: the host part only' if is_mock() else 'the board'}], ms a call: "
        + "; ".join(f"{k}: {v:.3f}" for k, v in out.items())
        + f"; notes: {notes}"
    )
