"""Diagnostic on selected SC4 ranks. Capture program boundaries in the actual model pipeline.

Install next to the prefill runner and its clock_sampler. Only the int counter
series and program identifiers leave the process, along with an optional final
layer count vector. There are no extra programs in the timed forward.
"""

import os
import socket
import time
import traceback
from pathlib import Path

import numpy as np
import ttnn

NAMES = ["moe_head", "sparse_dispatch_2d", "routed_experts_combine", "moe_tail"]


def anchor(mon, chips):
    def stamp(i):
        for _ in range(4):
            t0 = time.perf_counter_ns()
            hi = ttnn.cluster.read_reg(i, mon.coord.x, mon.coord.y, 0xFFB121F4)
            lo = ttnn.cluster.read_reg(i, mon.coord.x, mon.coord.y, 0xFFB121F0)
            if hi == ttnn.cluster.read_reg(i, mon.coord.x, mon.coord.y, 0xFFB121F4):
                return t0, (int(hi) << 32) | int(lo), time.perf_counter_ns()
        return 0, 0, 0

    return np.array([stamp(i) for i in range(chips)], dtype=np.uint64)


def start(mon, stage, cpf, chips, model):
    if stage not in ((2, 3) if model == "kimi_k3_1" else (3, 5)):
        return 200000
    try:
        cache = {}
        rows = []
        counts = [0, 0]

        mon.callback_ns = []

        def collect(batch):
            tick = time.perf_counter_ns()
            counts[1] += batch.dropped
            for r in batch.records:
                ident = r.runtime_id
                if not ident:
                    continue
                counts[0] += 1
                if ident not in cache:
                    op = next(
                        (k.split("/moe_block/")[1].split("/")[0] for k in r.kernel_sources if "/moe_block/" in k),
                        "",
                    )
                    cache[ident] = NAMES.index(op) if op in NAMES else -1
                op = cache[ident]
                if op >= 0:
                    rows.append((r.chip_id, r.start_timestamp, r.end_timestamp, r.frequency, ident, op))

            mon.callback_ns.append((tick, time.perf_counter_ns()))

        first = anchor(mon, chips)
        handle = ttnn.device.RegisterProgramRealtimeProfilerCallback(collect)
        mon.programs = (stage, cpf, model, handle, rows, counts, first)
        print("PROGRAM_PROBE_START", stage, cpf, model, chips, flush=True)
        return 25000
    except Exception:
        traceback.print_exc()
        return 200000


def final_counts():
    """The 16-device K3.1 stage 2 shares the last layer's head across all 12 layers."""
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import _BLOCKS

    result = {}
    for j, (_, _, block, _) in enumerate(list(_BLOCKS.values())):
        head = getattr(block, "last_head", None)
        if head is None:
            continue
        parts = ttnn.get_device_tensors(head.counts)
        if len(parts) != 16:
            continue
        result[f"last_counts_{j}"] = np.stack(
            [ttnn.to_torch(t).reshape(-1)[i * 56 : (i + 1) * 56].long().numpy() for i, t in enumerate(parts)]
        )
    return result


def save(mon, samples, rank, leg, epoch):
    if not hasattr(mon, "programs"):
        return
    stage, cpf, model, handle, rows, counts, first = mon.programs
    try:
        last = anchor(mon, len(samples))
        time.sleep(0.3)
        ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
        folder = Path(os.environ["FINE_DIR"])
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"programs-{leg}-r{rank}.npz"
        data = dict(
            host=socket.gethostname(),
            stage=stage,
            model=model,
            cpf=cpf,
            rank=rank,
            names=NAMES,
            first=first,
            last=last,
            epoch=epoch,
            callback_ns=np.array(mon.callback_ns, np.int64),
            total=counts[0],
            dropped=counts[1],
            rec=np.asarray(rows, dtype=np.float64).reshape(-1, 6),
        )
        for k, x in samples.items():
            t = x[:, 0].astype(np.int64)
            c = x[:, 1].astype(np.uint32)
            ns = (x[:, 1] >> 32).astype(np.uint32)
            data[f"base{k}"] = np.array([t[0], c[0]], np.int64)
            dt = np.diff(t)
            data[f"dt{k}"] = dt.astype(np.uint32) if dt.max() < 2**32 else dt
            data[f"dc{k}"] = np.diff(c)
            data[f"ns{k}"] = ns
        if model == "kimi_k3_1" and stage == 2 and cpf == 1 and getattr(mon, "clean_end", False):
            try:
                data.update(final_counts())
            except Exception:
                traceback.print_exc()
        print("PROGRAM_PROBE", rank, leg, model, stage, cpf, len(rows), counts, flush=True)
        np.savez_compressed(path, **data)
    except Exception:
        traceback.print_exc()
