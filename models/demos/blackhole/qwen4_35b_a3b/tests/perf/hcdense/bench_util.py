# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE bench helpers: real HC weights from the checkpoint, oracle, one-chip device open, trace-replay timing."""
import time

import torch


def load_hc_weights(layer: int, block: str = "attn"):
    """tt/gr.py GatedResidualWeights of one HC from the real checkpoint (lazy safetensors). block: attn | mlp | mixer."""
    from models.demos.blackhole.qwen4_35b_a3b.checkpoint import FINAL_MIXER_PREFIX, LM
    from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidualWeights

    ck = _ckpt()
    if block == "mixer":
        return GatedResidualWeights.load(ck, ck.config, FINAL_MIXER_PREFIX, inject=False)
    return GatedResidualWeights.load(ck, ck.config, f"{LM}.layers.{layer}.{block}_hyper_connection")


_CK = []


def _ckpt():
    if not _CK:
        from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

        _CK.append(Qwen4Checkpoint(SNAPSHOT))
    return _CK[0]


def make_residual(seed: int, rows: int = 32, hidden: int = 2048):
    """[4, rows, hidden] bf16 residual: unit-ish noise + a few large channels (massive-activation-like), per-branch scale."""
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(4, rows, hidden, generator=g) * torch.tensor([1.0, 2.0, 0.5, 4.0]).reshape(4, 1, 1)
    hot = torch.randint(0, hidden, (4, 3), generator=g)
    for b in range(4):
        r[b, :, hot[b]] *= 20.0
    return r.bfloat16()


def oracle_read_write(ws, R4, y):
    """tt/gr.py oracle on flat rows. R4 [4,rows,H] bf16, y [rows,H] -> (block [rows,H], injection [rows,4] | None, new R [4,rows,H] | None)."""
    from dataclasses import replace

    from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidual

    ws = replace(
        ws,
        **{k: getattr(ws, k).float() for k in ("norm", "down", "up")},
        inject=None if ws.inject is None else ws.inject.float(),
    )
    gr = GatedResidual(ws, _ckpt().config)
    flat = R4.permute(1, 0, 2).reshape(R4.shape[1], -1).float()
    if ws.inject is None:
        return gr.mix(flat), None, None
    block, state = gr.read(flat)
    out = gr.write(y.float(), state)  # [rows, 4*H]
    return block, state.injection, out.reshape(R4.shape[1], 4, -1).permute(1, 0, 2)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


def open_dev(trace_mb: int = 96):
    import ttnn

    return ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=trace_mb << 20)


def trace_time(dev, fn, reps: int = 10, secs: float = 1.5, min_windows: int = 8, replays: int = 5):
    """fn() runs ONE unit (it deallocates its own temporaries; may return tensors, freed here). Traced `reps` units back to back;
    first (uncaptured) call timed separately; windows of `replays` trace replays; us per unit: median / min / max over windows.
    """
    import ttnn

    def free(x):
        for t in x if isinstance(x, (tuple, list)) else (x,):
            if isinstance(t, (tuple, list)):
                free(t)
            elif t is not None and hasattr(t, "deallocate"):
                ttnn.deallocate(t)

    t0 = time.perf_counter()
    free(fn())
    ttnn.synchronize_device(dev)
    first_ms = (time.perf_counter() - t0) * 1e3
    free(fn())  # second eager call: program cache warm before capture
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(reps):
        free(fn())
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    wins, t_end = [], time.time() + secs
    while time.time() < t_end or len(wins) < min_windows:
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        wins.append((time.perf_counter() - t0) / (replays * reps) * 1e6)
    ttnn.release_trace(dev, tid)
    wins.sort()
    return dict(
        median_us=round(wins[len(wins) // 2], 2),
        min_us=round(wins[0], 2),
        max_us=round(wins[-1], 2),
        windows=len(wins),
        first_ms=round(first_ms, 1),
        reps=reps,
    )
