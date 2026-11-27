# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""last_kblock_finalize bench: correctness (vs torch, and bit-identity between variants) + device kernel ns.

    scripts/run_safe_pytest.sh ttnn/ttnn/operations/g1_linear/perf_experiments/last_kblock_finalize/test_bench.py -k focus

Env: FIN_VARIANTS=floor,helper,stream,... (default: all); FIN_ORDER_REVERSE=1 runs them in reverse order;
FIN_LAUNCHES (in-process launches per variant, median; default 3). Perf is evidence, never asserted.
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")

import dataclasses
import socket
import statistics
import sys

import pytest
import ttnn
from loguru import logger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
from bench import Cfg  # noqa: E402

PCC_GATE, RMS_GATE = 0.9995, 0.02
_KEY = "DEVICE KERNEL DURATION [ns]"
LAUNCHES = int(os.environ.get("FIN_LAUNCHES", "3"))

BF16, BFP8, BFP4 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b
LOFI, HIFI2, HIFI4 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4

CASES = {
    "focus": Cfg(),  # 4x3 block, sb 1x3, block_k 32, 5 K-blocks, bf16 x bfp4, LoFi, fp32 DEST
    "focus_nb4": Cfg(nblocks=4),
    # DM-bound emulation of the op's critical path: every delivery lands 8000 cycles (5.9 us) after the previous
    # one (> the 4.68 us K-block), each output row group costs a 400-cycle (0.3 us) write. Kernel time - 5 x 8000
    # cycles = the last K-block + finalize + output drain.
    "focus_dm": Cfg(dm_delay=8000, wr_delay=400),
    # activations on the final pack (helper vs candidate only: FIN_VARIANTS=helper,reload_direct_pf,...)
    "focus_dm_relu": Cfg(dm_delay=8000, wr_delay=400, act=1),
    "focus_dm_silu": Cfg(dm_delay=8000, wr_delay=400, act=2),
    "focus_dm_gelu": Cfg(dm_delay=8000, wr_delay=400, act=3),
    "focus_dm_tb": Cfg(dm_delay=8000, wr_delay=400, transpose_b=True),  # transpose_b (helper + reload variants)
    # domain sweep: each regime compute-bound (operands always ready) and DM-bound (_dm: 12000-cycle deliveries)
}
_REGIMES = {
    "sb1x4_m4n2": Cfg(sb_h=1, sb_w=4, m_sb=4, n_sb=2, block_k=16),  # 4x8 block, 1x4 (the whole fp32 DEST half)
    "sb2x2_m2n2": Cfg(sb_h=2, sb_w=2, m_sb=2, n_sb=2, block_k=16),  # 4x4, 2x2
    "sb4x1_m2n3": Cfg(sb_h=4, sb_w=1, m_sb=2, n_sb=3, block_k=16),  # 8x3, the one-column walk 4x1
    "bk8_nkb4": Cfg(block_k=8, nkb=4),
    "nkb2": Cfg(nkb=2),
    "hifi2_bfp8": Cfg(block_k=16, b_dtype=BFP8, fidelity=HIFI2),
    "hifi4_bf16": Cfg(block_k=8, b_dtype=BF16, fidelity=HIFI4),
    "dest16_sb2x4": Cfg(sb_h=2, sb_w=4, m_sb=2, n_sb=1, block_k=8, fp32_dest=False),  # bf16 partials, 8-tile half
    "dest16_sb1x3": Cfg(block_k=8, fp32_dest=False),
}
for _n, _c in _REGIMES.items():
    CASES[_n] = _c
    CASES[_n + "_dm"] = dataclasses.replace(_c, dm_delay=12000, wr_delay=400)


def _read_ns(device):
    ttnn.ReadDeviceProfiler(device)
    total, found = 0.0, False
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for program in programs:
            entry = (getattr(program, "program_analyses_results", None) or {}).get(_KEY)
            if entry is not None:
                total += float(entry.duration)
                found = True
    return total if found else None


def _fresh_out(device, cfg, like):
    import torch  # local: no global torch import under ttnn/

    crs, ncores = bench.grid(device)
    return ttnn.from_torch(
        torch.full((ncores * cfg.block_m * 32, cfg.block_n * 32), float("nan")),
        dtype=BF16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=like.memory_config(),
    )


@pytest.mark.parametrize("case", list(CASES))
def test_finalize(device, case):
    import torch  # local: no global torch import under ttnn/

    cfg = CASES[case]
    names = os.environ.get("FIN_VARIANTS", ",".join(bench.VARIANTS)).split(",")
    if os.environ.get("FIN_ORDER_REVERSE") == "1":
        names = names[::-1]
    a, b, out0, ref = bench.make_inputs(device, cfg)
    _read_ns(device)
    res, outs = {}, {}
    for v in names:
        out = _fresh_out(device, cfg, out0)
        samples = []
        for _ in range(LAUNCHES):
            bench.run(device, cfg, a, b, out, v)
            ttnn.synchronize_device(device)
            samples.append(_read_ns(device))
        ns = statistics.median(samples)
        if v == "floor":
            res[v] = (ns, None, None, samples)
            continue
        got = ttnn.to_torch(out).float()
        outs[v] = got
        pcc, rms = bench.metrics(got, ref)
        res[v] = (ns, pcc, rms, samples)
    base = res.get("floor", (None,))[0]
    lines = [
        f"=== last_kblock_finalize [{case}] box={socket.gethostname()} arch={device.arch()} cores={bench.grid(device)[1]} "
        f"cfg={cfg}",
        f"{'variant':<15}{'ns':>10}{'-floor':>9}{'pcc':>10}{'relrms':>9}  bit-identical-to  samples",
    ]
    for v in names:
        ns, pcc, rms, samples = res[v]
        same = [w for w in outs if w != v and v in outs and torch.equal(outs[w], outs[v])]
        d = f"{ns - base:9.0f}" if base is not None else f"{'':>9}"
        p = f"{pcc:10.6f}{rms:9.5f}" if pcc is not None else f"{'':>19}"
        lines.append(f"{v:<15}{ns:10.0f}{d}{p}  {','.join(same) or '-':<16}  {[int(s) for s in samples]}")
    logger.info("\n" + "\n".join(lines))
    print("\n".join(lines))
    for v, (ns, pcc, rms, _) in res.items():
        if pcc is None:
            continue
        assert not torch.isnan(outs[v]).any(), f"{v}: output not fully written"
        gate_pcc, gate_rms = (PCC_GATE, RMS_GATE) if cfg.fp32_dest else (0.999, 0.05)  # 16-bit DEST: bf16 partials
        assert pcc >= gate_pcc and rms <= gate_rms, f"{v}: pcc {pcc} rms {rms}"
