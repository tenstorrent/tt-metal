# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Clock and power of the chip while all cores repeat one kind of work: what the power limit makes expensive.

    python power_probe.py [SECONDS] [MODE ... | data]       data: matmuls with fewer bits in the operands

Power: hwmon of the driver, one value per chip of the machine (those of other chips show whether they are busy)."""

import glob
import sys
import threading
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf.chip_clock import Clock
from models.demos.pplx_embed_v2_context.tt.vision.mlp_ring import KERNEL_DIR
from models.demos.pplx_embed_v2_context.tt.vision.fast import round_significant

COMPUTE = """
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "ZIGZAG"
void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
#if defined(POLL)
    cb_wait_front(3, 1);
#elif defined(MM)
    mm_no_mop_init_short_fidelity<MathFidelity::LoFi>(0, 1, false, 8, 1, 6);
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 6; ++k) {
            matmul_block_no_mop_fidelity<MathFidelity::LoFi>(0, 1, k, 8 * k, 0, false, 8, 1, 6);
        }
        tile_regs_commit();
        tile_regs_wait();
#ifdef PACK_OUT
        for (uint32_t t = 0; t < 8; ++t) {
            pack_tile<true>(t, 16, t);
        }
#endif
        tile_regs_release();
    }
#elif defined(MM4)
    mm_no_mop_init_short_fidelity<MathFidelity::LoFi>(0, 1, false, 4, 1, 6);
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 6; ++k) {
            matmul_block_no_mop_fidelity<MathFidelity::LoFi>(0, 1, k, 4 * k, 0, false, 4, 1, 6);
        }
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
#elif defined(ZIGZAG_MM)
    zigzag_begin<true>(0, 1);
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        zigzag_rows(0, 1, 0, 6, 0, 4, 4, 6);
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
    zigzag_end();
#elif defined(COPY)
    copy_init(0);
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < 8; ++t) {
            copy_tile(0, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
#elif defined(EXP)
    exp_tile_init<true>();
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < 8; ++t) {
            exp_tile<true>(t);
        }
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
#endif
}
""".replace(
    'ZIGZAG"', str(KERNEL_DIR.parent / "zigzag.h") + '"'
)
MOVER = """
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t kcycles = get_arg_val<uint32_t>(0);
    for (uint32_t i = 0; i < kcycles; ++i) {
        const uint32_t t0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        while (reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - t0 < 1000) {
        }
    }
    if (get_arg_val<uint32_t>(1)) {
        cb_reserve_back(3, 1);
        cb_push_back(3, 1);
    }
}
"""
# name: (compute defines, products or tiles per iteration, estimated cycles per iteration, data movers poll, zero data, in0 bf16)
MODES = {
    "return": ([], 0, 0, 0, 0, 0),
    "movers poll": ([], 0, 0, 1, 0, 0),
    "all poll": (["POLL"], 0, 0, 1, 0, 0),
    "mm": (["MM"], 48, 900, 0, 0, 0),
    "mm + movers poll": (["MM"], 48, 900, 1, 0, 0),
    "mm zeros": (["MM"], 48, 900, 0, 1, 0),
    "mm bf16": (["MM"], 48, 900, 0, 0, 1),
    "mm + pack": (["MM", "PACK_OUT"], 48, 1050, 0, 0, 0),
    "mm zigzag": (["ZIGZAG_MM"], 48, 900, 0, 0, 0),
    "copy": (["COPY"], 8, 300, 0, 0, 1),
    "exp": (["EXP"], 8, 600, 0, 0, 0),
}
# mm again with other operands: (in0 bf16, significant bits of in0 or 0 for zeros, those of in1), 24: as they are
DATA = {
    f"mm in0 {'bf16' if w else 'bfp8'} {a} bits, in1 {b} bits": (w, a, b)
    for w, a, b in (
        (0, 24, 24),
        (0, 6, 24),
        (0, 5, 24),
        (0, 4, 24),
        (0, 3, 24),
        (0, 24, 5),
        (0, 24, 4),
        (0, 24, 3),
        (0, 24, 2),
        (0, 0, 24),
        (0, 24, 0),
        (1, 24, 24),
        (1, 24, 5),
        (1, 8, 5),
        (1, 7, 5),
        (1, 6, 5),
        (1, 5, 5),
        (1, 4, 5),
    )
}
if "data" in sys.argv:
    MODES = {k: (["MM"], 48, 900, 0, 0, w) for k, (w, *_) in DATA.items()}
    MODES["mm fp32 DEST"] = (["MM4"], 24, 450, 0, 0, 0)
    MODES["mm again"] = MODES[next(iter(DATA))]
secs = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
names = [m for m in MODES if len(sys.argv) < 3 or "data" in sys.argv or m.replace(" ", "_") in sys.argv[2:]]

dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
g = dev.compute_with_storage_grid_size()
cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
N = 64


def sharded(t, dtype):
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(cores, [N * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )


torch.manual_seed(0)
data = torch.randn(1, 1, N * g.x * g.y * 32, 32)
B8, B16 = ttnn.bfloat8_b, ttnn.bfloat16
t8, t16, z8, out = sharded(data, B8), sharded(data, B16), sharded(data * 0, B8), sharded(data, B16)
operands = {}


def rounded(bits):
    return data if bits == 24 else data * 0 if bits == 0 else round_significant(data, bits)


files = sorted(f for f in glob.glob("/sys/class/hwmon/hwmon*/power1_input"))
files = [
    f
    for f in files
    if "blackhole" in open(f.replace("power1_input", "name")).read()
    or "tt" in open(f.replace("power1_input", "name")).read()
]
print("POWER files", files, flush=True)
samples, stop = [], False


def sample():
    while not stop:
        try:
            samples.append((time.perf_counter(), [int(open(f).read()) / 1e6 for f in files]))
        except OSError:
            pass
        time.sleep(0.05)


thread = threading.Thread(target=sample, daemon=True)
thread.start()
clock = Clock(dev)


def run(mode, n, kcycles):
    defines, _, _, poll, zeros, wide = MODES[mode]
    a, b = (z8, z8) if zeros else (t16 if wide else t8, t8)
    if mode in DATA:
        a, b = operands[mode]
    at = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]

    def kernel(src, args, cfg, d=()):
        return ttnn.KernelDescriptor(
            kernel_source=src,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            compile_time_args=[],
            runtime_args=[(c, args) for c in at],
            config=cfg,
            defines=[(x, "1") for x in d],
        )

    ks = [
        kernel(
            COMPUTE,
            [n],
            ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en="MM4" in defines
            ),
            defines,
        )
    ]
    ks += [
        kernel(MOVER, [kcycles * poll, int(i == 0 and "POLL" in defines)], c)
        for i, c in enumerate((ttnn.WriterConfigDescriptor(), ttnn.ReaderConfigDescriptor()))
    ]
    tok = ttnn.CBDescriptor(
        total_size=64,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.uint32, page_size=32)],
    )
    cbs = [ttnn.cb_descriptor_from_sharded_tensor(i, t) for i, t in ((0, a), (1, b), (16, out))] + [tok]
    ttnn.generic_op([a, b, out], ttnn.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=[]))
    ttnn.synchronize_device(dev)


for m in names:
    _, per, est, poll, *_ = MODES[m]
    if m in DATA:
        w, a, b = DATA[m]
        operands[m] = (sharded(rounded(a), B16 if w else B8), sharded(rounded(b), B8))
    run(m, 1, 1)
    n = int(secs * 1.2e9 / est) if est else 1
    t0, c0 = clock()
    run(m, n, int(secs * 1.2e6))
    if not est and not poll:
        time.sleep(secs)
    t1, c1 = clock()
    p = [v for t, v in samples if t0 + (t1 - t0) / 2 < t < t1 - 0.05]
    watts = " ".join(f"{sum(x) / len(x):.0f}" for x in zip(*p)) if p else "-"
    print(
        f"POWER {m:36s} {t1 - t0:5.2f} s {(c1 - c0) / (t1 - t0) / 1e6:5.0f} MHz {(c1 - c0) / (n * per) if per else 0:6.2f} cycles per product, {n * per / (t1 - t0) / 1e6:5.1f} M products/s per core, W per chip {watts}",
        flush=True,
    )
    for t in operands.pop(m, ()):
        ttnn.deallocate(t)
stop = True
thread.join()
ttnn.close_device(dev)
