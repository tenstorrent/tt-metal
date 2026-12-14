# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""CLI: measure the block-matmul K-loop variants on YOUR matmul shape.

    python -m ttnn.operations.examples.matmul_block_k [--variant all] [--mt 8] [--nt 8] [--kt 16]
                                                      [--subblock 1x1 1x2 1x4 2x2 4x1] [--fidelity LoFi HiFi2 HiFi3 HiFi4]
                                                      [--bf16-dest] [--kernel-iters 10] [--trials 3]
                                                      [--report PATH]

Runs the device-perf test through scripts/run_safe_pytest.sh (device lock, in-process profiler,
post-run reset) and prints the variant x subblock x fidelity table. Run from the repo root with the
Python env active.
"""

import argparse
import os
import subprocess
import sys

from .program_descriptor_with_inline_kernels import FIDELITIES, VARIANTS

_TEST = "tests/ttnn/unit_tests/operations/examples/test_matmul_block_k.py::test_matmul_block_k_device_perf"


def _positive(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _subblock(value):
    try:
        h, w = (int(d) for d in value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"subblock must look like HxW, got {value!r}")
    if h < 1 or w < 1:
        raise argparse.ArgumentTypeError("subblock dims must be positive")
    return f"{h}x{w}"


def main():
    ap = argparse.ArgumentParser(prog="python -m ttnn.operations.examples.matmul_block_k")
    ap.add_argument("--variant", nargs="+", choices=("all",) + VARIANTS, default=["all"])
    ap.add_argument("--mt", type=_positive, default=8, help="output tile rows (M in tiles)")
    ap.add_argument("--nt", type=_positive, default=8, help="output tile cols (N in tiles)")
    ap.add_argument("--kt", type=_positive, default=16, help="inner dimension in tiles = K steps per subblock")
    ap.add_argument(
        "--subblock",
        nargs="+",
        type=_subblock,
        default=["1x1", "1x2", "1x4", "2x2", "4x1"],
        help="HxW output subblocks",
    )
    ap.add_argument("--fidelity", nargs="+", choices=tuple(FIDELITIES), default=["LoFi", "HiFi2", "HiFi3", "HiFi4"])
    ap.add_argument("--bf16-dest", action="store_true", help="16-bit DEST (8 tiles) instead of fp32 DEST (4 tiles)")
    ap.add_argument("--kernel-iters", type=_positive, default=10, help="in-kernel repeats of the whole matmul")
    ap.add_argument("--trials", type=_positive, default=3, help="measured passes per variant (median)")
    ap.add_argument("--report", default="", help="also write the report to this path")
    args = ap.parse_args()

    variants = list(VARIANTS) if "all" in args.variant else list(dict.fromkeys(args.variant))
    env = dict(
        os.environ,
        MBK_VARIANTS=",".join(variants),
        MBK_MT=str(args.mt),
        MBK_NT=str(args.nt),
        MBK_KT=str(args.kt),
        MBK_SUBBLOCKS=",".join(args.subblock),
        MBK_FIDELITIES=",".join(args.fidelity),
        MBK_FP32_DEST="0" if args.bf16_dest else "1",
        MBK_KERNEL_ITERS=str(args.kernel_iters),
        MBK_TRIALS=str(args.trials),
        MBK_REPORT=args.report,
    )
    cmd = ["scripts/run_safe_pytest.sh", "--run-all", _TEST]
    print(f"[matmul_block_k] {' '.join(cmd)}")
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    sys.exit(main())
