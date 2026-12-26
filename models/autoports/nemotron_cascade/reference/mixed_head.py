# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare mixed vocabulary projections with two independent, uniform controls."""

import argparse
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bf16", type=Path)
    p.add_argument("bfp8", type=Path)
    p.add_argument("mixed", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    for name in ("short", "agent", "long"):
        for mode in ("cold",) if name == "short" else ("cold", "cached"):
            file = f"{name}-{mode}.pt"
            a, b, c = [
                torch.load(d / file, weights_only=True, mmap=True).view(-1, 4, 32768)
                for d in (args.bf16, args.bfp8, args.mixed)
            ]
            torch.testing.assert_close(c[:, :, :2048], a[:, :, :2048], rtol=0, atol=0)
            torch.testing.assert_close(c[:, :, 2048:], b[:, :, 2048:], rtol=0, atol=0)
            print(file, "matched", c.numel(), "logits", flush=True)


if __name__ == "__main__":
    main()
