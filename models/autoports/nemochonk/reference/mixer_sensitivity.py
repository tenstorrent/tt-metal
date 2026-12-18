# SPDX-License-Identifier: Apache-2.0
"""Rank remaining input projection error after protecting one stripe per bank."""

import argparse
import time
from pathlib import Path

import torch
from fp32 import gdp, snapshot_path, write
from precision import Approximate
from value_columns import reduced_columns


def relative(x, y):
    return float((x - y).norm() / y.norm())


@torch.inference_mode()
def main(folder):
    weights = Approximate(snapshot_path(), 1, False, protect_v=True)
    errors = {}
    start = time.monotonic()
    for index, kind in enumerate(weights.config["hybrid_layer_pattern"]):
        if kind != "M":
            continue
        sample = torch.load(folder / f"layer_{index:02d}.pt", weights_only=True, mmap=True, map_location="cpu")

        def read(key):
            return weights(f"layers.{index}." + key)

        record = {}
        update = gdp(sample["attention_input"], read, record)
        out = write(sample["input"], update, read, "attention")
        metrics = (
            relative(update, sample["attention_output"]),
            relative(record["state"], sample["state"]),
            relative(out, sample["post_attention"]),
        )
        print(index, *metrics, round(time.monotonic() - start, 3), flush=True)
        if index:
            errors[index] = metrics[-1] ** 2
        else:
            assert max(metrics) < 1e-5
    assert len(errors) == 31
    total = sum(errors.values())
    cumulative = 0
    rank = []
    for index in sorted(errors, key=errors.get, reverse=True):
        cumulative += errors[index]
        rank.append(index)
        print(
            "coverage",
            cumulative / total,
            "floor_us",
            len(rank) * reduced_columns(True) * 3072 * 960 / 1024 / 512000,
            "layers",
            rank,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
