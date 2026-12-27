# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The router tail's scalar top-k (``router_tail/kernels/router_select.h``) built with the host compiler, against a
stable descending sort (equal values by ascending expert, -0.0 equal to +0.0, NaN of either sign first): one scan over
all experts, and the kernel's group form (per-slot lists merged in slot order). And ``split_routed``'s screened scan,
which takes no NaN with the sign set."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

HEADER = Path(__file__).resolve().parents[1] / "ttnn/fused/router_tail/kernels/router_select.h"
SCREENED = Path(__file__).resolve().parents[1] / "ttnn/fused/split_routed/kernels/router_select.h"
EXPERTS = 512
TOP_K = 10

DRIVER = r"""
#include <cstdio>
#include "router_select.h"
int main() {
    unsigned row[512];
    while (true) {
        for (int e = 0; e < 512; ++e) {
            if (std::scanf("%x", &row[e]) != 1) return 0;
        }
        uint32_t bits[10];
        uint16_t index[10];
        router_select::top_k<10>([&](uint32_t e) { return row[e]; }, [](uint32_t e) { return e; }, 512, bits, index);
        for (int i = 0; i < 10; ++i) std::printf("%x %u ", bits[i], index[i]);
        std::printf("\n");
        // the kernel's group form: eight slots of 64 experts, each a top-10 list, merged in slot order
        uint32_t lists[8][20];
        for (uint32_t g = 0; g < 8; ++g) {
            uint32_t b2[10];
            uint16_t i2[10];
            router_select::top_k<10>([&](uint32_t e) { return row[g * 64 + e]; }, [&](uint32_t e) { return g * 64 + e; }, 64, b2, i2);
            for (int i = 0; i < 10; ++i) { lists[g][i] = b2[i]; lists[g][10 + i] = i2[i]; }
        }
        router_select::top_k<10>([&](uint32_t i) { return lists[i / 10][i % 10]; }, [&](uint32_t i) { return lists[i / 10][10 + i % 10]; }, 80, bits, index);
        for (int i = 0; i < 10; ++i) std::printf("%x %u ", bits[i], index[i]);
        std::printf("\n");
    }
}
"""


# the same two lines a row: the scan over all experts and over the first 510 of them
SCREENED_DRIVER = r"""
#include <cstdio>
#include "router_select.h"
int main() {
    unsigned row[512];
    while (true) {
        for (int e = 0; e < 512; ++e) {
            if (std::scanf("%x", &row[e]) != 1) return 0;
        }
        for (uint32_t n = 512; n >= 510; n -= 2) {
            uint32_t bits[10];
            uint16_t index[10];
            router_select::top_k_screened<10>([&](uint32_t e) { return row[e]; }, [](uint32_t e) { return e; }, n, bits, index);
            for (int i = 0; i < 10; ++i) std::printf("%x %u ", bits[i], index[i]);
            std::printf("\n");
        }
    }
}
"""


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("router_select"), DRIVER, HEADER)


@pytest.fixture(scope="module")
def screened(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("screened"), SCREENED_DRIVER, SCREENED)


def _build(work: Path, source: str, header: Path) -> Path:
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no host C++ compiler")
    (work / "driver.cpp").write_text(source)
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Werror",
            f"-I{header.parent}",
            str(work / "driver.cpp"),
            "-o",
            str(work / "driver"),
        ],
        check=True,
    )
    return work / "driver"


def _bits(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float32).view(np.uint32)


def _reference(row_bits: np.ndarray) -> list[int]:
    values = row_bits.view(np.float32).astype(np.float64)
    nan = np.isnan(values)
    key = np.where(nan, np.inf, values)
    key = np.where(values == 0, 0.0, key)  # -0.0 == +0.0
    order = sorted(range(EXPERTS), key=lambda e: (not nan[e], -key[e], e))
    return order[:TOP_K]


def _check(driver, rows):
    text = "\n".join(" ".join(f"{int(v):x}" for v in row) for row in rows) + "\n"
    out = subprocess.run([str(driver)], input=text, capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(out) == 2 * len(rows)
    for row, whole, merged in zip(rows, out[0::2], out[1::2]):
        for line in (whole, merged):  # one scan, and eight slot scans merged
            fields = line.split()
            bits = [int(fields[2 * i], 16) for i in range(TOP_K)]
            index = [int(fields[2 * i + 1]) for i in range(TOP_K)]
            assert index == _reference(row)
            assert bits == [int(row[e]) for e in index]


def test_distinct_values(driver):
    rng = np.random.default_rng(7)
    _check(driver, _bits(rng.standard_normal((64, EXPERTS))))


def test_bf16_values_tie_by_ascending_expert(driver):
    rng = np.random.default_rng(8)
    logits = rng.standard_normal((256, EXPERTS)).astype(np.float32)
    _check(driver, (logits.view(np.uint32) & 0xFFFF0000).astype(np.uint32))


def test_heavy_ties(driver):
    rows = [np.full(EXPERTS, _bits([1.0])[0], dtype=np.uint32)]  # every value equal: experts 0..9
    row = _bits(np.linspace(-6.0, 0.0, EXPERTS))
    row[100:116] = _bits([3.0])[0]  # sixteen equal maxima: the first ten of them
    rows.append(row)
    row = _bits(np.linspace(-6.0, 0.0, EXPERTS))[::-1].copy()
    row[[9, 10, 300]] = row[9]  # a tie straddling rank 10: the lower experts
    rows.append(row)
    _check(driver, rows)


@pytest.mark.parametrize("special", [float("nan"), -float("nan"), float("inf"), -float("inf"), -0.0, 0.0])
def test_signed_and_non_finite(driver, special):
    rng = np.random.default_rng(10)
    row = _bits(rng.standard_normal(EXPERTS) - 10.0)
    row[[3, 300]] = _bits([special])[0]
    row[400] = _bits([-0.0 if special == 0.0 else 0.0])[0]
    _check(driver, row[None])


def test_screened_scan(screened):
    """Most rows positive at the k-th place (where one compare screens), some with fewer than k positive values."""

    rng = np.random.default_rng(11)
    rows = [rng.standard_normal(EXPERTS) - shift for shift in (0.0, 1.0, 2.0, 2.5, 3.0, 9.0) for _ in range(32)]
    rows = _bits(rows) & 0xFFFF0000  # bf16, so that values tie
    rows[:, 510:] = _bits([-100.0])[0]  # what the shorter scan does not see
    ties = np.full(EXPERTS, _bits([1.0])[0], dtype=np.uint32)
    zeros = np.where(np.arange(EXPERTS) % 3 == 0, _bits([-0.0])[0], 0).astype(np.uint32)
    special = _bits(rng.standard_normal(EXPERTS)).copy()
    special[[5, 77]], special[400] = _bits([float("inf")])[0], _bits([float("nan")])[0]
    _check(screened, [*rows, ties, zeros, special])
