# SPDX-License-Identifier: Apache-2.0
"""Compile device math for the CPU and compare it with NumPy and FP64."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .reference import SCALE, VOCAB, fixed_noise, noise, pack, pick, quantiles, words

HERE = Path(__file__).resolve().parent


class TestMath(unittest.TestCase):
    def test_header(self):
        runner = r"""
#include "math.hpp"
#include <cstdio>
int main(){
    int32_t table[2 * 32 * 129];
    if (std::fread(table, sizeof(table), 1, stdin) != 1) return 1;
    for (uint32_t i = 0; i < 262144; ++i) {
        const auto w = sample::random_word(i, 32768, 7, 0xfabcde67U);
        const auto g = sample::gumbel(w, table);
        uint32_t out[2] = {w, static_cast<uint32_t>(g)};
        if (std::fwrite(out, sizeof(out), 1, stdout) != 1) return 1;
    }
}
"""
        with tempfile.TemporaryDirectory(dir=HERE) as workspace:
            exe = Path(workspace) / "sample"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", "-I", str(HERE), "-x", "c++", "-", "-o", str(exe)],
                input=runner.encode(),
                env={**os.environ, "TMPDIR": workspace},
                check=True,
            )
            got = np.frombuffer(subprocess.check_output([exe], input=quantiles().tobytes()), dtype=np.uint32)
        q = words(np.arange(VOCAB), 32768, 7, 0xFABCDE67)
        self.assertEqual(int(words([0], 0, 0, 0)[0]), 0xFF1DAE59)
        self.assertTrue(np.array_equal(got[::2], q))
        fixed = got[1::2].view(np.int32)
        self.assertTrue(np.array_equal(fixed, fixed_noise(q)))
        g = fixed.astype(np.float32) / np.float32(SCALE)
        self.assertTrue(np.array_equal(g, noise(q)))
        exact = noise(q, exact=True)
        error = np.abs(g - exact)
        self.assertLess(error.max(), 1.2e-5)
        print("Gumbel error", json.dumps({"max": error.max(), "mean": error.mean()}))

    def test_distribution(self):
        positions = np.arange(200000, dtype=np.uint64)
        logits = np.array([0.2, 1.3, 2, 0.9, -9])
        draws = [noise(words(positions * 0 + i, positions, 42, 11)) for i in range(len(logits))]
        out = (np.stack(draws, axis=1) + logits).argmax(axis=1)
        expected = np.exp(logits) / np.exp(logits).sum()
        measured = np.bincount(out, minlength=len(logits)) / len(out)
        self.assertLess(np.max(np.abs(expected - measured)), 0.004)
        print("Max probability deviation", np.max(np.abs(expected - measured)))

    def test_policy(self):
        params = SimpleNamespace(
            temperature=[0, 1, 0.7], top_p=[1] * 3, top_k=[VOCAB] * 3, seed=[2**60, -8, None], min_p=[0, 0.005, 0.01]
        )
        p = pack(params)
        self.assertTrue(np.array_equal(p, pack(params, p, False)))
        self.assertFalse(np.array_equal(p[2], pack(params)[2]))
        logits = torch.zeros((3, VOCAB))
        logits[:, [260000, 81000]] = 10
        for i in range(32):
            got = pick(logits, p, [i, i, -1])
            self.assertEqual(got[0].item(), 81000)
            self.assertIn(got[1].item(), (81000, 260000))
            self.assertFalse(got[2:].any())
            self.assertTrue(torch.equal(got, pick(logits, p, [i, i, -1], exact=True)))

    def test_peak_words(self):
        runner = r"""
#include "peak.hpp"
#include <type_traits>
#define NEMO_SAMPLE_ROTATE
#include "layout.hpp"
#include <cstdio>
using namespace sample;
int main() {
    for (uint32_t batch = 1; batch <= 16; ++batch) {
        uint32_t visits[16] = {};
        for (uint32_t r = 0; r < batch; ++r) {
            for (uint32_t w = 0; w < workers; ++w) {
                const uint32_t block = page_owner(w, r);
                if (block >= workers || page_owner(block, r) != w || (w % 8 != block % 8)) return 11;
                if (page_owner(w & ~7U, r) + w % 8 != block) return 12;
            }
        }
        auto apply = [&](auto split) {
            for (uint32_t r = split.first; r < batch; r += split.step) ++visits[r];
        };
        if (batch == 1) apply(ScanRows<0>{});
        else {
            apply(ScanRows<1>{});
            apply(ScanRows<2>{});
        }
        for (uint32_t r = 0; r < 16; ++r) if (visits[r] != (r < batch)) return 8;
    }
    int32_t noise[2 * 32 * 129];
    if (std::fread(noise, sizeof(noise), 1, stdin) != 1) return 1;
    constexpr uint32_t n = 1024;
    uint32_t words[n], seed = 123;
    volatile uint32_t *row = words;
    for (uint32_t k = 0; k < 1024; ++k) {
        const uint32_t first = (k % 256) * n;
        for (uint32_t j = 0; j < n; ++j) {
            seed = seed * 1664525U + 1013904223U;
            const float x = static_cast<int32_t>(seed) * 1.e-8f;
            words[j] = k < 128 ? seed : __builtin_bit_cast(uint32_t, x);
            if (k % 2) words[j] |= 0x80000000U;
            if (k == 0) words[j] = 0xffffffffU;
            if (k == 2) words[j] = 0x80000000U;
            if (k == 4) words[j] = 0x7fffffffU;
        }
        if (k % 4 == 1) {
            words[9] = k % 8 == 1 ? 0 : 0x80000000U;
            words[45] = words[9] ^ 0x80000000U;
        }
        Peak expected{0, 0xffffffffU};
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t score = key(words[j]);
            if (score > expected.score) expected = {score, first + j};
        }
        const auto got = peak<n>(row, first);
        if (got.score != expected.score || got.id != expected.id) return 2;
        uint32_t bounds[16];
        const auto segmented = region_peak<n,64>(row, first, bounds);
        if (segmented.score != expected.score || segmented.id != expected.id) return 9;
        auto compare = [&](auto width) {
            constexpr uint32_t size = decltype(width)::value;
            uint32_t old[16] = {}, trial[16] = {};
            const auto a = region_peak<n,size>(row, first, old);
            const auto b = score_first_peak<n,size>(row, first, trial);
            if (a.score != b.score || a.id != b.id) return false;
            for (int i = 0; i < 16; ++i) if (old[i] != trial[i]) return false;
            return true;
        };
        if (!compare(std::integral_constant<int,64>{}) || !compare(std::integral_constant<int,128>{}) ||
            !compare(std::integral_constant<int,256>{}) || !compare(std::integral_constant<int,1024>{})) return 13;
        if (k < 128) continue; // Arbitrary NaN payloads exercised the raw-key ordering.
        uint32_t thresholds[] = {key(0xff800000U), key(0xbf800000U), key(0U), key(1U),
                                 key(0x41000000U), got.score, got.score + 1};
        for (auto threshold : thresholds) {
            Peak control{0, 0xffffffffU};
            for (uint32_t j = 0; j < n; ++j) {
                if (key(words[j]) < threshold) continue;
                const auto score = draw_key(words[j], first+j,k,1U,0xffffffffU,0x1p-22f,noise);
                if (score > control.score) control = {score, first + j};
            }
            Peak chosen{0, 0xffffffffU};
            if (got.score >= threshold) {
                chosen = threshold > 0x80000000U
                    ? filtered<true,n>(row,first,threshold,k,1U,0xffffffffU,0x1p-22f,noise)
                    : filtered<false,n>(row,first,threshold,k,1U,0xffffffffU,0x1p-22f,noise);
            }
            if (chosen.score != control.score || chosen.id != control.id) return 3;
            const auto pruned = threshold > 0x80000000U
                    ? region_filtered<true,n,64>(row,first,threshold,k,1U,0xffffffffU,0x1p-22f,noise,bounds)
                    : region_filtered<false,n,64>(row,first,threshold,k,1U,0xffffffffU,0x1p-22f,noise,bounds);
            if (pruned.score != control.score || pruned.id != control.id) return 10;
        }
    }
}
"""
        with tempfile.TemporaryDirectory(dir=HERE) as workspace:
            exe = Path(workspace) / "peak"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", "-I", str(HERE), "-x", "c++", "-", "-o", str(exe)],
                input=runner.encode(),
                env={**os.environ, "TMPDIR": workspace},
                check=True,
            )
            subprocess.run([exe], input=quantiles().tobytes(), check=True)
