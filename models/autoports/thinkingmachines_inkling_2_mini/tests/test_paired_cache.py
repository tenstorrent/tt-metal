# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the optional two-term attention cache."""

import unittest
from types import SimpleNamespace

from ..tt.decoder.variants import (
    cache_planes,
    float_history,
    paired_cache,
    paired_visits,
    schedule,
    visit_schedule,
    wide_attention_options,
)
from ..tt.roofline import decode


class TestPairedCache(unittest.TestCase):
    base = ("INKLING_FIXED_SPLITS", "INKLING_FP16_KV")

    def test_groups(self):
        raw = SimpleNamespace(shape=(12 * 9232, 128))
        standard = SimpleNamespace(shape=(4 * 9232, 128, 128))
        paired = SimpleNamespace(shape=(8 * 9232, 128, 128))
        for selection, n in [((), 0), (("INK_PAIR_FIRST",), 6), (("INK_PAIR_TWO",), 12), (("INK_PAIR_ALL",), 48)]:
            flags = self.base + selection
            self.assertEqual(paired_visits(flags), n)
            for i in range(48):
                self.assertEqual(paired_cache(flags, i, raw, paired if i < n else standard), i < n)
                if i < n:
                    with self.assertRaises(ValueError):
                        paired_cache(flags, i, raw, standard)

    def test_bad_flags(self):
        for f in [
            ("INK_PAIR_TWO",),
            self.base + ("INK_PAIR_TWO", "INK_PAIR_FIRST"),
            ("INK_PAIR_ALL",),
            self.base + ("INK_PAIR_FIRST", "INK_PAIR_ALL"),
        ]:
            with self.assertRaises(ValueError):
                paired_visits(f)

    def test_split(self):
        fixed = self.base + ("INK_ROUTE_SUM", "INK_FLOAT_RING", "INK_PRECISE_HISTORY", "INK_LIGHT_LATE")
        high = ("INK_FLOAT_ATTN", "INK_LOCAL_WO", "INK_MOE_PLANES", "INK_LOCAL_QKV")
        for n, name in ((18, "THREE"), (24, "FOUR"), (30, "FIVE"), (36, "SIX")):
            flags = fixed + ("INK_PAIR_" + name,) + high
            self.assertEqual(paired_visits(flags), n)
            for v in range(48):
                scheduled = visit_schedule(flags, v)
                self.assertEqual(paired_visits(scheduled), n)
                self.assertEqual(scheduled, flags if v < n else flags[: -len(high)])
                self.assertTrue(float_history(scheduled))
        for keys in ((), ("INK_PAIR_ALL",), ("INK_PAIR_THREE", "INK_HALF_QKV"), ("INK_PAIR_SIX", "INK_PAIR_FIRST")):
            with self.assertRaises(ValueError):
                visit_schedule(fixed + keys, 0)

    def test_split_does_not_leave_an_unaligned_half_round(self):
        base = self.base + ("INK_PAIR_FOUR", "INK_LIGHT_LATE")
        rounding = ("INK_HALF_RNE", "INK_ALIGNED_HALF_RNE")
        for flag in rounding:
            with self.assertRaises(ValueError):
                paired_visits(base + (flag,))
        for v in range(48):
            actual = visit_schedule(base + rounding, v)
            self.assertEqual(actual, base + rounding if v < 24 else base)
            self.assertEqual(paired_visits(actual), 24)

    def test_signed_split(self):
        base = self.base + ("INK_PAIR_FOUR", "INK_LIGHT_POST")
        required = ("INK_QKV_SIGNS", "INK_LANE_QKV", "INK_LOCAL_QKV", "INK_LOW_QKV")
        extra = ("INK_FOLD_QKV", "INK_EXPAND_LOOP", "INK_ROW_LOCAL", "INK_QKV_LOAD", "INK_QKV_PAIR")
        temporary = ("INK_FLOAT_ATTN", "INK_MOE_PLANES", "INK_HALF_RNE", "INK_ALIGNED_HALF_RNE", "INK_LOCAL_WO")
        for rows in range(1, 17):
            early = schedule(base + required + extra + temporary, rows)
            for visit in range(48):
                actual = visit_schedule(early, visit)
                self.assertEqual(actual, early if visit < 24 else early[: -len(temporary)])
                self.assertEqual(cache_planes(actual, visit), 8 if visit < 24 else 4)
                self.assertEqual("INK_EXPAND_LOOP" in actual, rows == 1)
                self.assertEqual("INK_FOLD_QKV" in actual, rows == 1)
                self.assertTrue(set(required + extra[2:]).issubset(actual))
        for opt in required:
            with self.assertRaises(ValueError):
                visit_schedule(base + tuple(k for k in required if k != opt), 24)
        for opt in ("INK_LIGHT_LATE", "INK_HALF_MLP", "INK_HALF_WO", "INK_BYTE_KV", "INK_HALF_QKV"):
            with self.assertRaises(ValueError):
                visit_schedule(base + required + (opt,), 24)
        for opt in ("INK_EXPAND_MASK", "INK_EXPAND_UNROLL"):
            with self.assertRaises(ValueError):
                schedule(base + required + extra + (opt,), 1)
            with self.assertRaises(ValueError):
                schedule(base + required + (opt,), 1)

    def test_tiny_heads(self):
        fixed = self.base + (
            "INK_HEAD_PLANES",
            "INK_FLOAT_ATTN",
            "INK_FLOAT_RING",
            "INKLING_LOW_GATE",
            "INKLING_LOW_WO",
        )
        small = ("INK_TINY_HEADS", "INK_HEAD_CACHE", "INK_DENSE_HEADS")
        valid = fixed + ("INK_PAIR_ALL",) + small
        self.assertEqual(paired_visits(valid), 48)
        for k in valid[:-2]:
            with self.assertRaises(ValueError):
                paired_visits(tuple(f for f in valid if f != k))
        for k in ("INK_TYPED_PLANES", "INK_HALF_QKV", "INK_HALF_WO", "INK_HALF_MLP"):
            with self.assertRaises(ValueError):
                paired_visits(valid + (k,))
        with self.assertRaises(ValueError):
            paired_visits(fixed + ("INK_PAIR_ALL", "INK_PREFETCH_HEAD_PLANES"))
        with self.assertRaises(ValueError):
            paired_visits(valid + ("INK_BURST_PAIR",))
        small = (*small, "INK_PREFETCH_HEAD_PLANES")
        split = fixed + ("INK_PAIR_FOUR",) + small
        with self.assertRaises(ValueError):
            paired_visits(split)
        for v in range(48):
            s = visit_schedule(split + ("INK_LIGHT_LATE",), v)
            self.assertEqual(paired_visits(s), 24)
            self.assertEqual(set(s).intersection(small), set(small) if v < 24 else set())

    def test_full_tile_projections_around_small_heads(self):
        front = (
            "INK_HALF_QKV",
            "INK_SIX_QKV",
            "INK_QKV_SIGNS",
            "INK_LANE_QKV",
            "INK_LOCAL_QKV",
            "INK_LOW_QKV",
            "INK_STRIPE",
        )
        heads = ("INK_TINY_HEADS", "INK_HEAD_CACHE", "INK_DENSE_HEADS", "INK_HEAD_PLANES", "INK_FLOAT_ATTN")
        fixed = self.base + ("INK_FLOAT_RING", "INKLING_LOW_GATE", "INKLING_LOW_WO")
        split = fixed + ("INK_PAIR_FOUR", "INK_LIGHT_POST")
        for choice in (("INK_HALF_WO",), ()):
            opts = fixed + ("INK_PAIR_ALL", "INK_LOCAL_WO") + choice + front + heads
            self.assertEqual(paired_visits(schedule(opts, 1)), 48)
        for flags in (
            split,
            fixed + ("INK_PAIR_SIX", "INK_MIXED_CACHE", "INK_BYTE_KV"),
        ):
            for visit in range(48):
                variant = visit_schedule(flags + front + heads, visit)
                self.assertTrue(set(front).issubset(variant))
                self.assertEqual("INK_TINY_HEADS" in variant, visit < paired_visits(flags + front + heads))
                self.assertEqual(cache_planes(variant, visit), cache_planes(flags + front + heads, visit))
        for key in front[1:]:
            with self.assertRaises(ValueError):
                visit_schedule(split + tuple(k for k in front if k != key) + heads, 47)
        for key in ("INK_HALF_MLP", "INK_HALF_WO", "INK_TYPED_PLANES", "INK_LIGHT_LATE"):
            with self.assertRaises(ValueError):
                visit_schedule(split + front + heads + (key,), 18)

    def test_shared_signed_dense_tail(self):
        from ..tt.decoder.planes import validate_half

        base = self.base + (
            "INK_PAIR_FOUR",
            "INK_DENSE_POST",
            "INK_LIGHT_POST",
            "INK_STRIPE",
            "INK_RESIDENT",
            "INK_HALF_QKV",
            "INK_SIX_QKV",
            "INK_QKV_SIGNS",
            "INK_LOCAL_QKV",
            "INK_LOW_QKV",
            "INK_LANE_QKV",
        )
        for rows in (1, 2, 4, 8, 16):
            for visit in range(48):
                flags = visit_schedule(schedule(base, rows), visit)
                self.assertEqual("INK_ALTERNATE_X" in flags, visit >= 24)
                self.assertEqual("INK_LOCAL_QKV" in flags, visit < 24)
                self.assertEqual("INK_LANE_QKV" in flags, visit < 24)
                validate_half({"half_qkv": True, "qkv_signs": True}, flags)
                with self.assertRaises(ValueError):
                    validate_half({"half_qkv": True}, flags)
        for key in ("INK_HALF_QKV", "INK_SIX_QKV", "INK_QKV_SIGNS", "INK_LIGHT_POST"):
            with self.assertRaises(ValueError):
                visit_schedule(tuple(x for x in base if x != key), 47)
        for flag in ("INK_LOCAL_QKV", "INK_LANE_QKV", "INK_HALF_MLP"):
            with self.assertRaises(ValueError):
                validate_half({"half_qkv": True, "qkv_signs": True}, flags + (flag,))

    def test_correction_window(self):
        flags = self.base + (
            "INK_PAIR_ALL",
            "INK_PRECISE_TAU",
            "INK_FLOAT_ATTN",
            "INK_WIDE_FLOAT_PIPE",
            "INK_WIDE_FLOAT_TILED",
            "INK_BYTE_KV",
            "INK_BYTE_WINDOW",
        )
        for flag in flags[:-1]:
            with self.assertRaises(ValueError):
                paired_visits(tuple(f for f in flags if f != flag))
        for packed in ((), ("INK_PACK_PROMPTS",)):
            for v in range(48):
                self.assertEqual(cache_planes(flags + packed, v), 6)
            self.assertEqual(wide_attention_options(flags + packed, True), wide_attention_options(flags[:-1], True))

    def test_compact_schedule(self):
        base = self.base + ("INK_FLOAT_ATTN", "INK_PAIR_ALL")
        opts = ("INK_NINTH_BIT", "INK_OFFSET_KV", "INK_PIPE_BYTES", "INK_WIDE_BYTES")
        for opt in opts:
            with self.assertRaises(ValueError):
                paired_visits(base + (opt,))
        compact = base + ("INK_BYTE_KV",) + opts
        for layout in ("INK_BURST_KV", "INK_BURST_PAIR", "INK_TAGGED_KV"):
            with self.assertRaises(ValueError):
                paired_visits(compact + (layout,))
        fixed = compact + ("INK_WIDE_FLOAT_TILED", "INK_WIDE_FLOAT_PIPE")
        with self.assertRaises(ValueError):
            paired_visits(fixed)
        fixed += ("INK_PRECISE_TAU",)
        self.assertEqual(paired_visits(fixed), 48)
        self.assertEqual(wide_attention_options(fixed, False), {})
        selected = wide_attention_options(fixed, True)
        self.assertTrue(selected["byte_kv"] and selected["ninth_bit"] and selected["offset_kv"])
        self.assertEqual(selected["byte_options"], ("wide", "pipe"))
        self.assertEqual(len(selected["float_options"]), 13)
        self.assertEqual(selected["float_options"][-4:], ("tile", "bias", "fold", "cross"))

    def test_delayed_scores(self):
        flags = self.base + ("INK_PAIR_ALL", "INK_FLOAT_ATTN", "INK_WIDE_FLOAT_PIPE", "INK_PRECISE_TAU")
        with self.assertRaises(ValueError):
            paired_visits((*flags, "INK_WIDE_FLOAT_ROW"))
        for extra in ((), ("INK_BYTE_KV", "INK_BYTE_WINDOW")):
            tiled = flags + extra + ("INK_WIDE_FLOAT_TILED",)
            with self.assertRaises(ValueError):
                paired_visits((*tiled, "INK_WIDE_FLOAT_WORD8"))
            row = tiled + ("INK_WIDE_FLOAT_ROW",)
            word = row + ("INK_WIDE_FLOAT_WORD8",)
            self.assertEqual(paired_visits(word), 48)
            base = wide_attention_options(tiled, True)["float_options"]
            expected = base + ("row", "defer", "ahead_pv")
            self.assertEqual(wide_attention_options(row, True)["float_options"], expected)
            self.assertEqual(wide_attention_options(word, True)["float_options"], expected + ("word8",))
            self.assertEqual(wide_attention_options(word, False), {})

    def test_byte_cache(self):
        raw = SimpleNamespace(shape=(12 * 9232, 128))
        flags = self.base + ("INK_BYTE_KV", "INK_FLOAT_ATTN", "INK_PAIR_FOUR")
        for visit in range(48):
            n = 6 if visit < 24 else 4
            self.assertEqual(cache_planes(flags, visit), n)
            kv = SimpleNamespace(shape=(n * 9232, 128, 128))
            self.assertEqual(paired_cache(flags, visit, raw, kv), visit < 24)
        for n in (4, 5, 7, 8):
            with self.assertRaises(ValueError):
                paired_cache(flags, 0, raw, SimpleNamespace(shape=(n * 9232, 128, 128)))
        for f in (flags[:-1], self.base + ("INK_BYTE_KV", "INK_PAIR_ALL"), flags + ("INK_LIGHT_LATE",)):
            with self.assertRaises(ValueError):
                cache_planes(f, 0)
        for n in (0, 1, 1024, 32768, 1048576):
            for v in (6, 24, 48):
                extra = (v // 6) * (n + 5 * min(1023, n)) * 512
                self.assertEqual(decode(1, n, paired_visits=v, byte_kv=True).total() - decode(1, n).total(), extra)

    def test_history(self):
        self.assertFalse(float_history(self.base))
        with self.assertRaises(ValueError):
            float_history(("INK_FLOAT_RING",))
        self.assertTrue(float_history(("INK_FLOAT_RING", "INK_PRECISE_HISTORY")))
        for n in (0, 1, 2, 3, 4096):
            self.assertEqual(decode(1, n, float_ring=True).total() - decode(1, n).total(), 48 * min(n, 3) * 1024)

    def test_traffic(self):
        baseline = decode(1, 32768).total()
        for n in (6, 12, 48):
            extra = decode(1, 32768, paired_visits=n).total() - baseline
            self.assertEqual(extra, (n // 6) * (32768 + 5 * 1023) * 1024)
