# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check allocation, both schedule transitions and the floor against physical bytes."""

import unittest
from types import SimpleNamespace

from ..tt.decoder.variants import (
    cache_planes,
    expanded_prefix,
    paired_cache,
    paired_visits,
    schedule,
    small_l1_bytes,
    visit_schedule,
    wide_attention_options,
)
from ..tt.roofline import decode


class MixedCache(unittest.TestCase):
    base = (
        "INKLING_FIXED_SPLITS",
        "INKLING_FP16_KV",
        "INK_FLOAT_ATTN",
        "INK_BYTE_KV",
        "INK_MIXED_CACHE",
        "INK_OFFSET_KV",
        "INK_NINTH_BIT",
        "INK_QKV_SIGNS",
        "INK_LANE_QKV",
        "INK_LOCAL_QKV",
        "INK_LOW_QKV",
    )

    def test_four_row_qkv(self):
        compact = ("INK_BATCH_STRIPES", "INK_BATCH_READ", "INK_FOLD_BATCH", "INK_FOLD_COMPACT")
        options = ("INK_MASK_QKV_ROWS", "INK_QKV_PIPE", "INK_FOLD_RUN", "INK_MASK_QKV_FACES")
        base = (
            *self.base,
            *compact,
            "INK_PAIR_SIX",
            "INK_STRIPE",
            "INK_DIRECT",
            "INK_RESIDENT",
            "INK_HALF_QKV",
            "INK_SIX_QKV",
            "INK_ORDERED_EXPERTS_12",
            "INK_ORDERED_DIRECT",
            "INK_PROMPT_SLOTS",
            "INK_MOE_SINGLE",
            "INK_MOE_FOLD",
            "INK_MOE_PLANES",
            "INK_MOE_LOW_X",
            "INK_MOE_LOW_A",
            "INK_MOE_OUTER",
            "INK_MOE_DUAL",
            "INK_MOE_EARLY",
            "INK_MOE_TRIM",
            "INK_MOE_SITU",
            "INK_MOE_NORM",
        )
        for rows in (1, 2, 4, 8, 16):
            original = schedule(base, rows)
            trial = schedule((*base, "INK_QKV_FOUR"), rows)
            self.assertEqual(trial, (*original, *options) if rows == 4 else original)
            for visit in range(48):
                flags = visit_schedule(trial, visit)
                self.assertEqual(tuple(k for k in flags if k not in options), visit_schedule(original, visit))
                self.assertEqual(set(options).intersection(flags), set(options) if rows == 4 else set())
                self.assertEqual(cache_planes(flags, visit), 8 if visit < 12 else 6 if visit < 36 else 4)
                if rows == 4:
                    self.assertEqual("INK_MOE_DIRECT_LOW" in flags, visit < 12)
        for missing in compact:
            partial = tuple(k for k in base if k != missing)
            with self.assertRaisesRegex(ValueError, "Four-row QKV"):
                schedule((*partial, "INK_QKV_FOUR"), 4)

    def test_early_experts(self):
        for mode in (("INK_PAIR_FIVE",), ("INK_PAIR_SIX",), ("INK_PAIR_FOUR", "INK_LIGHT_POST")):
            base = (
                self.base
                if len(mode) == 1
                else tuple(
                    k
                    for k in self.base
                    if k not in ("INK_MIXED_CACHE", "INK_BYTE_KV", "INK_OFFSET_KV", "INK_NINTH_BIT")
                )
            )
            flags = (*base, *mode, "INK_ORDERED_EXPERTS_12", "INK_PROMPT_SLOTS", "INK_MOE_FOLD", "INK_WIDE_FOLD_DOWN")
            for i in range(48):
                use = visit_schedule(flags, i)
                self.assertNotIn("INK_ORDERED_EXPERTS_12", use)
                self.assertEqual("INK_MOE_SEPARATE_LOW" in use, i < 12)
                self.assertEqual("INK_WIDE_FOLD_DOWN" in use, 12 <= i < paired_visits(flags))
                self.assertEqual("INK_MOE_FOLD" in use, 12 <= i < paired_visits(flags))
                single = visit_schedule((*flags, "INK_MOE_SINGLE"), i)
                self.assertNotIn("INK_MOE_SEPARATE_LOW", single)
                self.assertEqual("INK_MOE_CACHE" in single, i < 12)

    def test_short_expansion(self):
        base = (*self.base, "INK_MOE_FOLD", "INK_MOE_PLANES", "INK_PROMPT_SLOTS", "INK_PAIR_SEVEN")
        flags = (*base, "INK_ORDERED_EXPERTS_6")
        for i in range(48):
            use = visit_schedule(flags, i)
            self.assertEqual("INK_MOE_SEPARATE_LOW" in use, i < 6)
            self.assertEqual("INK_MOE_FOLD" in use, 6 <= i < 42)
            self.assertEqual(cache_planes(use, i), 8 if i < 6 else 6 if i < 42 else 4)
            with self.assertRaises(ValueError):
                visit_schedule((*base, "INK_ORDERED_EXPERTS_12"), i)

    def test_ordered_first_pass(self):
        opts = (*self.base, "INK_ORDERED_EXPERTS_18", "INK_ORDERED_DIRECT", "INK_PROMPT_SLOTS", "INK_MOE_FOLD")
        for i in range(48):
            flags = visit_schedule((*opts, "INK_PAIR_FIVE"), i)
            self.assertNotIn("INK_ORDERED_EXPERTS_18", flags)
            self.assertEqual("INK_MOE_DIRECT_LOW" in flags, i < 18)
            self.assertEqual("INK_MOE_FOLD" in flags, 18 <= i < 30)
            self.assertEqual(cache_planes(flags, i), 8 if i < 18 else 6 if i < 30 else 4)
            for short in ("INK_PAIR_SIX", "INK_PAIR_SEVEN"):
                with self.assertRaises(ValueError):
                    visit_schedule((*opts, short), i)

    def test_expert_suffix(self):
        flags = (
            *self.base,
            "INK_PAIR_SIX",
            "INK_ORDERED_EXPERTS_12",
            "INK_PROMPT_SLOTS",
            "INK_MOE_PLANES",
            "INK_MOE_FOLD",
            "INK_MOE_ROWSEND",
            "INK_WIDE_FOLD_DOWN",
            "INK_WIDE_FOLD_DUO",
        )
        for n in (24, 30):
            trial = (*flags, f"INK_PLAIN_EXPERTS_{n}")
            for i in range(48):
                use = visit_schedule(trial, i)
                self.assertEqual(cache_planes(use, i), cache_planes(flags, i))
                self.assertEqual("INK_MOE_SEPARATE_LOW" in use, i < 12)
                self.assertEqual("INK_MOE_FOLD" in use, 12 <= i < n)
                self.assertEqual("INK_WIDE_FOLD_DUO" in use, 12 <= i < n)
                self.assertEqual("INK_MOE_PLANES" in use, i < n)
                self.assertEqual("INK_MOE_ROWSEND" in use, 12 <= i < n)
                self.assertEqual("INK_BYTE_KV" in use, 12 <= i < 36)
            for key in ("INK_POST_EXPERT", "INK_COMPACT_PLAIN_MOE", f"INK_PLAIN_EXPERTS_{54-n}"):
                with self.assertRaises(ValueError):
                    visit_schedule((*trial, key), 34)

    def test_independent_boundaries(self):
        flags = (*self.base, "INK_PAIR_SIX", "INK_ORDERED_EXPERTS_6", "INK_PROMPT_SLOTS", "INK_MOE_FOLD")
        for i in range(48):
            use = visit_schedule(flags, i)
            self.assertEqual(use, visit_schedule(flags, i // 6 * 6))
            self.assertEqual("INK_BYTE_KV" in use, 12 <= i < 36)
            self.assertEqual("INK_MOE_FOLD" in use, 6 <= i < 36)
            self.assertEqual("INK_MOE_WEIGHT_MASK" in use, i < 6)
        with self.assertRaises(ValueError):
            visit_schedule((*flags, "INK_ORDERED_EXPERTS_12"), 0)

    def test_wide_stage_selection(self):
        base = self.base + (
            "INK_PAIR_SIX",
            "INK_PRECISE_TAU",
            "INK_WIDE_FLOAT_PIPE",
            "INK_WIDE_FLOAT_TILED",
            "INK_WIDE_FLOAT_ROW",
            "INK_BYTE_WINDOW",
        )
        word = base + ("INK_WIDE_FLOAT_WORD8",)
        prefix = wide_attention_options(word, True)["float_options"]
        ordered = ("three", "edge", "edge4")
        optional = ("mass", "early_gate", "early_query", "cache_rows", "once", "vector_update", "share")

        def flags(stages):
            return tuple("INK_WIDE_FLOAT_" + stage.upper() for stage in stages)

        for extra in (("edge",), ("edge4",), ("three", "edge4")):
            with self.assertRaises(ValueError):
                paired_visits(word + flags(extra))
        with self.assertRaises(ValueError):
            paired_visits(base + flags(("three",)))
        with self.assertRaises(ValueError):
            paired_visits(tuple(k for k in word if k != "INK_BYTE_WINDOW") + flags(("once",)))
        for stages in [ordered[:i] for i in range(4)] + [(s,) for s in optional] + [ordered + optional]:
            variant = word + flags(reversed(stages))
            for visit in (0, 11, 12, 35, 36, 47):
                active = visit_schedule(variant, visit)
                self.assertEqual(cache_planes(variant, visit), cache_planes(word, visit))
                opts = wide_attention_options(active, visit < 36)
                if visit < 36:
                    expected = tuple(k for k in stages if k != "once" or visit >= 12)
                    self.assertEqual(opts["float_options"], prefix + expected)
                else:
                    self.assertFalse(set(active).intersection(flags(stages)))
                    self.assertEqual(opts, {})

    def test_late_attention(self):
        flags = (*self.base, "INK_PAIR_SIX", "INK_POST_RESIDENT", "INK_DENSE_PAGES")
        for i in range(48):
            use = visit_schedule(flags, i)
            self.assertNotIn("INK_POST_RESIDENT", use)
            for name in ("INK_WIDE_SFEXP", "INK_RESIDENT_ATTN", "INK_SHARED_PAGES"):
                self.assertEqual(name in use, i >= 36)
        for invalid in (flags[:-1], (*flags, "INK_WIDE_SFEXP"), ("INK_POST_RESIDENT", "INK_PAIR_ALL")):
            with self.assertRaises(ValueError):
                visit_schedule(invalid, 0)

    def test_transitions(self):
        for n, mode in enumerate(("FIVE", "SIX", "SEVEN"), 5):
            flags = (*self.base, "INK_PAIR_" + mode)
            self.assertEqual(expanded_prefix(flags), 6 * (8 - n))
            self.assertEqual(paired_visits(flags), 6 * n)
            physical = [8] * (8 - n) + [6] * (2 * n - 8) + [4] * (8 - n)
            self.assertEqual(sum(physical), 48)
            for i in range(48):
                planes = physical[i // 6]
                use = visit_schedule(flags, i)
                self.assertEqual(cache_planes(flags, i), planes)
                self.assertEqual(cache_planes(use, i), planes)
                self.assertEqual("INK_BYTE_KV" in use, planes == 6)
                self.assertEqual("INK_FLOAT_ATTN" in use, planes > 4)
                self.assertIn("INK_QKV_SIGNS", use)
                raw = SimpleNamespace(shape=(120, 128))
                page = SimpleNamespace(shape=(planes * 10, 128, 128))
                self.assertEqual(paired_cache(use, i, raw, page), planes > 4)
                if planes > 4:
                    page.shape = (140 - planes * 10, 128, 128)
                    with self.assertRaises(ValueError):
                        paired_cache(use, i, raw, page)
            floor = decode(1, 32768, paired_visits=6 * n, byte_kv=True, expanded_prefix=expanded_prefix(flags))
            self.assertEqual(floor, decode(1, 32768, paired_visits=24))

    def test_offset_carry(self):
        baseline = (*self.base, "INK_PAIR_SIX", "INK_PIPE_BYTES", "INK_WIDE_BYTES")
        current = (*baseline, "INK_CARRY_BYTES")
        for v in range(48):
            old = visit_schedule(baseline, v)
            new = visit_schedule(current, v)
            self.assertEqual("INK_CARRY_BYTES" in new, 12 <= v < 36)
            self.assertEqual(cache_planes(new, v), cache_planes(old, v))
            self.assertEqual(wide_attention_options(old, v < 36), wide_attention_options(new, v < 36))
        for required in ("INK_OFFSET_KV", "INK_NINTH_BIT", "INK_BYTE_KV"):
            with self.assertRaises(ValueError):
                paired_visits(tuple(k for k in current if k != required))

    def test_saturating_expansion(self):
        for extent, start in (("INK_PAIR_FIVE", 18), ("INK_PAIR_SIX", 12), ("INK_PAIR_SEVEN", 6)):
            base = (*self.base, extent, "INK_PIPE_BYTES", "INK_WIDE_BYTES", "INK_CARRY_BYTES")
            signed = (*base, "INK_SAT_BYTES")
            for v in range(48):
                old, new = visit_schedule(base, v), visit_schedule(signed, v)
                self.assertEqual("INK_SAT_BYTES" in new, start <= v < 48 - start)
                self.assertEqual(old, tuple(k for k in new if k != "INK_SAT_BYTES"))
                self.assertEqual(cache_planes(old, v), cache_planes(new, v))
                self.assertEqual(
                    wide_attention_options(old, v < 48 - start), wide_attention_options(new, v < 48 - start)
                )
            with self.assertRaises(ValueError):
                paired_visits(tuple(k for k in signed if k != "INK_CARRY_BYTES"))

    def test_independent_products(self):
        physical = ("INK_PAIR_SIX", "INK_LOCAL_WO", "INK_LOCAL_CTRL", "INK_MOE_PLANES", "INK_MOE_CACHE")
        for expert in ((), ("INK_POST_EXPERT",)):
            flags = self.base + physical + ("INK_COMPACT_PLAIN_MOE", "INK_POST_CTRL") + expert
            for i in range(48):
                local = visit_schedule(flags, i)
                self.assertIn("INK_LOCAL_CTRL", local)
                self.assertEqual("INK_LOCAL_WO" in local, i < 36)
                for key in ("INK_MOE_PLANES", "INK_MOE_CACHE"):
                    self.assertEqual(key in local, i < 12 or (i >= 36 and bool(expert)))
                self.assertEqual(cache_planes(flags, i), cache_planes(local, i))
        for mode in ("INK_POST_WO", "INK_POST_CTRL", "INK_POST_EXPERT", "INK_COMPACT_PLAIN_MOE"):
            with self.assertRaises(ValueError):
                visit_schedule(("INK_PAIR_ALL", mode), 0)

    def test_worker_reserve(self):
        flags = ("INK_PRECISE_HISTORY", "INK_FLOAT_RING", "INK_MOE_SEPARATE_LOW")
        self.assertEqual(small_l1_bytes(flags), 8192)
        for expert in ("INK_MOE_SEPARATE_LOW", "INK_MOE_FOLD"):
            self.assertEqual(small_l1_bytes((*flags[:2], expert, "INK_PROMPT_SLOTS")), 4096)
        self.assertEqual(small_l1_bytes(flags[:2]), 24576)
        self.assertEqual(small_l1_bytes((*flags, "INK_MOE_FIRST_LOW")), 24576)

    def test_configuration(self):
        for option in ("INK_PAIR_ALL", "INK_PAIR_FOUR"):
            with self.assertRaises(ValueError):
                expanded_prefix((*self.base, option))
        with self.assertRaises(ValueError):
            visit_schedule((*self.base, "INK_PAIR_SIX", "INK_LIGHT_POST"), 35)
        with self.assertRaises(ValueError):
            decode(1, 32768, paired_visits=36, byte_kv=True, expanded_prefix=42)


if __name__ == "__main__":
    unittest.main()
