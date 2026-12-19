# SPDX-License-Identifier: Apache-2.0
import unittest

from ..report_windows import projection, read


def lines(other="scalar hits", extra=()):
    out = []
    for p in (4096, 12288):
        out.extend(
            f"identical update and residual and normalized input 4096 {p} {n}" for n in (0, 1, 513, 4089, 4096, *extra)
        )
        out.extend(
            [
                f"identical caches 4096 {p}",
                f"candidate DSA 4096 rows prefix {p} 100.0 us,",
                f"{other} DSA 4096 rows prefix {p} {100+p//4096}.0 us,",
            ]
        )
    return out


class WindowReport(unittest.TestCase):
    def test_interpolate(self):
        other, savings = read(lines())
        self.assertEqual(other, "scalar hits")
        self.assertEqual(savings, {4096: 1.0, 12288: 3.0})
        self.assertEqual(projection(savings), (4096, 16384, 48e-6))
        self.assertEqual(projection({2027: 1.0, 8192: 1.0}), (4096, 12288, 16e-6))

    def test_reversed_variants(self):
        for rows in (lines("KV phase"), lines("rolling", (3584, 3968))):
            self.assertEqual(read(rows)[1], {4096: -1.0, 12288: -3.0})

    def test_rolling_boundary_work(self):
        for name in ("rolling exit", "rolling both"):
            self.assertEqual(read(lines(name, (3584, 3968))), (name, {4096: -1.0, 12288: -3.0}))
            for missing in ((), (3584,), (3968,)):
                with self.assertRaises(ValueError):
                    read(lines(name, missing))

    def test_coordinate_boundaries(self):
        extra = (255, 256, 257, 639, 640, 641, 1792, 1793, 2048, 2049, 3712, 3713)
        name = "uncached coordinates"
        self.assertEqual(read(lines(name, extra)), (name, {4096: 1.0, 12288: 3.0}))
        for skip in range(len(extra)):
            with self.assertRaises(ValueError):
                read(lines(name, extra[:skip] + extra[skip + 1 :]))

    def test_held_page_boundaries(self):
        extra = (255, 256, 257, 639, 640, 641, 1792, 1793, 2048, 2049, 3712, 3713)
        name = "without decode workspace"
        self.assertEqual(read(lines(name, extra)), (name, {4096: 1.0, 12288: 3.0}))
        for skip in range(len(extra)):
            with self.assertRaises(ValueError):
                read(lines(name, extra[:skip] + extra[skip + 1 :]))

    def test_dense_page_boundaries(self):
        extra = (255, 256, 257, 639, 640, 641, 1792, 1793, 2048, 2049)
        name = "row-major dense K/V"
        self.assertEqual(read(lines(name, extra)), (name, {4096: 1.0, 12288: 3.0}))
        for skip in range(len(extra)):
            with self.assertRaises(ValueError):
                read(lines(name, extra[:skip] + extra[skip + 1 :]))

    def test_projection_boundaries(self):
        extra = (255, 256, 640, 641, 3712, 3713)
        for name in ("ordinary W1", "serial first", "ordinary adjacent"):
            trial = lines(name, extra)
            self.assertEqual(read(trial), (name, {4096: 1.0, 12288: 3.0}))
            for n in range(len(trial)):
                with self.assertRaises(ValueError):
                    read(trial[:n] + trial[n + 1 :])
                with self.assertRaises(ValueError):
                    read(trial + [trial[n]])

    def test_reject_unverified_comparisons(self):
        data = lines()
        for i in range(len(data)):
            with self.assertRaises(ValueError):
                read(data[:i] + data[i + 1 :])
            with self.assertRaises(ValueError):
                read(data + [data[i]])
        for other in ("rolling", "ordinary W1", "serial first", "control"):
            with self.assertRaises(ValueError):
                read(lines(other))
