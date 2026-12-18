# SPDX-License-Identifier: Apache-2.0
import unittest

from ..report_carry import read


class Carries(unittest.TestCase):
    def test_carry(self):
        record = {"state": 0.001, "history": 0.002, "worst_head": 17, "head_error": 0.004}
        lines = [
            f"GDP carry teacher layer_{i:02} {j} lane 0 {record}"
            for i in (0, 23)
            for j in (32768, 262144, 524288, 1048064, 1048576)
        ]
        self.assertEqual(len(read(lines, "teacher")), 10)
        for x in [lines[:-1], lines + lines[:1]]:
            with self.assertRaises(ValueError):
                read(x, "teacher")
        for old, new in [
            ("0.001", "1e400"),
            ("0.004", "0.0001"),
            ("lane 0", "lane 1"),
            ("1048576", "1048575"),
            ("17,", "24,"),
        ]:
            with self.assertRaises(ValueError):
                read([s.replace(old, new) for s in lines], "teacher")
