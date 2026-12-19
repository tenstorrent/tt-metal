# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the public ARC sample, prompt and exact-match protocol."""

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import arc
else:
    import arc


class ArcAnswers(unittest.TestCase):
    def setUp(self):
        self.item = {"answers": [["02", "71"], ["300"]]}
        self.response = [
            {"attempt_1": ["02", "71"], "attempt_2": ["6"]},
            {"attempt_1": ["0"], "attempt_2": ["300"]},
        ]

    def test_different_correct_attempts(self):
        payload = json.dumps(self.response)
        self.assertEqual(arc.score(self.item, payload), 1)
        self.assertEqual(arc.score(self.item, f"\n```JSON\r\n{payload}\r\n```\n"), 1)
        self.assertEqual(arc.score(self.item, f"```\n{payload}\n```"), 1)
        self.assertEqual(arc.score(self.item, json.dumps(self.response[::-1])), 0)
        self.response[1]["attempt_2"] = ["030"]
        self.assertEqual(arc.score(self.item, json.dumps(self.response)), 0)

    def test_exact_shape_and_repeated_guess(self):
        single = {"answers": [["02", "71"]]}
        guess = self.response[0]
        for wrong in (["0271"], ["02", "17"], ["20", "71"], ["02"], ["02", "71", "00"]):
            guess["attempt_1"] = wrong
            self.assertEqual(arc.score(single, json.dumps([guess])), 0)
        guess["attempt_1"] = guess["attempt_2"] = single["answers"][0]
        self.assertEqual(arc.score(single, json.dumps([guess])), 1)

    def test_exact_number_of_attempts(self):
        cases = [
            self.response[0],
            self.response[:1],
            self.response + self.response[:1],
            [{"attempt_1": self.item["answers"][0]}, self.response[1]],
            [dict(self.response[0], attempt_3=["4"]), self.response[1]],
        ]
        for obj in cases:
            self.assertEqual(arc.score(self.item, json.dumps(obj)), 0)
        repeated = json.dumps(self.response).replace('"attempt_1":', '"attempt_1":["0"],"attempt_1":')
        self.assertEqual(arc.score(self.item, repeated), 0)

    def test_ill_formed_secondary_guess(self):
        for bad in (None, 0, "6", [], [""], [6], [[6]], ["1 2"], ["３"], ["12", "1"], ["0"] * 31, ["0" * 31]):
            self.response[0]["attempt_2"] = bad
            self.assertEqual(arc.score(self.item, json.dumps(self.response)), 0)

    def test_strict_text(self):
        payload = json.dumps(self.response)
        for value in (None, "", "[]", "{}", "null", "x" + payload, payload * 2, payload[:-1], "[" * 5000):
            self.assertEqual(arc.score(self.item, value), 0)


class ArcData(unittest.TestCase):
    def test_manifest(self):
        manifest = arc._arc_manifest()
        for suite, first in (("arc_agi_1", "8b28cd80"), ("arc_agi_2", "5dbc8537")):
            tasks = manifest[suite]["tasks"]
            self.assertEqual(len(tasks), 24)
            self.assertEqual(sorted(tasks, key=arc._arc_rank)[0], first)

    @staticmethod
    def _arc_source():
        task = {"train": [{"input": [[0, 1]], "output": [[1, 0]]}], "test": [{"input": [[2, 3]], "output": [[3, 2]]}]}
        data = json.dumps(task).encode()
        ids = [f"{i:08x}" for i in range(30)]
        selected = sorted(ids, key=arc._arc_rank)[:24]
        source = {
            "n_evaluation": len(ids),
            "evaluation_ids_sha256": arc._arc_sha(("\n".join(ids) + "\n").encode()),
            "repository": "test/corpus",
            "commit": "a" * 40,
            "tasks": {stem: arc._arc_sha(data) for stem in selected},
        }
        f = io.BytesIO()
        with zipfile.ZipFile(f, "w") as z:
            z.comment = source["commit"].encode()
            for stem in reversed(ids):
                z.writestr(f"corpus-{source['commit']}/data/evaluation/{stem}.json", data)
        return f.getvalue(), data, source

    def test_no_answer_leak(self):
        _, raw, source = self._arc_source()
        stem = next(iter(source["tasks"]))
        x = arc._arc_item("suite", stem, raw, source)
        changed = raw.replace(b"[3, 2]", b"[2, 2]")
        source["tasks"][stem] = arc._arc_sha(changed)
        y = arc._arc_item("suite", stem, changed, source)
        self.assertEqual(x["messages"], y["messages"])
        self.assertNotEqual(x["answers"], y["answers"])
        self.assertEqual([m["role"] for m in y["messages"]], ["user"])

    def test_fetch_and_offline_preparation(self):
        archive, _, source = self._arc_source()
        fixture = {key: source for key in arc._ARC_SUITES}
        with tempfile.TemporaryDirectory() as tmp, patch.object(arc, "_arc_manifest", return_value=fixture):
            root = Path(tmp)
            with patch.object(arc.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(archive)) as fetch:
                arc.arc_fetch(root)
                items = arc.prepare(root)
                self.assertEqual(fetch.call_count, 2)
                self.assertEqual(len(items), 48)
                self.assertEqual(json.loads(json.dumps(items)), items)
                for item in items:
                    self.assertEqual(arc.score(item, '[{"attempt_1":["00"],"attempt_2":["32"]}]'), 1)
                next(root.glob("*/*.json")).write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    arc.prepare(root)

    def test_population_and_ranking(self):
        archive, _, source = self._arc_source()
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            actual = list(arc._arc_selected(z, source))
            self.assertEqual([x[0] for x in actual], list(source["tasks"]))
            for change in ({"n_evaluation": 31}, {"commit": "b" * 40}, {"tasks": dict(source["tasks"], bad="")}):
                with self.assertRaises(ValueError):
                    list(arc._arc_selected(z, {**source, **change}))


if __name__ == "__main__":
    unittest.main()
