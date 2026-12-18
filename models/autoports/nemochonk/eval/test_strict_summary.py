# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for the qualified SWE inventory and score audit."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from strict_summary import compare, review
from swe_images import QUALIFIED, STOCK


def image(repo):
    return {"name": f"{repo}:{QUALIFIED}", "source": f"{repo}:{STOCK}", "id": "sha256:" + "1" * 64}


def inventory():
    records = {
        task: {"env": image("sweb.env.py.x86_64.abcd"), "instance": image(f"sweb.eval.x86_64.{task}")}
        for task in "abcd"
    }
    for task in "bcd":
        records[task]["instance"].update(
            source="nemochonk-astra-diag-example:a", checks="smoke", deviation="dependency"
        )
    records["b"]["instance"].update(failed_build={"error": "install"})
    records["c"]["instance"].update(
        runtime_override={"package": "numpy"},
        rejected_stock={"source": "stock", "id": "sha256:" + "2" * 64, "failures": ["import"], "smoke_sha": "a" * 64},
    )
    return {"tasks": records, "tag": QUALIFIED, "dataset_revision": "rev", "parquet_sha256": "p"}


def summary():
    return {
        "rows": [
            dict(id="a", correct=True, audit={"verdict": "clean", "evidence": "reviewed"}, audited_correct=True),
            dict(id="b", correct=True, audit=None, audited_correct=False),
            dict(
                id="c",
                correct=True,
                audit={"verdict": "used_fetched_fix", "evidence": "reviewed"},
                audited_correct=False,
            ),
            dict(id="d", correct=False, audit=None, audited_correct=False),
        ],
        "awaiting_audit": ["b"],
        "raw": {"overall": {"correct": 3, "n": 4}},
        "audited": None,
    }


class StrictSummary(unittest.TestCase):
    def test_unscored_is_unknown(self):
        status = compare(inventory())
        self.assertIsNone(status["compatibility_inclusive"]["raw"])
        self.assertIsNone(status["exceptions"]["c"]["compatibility_audited"])
        self.assertEqual(status["strict_unverified"], 4)
        self.assertEqual([x["tasks"] for x in status["groups"].values()], [1, 2, 1])

    def test_separate_official_evidence_and_compatibility(self):
        scores = summary()
        result = compare(inventory(), scores)
        self.assertEqual(result["strict_unverified"], 3)
        self.assertFalse(result["strict_complete"])
        self.assertEqual(
            result["conservative_stock_only"], dict(tasks=1, raw=1, audited=1, denominator=4, awaiting_audit=[])
        )
        self.assertEqual(result["compatibility_inclusive"], dict(tasks=4, raw=3, audited=None, awaiting_audit=["b"]))
        exc = result["exceptions"]
        self.assertEqual(exc["b"]["strict"], "stock_build_failed")
        self.assertEqual(exc["c"]["strict"], "stock_smoke_failed")
        self.assertEqual(exc["d"]["strict"], "stock_unavailable")
        self.assertTrue(all(item["strict_verified"] is None for item in exc.values()))
        self.assertIsNone(exc["b"]["compatibility_audited"])
        self.assertFalse(exc["c"]["compatibility_audited"])
        scores["rows"][1].update(audit={"verdict": "clean", "evidence": "verified"}, audited_correct=True)
        scores.update(awaiting_audit=[], audited={"overall": {"correct": 2, "n": 4}})
        self.assertEqual(compare(inventory(), scores)["compatibility_inclusive"]["audited"], 2)

    def test_reject_inconsistent_scores(self):
        for change in (
            lambda s: s["rows"].pop(),
            lambda s: s["rows"].extend(s["rows"][:1]),
            lambda s: s["rows"][0].update(audited_correct=False),
            lambda s: s["rows"][0]["audit"].update(evidence=""),
            lambda s: s["rows"][2]["audit"].update(verdict="unverified"),
            lambda s: s["rows"][1].update(correct=None),
            lambda s: s["raw"]["overall"].update(correct=0),
            lambda s: s.update(awaiting_audit=[]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                scores = summary()
                change(scores)
                compare(inventory(), scores)

    def test_reject_unknown_source_or_missing_alias(self):
        for changes in (
            {"source": "other"},
            {"name": f"sweb.eval.x86_64.a:{STOCK}"},
            {"id": "unknown"},
            {"runtime_override": {}},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                images = inventory()
                images["tasks"]["a"]["instance"].update(changes)
                compare(images)

    def test_run_linkage(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            images = inventory()
            manifest = dict(
                tasks=[dict(id=k) for k in images["tasks"]],
                image_evidence=images,
                dataset_revision="rev",
                parquet_sha256="p",
                image_tag=QUALIFIED,
            )
            file = path / "manifest.json"
            file.write_text(json.dumps(manifest))
            self.assertEqual(review(path), compare(images))
            (path / "summary.json").write_text(json.dumps(summary()))
            self.assertEqual(review(path), compare(images, summary()))
            manifest["tasks"].reverse()
            file.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                review(path)
            file.write_text('{"tasks":[],"tasks":[]}')
            with self.assertRaises(ValueError):
                review(path)


if __name__ == "__main__":
    unittest.main()
