"""CPU checks for the stock and qualified SWE image paths in the pinned SWE environment."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import swe_images
from freeze_images import failed_smoke, publish


class LocalImage:
    def __init__(self, index, layers, registry):
        self.id = f"sha256:{index:064x}"
        self.attrs = {"RootFS": {"Layers": layers}}
        self.registry = registry

    def tag(self, name, *, tag, force):
        key = f"{name}:{tag}"
        if force or key in self.registry:
            raise AssertionError("Tag overwrite")
        self.registry[key] = self
        return True


class Images(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.registry = {}
        self.source = {
            "env": "sweb.env.py.x86_64.123:" + swe_images.STOCK,
            "instance": "sweb.eval.x86_64.demo__demo-1:" + swe_images.STOCK,
        }
        self.item = "demo__demo-1"
        self.rows = [{"instance_id": self.item, "base_commit": "commit"}]
        self.base = "sweb.base.py.x86_64:latest"
        self.registry[self.base] = LocalImage(1, ["base"], self.registry)
        self.task = {"base_commit": "commit"}
        for idx, (key, name) in enumerate(self.source.items(), 2):
            source = name if key == "env" else "nemochonk-astra-diag-demo:pip24"
            obj = self.registry[source] = LocalImage(idx, ["base", "env", "instance"][:idx], self.registry)
            self.task[key] = dict(
                id=obj.id,
                source=source,
                name=swe_images.tagged(name),
                setup_sha=hashlib.sha256(key.encode()).hexdigest(),
                build_log_sha="a" * 64,
                inspection_sha="b" * 64,
                dockerfile_sha="d" * 64,
                checks="checked",
                deviation="temporary pip",
            )
        self.images = dict(
            tag=swe_images.QUALIFIED,
            dataset_revision="revision",
            parquet_sha256="sha",
            base_id=self.registry[self.base].id,
            tasks={self.item: self.task},
        )

    def verify(self):
        spec = SimpleNamespace(
            env_image_key=self.source["env"],
            instance_image_key=self.source["instance"],
            setup_env_script="env",
            install_repo_script="instance",
        )
        return swe_images.verify_evidence(self.images, self.rows, "revision", "sha", lambda *a, **kw: spec)

    def test_publish_is_local_and_repeatable(self):
        self.verify()
        publish(self.images, self.registry.get, create=False)
        self.assertEqual(len(self.registry), 3)
        for _ in range(2):
            publish(self.images, self.registry.get, create=True)
        self.assertEqual(len(self.registry), 5)
        for key in self.source:
            build = self.task[key]
            self.assertIs(self.registry[build["name"]], self.registry[build["source"]])

    def test_preflight_refuses_occupied_instance_before_env_tag(self):
        self.registry[self.task["instance"]["name"]] = self.registry[self.base]
        with self.assertRaisesRegex(ValueError, "Occupied tag"):
            publish(self.images, self.registry.get, create=True)
        self.assertNotIn(self.task["env"]["name"], self.registry)

    def test_preflight_requires_lineage(self):
        self.registry[self.task["instance"]["source"]].attrs["RootFS"]["Layers"][1] = "foreign"
        with self.assertRaisesRegex(ValueError, "ancestry"):
            publish(self.images, self.registry.get, create=True)

    def test_manifest_rejects_changed_task_or_qualifications(self):
        for key, bad in (
            ("checks", ""),
            ("deviation", ""),
            ("source", "unknown"),
            ("setup_sha", "bad"),
            ("id", "bad"),
            ("name", "foreign"),
        ):
            with self.subTest(key=key), patch.dict(self.task["instance"], {key: bad}), self.assertRaises(ValueError):
                self.verify()
        with patch.dict(self.task, {"base_commit": "other"}), self.assertRaises(ValueError):
            self.verify()

    def test_harness_binding(self):
        publish(self.images, self.registry.get, create=True)
        tag = swe_images.QUALIFIED
        agent = self.root / "agent_dataset"
        agent.mkdir()
        (agent / "test.json").write_text(
            json.dumps([dict(instance_id=self.item, image_name=self.task["instance"]["name"])])
        )
        run = dict(
            image_tag=tag,
            image_evidence=self.images,
            tasks=[dict(id=self.item)],
            image_command=["--tag", tag, "--env_image_tag", tag],
            verify_command=["--instance_image_tag", tag, "--env_image_tag", tag],
        )
        swe_images.check_run(self.root, run, self.registry.get)
        run["verify_command"][-1] = swe_images.STOCK
        with self.assertRaisesRegex(ValueError, "harness tag"):
            swe_images.check_run(self.root, run, self.registry.get)
        run["verify_command"][-1] = tag
        self.registry[self.task["env"]["name"]] = self.registry[self.base]
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            swe_images.check_run(self.root, run, self.registry.get)

    def test_replacement_requires_specific_failed_import(self):
        probe = self.root / "solver-dry-run"
        probe.mkdir()
        log = probe / "failure.log"
        evidence = dict(failed_stock_log=log.name)
        original = dict(source=self.source["env"], id=self.task["env"]["id"])
        first = original["source"] + " " + original["id"]
        with self.assertRaisesRegex(ValueError, "available stock"):
            failed_smoke(self.root, original, {})
        log.write_text(first + "\nsmoke exit 1\n")
        with self.assertRaisesRegex(ValueError, "failed stock import"):
            failed_smoke(self.root, original, evidence)
        log.write_text(first + "\nimport failure distributed ModuleNotFoundError\nsmoke exit 1\n")
        result = failed_smoke(self.root, original, evidence)
        self.assertEqual(result["failures"], ["import failure distributed ModuleNotFoundError"])
        original["id"] = self.task["instance"]["id"]
        with self.assertRaisesRegex(ValueError, "stock digest"):
            failed_smoke(self.root, original, evidence)

    def test_repaired_inventory_requires_original_digests_and_exact_layer_parent(self):
        self.verify()
        publish(self.images, self.registry.get, create=True)
        self.images["tag"] = swe_images.REPAIRED
        build = self.task["instance"]
        previous = self.registry[build["name"]]
        repaired = LocalImage(4, ["base", "env", "instance", "dependencies"], self.registry)
        self.registry["nemochonk-astra-diag-demo:deps"] = repaired
        build.update(id=repaired.id, source="nemochonk-astra-diag-demo:deps", repair=dict(parent_id=previous.id))
        for key, name in self.source.items():
            self.task[key]["name"] = swe_images.tagged(name, swe_images.REPAIRED)
        with self.assertRaisesRegex(ValueError, "Unknown r2"):
            self.verify()
        canonical = json.dumps(self.images, sort_keys=True, separators=(",", ":")).encode()
        with patch.object(swe_images, "REPAIRED_SHA", hashlib.sha256(canonical).hexdigest()):
            self.verify()
            publish(self.images, self.registry.get, create=True)
            with patch.dict(build, {"id": previous.id}), self.assertRaisesRegex(ValueError, "Unknown r2"):
                self.verify()
        repaired.attrs["RootFS"]["Layers"][2] = "foreign"
        with self.assertRaisesRegex(ValueError, "Wrong r1 parent"):
            swe_images.check_local(self.images, self.registry.get)
        repaired.attrs["RootFS"]["Layers"][2] = "instance"
        self.registry[swe_images.tagged(self.source["env"])] = self.registry[self.base]
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            swe_images.check_local(self.images, self.registry.get)

    def test_stock_stays_independent(self):
        swe_images.check_run(self.root, dict(image_tag=swe_images.STOCK), lambda key: self.fail(key))


if __name__ == "__main__":
    unittest.main()
