"""F352 (2026-12-08): the ledger parses tasks.yaml and its archive once per change, not once per lookup, and no caller
can change the cached copy."""

import os
import time

import yaml

from models.demos.common.bringup.core import ledger as LG


def test_a_changed_file_is_read_again_and_copies_are_independent(tmp_path, monkeypatch):
    p = tmp_path / "tasks.yaml"
    p.write_text(yaml.safe_dump({"tasks": [{"id": "A.1"}]}))
    calls = []
    real = LG.yaml.safe_load
    monkeypatch.setattr(LG.yaml, "safe_load", lambda t: calls.append(1) or real(t))
    a = LG._load_yaml_cached(p)
    b = LG._load_yaml_cached(p)
    assert len(calls) == 1 and a == b
    a["tasks"][0]["id"] = "changed"
    assert LG._load_yaml_cached(p)["tasks"][0]["id"] == "A.1"
    time.sleep(0.01)
    p.write_text(yaml.safe_dump({"tasks": [{"id": "B.1"}]}))
    os.utime(p, None)
    assert LG._load_yaml_cached(p)["tasks"][0]["id"] == "B.1" and len(calls) == 2
