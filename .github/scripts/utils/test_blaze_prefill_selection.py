# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run the Blaze selector against real matrix entries, including the opt-in Flash jobs."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
BLAZE = ROOT / ".github/workflows/blaze-models-prefill-tests"
MATRIX = ROOT / "tests/pipeline_reorg/blaze_models_prefill_tests.yaml"


@pytest.fixture(scope="module")
def entries():
    # The workflow filters the expanded SKU rows. Keep only the columns the filter consumes.
    fields = ("name", "test_type", "test_tags", "test_group", "opt_in")
    return [
        {key: row[key] for key in fields if key in row}
        for row in yaml.safe_load(MATRIX.read_text())
        if row.get("sp_config") == "sc1"
    ]


@pytest.fixture
def select(entries, tmp_path):
    workflow = yaml.safe_load(BLAZE.with_name(BLAZE.name + "-impl.yaml").read_text())
    steps = workflow["jobs"]["load-test-matrix"]["steps"]
    script = next(step["run"] for step in steps if step.get("id") == "apply-test-type-filter")

    def run(selection, *, include="", exclude=""):
        output = tmp_path / "output"
        output.write_text("")
        command = script
        for key, value in (
            ("test-type", selection),
            ("enabled-skus", "bh_sc1,bh_sc1_high_power"),
            ("include-test-group", include),
            ("exclude-test-group", exclude),
        ):
            command = command.replace("${{ inputs." + key + " }}", value)
        assert "${{" not in command
        env = dict(os.environ, MATRIX=json.dumps(entries), GITHUB_OUTPUT=str(output))
        subprocess.run(["bash", "-eo", "pipefail", "-c", command], check=True, env=env)
        return json.loads(output.read_text().split("<<EOF\n", 1)[1].split("\nEOF")[0])

    return run


@pytest.mark.skipif(not shutil.which("jq"), reason="The Blaze workflow filter requires jq")
def test_flash_is_opt_in_and_routes_to_its_own_jobs(entries, select):
    workflow = yaml.safe_load(BLAZE.with_suffix(".yaml").read_text())
    inputs = workflow.get("on", workflow.get(True))["workflow_dispatch"]["inputs"]
    assert inputs["mistral_5_flash"]["default"] is False
    assert len(inputs) <= 25
    ordinary = [e for e in entries if not e.get("opt_in")]
    for default in ("", "all"):
        assert select(default) == ordinary
    for group in ("module", "disagg_prefill"):
        assert select(group) == [e for e in ordinary if e.get("test_group") == group]
    blocks = select("mistral_5_flash", exclude="sdpa_perf,disagg_prefill")
    assert [e["test_type"] for e in blocks] == ["m5_flash_blocks"]
    runners = select("mistral_5_flash", include="disagg_prefill")
    assert len(runners) == 4
    assert {e["test_type"] for e in runners} == {
        f"m5_flash_{kind}_f{width}" for kind in ("accuracy", "perf") for width in (1, 4)
    }
    assert select("mistral_5_flash") == blocks + runners
    assert select("m5_flash_perf_f4") == [e for e in runners if e["test_type"] == "m5_flash_perf_f4"]
    assert select("mistral_large_4") == [e for e in ordinary if "mistral_large_4" in e.get("test_tags", [])]
