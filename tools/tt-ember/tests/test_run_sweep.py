# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Host-only tests for run_sweep.py configuration and provenance."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run_sweep  # noqa: E402


def write_config(tmp_path: Path, config: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def minimal_config() -> dict:
    return {
        "name": "test",
        "app_args": [128, 128, 32, 1],
        "runs": {"blocks": [[1, 1]]},
    }


@pytest.mark.parametrize("value", [True, "1", None, float("nan"), float("inf"), 0, -1, 0.5])
def test_positive_int_rejects_invalid_values(value):
    with pytest.raises(SystemExit, match="positive integer"):  # allow-pytest.raises: root conftest is excluded
        run_sweep._positive_int(Path("test.yaml"), "slot_ms", value)


@pytest.mark.parametrize("value", [True, "1.0", None, float("nan"), float("inf"), -0.5])
def test_trim_ms_rejects_invalid_values(tmp_path, value):
    config = minimal_config()
    config["trim_ms"] = value
    with pytest.raises(SystemExit, match="trim_ms"):  # allow-pytest.raises: root conftest is excluded
        run_sweep.load_sweep(write_config(tmp_path, config))


def test_naive_vs_blocked_requires_a_real_blocked_run(tmp_path):
    config = minimal_config()
    config["analyses"] = ["naive_vs_blocked"]
    with pytest.raises(SystemExit, match="needs a blocked run"):  # allow-pytest.raises: root conftest is excluded
        run_sweep.load_sweep(write_config(tmp_path, config))

    config["runs"]["blocks"].append([2, 4])
    sweep = run_sweep.load_sweep(write_config(tmp_path, config))
    assert any(spec.block == (2, 4) for spec in sweep.runs)

    config["analyses"] = [{"naive_vs_blocked": {"blocked": "matmul/regular_b3x2"}}]
    with pytest.raises(SystemExit, match="must name a blocked run"):  # allow-pytest.raises: root conftest is excluded
        run_sweep.load_sweep(write_config(tmp_path, config))


def provenance_args(config: Path) -> SimpleNamespace:
    return SimpleNamespace(config=config, tt_metal_root=config.parent, tt_smi="tt-smi")


def test_resume_without_provenance_separates_old_and_new_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(run_sweep, "_git", lambda *args: "test-revision")
    monkeypatch.setattr(run_sweep, "_board_list", lambda args: "test-board")
    config = minimal_config()
    config["runs"] = {"power_cases": [0, 1], "blocks": [[1, 1]]}
    path = write_config(tmp_path, config)
    sweep = run_sweep.load_sweep(path)
    output = tmp_path / "out"

    run_sweep.write_provenance(provenance_args(path), sweep, output, resumed=True, pending=[sweep.runs[0].subdir])

    text = (output / "PROVENANCE.md").read_text(encoding="utf-8")
    assert f"runs requested in this session: 1 -> {sweep.runs[0].subdir}" in text
    assert f"runs predating this record: 1 -> {sweep.runs[1].subdir}" in text
    assert "their original board and commits are unknown" in text
    assert "test-board" in text


def test_resume_records_tools_commit_and_boards(tmp_path, monkeypatch):
    monkeypatch.setattr(run_sweep, "_git", lambda *args: "test-revision")
    monkeypatch.setattr(run_sweep, "_board_list", lambda args: "test-board")
    path = write_config(tmp_path, minimal_config())
    sweep = run_sweep.load_sweep(path)
    output = tmp_path / "out"
    args = provenance_args(path)

    run_sweep.write_provenance(args, sweep, output, pending=[sweep.runs[0].subdir])
    run_sweep.write_provenance(args, sweep, output, resumed=True, pending=[sweep.runs[0].subdir])

    text = (output / "PROVENANCE.md").read_text(encoding="utf-8")
    assert "## Resumed" in text
    assert text.count("- tools/tt-ember: test-revision") == 2
    assert "### Boards (tt-smi -ls)" in text
    assert text.count("test-board") == 2


def test_force_preserves_records_and_clears_only_this_sweeps_markers(tmp_path):
    path = write_config(tmp_path, minimal_config())
    sweep = run_sweep.load_sweep(path)
    output = tmp_path / "out"
    output.mkdir()
    (output / "PROVENANCE.md").write_text("old provenance\n", encoding="utf-8")
    (output / "sweep.yaml").write_text("old config\n", encoding="utf-8")
    marker = output / sweep.runs[0].subdir / run_sweep.RUN_COMPLETE_FILE
    marker.parent.mkdir(parents=True)
    marker.write_text("{}\n", encoding="utf-8")
    unrelated = output / "unrelated" / run_sweep.RUN_COMPLETE_FILE
    unrelated.parent.mkdir()
    unrelated.write_text("{}\n", encoding="utf-8")

    run_sweep._prepare_forced_run(SimpleNamespace(dry_run=False), sweep, output, run_sweep.Log(None))

    provenance_backups = list(output.glob("PROVENANCE.*.md"))
    config_backups = list(output.glob("sweep.*.yaml"))
    assert len(provenance_backups) == 1
    assert provenance_backups[0].read_text(encoding="utf-8") == "old provenance\n"
    assert len(config_backups) == 1
    assert config_backups[0].read_text(encoding="utf-8") == "old config\n"
    assert not (output / "PROVENANCE.md").exists()
    assert not (output / "sweep.yaml").exists()
    assert not marker.exists()
    assert unrelated.exists()
