# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F315 (2026-12-01, DeepSeek-V4.1 GE.1): F300 put an agent's results/<task>_*.md back only when the gate finished; a
gate killed in between (the agent's own `gate --check`, killed with its shell) lost the report. The saved copy now
lives on disk until the gate restores it, and the next gate (any task) puts back a missing report. CPU only."""

from models.demos.common.bringup.core import gate as G
from models.demos.common.bringup.core.ledger import Ledger


def test_a_killed_gate_loses_no_report(tmp_path):
    led = Ledger(tmp_path / "ledger")
    led.results_dir.mkdir(parents=True)
    rep = led.results_dir / "GE.1_report.md"
    rep.write_text("# the agent's report\n")
    # what run_gate does before the gate's command (F292 / F300 / F315), then the process dies
    G._save_report_copy(led, rep)
    rep.unlink()
    assert not rep.exists()
    # the next gate (or the overseer) restores it
    assert G.restore_saved_reports(led) == [rep]
    assert rep.read_text() == "# the agent's report\n"
    assert not list((led.dir / ".gate_saved").glob("*.md"))
    assert ".gate_saved/" in (led.dir / ".gitignore").read_text().splitlines()


def test_a_rewritten_report_wins_over_its_stale_copy(tmp_path):
    led = Ledger(tmp_path / "ledger")
    led.results_dir.mkdir(parents=True)
    rep = led.results_dir / "X.1_table.md"
    rep.write_text("old\n")
    G._save_report_copy(led, rep)
    rep.write_text("new, written by the gate's test\n")
    assert G.restore_saved_reports(led) == []
    assert rep.read_text() == "new, written by the gate's test\n"
    assert not list((led.dir / ".gate_saved").glob("*.md"))


def test_a_gate_commit_that_reformats_keeps_its_units_reusable(tmp_path):
    """F317 (DeepSeek-V4.1 GE.1): the commit's pre-commit hooks rewrote files, so the committed tree's code key
    differed from the one the units passed on, and all six units looked stale right after the commit. The gate now
    records the pre-commit key as an alias of the committed one; the unit's old stamp id is found under it."""
    from models.demos.common.bringup.core import stamps as S

    run = tmp_path / "run"
    st_old = S.stamp("pytest t.py", None, {}, "pre_key_0000000", "goldens")
    st_new = dict(st_old, code="post_key_000000")
    S.add_code_alias(run, "pre_key_0000000", "post_key_000000", "T.1 commit abc: pre-commit hooks")
    import json

    aliases = json.loads((run / "stamps" / S.ALIASES).read_text())
    assert S.stamp_id(st_old) in S.alias_sids(st_new, aliases)
    S.add_code_alias(run, "same", "same", "no-op")  # an unchanged key records nothing
    assert "same" not in json.loads((run / "stamps" / S.ALIASES).read_text())["code"]


def test_a_unit_kept_under_its_pre_commit_under_test_key(tmp_path):
    """F317: the per-unit reuse check (F169 `_kept`) compares the code-under-test key; the commit hooks' reformatting
    changed it for GE.1's units. An under_test alias written by the gate's commit makes the unit kept."""
    import json

    from models.demos.common.bringup.core import gate as G
    from models.demos.common.bringup.core import stamps as S

    run = tmp_path / "run"
    cmd, uenv = "pytest t.py", {}
    d = {
        "verdict": "PASS",
        "under_test": "pre_under_00000",
        "cmd": S.sha16(cmd),
        "env": S.unit_env_key(cmd, uenv, None),
        "metrics": {},
    }
    assert not G._kept(d, ("post_under_0000", "post_bytes_0000"), cmd, uenv, {}, True, {}, None)
    S.add_code_alias(run, "pre_under_00000", "post_under_0000", "T.1 commit abc: pre-commit hooks", kind="under_test")
    aliases = json.loads((run / "stamps" / S.ALIASES).read_text())
    assert G._kept(d, ("post_under_0000", "post_bytes_0000"), cmd, uenv, {}, True, aliases, None)


def test_a_gate_commit_includes_a_folder_the_task_deleted(tmp_path):
    """F318 (DeepSeek-V4.1 CL.1): stage_paths dropped a task path whose folder no longer existed, so the deletion of a
    whole folder (models/demos/moe_block_main, 18 files) stayed out of the gate commit."""
    import subprocess

    from models.demos.common.bringup.core import gate as G

    repo = tmp_path / "repo"
    (repo / "gone").mkdir(parents=True)
    (repo / "gone" / "a.py").write_text("x = 1\n")
    (repo / "kept.py").write_text("y = 2\n")
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init", "--no-verify")
    run("rm", "-q", "-r", "gone")
    assert not (repo / "gone").exists()
    assert G._in_head(repo, "gone") and not G._files_under(repo, ["gone"])
    assert G._commit_files(repo, ["gone"]) == ["gone/a.py"]


def test_a_deleted_file_keys_like_an_absent_one(tmp_path):
    """F319 (DeepSeek-V4.1 CL.1): _file_map recorded a deleted-but-committed file as "-", so committing the deletion
    later changed the code key of an identical tree (CL.1's passed units looked stale)."""
    import subprocess

    from models.demos.common.bringup.core import stamps as S

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n")
    (repo / "b.py").write_text("y = 2\n")
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("add", "-A")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init", "--no-verify")
    (repo / "b.py").unlink()
    before = S._file_map(repo, lambda p: True)
    run("add", "-A")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "rm", "--no-verify")
    assert S._file_map(repo, lambda p: True) == before == {"a.py": before["a.py"]}
