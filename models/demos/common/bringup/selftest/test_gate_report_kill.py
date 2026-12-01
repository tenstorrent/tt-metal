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
