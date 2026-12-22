# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from importlib import import_module
from pathlib import Path
import re
from types import SimpleNamespace


def test_dashboard_logger_reports_validation_loss_by_step(tmp_path, monkeypatch):
    example = Path(__file__).resolve().parents[2] / "sources" / "examples" / "gsm8k_finetune"
    monkeypatch.syspath_prepend(str(example))
    DashboardLogger = import_module("gsm8k_finetune").DashboardLogger

    output = tmp_path / "output.txt"
    validation = tmp_path / "validation.txt"
    callback = DashboardLogger(output, validation)
    loader_state = {"epoch": 0}
    trainer = SimpleNamespace(
        config=SimpleNamespace(eval_interval=2),
        train_dataloader=SimpleNamespace(get_state_dict=lambda: loader_state),
        _eval=lambda: 9.0,
    )
    callback.on_train_begin(trainer)
    callback.on_step_end(trainer, 1, 2.0, 1e-8)
    callback.on_step_end(trainer, 2, 1.0, 0.001)
    callback.on_eval_end(trainer, 2, 8.0)
    loader_state["epoch"] = 1
    callback.on_step_end(trainer, 3, 0.5, 0.001)

    # The output.txt format parsed by streamlit_finetune_app.parse_output_file.
    pattern = (
        r"LR:\s*([\d.e+-]+),\s*training_loss:\s*([\d.]+),\s*val_loss:\s*([\d.]+),\s*step:\s*(\d+),\s*epoch:\s*(\d+)"
    )
    rows = [re.fullmatch(pattern, line) for line in output.read_text().splitlines()]
    assert all(rows)
    assert float(rows[0][1]) == 1e-8
    assert [int(row[5]) for row in rows] == [1, 1, 2]
    assert [(int(row[4]), float(row[3])) for row in rows] == [(0, 9.0), (1, 8.0), (2, 8.0)]
    assert validation.read_text().splitlines() == [
        "Validation loss at step 0: 9.0000",
        "Validation loss at step 2: 8.0000",
    ]
