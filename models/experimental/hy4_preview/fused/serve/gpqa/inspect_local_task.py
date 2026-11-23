# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The team's gpqa_diamond_shuffled inspect task with its data taken from a local json / jsonl file instead of the
Hub; nothing else differs (the same record_to_mcq_sample, MCQEval, system message, config and epochs). Used by
crosscheck_inspect.sh to hold run_gpqa.py against the harness the team runs."""

import os
import sys

sys.path.insert(
    0, os.environ.get("GPQA_TEAM_TASK_DIR", "/mnt/data/zni/mm/tt-inference-server/llm_module/openbench_tasks")
)
from gpqa_shuffled import record_to_mcq_sample  # noqa: E402
from inspect_ai import Epochs, task  # noqa: E402
from inspect_ai.model import GenerateConfig  # noqa: E402
from openbench.utils.mcq import MCQEval  # noqa: E402
from openbench.utils.text import SIMPLE_EVALS_SYSTEM_MESSAGE  # noqa: E402


@task
def gpqa_local(path: str, epochs: int = 1, temperature: float = 0.5):
    return MCQEval(
        name="gpqa_local", dataset_type="json", dataset_path=path, record_to_mcq_sample=record_to_mcq_sample,
        auto_id=True, prompt_template=SIMPLE_EVALS_SYSTEM_MESSAGE, config=GenerateConfig(temperature=temperature),
        epochs=Epochs(epochs),
    )  # fmt: skip
