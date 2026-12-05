# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``python -m ttml.jobs <config.yaml>``: run a training job from a YAML file holding an ``SFTJobConfig``.

    python -m ttml.jobs tt-train/configs/jobs/llama_3_2_1b_sst2_lora.yaml --max-steps 10 --output-dir /tmp/run

The config is checked field by field before a device opens; progress goes to stdout.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

import yaml

from . import JobCallback, SFTJobConfig, TrainingJob


class Progress(JobCallback):
    """Prints the run's progress: the losses, the validations and the checkpoints."""

    def on_train_begin(self, trainer):
        print(f"training {self.job.config.model.name} for {self.job.total_steps} steps", flush=True)

    def on_step_end(self, trainer, step, *args, **kwargs):
        loss, lr = (args + (None, None))[:2]
        line = f"step {step}/{self.job.total_steps}"
        if loss is not None:
            line += f"  loss {float(loss):.4f}"
        if lr is not None:
            line += f"  lr {float(lr):.2e}"
        print(line, flush=True)

    def on_eval_end(self, trainer, step, eval_loss):
        print(f"step {step}/{self.job.total_steps}  validation loss {float(eval_loss):.4f}", flush=True)

    def on_save(self, trainer, step, path):
        print(f"step {step}/{self.job.total_steps}  saved {path}", flush=True)

    def on_setup_error(self, job, exception):
        print(f"setup failed: {exception}", file=sys.stderr, flush=True)

    def on_train_error(self, trainer, exception):
        print(f"training failed: {exception}", file=sys.stderr, flush=True)


def load_config(path: str, max_steps: Optional[int] = None, output_dir: Optional[str] = None) -> SFTJobConfig:
    """The ``SFTJobConfig`` in the YAML file *path*, with the command line's overrides."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if max_steps is not None:
        raw.setdefault("run", {})
        raw["run"].pop("epochs", None)
        raw["run"]["max_steps"] = max_steps
    if output_dir is not None:
        raw.setdefault("checkpoint", {})["output_dir"] = output_dir
    return SFTJobConfig.model_validate(raw)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttml.jobs", description=__doc__.split("\n\n")[0])
    parser.add_argument("config", help="YAML file holding an SFTJobConfig")
    parser.add_argument("--max-steps", type=int, default=None, help="override run.max_steps (and drop run.epochs)")
    parser.add_argument("--output-dir", default=None, help="override checkpoint.output_dir")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.max_steps, args.output_dir)
    job = TrainingJob([Progress()])
    try:
        job.setup(config)
        job.train()
    finally:
        job.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
