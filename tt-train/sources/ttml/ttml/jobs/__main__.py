# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``python -m ttml.jobs <config.yaml>``: train from a YAML file in train.py's layout, with a strategy block.

    python -m ttml.jobs tt-train/configs/training_configs/sft_llama_3_2_1b_sst2_lora.yaml --max-steps 10 --output-dir /tmp/run

``ttml.jobs.config`` describes the layout; the file is read as train.py reads its own (``${VAR}`` expanded, a
relative path also looked up under ``tt-train/configs``). The config is checked before a device opens; progress goes
to stdout. ``--preset <name>`` lays the file, a job, over a registered preset (``ttml.jobs.presets``), ``--list-models``
lists the registered trainable models, and ``--list-presets`` lists the registered presets. ``--plugin`` loads a plug-in
module whose components the config names, as ``$TTML_JOBS_PLUGINS`` and installed plug-in packages do (see
``ttml.jobs.plugins``).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from typing import Optional, Sequence

from . import JobCallback, TrainingJob, apply_preset, load_plugins, presets, trainable_models
from .config import _load_yaml_file


def _step_label(trainer, step) -> str:
    total = getattr(getattr(trainer, "config", None), "max_steps", None)
    return f"step {step}/{total}" if total is not None else f"step {step}"


class Progress(JobCallback):
    """Prints the run's progress: the losses, the validations and the checkpoints."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def on_train_begin(self, trainer):
        total = getattr(getattr(trainer, "config", None), "max_steps", None)
        if total is not None:
            print(f"training {self.model_name} for {total} steps", flush=True)
        else:
            print(f"training {self.model_name}", flush=True)

    def on_step_end(self, trainer, step, *args, **kwargs):
        raw = args[0] if len(args) > 0 else kwargs.get("loss", kwargs.get("metrics"))
        lr = args[1] if len(args) > 1 else kwargs.get("lr")
        if isinstance(raw, Mapping):
            loss = raw.get("train_loss", raw.get("loss"))
            if lr is None:
                lr = raw.get("lr")
        else:
            loss = raw
        line = _step_label(trainer, step)
        if loss is not None:
            line += f"  loss {float(loss):.4f}"
        if lr is not None:
            line += f"  lr {float(lr):.2e}"
        print(line, flush=True)

    def on_eval_end(self, trainer, step, eval_loss):
        if eval_loss is not None:
            print(f"{_step_label(trainer, step)}  validation loss {float(eval_loss):.4f}", flush=True)

    def on_save(self, trainer, step, path):
        print(f"{_step_label(trainer, step)}  saved {path}", flush=True)

    def on_setup_error(self, job, exception):
        print(f"setup failed: {exception}", file=sys.stderr, flush=True)

    def on_train_error(self, trainer, exception):
        print(f"training failed: {exception}", file=sys.stderr, flush=True)


def load_config(path: str, max_steps: Optional[int] = None, output_dir: Optional[str] = None) -> dict:
    """The config in the YAML file *path*, with the command line's overrides."""
    from ttml.common.utils import validate_non_empty_str, validate_positive_int

    loaded = _load_yaml_file(path)
    if loaded is None:
        raw: dict = {}
    elif isinstance(loaded, Mapping):
        raw = dict(loaded)
    else:
        raise ValueError(f"{path} must contain a YAML mapping, got {type(loaded).__name__}")
    raw_training = raw.get("training_config")
    if raw_training is None:
        training: dict = {}
        raw["training_config"] = training
    elif isinstance(raw_training, Mapping):
        training = dict(raw_training)
        raw["training_config"] = training
    else:
        raise ValueError(f"training_config in {path} must be a mapping, got {type(raw_training).__name__}")
    if max_steps is not None:
        try:
            validated_steps = validate_positive_int(max_steps, what="--max-steps")
        except TypeError as error:
            raise ValueError(f"--max-steps must be a positive integer, got {max_steps!r}") from error
        training.pop("num_epochs", None)
        training["max_steps"] = validated_steps
    if output_dir is not None:
        try:
            validate_non_empty_str(output_dir, name="--output-dir")
        except TypeError as error:
            raise ValueError(f"--output-dir must be a non-empty path, got {output_dir!r}") from error
        training["checkpoint_dir"] = output_dir
    return raw


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttml.jobs", description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "config", nargs="?", help="YAML file in train.py's layout, with a strategy block (ttml.jobs.config)"
    )
    parser.add_argument("--preset", default=None, help="lay the config, a job, over this registered preset")
    parser.add_argument("--list-models", action="store_true", help="list the registered trainable models and exit")
    parser.add_argument("--list-presets", action="store_true", help="list the registered presets and exit")
    parser.add_argument(
        "--max-steps", type=int, default=None, help="override training_config.max_steps (and drop num_epochs)"
    )
    parser.add_argument("--output-dir", default=None, help="override training_config.checkpoint_dir")
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="MODULE",
        help="load a plug-in module (e.g. my_bringup.ttml_plugin) before the config; may be given more than once",
    )
    args = parser.parse_args(argv)
    load_plugins(args.plugin)
    if args.list_models or args.list_presets:
        if args.list_models:
            for model in trainable_models():
                print(f"{model.id} ({model.source})")
        if args.list_presets:
            for preset in presets():
                print(
                    f"{preset.name}: {preset.strategy}/{preset.method} on {preset.device_type}, {preset.model_id}; "
                    f"max_sequence_length={preset.limits.max_sequence_length} ({preset.source})"
                )
        return 0
    if args.config is None:
        parser.error("a config is needed, unless --list-presets or --list-models")
    config = load_config(args.config, args.max_steps, args.output_dir)
    if args.preset is not None:
        config = apply_preset(args.preset, config)
    model_name = config["training_config"].get("model_source") or "model"
    job = TrainingJob([Progress(str(model_name))])
    try:
        job.setup(config)
        job.train()
    finally:
        job.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
