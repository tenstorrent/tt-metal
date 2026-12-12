# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``python -m ttml.training <config.yaml>``: train from a YAML file in train.py's layout, with a strategy block.

    python -m ttml.training tt-train/configs/training_configs/sft_llama_3_2_1b_sst2_lora.yaml --max-steps 10 --output-dir /tmp/run

``ttml.training.config`` describes the layout; the file is read as train.py reads its own (``${VAR}`` expanded, a
relative path also looked up under ``tt-train/configs``). The config is checked before a device opens; progress goes
to stdout. ``--preset <name>`` lays the file, a job, over a registered preset (``ttml.training.presets``), and
``--list-presets`` lists them. ``--plugin`` loads a plug-in
(``module`` or ``module:function``) whose components the config names, as ``$TTML_TRAINING_PLUGINS`` and installed
plug-in packages do (see ``ttml.training.plugins``).
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from . import Training, TrainingCallback, apply_preset, load_plugins, presets


class Progress(TrainingCallback):
    """Prints the run's progress: the losses, the validations and the checkpoints."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def on_train_begin(self, trainer):
        print(f"training {self.model_name} for {trainer.config.max_steps} steps", flush=True)

    def on_step_end(self, trainer, step, *args, **kwargs):
        loss, lr = (args + (None, None))[:2]
        line = f"step {step}/{trainer.config.max_steps}"
        if loss is not None:
            line += f"  loss {float(loss):.4f}"
        if lr is not None:
            line += f"  lr {float(lr):.2e}"
        print(line, flush=True)

    def on_eval_end(self, trainer, step, eval_loss):
        print(f"step {step}/{trainer.config.max_steps}  validation loss {float(eval_loss):.4f}", flush=True)

    def on_save(self, trainer, step, path):
        print(f"step {step}/{trainer.config.max_steps}  saved {path}", flush=True)

    def on_setup_error(self, training, exception):
        print(f"setup failed: {exception}", file=sys.stderr, flush=True)

    def on_train_error(self, trainer, exception):
        print(f"training failed: {exception}", file=sys.stderr, flush=True)


def load_config(path: str, max_steps: Optional[int] = None, output_dir: Optional[str] = None) -> dict:
    """The config in the YAML file *path*, with the command line's overrides."""
    from ttml.common.config import load_config as load_yaml

    raw = load_yaml(path) or {}
    training = raw.setdefault("training_config", {})
    if max_steps is not None:
        training.pop("num_epochs", None)
        training["max_steps"] = max_steps
    if output_dir is not None:
        training["checkpoint_dir"] = output_dir
    return raw


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttml.training", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "config", nargs="?", help="YAML file in train.py's layout, with a strategy block (ttml.training.config)"
    )
    parser.add_argument("--preset", default=None, help="lay the config, a job, over this registered preset")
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
        help="load a plug-in (module or module:function) before the config; may be given more than once",
    )
    args = parser.parse_args(argv)
    load_plugins(args.plugin)
    if args.list_presets:
        for preset in presets():
            limits = preset.limits
            print(
                f"{preset.name}: {preset.method} on {preset.device_type}, {', '.join(preset.models)}; up to "
                f"{limits.max_sequence_length} tokens a sequence, {limits.max_tokens_per_device} a device "
                f"({preset.source})"
            )
        return 0
    if args.config is None:
        parser.error("a config is needed, unless --list-presets")
    config = load_config(args.config, args.max_steps, args.output_dir)
    if args.preset is not None:
        config = apply_preset(args.preset, config)
    training = Training([Progress(str(config["training_config"].get("model_source")))])
    try:
        training.setup(config)
        training.train()
    finally:
        training.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
