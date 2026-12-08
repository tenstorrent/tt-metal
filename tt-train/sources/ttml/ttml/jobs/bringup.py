# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The checks a model bring-up runs on its package before a training server offers its model.

A bring-up delivers, from a package outside ttml: the model on ttml modules, its HF translation
(``ttml.models.register_hf_model``: the config, the model, the layout, the tensor-parallel check), presets for the
hardware and methods it trains on (``ttml.training.register_preset``), and any components of its own (a model or
dataset provider, a loss, an optimizer), all registered from its plug-in. ``check_bringup`` checks them on a
checkpoint of the model, and reports each check:

- with no device: the plug-ins load; ``check_hf`` takes the checkpoint (its config, every tensor the layout names with
  the shape the config implies, the LoRA targets); every tensor of the checkpoint is read by the layout (one that
  isn't would be dropped from every export); the tensor-parallel split of each preset that uses one; and each preset
  that covers the model applies to a job, and covers the checkpoint itself when it has an ``hf_config``;
- on a device (``on_device=True``): the model builds with every parameter loaded; its logits match ``transformers``'
  (when ``transformers`` has the architecture); its HF export gives back the checkpoint, bit for bit; and a PEFT
  adapter exported from it loads back into it.

    python -m ttml.training.bringup <hf_dir> --plugin my_bringup.ttml_plugin --model-name my-org/my-model [--device]

``tests/e2e/test_training_presets.py`` then runs each preset at its limits on its hardware.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from .plugins import load_plugins


@dataclass(frozen=True)
class Check:
    """One check: its name, whether it passed (None: it didn't apply), and what it found."""

    name: str
    ok: Optional[bool]
    detail: str = ""


def _run(checks: list[Check], name: str, check: Callable[[], str]) -> bool:
    """Run *check* (returning a detail, or raising what it found wrong) as *name*."""
    try:
        checks.append(Check(name, True, check() or ""))
        return True
    except _NotApplicable as reason:
        checks.append(Check(name, None, str(reason)))
        return True
    except Exception as error:  # noqa: BLE001 -- a failed check is reported, the next one still runs
        checks.append(Check(name, False, f"{type(error).__name__}: {error}"))
        return False


class _NotApplicable(Exception):
    pass


def _unread_tensors(hf_dir: str, layout: Any) -> list[str]:
    from ttml.models.hf import HfCheckpoint

    read = {tensor.name for held in layout.values() for tensor in held.tensors}
    with HfCheckpoint(hf_dir) as checkpoint:
        return sorted(checkpoint.names - read)


def _logits(model: Any, ids: np.ndarray) -> np.ndarray:
    """The ttml model's float32 ``[seq, vocab]`` logits for one sequence *ids* (a causal LM's forward)."""
    import ttnn
    import ttml
    from ttml.common.utils import build_causal_mask

    tokens = ttml.autograd.Tensor.from_numpy(
        ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
    )
    logits = model(tokens, build_causal_mask(ids.size, device=True))
    values = logits.to_numpy(ttnn.DataType.FLOAT32)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return values.reshape(ids.size, -1)


def check_bringup(
    hf_dir: str | os.PathLike,
    *,
    model_name: Optional[str] = None,
    model_type: Optional[str] = None,
    plugins: Iterable[str] = (),
    max_sequence_length: int = 128,
    lora_targets: Sequence[str] = ("q_proj", "v_proj"),
    on_device: bool = False,
    logits_tolerance: float = 3e-2,
) -> list[Check]:
    """Check the model in the HF checkpoint *hf_dir*, as a bring-up's plug-ins (*plugins*, loaded first) build it with
    the registered implementation *model_type* (by default the checkpoint's). *model_name* is the name its presets
    cover (by default *hf_dir*, which a preset covers by its ``hf_config``). Returns every check; ``ok`` is False for a
    failed one, None for one that didn't apply. ``on_device`` adds the checks that build the model on a one-device
    mesh."""
    from ttml.models import HfLora, check_hf, hf_architecture

    from .presets import apply_preset, presets

    hf_dir = str(hf_dir)
    model_name = model_name or hf_dir
    checks: list[Check] = []
    if not _run(checks, "the plug-ins load", lambda: ", ".join(load_plugins(plugins)) or "none"):
        return checks
    spec_holder: dict[str, Any] = {}

    def checkpoint() -> str:
        spec = check_hf(
            hf_dir, max_sequence_length=max_sequence_length, lora=HfLora(tuple(lora_targets)), model_type=model_type
        )
        spec_holder["spec"] = spec
        return f"model_type {spec.model_type}, {len(spec.layout)} parameters, LoRA on {list(lora_targets)}"

    if not _run(checks, "check_hf takes the checkpoint", checkpoint):
        return checks
    spec = spec_holder["spec"]

    def every_tensor_read() -> str:
        if unread := _unread_tensors(hf_dir, spec.layout):
            raise AssertionError(f"no parameter reads {unread}: every export would drop them")
        return "every tensor of the checkpoint has a parameter"

    _run(checks, "the layout reads every tensor", every_tensor_read)
    covering = [preset for preset in presets() if preset.covers(model_name)]

    def tensor_parallel() -> str:
        sizes = sorted(
            {
                int(np.prod(p.config["device_config"]["mesh_shape"]))
                for p in covering
                if p.config.get("device_config", {}).get("enable_tp")
            }
        )
        if not sizes:
            raise _NotApplicable("no preset of the model uses tensor parallel")
        architecture = hf_architecture(spec.model_type)
        if architecture.check_tensor_parallel is None:
            raise AssertionError(f"presets split the model over {sizes} devices, and it has no tensor parallel")
        for size in sizes:
            architecture.check_tensor_parallel(spec.config, size)
        return f"splits over {sizes} devices"

    _run(checks, "the presets' tensor-parallel splits", tensor_parallel)

    def presets_apply() -> str:
        if not covering:
            raise _NotApplicable(f"no preset covers {model_name}")
        from .config import read_config

        for preset in covering:
            sft: dict = {"data": {"provider": "sst2"}}
            if preset.method == "lora":
                sft["lora"] = {"r": 8, "alpha": 16, "target_modules": list(lora_targets)}
            # A preset with an hf_config covers the checkpoint itself: its config.json has those values.
            for source in dict.fromkeys([model_name, hf_dir] if preset.hf_config else [model_name]):
                job = {
                    "training_config": {
                        "model_source": source,
                        "batch_size": 1,
                        "max_steps": 1,
                        "optimizer": {"type": "AdamW", "lr": 1e-4},
                        "sft_config": sft,
                    },
                    "transformer_config": {"max_sequence_length": preset.limits.max_sequence_length},
                }
                read_config(apply_preset(preset, job))
        return ", ".join(preset.name for preset in covering)

    _run(checks, "its presets apply to a job", presets_apply)
    if on_device:
        checks += _device_checks(hf_dir, model_type, max_sequence_length, lora_targets, logits_tolerance)
    return checks


def _device_checks(
    hf_dir: str, model_type: Optional[str], max_sequence_length: int, lora_targets: Sequence[str], tolerance: float
) -> list[Check]:
    import ttml
    from ttml.distributed_checkpointing import assign_canonical, canonical_parameters
    from ttml.models import HfLora, from_hf
    from ttml.models.hf import export_hf
    from ttml.models.peft import export_peft, load_peft

    checks: list[Check] = []
    ttml.open_device_mesh((1, 1))
    try:
        built_holder: dict[str, Any] = {}

        def builds() -> str:
            built = from_hf(hf_dir, max_sequence_length=max_sequence_length, model_type=model_type)
            built_holder["built"] = built
            return f"{len(built.loaded.loaded)} parameters loaded, none left at their initial value"

        if not _run(checks, "it builds with every parameter loaded", builds):
            return checks
        built = built_holder["built"]
        built.model.eval()

        def logits() -> str:
            try:
                import torch
                import transformers

                reference = transformers.AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.float32)
            except (ImportError, ValueError, KeyError, OSError) as error:
                raise _NotApplicable(f"transformers can't build it: {error}")
            ids = np.arange(1, 33, dtype=np.int64) % reference.config.vocab_size
            with torch.no_grad():
                expected = reference.eval()(torch.from_numpy(ids[None])).logits[0].numpy()
            got = _logits(built.model, ids)[:, : expected.shape[-1]]
            error = float(np.linalg.norm(got - expected) / np.linalg.norm(expected))
            if error > tolerance:
                raise AssertionError(f"the logits are {error:.2%} off transformers' (tolerance {tolerance:.0%})")
            return f"{error:.2%} off transformers'"

        _run(checks, "its logits match transformers'", logits)

        def round_trip() -> str:
            from safetensors.numpy import load_file

            with tempfile.TemporaryDirectory() as out:
                export_hf(built.base, built.layout, out, hf_source_dir=hf_dir)
                written, source = {}, {}
                for path in Path(out).glob("*.safetensors"):
                    written.update(load_file(str(path)))
                for path in Path(hf_dir).glob("*.safetensors"):
                    source.update(load_file(str(path)))
            if differ := sorted(n for n in written if n not in source or not np.array_equal(written[n], source[n])):
                raise AssertionError(f"the export differs from the checkpoint at {differ[:8]}")
            if missing := sorted(set(source) - set(written)):
                raise AssertionError(f"the export lacks {missing[:8]}")
            return f"{len(written)} tensors, bit for bit"

        _run(checks, "its HF export gives back the checkpoint", round_trip)

        def peft_round_trip() -> str:
            from safetensors.numpy import load_file

            lora = HfLora(tuple(lora_targets), rank=4, alpha=8)
            adapted = from_hf(hf_dir, max_sequence_length=max_sequence_length, lora=lora, model_type=model_type)
            rng = np.random.default_rng(0)
            adapters = {n: a for n, a in canonical_parameters(adapted.model) if n.endswith(("lora_A", "lora_B"))}
            assign_canonical(
                adapted.model, {n: rng.standard_normal(a.shape).astype(np.float32) * 0.02 for n, a in adapters.items()}
            )
            # What PEFT holds of the adapters, exported, loaded into a fresh model, and exported from it again.
            with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
                export_peft(adapted.model, adapted.layout, first, base_model_name_or_path=hf_dir)
                fresh = from_hf(hf_dir, max_sequence_length=max_sequence_length, lora=lora, model_type=model_type)
                load_peft(fresh.model, fresh.layout, first, base_model_name_or_path=hf_dir)
                export_peft(fresh.model, fresh.layout, second, base_model_name_or_path=hf_dir)
                before = load_file(str(Path(first) / "adapter_model.safetensors"))
                after = load_file(str(Path(second) / "adapter_model.safetensors"))
            if differ := sorted(n for n in before if n not in after or not np.array_equal(before[n], after[n])):
                raise AssertionError(f"the adapter differs after a PEFT round trip at {differ[:8]}")
            if not any(np.any(tensor) for name, tensor in before.items() if "lora_B" in name):
                raise AssertionError("the exported lora_B tensors are all zero")
            return f"{len(before)} adapter tensors on {list(lora_targets)}, bit for bit"

        _run(checks, "a PEFT adapter exported from it loads back", peft_round_trip)
    finally:
        ttml.autograd.AutoContext.get_instance().reset_graph()
        ttml.close_device_mesh()
    return checks


def report(checks: Sequence[Check]) -> str:
    marks = {True: "ok  ", False: "FAIL", None: "n/a "}
    return "\n".join(f"{marks[c.ok]}  {c.name}" + (f": {c.detail}" if c.detail else "") for c in checks)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttml.training.bringup", description=__doc__.split("\n\n")[0])
    parser.add_argument("hf_dir", help="a HuggingFace checkpoint of the model")
    parser.add_argument(
        "--model-name", default=None, help="the name its presets cover (by default hf_dir: covered by hf_config)"
    )
    parser.add_argument(
        "--model-type", default=None, help="the registered implementation (by default the checkpoint's)"
    )
    parser.add_argument("--plugin", action="append", default=[], metavar="MODULE", help="a plug-in to load first")
    parser.add_argument("--max-sequence-length", type=int, default=128)
    parser.add_argument("--lora-targets", default="q_proj,v_proj", help="comma-separated HF projection names")
    parser.add_argument("--device", action="store_true", help="also run the checks that build the model on a device")
    args = parser.parse_args(argv)
    checks = check_bringup(
        args.hf_dir,
        model_name=args.model_name,
        model_type=args.model_type,
        plugins=args.plugin,
        max_sequence_length=args.max_sequence_length,
        lora_targets=[t.strip() for t in args.lora_targets.split(",") if t.strip()],
        on_device=args.device,
    )
    print(report(checks), flush=True)
    return 0 if all(check.ok is not False for check in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
