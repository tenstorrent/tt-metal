# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The checks a model bring-up runs on its package before a training server offers its model.

A bring-up delivers, from a package outside ttml: the model on ttml modules, its declarative HF translation
(``@classmethod def hf_spec(...) -> HfSpec`` on the model class), presets for the hardware and methods it trains on
(``ttml.jobs.register_preset``), and any components of its own (a model or dataset provider, a loss, an optimizer), all
registered from its plug-in. ``check_bringup`` checks them on a checkpoint of the model, and reports each check:

- with no device: the plug-ins load; ``check_hf`` takes the checkpoint (its config, every tensor the ``hf_spec`` names
  with the shape the config implies, the LoRA targets); every tensor of the checkpoint is read by the spec (one that
  isn't would be dropped from every export); the tensor-parallel split of each preset that uses one; and each preset
  that covers the model applies to a job, and covers the checkpoint itself when it has an ``hf_config``;
- on a device (``on_device=True``): the model builds with every parameter loaded; its logits match ``transformers``'
  (when ``transformers`` has the architecture); its HF export gives back the checkpoint, bit for bit (rounded to the
  dtype the model holds, for a checkpoint shipped in float32 or float16); a PEFT adapter exported from it loads back
  into it; and with that adapter, its logits match ``peft``'s on the ``transformers`` model (when ``peft`` is
  installed). The ``transformers`` model is held in float32 in host memory: 4 bytes a parameter.

    python -m ttml.jobs.bringup <hf_dir> --plugin my_bringup.ttml_plugin --model-name my-org/my-model [--device]

A bring-up's own CI then runs each of its presets at its limits on its hardware, as
``tests/e2e/test_training_presets.py`` does for the built-in ones.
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


def _unread_tensors(hf_dir: str, hf_spec: Any) -> list[str]:
    from ttml.formats.hf import HfCheckpoint

    read = set(hf_spec.target_names)
    with HfCheckpoint(hf_dir, canonical_name=hf_spec.canonical_name) as checkpoint:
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
    from ttml.models import check_hf
    from ttml.modules import LoraConfig
    from ttml.parallel import TPStrategy

    from .presets import apply_preset, presets

    hf_dir = str(hf_dir)
    model_name = model_name or hf_dir
    checks: list[Check] = []
    if not _run(checks, "the plug-ins load", lambda: ", ".join(load_plugins(plugins)) or "none"):
        return checks
    spec_holder: dict[str, Any] = {}

    def checkpoint() -> str:
        spec = check_hf(
            hf_dir,
            max_sequence_length=max_sequence_length,
            lora=LoraConfig(target_modules=list(lora_targets)),
            model_type=model_type,
        )
        spec_holder["spec"] = spec
        return f"model_type {spec.model_type}, {len(spec.hf_spec.ttml_names)} parameters, LoRA on {list(lora_targets)}"

    if not _run(checks, "check_hf takes the checkpoint", checkpoint):
        return checks
    spec = spec_holder["spec"]

    def every_tensor_read() -> str:
        if unread := _unread_tensors(hf_dir, spec.hf_spec):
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
        for size in sizes:
            check_hf(
                hf_dir,
                max_sequence_length=max_sequence_length,
                tp_strategy=TPStrategy.TENSOR,
                tp_size=size,
                model_type=model_type,
            )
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


def _hf_logits(model: Any, ids: np.ndarray) -> np.ndarray:
    """A ``transformers`` causal LM's float32 ``[seq, vocab]`` logits for one sequence *ids*."""
    import torch

    with torch.no_grad():
        return model(torch.from_numpy(ids[None])).logits[0].float().numpy()


def _off(got: np.ndarray, expected: np.ndarray) -> float:
    """The relative error of ttml's logits *got* (its vocabulary padded past the checkpoint's) against *expected*."""
    got = got[:, : expected.shape[-1]]
    return float(np.linalg.norm(got - expected) / np.linalg.norm(expected))


def _device_checks(
    hf_dir: str, model_type: Optional[str], max_sequence_length: int, lora_targets: Sequence[str], tolerance: float
) -> list[Check]:
    import ttml
    from ttml.distributed_checkpointing import assign_canonical, canonical_parameters
    from ttml.formats import hf
    from ttml.formats.peft import export_peft, load_peft
    from ttml.models import from_hf
    from ttml.modules import LoraConfig

    checks: list[Check] = []
    # The transformers model both logits checks compare with: loaded once, in float32 on the host.
    reference: dict[str, Any] = {}

    def transformers_model() -> tuple[Any, np.ndarray, np.ndarray]:
        """The reference model, the ids the checks run, and its logits for them; n/a when transformers can't build it."""
        if not reference:
            try:
                import torch
                import transformers

                model = transformers.AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()
            except (ImportError, ValueError, KeyError, OSError) as error:
                reference["error"] = f"transformers can't build it: {error}"
            else:
                ids = np.arange(1, 33, dtype=np.int64) % model.config.vocab_size
                reference.update(model=model, ids=ids, logits=_hf_logits(model, ids))
        if "error" in reference:
            raise _NotApplicable(reference["error"])
        return reference["model"], reference["ids"], reference["logits"]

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
            _, ids, expected = transformers_model()
            error = _off(_logits(built.model, ids), expected)
            if error > tolerance:
                raise AssertionError(f"the logits are {error:.2%} off transformers' (tolerance {tolerance:.0%})")
            return f"{error:.2%} off transformers'"

        _run(checks, "its logits match transformers'", logits)

        def round_trip() -> str:
            from safetensors.numpy import load_file

            with tempfile.TemporaryDirectory() as out:
                hf.export(built.base, out, hf_source_dir=hf_dir, spec=built.hf_spec)
                written, source = {}, {}
                for path in Path(out).glob("*.safetensors"):
                    written.update(load_file(str(path)))
                for path in Path(hf_dir).glob("*.safetensors"):
                    source.update(load_file(str(path)))
            # The export writes the dtype the model holds (bfloat16): a checkpoint shipped in float32 or float16 comes
            # back rounded to it.
            rounded = {name: source[name].astype(written[name].dtype) for name in written if name in source}
            if differ := sorted(n for n in written if n not in rounded or not np.array_equal(written[n], rounded[n])):
                raise AssertionError(f"the export differs from the checkpoint at {differ[:8]}")
            if missing := sorted(set(source) - set(written)):
                raise AssertionError(f"the export lacks {missing[:8]}")
            cast = sorted(
                {f"{source[n].dtype} to {written[n].dtype}" for n in rounded if source[n].dtype != written[n].dtype}
            )
            return f"{len(written)} tensors, bit for bit" + (f" (the checkpoint's {', '.join(cast)})" if cast else "")

        _run(checks, "its HF export gives back the checkpoint", round_trip)

        with tempfile.TemporaryDirectory() as adapter_dir:
            adapted_holder: dict[str, Any] = {}

            def peft_round_trip() -> str:
                from safetensors.numpy import load_file

                lora = LoraConfig(rank=4, alpha=8, target_modules=list(lora_targets))
                adapted = from_hf(hf_dir, max_sequence_length=max_sequence_length, lora=lora, model_type=model_type)
                # Adapters that move the logits clearly, so that peft's logits tell a wrong mapping: A ~ N(0, 1/in) and
                # B ~ N(0, 1/(4 rank)), which keep the scale of what they take.
                rng = np.random.default_rng(0)
                adapters = {n: a for n, a in canonical_parameters(adapted.model) if n.endswith(("lora_A", "lora_B"))}
                scale = {n: a.shape[-1] ** -0.5 * (0.5 if n.endswith("lora_B") else 1.0) for n, a in adapters.items()}
                assign_canonical(
                    adapted.model,
                    {n: (rng.standard_normal(a.shape) * scale[n]).astype(np.float32) for n, a in adapters.items()},
                )
                export_peft(adapted.model, adapted.hf_spec, adapter_dir, base_model_name_or_path=hf_dir)
                adapted_holder["adapted"] = adapted
                # What PEFT holds of the adapters, loaded into a fresh model and exported from it again.
                with tempfile.TemporaryDirectory() as second:
                    fresh = from_hf(hf_dir, max_sequence_length=max_sequence_length, lora=lora, model_type=model_type)
                    load_peft(fresh.model, fresh.hf_spec, adapter_dir, base_model_name_or_path=hf_dir)
                    export_peft(fresh.model, fresh.hf_spec, second, base_model_name_or_path=hf_dir)
                    before = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
                    after = load_file(str(Path(second) / "adapter_model.safetensors"))
                if differ := sorted(n for n in before if n not in after or not np.array_equal(before[n], after[n])):
                    raise AssertionError(f"the adapter differs after a PEFT round trip at {differ[:8]}")
                if not any(np.any(tensor) for name, tensor in before.items() if "lora_B" in name):
                    raise AssertionError("the exported lora_B tensors are all zero")
                return f"{len(before)} adapter tensors on {list(lora_targets)}, bit for bit"

            _run(checks, "a PEFT adapter exported from it loads back", peft_round_trip)

            def peft_logits() -> str:
                """The round trip can't tell an adapter PEFT reads as something else (another projection, another
                scale): peft's logits for the transformers model with the exported adapter can."""
                if "adapted" not in adapted_holder:
                    raise _NotApplicable("no adapter was exported")
                try:
                    import peft
                except ImportError as error:
                    raise _NotApplicable(f"peft isn't installed: {error}")
                model, ids, base = transformers_model()
                expected = _hf_logits(peft.PeftModel.from_pretrained(model, adapter_dir).eval(), ids)
                moved = float(np.linalg.norm(expected - base) / np.linalg.norm(base))
                if moved < 3 * tolerance:
                    raise AssertionError(f"the adapter moves peft's logits by {moved:.1%} only: too little to compare")
                adapted = adapted_holder["adapted"]
                adapted.model.eval()
                error = _off(_logits(adapted.model, ids), expected)
                if error > tolerance:
                    raise AssertionError(
                        f"with the adapter, the logits are {error:.2%} off peft's (tolerance {tolerance:.0%}); the "
                        f"adapter moves peft's by {moved:.0%}"
                    )
                return f"{error:.2%} off peft's; the adapter moves them {moved:.0%}"

            _run(checks, "its logits with a PEFT adapter match peft's", peft_logits)
    finally:
        reference.clear()
        ttml.autograd.AutoContext.get_instance().reset_graph()
        ttml.close_device_mesh()
    return checks


def report(checks: Sequence[Check]) -> str:
    marks = {True: "ok  ", False: "FAIL", None: "n/a "}
    return "\n".join(f"{marks[c.ok]}  {c.name}" + (f": {c.detail}" if c.detail else "") for c in checks)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttml.jobs.bringup", description=__doc__.split("\n\n")[0])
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
    parser.add_argument(
        "--device",
        action="store_true",
        help="also run the checks that build the model on a device (the transformers model they compare with is held "
        "in float32 in host memory: 4 bytes a parameter)",
    )
    parser.add_argument(
        "--logits-tolerance",
        type=float,
        default=0.03,
        help="the largest relative error of its logits against transformers' and peft's (default 0.03)",
    )
    args = parser.parse_args(argv)
    checks = check_bringup(
        args.hf_dir,
        model_name=args.model_name,
        model_type=args.model_type,
        plugins=args.plugin,
        max_sequence_length=args.max_sequence_length,
        lora_targets=[t.strip() for t in args.lora_targets.split(",") if t.strip()],
        on_device=args.device,
        logits_tolerance=args.logits_tolerance,
    )
    print(report(checks), flush=True)
    return 0 if all(check.ok is not False for check in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
