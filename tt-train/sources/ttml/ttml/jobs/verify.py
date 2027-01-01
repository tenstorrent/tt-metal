# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Model verification checks run on a model package before a training server offers it.

A model package (built-in or from a plug-in outside ttml) delivers: the model on ttml modules, its declarative HF
translation (``@classmethod def hf_spec(...) -> HfSpec`` on the model class), its registered trainable model
(``ttml.jobs.register_trainable_model``, with optional ``hf_config`` covering local copies), presets for the hardware
and methods it trains on (``ttml.jobs.register_preset``), and any components of its own (a model or dataset provider, a
loss, an optimizer), all registered from its plug-in. ``verify_model`` runs the verification checks on a checkpoint of
the model, and reports each check:

- with no device: the plug-ins load; the model provider (``hf`` by default, or one registered via
  ``ttml.jobs.register_model_provider``) takes the checkpoint (its config, every tensor the ``hf_spec`` names with the
  shape the config implies, the LoRA targets); every tensor of the checkpoint is read by the spec (one that isn't would
  be dropped from every export); the tensor-parallel split of each preset that uses one; and each preset that covers
  the model applies to a job, validates its ``limits.model.lora.target_modules`` against the model provider, and covers
  the checkpoint itself when its trainable model has an ``hf_config``;
- on a device (``on_device=True``): the model builds on its mesh (one chip by default, or the mesh of ``preset``) with
  every parameter loaded (when the provider returns ``BuiltModel.loaded``); its logits match ``transformers``' (when
  ``transformers`` has the architecture); its HF export gives back the checkpoint, bit for bit (rounded to the dtype
  the model holds, for a checkpoint shipped in float32 or float16); a PEFT adapter exported from it loads back into it;
  and with that adapter, its logits match ``peft``'s on the ``transformers`` model (when ``peft`` is installed). The
  ``transformers`` model is held in float32 in host memory: 4 bytes a parameter;
- worker reuse (``check_reuse=True``): runs two back-to-back ``TrainingJob`` runs on one instance (one aborted mid-step
  and one completing a step) with ``release_metal_env()`` between them, verifying the provider leaks no device state.

    python -m ttml.jobs.verify <hf_dir> --plugin my_model.ttml_plugin --model-name my-org/my-model [--device]

A model package's own CI then runs each of its presets at its limits on its hardware, as
``tests/e2e/test_training_presets.py`` does for the built-in ones.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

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


def _resolve_source_mapping(checkpoint: Any, hf_spec: Any) -> tuple[dict[str, str], dict[str, int], set[str]]:
    """Resolve ``(canonical_to_source, target_slices, ignored)`` via ``ttml.formats.hf.plan_load``."""
    from ttml.formats.hf import plan_load

    return plan_load(checkpoint, hf_spec)


def _unread_tensors(source_dir: str, hf_spec: Any) -> list[str]:
    from ttml.formats.hf import HfCheckpoint

    with HfCheckpoint(source_dir, canonical_name=hf_spec.canonical_name) as checkpoint:
        canonical_to_source, _, ignored = _resolve_source_mapping(checkpoint, hf_spec)
        return sorted(checkpoint.names - set(canonical_to_source.values()) - ignored)


def _provider_hf_spec(provider: Any) -> Any:
    """The provider's declarative ``HfSpec`` with no device, or None when it exports no HF form."""
    if not getattr(provider, "exports_hf", False):
        return None
    raw = getattr(provider, "hf_spec", None)
    return raw(None) if callable(raw) else raw


def _logits(model: Any, ids: np.ndarray, mesh: Any) -> np.ndarray:
    """The ttml model's float32 ``[seq, vocab]`` logits for one sequence *ids* (a causal LM's forward)."""
    import ttml
    import ttnn
    from ttml.common.utils import build_causal_mask

    tokens = ttml.autograd.Tensor.from_numpy(
        ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
    )
    try:
        with ttml.common.utils.no_grad():
            logits = model(tokens, build_causal_mask(ids.size, device=True))
        if math.prod(mesh.mesh.shape) > 1:
            from ttml.sharding import Sharding

            values = Sharding.from_tensor(logits).gather(logits, verify_replicas=True).astype(np.float32, copy=False)
        else:
            values = logits.to_numpy(ttnn.DataType.FLOAT32)
    finally:
        unwinding = sys.exc_info()[0] is not None
        try:
            from ttml.distributed_checkpointing._state_dict import reshard_fsdp_modules

            reshard_fsdp_modules(model)
        except Exception:
            if not unwinding:
                raise
        finally:
            ttml.autograd.AutoContext.get_instance().reset_graph()
    return values.reshape(ids.size, -1)


def _resolve_provider_defaults(
    covering: Sequence[Any],
    selected_preset: Any,
    model_provider: Optional[str],
    model_options: Optional[Mapping[str, Any]],
    model_type: Optional[str],
) -> tuple[str, dict[str, Any], Optional[str], Optional[str], Optional[str]]:
    """Resolve ``(provider, options, model_type, runner_type, embedding_placement)`` from explicit args and presets."""
    from .presets import _thaw

    resolved_type = (
        model_type if model_type is not None else (selected_preset.model_type if selected_preset is not None else None)
    )
    runner_type = selected_preset.runner_type if selected_preset is not None else None
    embedding_placement = selected_preset.embedding_placement if selected_preset is not None else None

    if model_provider is not None:
        resolved_provider = model_provider
    elif selected_preset is not None and selected_preset.model_provider is not None:
        resolved_provider = selected_preset.model_provider
    else:
        preset_providers = {p.model_provider for p in covering if p.model_provider is not None}
        resolved_provider = next(iter(preset_providers)) if len(preset_providers) == 1 else "hf"

    if model_options is not None:
        resolved_options = _thaw(model_options)
    elif selected_preset is not None:
        inherits_opts = selected_preset.model_provider == resolved_provider or (
            selected_preset.model_provider is None and resolved_provider != "hf"
        )
        resolved_options = (
            _thaw(selected_preset.model_options) if selected_preset.model_options and inherits_opts else {}
        )
    else:
        matching_opts = [_thaw(p.model_options) for p in covering if p.model_provider == resolved_provider]
        resolved_options = (
            matching_opts[0] if matching_opts and all(o == matching_opts[0] for o in matching_opts) else {}
        )

    return resolved_provider, resolved_options, resolved_type, runner_type, embedding_placement


_DEFAULT_LORA_TARGETS: tuple[str, ...] = ("q_proj", "v_proj")


def _preset_lora_params(
    preset: Any, requested_targets: Sequence[str], *, default_rank: int, strict: bool = False
) -> tuple[int, list[str]]:
    """Resolve ``(rank, target_modules)`` honoring *preset*'s ``limits.model.lora`` bounds when set."""
    from .presets import _target_allowed

    max_rank = preset.max_lora_rank if preset is not None else None
    rank = min(default_rank, max_rank) if max_rank is not None else default_rank
    allowed_targets = preset.allowed_lora_targets if preset is not None else None
    if allowed_targets is not None:
        allowed = set(allowed_targets)
        if strict and requested_targets:
            disallowed = [t for t in requested_targets if not _target_allowed(t, allowed)]
            if disallowed:
                raise ValueError(
                    f"lora_targets {disallowed} are not allowed by preset {preset.name!r} "
                    f"(allowed: {list(allowed_targets)})"
                )
        targets = [t for t in requested_targets if _target_allowed(t, allowed)] or list(allowed_targets)
    else:
        targets = list(requested_targets) or ["q_proj"]
    return rank, targets


def verify_model(
    hf_dir: str | os.PathLike,
    *,
    model_name: Optional[str] = None,
    model_type: Optional[str] = None,
    model_provider: Optional[str] = None,
    model_options: Optional[Mapping[str, Any]] = None,
    preset: Optional[str] = None,
    plugins: Iterable[str] = (),
    max_sequence_length: Optional[int] = None,
    lora_targets: Optional[Sequence[str]] = None,
    on_device: bool = False,
    check_reuse: bool = False,
    logits_tolerance: float = 3e-2,
) -> list[Check]:
    """Verify the model in the HF checkpoint *hf_dir*, as its plug-ins (*plugins*, loaded first) build it with
    *model_provider* (by default the preset's ``components.model.provider`` or ``hf``) and implementation *model_type*
    (by default the checkpoint's). *model_name* is the name its presets cover (by default *hf_dir*, which a preset
    covers by its ``hf_config``). *preset*, when given, selects the preset whose ``device`` and ``components`` settings
    the device and reuse checks run on (for multi-chip models). Returns every check; ``ok`` is False for a failed one,
    None for one that didn't apply. ``on_device`` adds the checks that build the model on its mesh; ``check_reuse``
    adds a back-to-back ``TrainingJob`` lifecycle check with ``release_metal_env()`` between jobs."""
    from ttml.common.utils import NON_SEQ_ITERABLES, validate_finite_float, validate_int_arg, validate_names
    from ttml.formats.peft import lora_targets as validate_peft_targets
    from ttml.modules import LoraConfig

    from .config import read_device
    from .device import plan_mesh
    from .model import ModelSettings, build_model_provider, check_model_options
    from .presets import _thaw, apply_preset, get_preset, presets

    explicit_seq_len: Optional[int] = None
    if max_sequence_length is not None:
        try:
            seq_len = validate_int_arg(max_sequence_length, "max_sequence_length")
        except TypeError:
            raise ValueError(
                f"max_sequence_length must be a whole number of at least 32, got {max_sequence_length!r}"
            ) from None
        if seq_len < 32:
            raise ValueError(f"max_sequence_length must be a whole number of at least 32, got {max_sequence_length!r}")
        if seq_len % 32:
            raise ValueError(f"max_sequence_length ({seq_len}) must be a multiple of 32")
        explicit_seq_len = seq_len

    tol = validate_finite_float(logits_tolerance, name="logits_tolerance")
    if tol <= 0.0:
        raise ValueError(f"logits_tolerance must be positive, got {tol}")
    logits_tolerance = tol

    if model_options is not None and not isinstance(model_options, Mapping):
        raise TypeError(f"model_options must be a mapping, got {type(model_options).__name__}")

    explicit_lora_targets: Optional[tuple[str, ...]] = None
    if lora_targets is not None:
        if isinstance(lora_targets, NON_SEQ_ITERABLES) or not isinstance(lora_targets, Sequence):
            raise TypeError(f"lora_targets must be a sequence of projection names, got {type(lora_targets).__name__}")
        explicit_lora_targets = validate_names(
            lora_targets, source="lora_targets", item_desc="HF projection names", reject_non_seq=True
        )

    hf_dir = str(hf_dir)
    model_name = model_name or hf_dir
    checks: list[Check] = []
    if not _run(checks, "the plug-ins load", lambda: ", ".join(load_plugins(plugins)) or "none"):
        return checks

    selected_preset = None
    if preset is not None:
        selected_holder: dict[str, Any] = {}
        if not _run(checks, "the preset exists", lambda: (selected_holder.setdefault("p", get_preset(preset))).name):
            return checks
        selected_preset = selected_holder["p"]

    if explicit_seq_len is not None:
        if selected_preset is not None and explicit_seq_len > selected_preset.limits.max_sequence_length:
            raise ValueError(
                f"max_sequence_length ({explicit_seq_len}) exceeds preset {selected_preset.name!r} limit "
                f"({selected_preset.limits.max_sequence_length})"
            )
        resolved_seq_len = explicit_seq_len
    elif selected_preset is not None:
        resolved_seq_len = min(128, selected_preset.limits.max_sequence_length)
    else:
        resolved_seq_len = 128

    if explicit_lora_targets is not None:
        resolved_lora_targets = explicit_lora_targets
    elif selected_preset is not None and selected_preset.method == "full":
        resolved_lora_targets = ()
    elif selected_preset is not None and selected_preset.allowed_lora_targets is not None:
        allowed = set(selected_preset.allowed_lora_targets)
        resolved_lora_targets = (
            tuple(t for t in _DEFAULT_LORA_TARGETS if t in allowed) or selected_preset.allowed_lora_targets
        )
    else:
        resolved_lora_targets = _DEFAULT_LORA_TARGETS

    covering = [p for p in presets() if p.covers(model_name)]
    if selected_preset is not None and selected_preset not in covering:
        covering = [selected_preset, *covering]

    provider_name, provider_options, resolved_type, runner_type, embedding_placement = _resolve_provider_defaults(
        covering, selected_preset, model_provider, model_options, model_type
    )
    raw_device_config = (
        _thaw(selected_preset.device_config)
        if selected_preset is not None and selected_preset.device_config
        else {"mesh_shape": [1, 1]}
    )

    state_holder: dict[str, Any] = {}

    def checkpoint() -> str:
        device_cfg = read_device({"training_config": {}, "device_config": raw_device_config})
        mesh = plan_mesh(device_cfg)
        use_lora = (
            not mesh.fsdp
            and bool(resolved_lora_targets)
            and (selected_preset is None or selected_preset.method == "lora")
        )
        if use_lora:
            rank, targets = _preset_lora_params(
                selected_preset, resolved_lora_targets, default_rank=8, strict=bool(explicit_lora_targets)
            )
            lora = LoraConfig(rank=rank, alpha=2 * rank, target_modules=targets)
        else:
            lora = None
        settings = ModelSettings(
            provider=provider_name,
            name=hf_dir,
            max_sequence_length=resolved_seq_len,
            options=dict(provider_options),
            model_type=resolved_type,
            runner_type=runner_type,
            lora=lora,
            embedding_placement=embedding_placement,
        )
        check_model_options(settings)
        provider = build_model_provider(settings, mesh)
        hf_spec = _provider_hf_spec(provider)
        source_dir = getattr(provider, "hf_source_dir", None) or hf_dir
        state_holder.update(
            provider=provider,
            hf_spec=hf_spec,
            source_dir=source_dir,
            settings=settings,
            mesh=mesh,
            device_cfg=device_cfg,
        )
        n_params = f"{len(hf_spec.ttml_names)} parameters" if hf_spec is not None else "no HF spec"
        who = (
            f"model_type {provider.spec.model_type}"
            if hasattr(provider, "spec") and hasattr(provider.spec, "model_type")
            else f"provider {provider_name!r}"
        )
        lora_desc = f", LoRA on {list(lora.target_modules)}" if lora is not None else ", full fine-tune"
        return f"{who}, {n_params}{lora_desc}"

    if not _run(checks, "check_hf takes the checkpoint", checkpoint):
        return checks
    hf_spec = state_holder["hf_spec"]
    source_dir: str = state_holder["source_dir"]
    base_settings: ModelSettings = state_holder["settings"]
    mesh = state_holder["mesh"]

    def every_tensor_read() -> str:
        if hf_spec is None:
            raise _NotApplicable("the model provider exports no HF spec")
        if unread := _unread_tensors(source_dir, hf_spec):
            raise AssertionError(f"no parameter reads {unread}: every export would drop them")
        return "every tensor of the checkpoint has a parameter"

    _run(checks, "the layout reads every tensor", every_tensor_read)

    def tensor_parallel() -> str:
        tp_presets = [p for p in covering if p.device_config.get("enable_tp")]
        if not tp_presets:
            raise _NotApplicable("no preset of the model uses tensor parallel")
        sizes = set()
        for p in tp_presets:
            tp_device = read_device({"training_config": {}, "device_config": _thaw(p.device_config)})
            tp_mesh = plan_mesh(tp_device)
            p_provider = p.model_provider or provider_name
            if "options" in p.model_component:
                p_options = _thaw(p.model_options)
            elif p.model_provider is None or p.model_provider == provider_name:
                p_options = _thaw(provider_options)
            else:
                p_options = {}
            p_settings = ModelSettings(
                provider=p_provider,
                name=hf_dir,
                max_sequence_length=min(resolved_seq_len, p.limits.max_sequence_length),
                options=p_options,
                model_type=p.model_type if p.model_type is not None else model_type,
                runner_type=p.runner_type,
                lora=None,
                embedding_placement=p.embedding_placement,
            )
            check_model_options(p_settings)
            build_model_provider(p_settings, tp_mesh)
            sizes.add(tp_mesh.tp_size)
        return f"splits over {sorted(sizes)} devices"

    _run(checks, "the presets' tensor-parallel splits", tensor_parallel)

    def presets_apply() -> str:
        if not covering:
            raise _NotApplicable(f"no preset covers {model_name}")
        from .config import read_config

        for p in covering:
            p_mesh = plan_mesh(read_device({"training_config": {}, "device_config": _thaw(p.device_config)}))
            sft: dict[str, Any] = {"data": {"provider": "sst2"}}
            model_block: dict[str, Any] = {}
            if p.model_provider is None and provider_name != "hf":
                model_block["provider"] = provider_name
            if (
                "options" not in p.model_component
                and provider_options
                and (p.model_provider is None or p.model_provider == provider_name)
            ):
                model_block["options"] = _thaw(provider_options)
            if model_block:
                sft["model"] = model_block
            if p.method == "lora":
                rank, targets = _preset_lora_params(p, resolved_lora_targets, default_rank=8)
                sft["lora"] = {"r": rank, "alpha": 2 * rank, "target_modules": targets}
            optimizer = {k: v for k, v in {"type": "AdamW", "lr": 1e-4}.items() if k not in p.optimizer_config}
            # A preset with an hf_config covers the checkpoint itself: its config.json has those values.
            for source in dict.fromkeys([model_name, source_dir] if p.hf_config else [model_name]):
                job = {
                    "training_config": {
                        "model_source": source,
                        "batch_size": p_mesh.dp_size,
                        "max_steps": 1,
                        "optimizer": optimizer,
                        "sft_config": sft,
                    },
                    "transformer_config": {"max_sequence_length": p.limits.max_sequence_length},
                }
                settings = read_config(apply_preset(p, job))
            if p.allowed_lora_targets is not None:
                p_lora = (
                    replace(settings.model.lora, target_modules=list(p.allowed_lora_targets))
                    if settings.model.lora is not None
                    else LoraConfig(target_modules=list(p.allowed_lora_targets))
                )
                p_provider = build_model_provider(
                    replace(
                        settings.model,
                        name=hf_dir,
                        model_type=p.model_type if p.model_type is not None else model_type,
                        lora=p_lora,
                    ),
                    p_mesh,
                )
                if (p_hf_spec := _provider_hf_spec(p_provider)) is not None:
                    validate_peft_targets(p_hf_spec, p.allowed_lora_targets)
        return ", ".join(p.name for p in covering)

    _run(checks, "its presets apply to a job", presets_apply)
    if on_device:
        checks += _device_checks(
            hf_dir, source_dir, base_settings, mesh, resolved_lora_targets, logits_tolerance, selected_preset
        )
        if check_reuse:
            import ttml

            if not _run(
                checks,
                "the device environment releases after device checks",
                lambda: (ttml.core.distributed.release_metal_env(), "released")[1],
            ):
                return checks
    if check_reuse:
        checks += _reuse_checks(
            hf_dir,
            source_dir,
            base_settings,
            raw_device_config,
            mesh,
            resolved_lora_targets,
            selected_preset,
            vocab_size=getattr(state_holder["provider"], "vocab_size", None),
        )
    return checks


def _hf_logits(model: Any, ids: np.ndarray) -> np.ndarray:
    """A ``transformers`` causal LM's float32 ``[seq, vocab]`` logits for one sequence *ids*."""
    import torch

    with torch.no_grad():
        return model(torch.from_numpy(ids[None])).logits[0].float().numpy()


def _off(got: np.ndarray, expected: np.ndarray) -> float:
    """The relative error of ttml's logits *got* (its vocabulary padded past the checkpoint's) against *expected*."""
    if got.ndim != 2 or got.shape[-1] < expected.shape[-1]:
        raise AssertionError(f"ttml logits shape {got.shape} is incompatible with reference shape {expected.shape}")
    got = got[:, : expected.shape[-1]]
    if got.shape != expected.shape:
        raise AssertionError(f"ttml logits shape {got.shape} does not match reference shape {expected.shape}")
    if not np.isfinite(got).all():
        raise AssertionError("ttml logits contain non-finite values (NaN or Inf)")
    if not np.isfinite(expected).all():
        raise AssertionError("reference logits contain non-finite values (NaN or Inf)")
    denom = float(np.linalg.norm(expected))
    if denom == 0.0:
        raise AssertionError("reference logits have zero norm")
    return float(np.linalg.norm(got - expected) / denom)


def _device_checks(
    hf_dir: str,
    source_dir: str,
    base_settings: Any,
    mesh: Any,
    lora_targets: Sequence[str],
    tolerance: float,
    selected_preset: Any = None,
) -> list[Check]:
    import ttml
    from ttml.distributed_checkpointing import assign_canonical, inspect_model
    from ttml.formats import hf
    from ttml.formats.hf import HfCheckpoint
    from ttml.formats.peft import export_peft, load_peft, lora_layers
    from ttml.modules import LoraConfig

    from .model import build_model_provider

    checks: list[Check] = []
    # The transformers model both logits checks compare with: loaded once, in float32 on the host.
    reference: dict[str, Any] = {}

    def transformers_model() -> tuple[Any, np.ndarray, np.ndarray]:
        """The reference model, the ids the checks run, and its logits for them; n/a when transformers can't build it."""
        if not reference:
            try:
                import torch
                import transformers

                model = transformers.AutoModelForCausalLM.from_pretrained(source_dir, dtype=torch.float32).eval()
            except (ImportError, ValueError, KeyError, OSError) as error:
                reference["error"] = f"transformers can't build it: {error}"
            except Exception as error:
                reference["fatal"] = error
            else:
                try:
                    ids = np.arange(1, 33, dtype=np.int64) % model.config.vocab_size
                    reference.update(model=model, ids=ids, logits=_hf_logits(model, ids))
                except Exception as error:
                    reference["fatal"] = error
        if "error" in reference:
            raise _NotApplicable(reference["error"])
        if "fatal" in reference:
            raise reference["fatal"]
        return reference["model"], reference["ids"], reference["logits"]

    if not _run(checks, "the device mesh opens", lambda: (mesh.open(), f"mesh {list(mesh.mesh.shape)}")[1]):
        return checks

    built: Any = None
    built_holder: dict[str, Any] = {}
    adapted_holder: dict[str, Any] = {}
    try:

        def builds() -> str:
            provider = build_model_provider(replace(base_settings, lora=None), mesh)
            built = provider.build()
            built_holder["built"] = built
            loaded = getattr(built, "loaded", None)
            if loaded is None:
                raise _NotApplicable(
                    f"built {len(built.base.parameters())} parameters; provider did not return BuiltModel.loaded"
                )
            if loaded.left_at_init:
                raise AssertionError(f"left at their initial values: {list(loaded.left_at_init)}")
            return f"{len(loaded.loaded)} parameters loaded, none left at their initial value"

        if not _run(checks, "it builds with every parameter loaded", builds):
            return checks
        built = built_holder["built"]
        built.model.eval()
        has_hf_spec = built.hf_spec is not None

        def logits() -> str:
            _, ids, expected = transformers_model()
            error = _off(_logits(built.model, ids, mesh), expected)
            if not (error <= tolerance):
                raise AssertionError(f"the logits are {error:.2%} off transformers' (tolerance {tolerance:.0%})")
            return f"{error:.2%} off transformers'"

        _run(checks, "its logits match transformers'", logits)

        def round_trip() -> str:
            if built.hf_spec is None:
                raise _NotApplicable("the model provider exports no HF spec")
            resolved_source = built.hf_source_dir or source_dir
            with tempfile.TemporaryDirectory() as out:
                hf.export(built.base, out, hf_source_dir=resolved_source, spec=built.hf_spec)
                canon = built.hf_spec.canonical_name
                differ: list[str] = []
                cast: set[str] = set()
                with (
                    HfCheckpoint(out, canonical_name=canon) as written_ckpt,
                    HfCheckpoint(resolved_source, canonical_name=canon) as source_ckpt,
                ):
                    canonical_to_source, target_slices, ignored = _resolve_source_mapping(source_ckpt, built.hf_spec)
                    expected_canonical = {name for name, src in canonical_to_source.items() if src not in ignored}
                    written_names = written_ckpt.names
                    if missing := sorted(expected_canonical - written_names):
                        raise AssertionError(f"the export lacks {missing[:8]}")
                    if extra := sorted(written_names - set(canonical_to_source)):
                        raise AssertionError(f"the export differs from the checkpoint at {extra[:8]}")
                    # Stream one tensor at a time to avoid holding multiple full copies in host RAM.
                    for name in sorted(written_names):
                        src = canonical_to_source[name]
                        w = written_ckpt[name]
                        s = (
                            source_ckpt.slice(src, slice(0, target_slices[name]))
                            if name in target_slices
                            else source_ckpt[src]
                        )
                        if s.dtype != w.dtype:
                            cast.add(f"{s.dtype} to {w.dtype}")
                        if not np.array_equal(w, s.astype(w.dtype)):
                            differ.append(name)
            if differ:
                raise AssertionError(f"the export differs from the checkpoint at {differ[:8]}")
            cast_list = sorted(cast)
            return f"{len(written_names)} tensors, bit for bit" + (
                f" (the checkpoint's {', '.join(cast_list)})" if cast_list else ""
            )

        _run(checks, "its HF export gives back the checkpoint", round_trip)

        # Free the base model before allocating the LoRA model so at most one model lives on device at once.
        built = None
        built_holder.clear()
        gc.collect()

        with tempfile.TemporaryDirectory() as adapter_dir:

            def peft_round_trip() -> str:
                from safetensors.numpy import load_file

                if mesh.fsdp:
                    raise _NotApplicable("LoRA under FSDP isn't supported yet")
                if selected_preset is not None and selected_preset.method == "full":
                    raise _NotApplicable("selected preset is for full fine-tuning")
                if not has_hf_spec:
                    raise _NotApplicable("the model provider exports no HF spec")
                if not lora_targets:
                    raise _NotApplicable("no lora_targets specified")
                rank, targets = _preset_lora_params(selected_preset, lora_targets, default_rank=4)
                lora = LoraConfig(rank=rank, alpha=2 * rank, target_modules=targets)
                lora_provider = build_model_provider(replace(base_settings, lora=lora), mesh)
                adapted = lora_provider.build()
                # Adapters that move the logits clearly, so that peft's logits tell a wrong mapping: A ~ N(0, 1/in) and
                # B ~ N(0, 1/(4 rank)), which keep the scale of what they take. Unadapted rows of fused lora_B stay 0.
                # Use inspect_model (metadata only) rather than canonical_parameters to avoid transferring base weights.
                rng = np.random.default_rng(0)
                infos = inspect_model(adapted.model, roles=("param",))
                layers = lora_layers(adapted.model, adapted.hf_spec)
                adapter_shapes = {n: infos[n].canonical_shape for layer in layers for n in (layer.a, layer.b)}
                b_names = {layer.b for layer in layers}
                scale = {n: shape[-1] ** -0.5 * (0.5 if n in b_names else 1.0) for n, shape in adapter_shapes.items()}
                values = {
                    n: (rng.standard_normal(shape) * scale[n]).astype(np.float32) for n, shape in adapter_shapes.items()
                }
                for layer in layers:
                    b_arr = values[layer.b]
                    offset = 0
                    for ref, has_adapter in zip(layer.rule.target.tensors, layer.adapted, strict=True):
                        n_rows = ref.shape[0]
                        if not has_adapter:
                            b_arr[..., offset : offset + n_rows, :] = 0.0
                        offset += n_rows
                assign_canonical(adapted.model, values)
                export_peft(adapted.model, adapted.hf_spec, adapter_dir, base_model_name_or_path=hf_dir)
                # Capture adapted ttml logits before freeing adapted, keeping peak device memory to 1 model.
                adapted.model.eval()
                try:
                    _, ids, _ = transformers_model()
                    adapted_holder["logits"] = _logits(adapted.model, ids, mesh)
                except _NotApplicable:
                    pass
                except Exception as error:
                    adapted_holder["logits_error"] = error
                adapted_holder["exported"] = True
                del adapted
                gc.collect()
                # What PEFT holds of the adapters, loaded into a fresh model and exported from it again.
                with tempfile.TemporaryDirectory() as second:
                    fresh = lora_provider.build()
                    try:
                        load_peft(fresh.model, fresh.hf_spec, adapter_dir, base_model_name_or_path=hf_dir)
                        export_peft(fresh.model, fresh.hf_spec, second, base_model_name_or_path=hf_dir)
                    finally:
                        del fresh
                        gc.collect()
                    before = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
                    after = load_file(str(Path(second) / "adapter_model.safetensors"))
                if differ := sorted(
                    n
                    for n in (before.keys() | after.keys())
                    if n not in before or n not in after or not np.array_equal(before[n], after[n])
                ):
                    raise AssertionError(f"the adapter differs after a PEFT round trip at {differ[:8]}")
                if not any(np.any(tensor) for name, tensor in before.items() if "lora_B" in name):
                    raise AssertionError("the exported lora_B tensors are all zero")
                return f"{len(before)} adapter tensors on {targets}, bit for bit"

            _run(checks, "a PEFT adapter exported from it loads back", peft_round_trip)

            def peft_logits() -> str:
                """The round trip can't tell an adapter PEFT reads as something else (another projection, another
                scale): peft's logits for the transformers model with the exported adapter can."""
                if not adapted_holder.get("exported"):
                    raise _NotApplicable("no adapter was exported")
                if "logits_error" in adapted_holder:
                    raise adapted_holder["logits_error"]
                try:
                    import peft
                except ImportError as error:
                    raise _NotApplicable(f"peft isn't installed: {error}")
                model, ids, base = transformers_model()
                expected = _hf_logits(peft.PeftModel.from_pretrained(model, adapter_dir).eval(), ids)
                if not np.isfinite(expected).all() or not np.isfinite(base).all():
                    raise AssertionError("peft reference logits contain non-finite values (NaN or Inf)")
                base_norm = float(np.linalg.norm(base))
                if base_norm == 0.0:
                    raise AssertionError("base reference logits have zero norm")
                moved = float(np.linalg.norm(expected - base) / base_norm)
                if not np.isfinite(moved) or moved < 3 * tolerance:
                    raise AssertionError(f"the adapter moves peft's logits by {moved:.1%} only: too little to compare")
                error = _off(adapted_holder["logits"], expected)
                if not (error <= tolerance):
                    raise AssertionError(
                        f"with the adapter, the logits are {error:.2%} off peft's (tolerance {tolerance:.0%}); the "
                        f"adapter moves peft's by {moved:.0%}"
                    )
                return f"{error:.2%} off peft's; the adapter moves them {moved:.0%}"

            _run(checks, "its logits with a PEFT adapter match peft's", peft_logits)
    finally:
        built = None
        built_holder.clear()
        adapted_holder.clear()
        reference.clear()
        try:
            ttml.autograd.AutoContext.get_instance().reset_graph()
        except Exception:  # noqa: BLE001 -- always close the mesh
            pass
        gc.collect()
        unwinding = sys.exc_info()[0] is not None
        try:
            mesh.close()
        except Exception as error:  # noqa: BLE001 -- preserve root exception or report as a failed Check
            if not unwinding:
                checks.append(Check("the device mesh closes", False, str(error)))
    return checks


class _AbortStep(Exception):
    """Sentinel raised inside ``on_after_forward`` or ``on_step_end`` to test mid-step failure recovery."""


def _synthetic_dataset(
    source_dir: str, max_sequence_length: int, count: int, *, vocab_size: Optional[int] = None
) -> Any:
    """Small in-memory tokenized examples sized to the checkpoint's vocab, needing no tokenizer or hub download."""
    from .data import InMemoryProvider

    resolved_vocab = (
        vocab_size if isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size >= 2 else None
    )
    if resolved_vocab is None:
        config_path = Path(source_dir) / "config.json"
        if config_path.is_file():
            try:
                raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
                raw_vocab = raw_cfg.get("vocab_size") if isinstance(raw_cfg, Mapping) else None
                if isinstance(raw_vocab, int) and not isinstance(raw_vocab, bool) and raw_vocab >= 2:
                    resolved_vocab = raw_vocab
            except (OSError, ValueError):
                pass
    if resolved_vocab is None:
        resolved_vocab = 256
    prompt_len = max(1, max_sequence_length // 2)
    examples = []
    for row in range(count):
        ids = [(row + idx + 1) % resolved_vocab for idx in range(max_sequence_length)]
        labels = [-100] * prompt_len + [
            (row + idx + 2) % resolved_vocab for idx in range(prompt_len, max_sequence_length)
        ]
        examples.append({"input_ids": ids, "labels": labels})
    return InMemoryProvider(examples)


def _reuse_checks(
    hf_dir: str,
    source_dir: str,
    base_settings: Any,
    raw_device_config: Mapping[str, Any],
    mesh: Any,
    lora_targets: Sequence[str],
    selected_preset: Any = None,
    *,
    vocab_size: Optional[int] = None,
) -> list[Check]:
    """Run two back-to-back ``TrainingJob`` runs on one instance (one aborted mid-step, one completing a step) with
    ``release_metal_env()`` between them, matching how a long-lived training server worker reuses chips across jobs."""
    import ttml

    from .callbacks import JobCallback
    from .job import TrainingJob
    from .presets import _thaw

    checks: list[Check] = []

    def back_to_back() -> str:
        class _Probe(JobCallback):
            def __init__(self) -> None:
                self.abort_on_forward = False
                self.train_errors = 0
                self.losses: list[float] = []

            def on_after_forward(self, trainer: Any, batch: Any, loss: float) -> None:
                if self.abort_on_forward:
                    raise _AbortStep("simulated mid-step cancellation")

            def on_step_end(self, trainer: Any, step: int, *args: Any, **kwargs: Any) -> None:
                if self.abort_on_forward:
                    raise _AbortStep("simulated mid-step cancellation")
                loss = args[0] if args else kwargs.get("loss", kwargs.get("metrics"))
                if isinstance(loss, Mapping):
                    loss = loss.get("train_loss", loss.get("loss"))
                self.losses.append(float(loss))

            def on_train_error(self, trainer: Any, exception: BaseException) -> None:
                self.train_errors += 1

        batch_size = max(1, mesh.dp_size)
        use_lora = not mesh.fsdp and (
            selected_preset.method == "lora" if selected_preset is not None else bool(lora_targets)
        )
        can_apply_preset = (
            selected_preset is not None
            and selected_preset.covers(hf_dir)
            and (selected_preset.model_provider is None or base_settings.provider == selected_preset.model_provider)
            and (selected_preset.model_type is None or base_settings.model_type == selected_preset.model_type)
            and (
                "options" not in selected_preset.model_component
                or _thaw(base_settings.options) == _thaw(selected_preset.model_options)
            )
        )
        if can_apply_preset:
            from .presets import apply_preset

            sft: dict[str, Any] = {"data": {"provider": "sst2"}, "eval_on_start": False, "eval_on_end": False}
            model_block: dict[str, Any] = {}
            if selected_preset.model_provider is None and base_settings.provider != "hf":
                model_block["provider"] = base_settings.provider
            if "options" not in selected_preset.model_component and base_settings.options:
                model_block["options"] = _thaw(base_settings.options)
            if model_block:
                sft["model"] = model_block
            if use_lora:
                rank, targets = _preset_lora_params(selected_preset, lora_targets, default_rank=4)
                sft["lora"] = {"r": rank, "alpha": 2 * rank, "target_modules": targets}
            optimizer = {
                k: v for k, v in {"type": "AdamW", "lr": 1e-4}.items() if k not in selected_preset.optimizer_config
            }
            transformer: dict[str, Any] = {"max_sequence_length": base_settings.max_sequence_length}
            if selected_preset.model_type is None and base_settings.model_type is not None:
                transformer["model_type"] = base_settings.model_type
            config = apply_preset(
                selected_preset,
                {
                    "training_config": {
                        "model_source": hf_dir,
                        "seed": 0,
                        "batch_size": batch_size,
                        "validation_batch_size": batch_size,
                        "max_steps": 1,
                        "eval_every": 0,
                        "optimizer": optimizer,
                        "sft_config": sft,
                    },
                    "transformer_config": transformer,
                },
            )
        else:
            sft = {
                "model": {"provider": base_settings.provider, "options": _thaw(base_settings.options)},
                "data": {"provider": "sst2"},
                "eval_on_start": False,
                "eval_on_end": False,
            }
            if use_lora:
                rank, targets = _preset_lora_params(selected_preset, lora_targets, default_rank=4)
                sft["lora"] = {"r": rank, "alpha": 2 * rank, "target_modules": targets}
            if selected_preset is not None and selected_preset.loss_type is not None:
                sft["loss"] = {"type": selected_preset.loss_type, "options": _thaw(selected_preset.loss_options)}
            transformer = {"max_sequence_length": base_settings.max_sequence_length}
            if base_settings.model_type is not None:
                transformer["model_type"] = base_settings.model_type
            if base_settings.runner_type is not None:
                transformer["runner_type"] = base_settings.runner_type
            if base_settings.embedding_placement is not None:
                transformer["embedding_placement"] = base_settings.embedding_placement
            optimizer = {"type": "AdamW", "lr": 1e-4}
            if selected_preset is not None and selected_preset.optimizer_config:
                optimizer = {k: v for k, v in {"lr": 1e-4}.items() if k not in selected_preset.optimizer_config}
                optimizer.update(_thaw(selected_preset.optimizer_config))
            training_cfg: dict[str, Any] = {
                "model_source": hf_dir,
                "seed": 0,
                "batch_size": batch_size,
                "validation_batch_size": batch_size,
                "max_steps": 1,
                "eval_every": 0,
                "optimizer": optimizer,
                "sft_config": sft,
            }
            if selected_preset is not None and selected_preset.precision:
                training_cfg["precision"] = _thaw(selected_preset.precision)
            config = {
                "training_config": training_cfg,
                "transformer_config": transformer,
                "device_config": _thaw(raw_device_config),
            }
        dataset = _synthetic_dataset(
            source_dir, base_settings.max_sequence_length, max(4, 2 * batch_size), vocab_size=vocab_size
        )
        probe = _Probe()
        job = TrainingJob(callbacks=[probe], dataset=dataset)

        def release() -> None:
            unwinding = sys.exc_info()[0] is not None
            job.cleanup()
            gc.collect()
            try:
                ttml.core.distributed.release_metal_env()
            except Exception:  # noqa: BLE001 -- never mask an actively unwinding exception
                if not unwinding:
                    raise

        # Job 1: aborted mid-step; must fire on_train_error and release the device cleanly.
        probe.abort_on_forward = True
        try:
            job.setup(config)
            try:
                job.train()
            except _AbortStep:
                pass
            else:
                raise AssertionError("the first job did not abort in on_after_forward or on_step_end")
            if probe.train_errors != 1:
                raise AssertionError(f"expected 1 on_train_error callback, got {probe.train_errors}")
        finally:
            release()

        # Job 2: clean 1-step run on the same TrainingJob instance after release_metal_env().
        probe.abort_on_forward = False
        probe.losses.clear()
        try:
            job.setup(config)
            job.train()
        finally:
            release()
        if len(probe.losses) != 1 or not math.isfinite(probe.losses[0]):
            raise AssertionError(f"expected one finite step loss on the second job, got {probe.losses!r}")
        return f"2 jobs (1 aborted mid-step, 1 finished with loss {probe.losses[0]:.4f}) released the device cleanly"

    _run(checks, "back-to-back TrainingJob runs release the device cleanly", back_to_back)
    return checks


def report(checks: Sequence[Check]) -> str:
    marks = {True: "ok  ", False: "FAIL", None: "n/a "}
    return "\n".join(f"{marks[c.ok]}  {c.name}" + (f": {c.detail}" if c.detail else "") for c in checks)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttml.jobs.verify", description=__doc__.split("\n\n")[0])
    parser.add_argument("hf_dir", help="a HuggingFace checkpoint of the model")
    parser.add_argument(
        "--model-name", default=None, help="the name its presets cover (by default hf_dir: covered by hf_config)"
    )
    parser.add_argument(
        "--model-type", default=None, help="the registered implementation (by default the checkpoint's)"
    )
    parser.add_argument(
        "--model-provider",
        default=None,
        help="the registered model provider (by default the preset's components.model.provider, or 'hf')",
    )
    parser.add_argument(
        "--model-options",
        default=None,
        help="JSON object of components.model.options for --model-provider (by default the preset's)",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help="a registered preset whose device and components settings the device and reuse checks run on",
    )
    parser.add_argument("--plugin", action="append", default=[], metavar="MODULE", help="a plug-in to load first")
    parser.add_argument(
        "--max-sequence-length",
        type=int,
        default=None,
        help="sequence length for verification (default: min(128, preset limit) when --preset is set, else 128)",
    )
    parser.add_argument(
        "--lora-targets",
        default=None,
        help="comma-separated HF projection names (by default the preset's allowed targets or q_proj,v_proj)",
    )
    parser.add_argument(
        "--device",
        action="store_true",
        help="also run the checks that build the model on a device (the transformers model they compare with is held "
        "in float32 in host memory: 4 bytes a parameter)",
    )
    parser.add_argument(
        "--check-reuse",
        action="store_true",
        help="also run two back-to-back TrainingJob runs (one aborted mid-step, one completing a step) with "
        "release_metal_env() between them, verifying the provider leaks no device state",
    )
    parser.add_argument(
        "--logits-tolerance",
        type=float,
        default=0.03,
        help="the largest relative error of its logits against transformers' and peft's (default 0.03)",
    )
    args = parser.parse_args(argv)
    model_options = None
    if args.model_options is not None:
        from ttml.formats import reject_json_constant

        try:
            parsed = json.loads(
                args.model_options, parse_constant=lambda tok: reject_json_constant(tok, filename="--model-options")
            )
        except (json.JSONDecodeError, ValueError) as error:
            parser.error(f"--model-options must be a valid JSON object: {error}")
        if not isinstance(parsed, dict):
            parser.error("--model-options must be a JSON object")
        model_options = parsed
    checks = verify_model(
        args.hf_dir,
        model_name=args.model_name,
        model_type=args.model_type,
        model_provider=args.model_provider,
        model_options=model_options,
        preset=args.preset,
        plugins=args.plugin,
        max_sequence_length=args.max_sequence_length,
        lora_targets=(
            [t.strip() for t in args.lora_targets.split(",") if t.strip()] if args.lora_targets is not None else None
        ),
        on_device=args.device,
        check_reuse=args.check_reuse,
        logits_tolerance=args.logits_tolerance,
    )
    print(report(checks), flush=True)
    return 0 if all(check.ok is not False for check in checks) else 1


__all__ = [
    "Check",
    "main",
    "report",
    "verify_model",
]

if __name__ == "__main__":
    sys.exit(main())
