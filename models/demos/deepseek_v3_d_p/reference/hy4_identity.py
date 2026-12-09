# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Which Hy4 checkpoint a run reads, and the stamp that names it on every file converted from it (#68937, #68944).

Two checkpoints share the backbone's tensor names, shapes and dtypes: tencent/Hy4-preview (``hy_v4``,
``HYV4ForCausalLM``) and tencent/Hy4 (``hy_v4_vl``, whose backbone is ``text_config``). A weight file converted from
one would load for the other without an error, so every converted file or directory carries a stamp naming the
checkpoint it came from (``checkpoint_stamp``) and a loader compares it with the checkpoint of the run
(``check_checkpoint_stamp``).

The stamp: ``repo_id`` (tencent/Hy4 or tencent/Hy4-preview, from the config's identity), ``revision`` (the commit
``hf download`` recorded in ``.cache/huggingface/download/config.json.metadata``; None when absent), ``model_type``,
``index_total_size`` (``model.safetensors.index.json`` metadata; None in the preview's index) and
``low_rank_norm_eps``, the q_a / kv_a latent norm epsilon of that checkpoint's official code (1e-6 for the preview:
transformers ``hy_v4`` builds ``HYV4RMSNorm(rank)`` with its default; 1e-5 for Hy4: transformers 5.24.0
``hy_v4_vl`` modeling_hy_v4_vl.py:299-300 ``eps=config.rms_norm_eps``).

Files written before this stamp existed carry none. They were all converted from the preview (nothing else was run
on this engine), so an unstamped file is accepted for a preview run with a warning and refused for Hy4.

``low_rank_norm_eps()`` is the one place the device code asks for the latent norm epsilon of the run: the
checkpoint's (``HY4_HF_MODEL`` / ``PREFILL_HF_MODEL``), or ``HY4_LOW_RANK_NORM_EPS`` when that is set (a control
for measurements only; it is logged). No checkpoint named: the preview's 1e-6, as before.

CPU only: no ttnn import.
"""

from __future__ import annotations

import functools
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional

FAMILY_HY4 = "hy4"
FAMILY_PREVIEW = "hy4_preview"
REPO_IDS = {FAMILY_HY4: "tencent/Hy4", FAMILY_PREVIEW: "tencent/Hy4-preview"}
# The q_a / kv_a layernorm eps of each checkpoint's official code (module docstring).
LOW_RANK_NORM_EPS = {FAMILY_PREVIEW: 1e-6, FAMILY_HY4: None}  # Hy4: its config's rms_norm_eps (1e-5)
PREVIEW_LOW_RANK_NORM_EPS = 1e-6

# Environment: the checkpoint of the run (the prefill stack reads PREFILL_HF_MODEL, the fused decode and the expert
# converters HY4_HF_MODEL; when both are set they must name the same checkpoint), and the eps override.
CHECKPOINT_ENVS = ("PREFILL_HF_MODEL", "HY4_HF_MODEL")
EPS_OVERRIDE_ENV = "HY4_LOW_RANK_NORM_EPS"
STAMP_KEY = "checkpoint"  # the key a stamp sits under in a manifest / stamp file
STAMP_FIELDS = ("repo_id", "revision", "model_type", "index_total_size", "low_rank_norm_eps")


class CheckpointMismatch(ValueError):
    """A converted file, a config or a weight set that belongs to another checkpoint than the run's."""


# ------------------------------------------------------------------------------------------------ config identity
def family_of_config(cfg: Mapping[str, Any]) -> str:
    """``hy4`` for a ``hy_v4_vl`` config.json, ``hy4_preview`` for a ``hy_v4`` one with the preview's architecture.
    Anything else (Hy4's text_config read on its own included) raises."""
    model_type, arch = cfg.get("model_type"), cfg.get("architectures")
    if model_type == "hy_v4_vl":
        return FAMILY_HY4
    if model_type == "hy_v4" and arch in (None, ["HYV4ForCausalLM"]) and "text_config" not in cfg:
        return FAMILY_PREVIEW
    raise CheckpointMismatch(f"config.json is neither Hy4 (hy_v4_vl) nor Hy4-preview (hy_v4): {model_type!r} {arch!r}")


def text_config(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    """The backbone's part of a config.json: Hy4's ``text_config``, the preview's top level."""
    return cfg["text_config"] if family_of_config(cfg) == FAMILY_HY4 else cfg


def config_low_rank_norm_eps(cfg: Mapping[str, Any]) -> float:
    """The q_a / kv_a latent norm eps of the checkpoint's official code (module docstring)."""
    family = family_of_config(cfg)
    if family == FAMILY_PREVIEW:
        return PREVIEW_LOW_RANK_NORM_EPS
    return float(text_config(cfg)["rms_norm_eps"])


def read_config(model_dir) -> dict:
    p = Path(model_dir)
    return json.loads((p / "config.json" if p.is_dir() else p).read_text())


# ------------------------------------------------------------------------------------------------ the stamp
def _revision(model_dir: Path) -> Optional[str]:
    meta = model_dir / ".cache" / "huggingface" / "download" / "config.json.metadata"
    if not meta.is_file():
        return None
    first = meta.read_text().split("\n", 1)[0].strip()
    return first or None


def _index(model_dir: Path) -> dict:
    index = model_dir / "model.safetensors.index.json"
    return json.loads(index.read_text()) if index.is_file() else {}


@functools.lru_cache(maxsize=8)
def _stamp_cached(model_dir: str) -> tuple:
    d = Path(model_dir)
    cfg = read_config(d)
    family = family_of_config(cfg)
    stamp = {
        "repo_id": REPO_IDS[family],
        "revision": _revision(d),
        "model_type": cfg.get("model_type"),
        "index_total_size": (_index(d).get("metadata") or {}).get("total_size"),
        "low_rank_norm_eps": config_low_rank_norm_eps(cfg),
    }
    return tuple(stamp.items())


def checkpoint_stamp(model_dir) -> dict:
    """The stamp naming the checkpoint at ``model_dir`` (module docstring)."""
    return dict(_stamp_cached(str(Path(model_dir).resolve())))


def family_of_stamp(stamp: Optional[Mapping[str, Any]]) -> Optional[str]:
    if stamp is None:
        return None
    return FAMILY_HY4 if stamp.get("model_type") == "hy_v4_vl" else FAMILY_PREVIEW


def stamp_difference(have: Optional[Mapping[str, Any]], want: Mapping[str, Any]) -> dict:
    """{field: (have, want)} of every field of the stamp that differs; a revision or a total size that one side
    does not know (None) is not a difference."""
    if have is None:
        return {"stamp": (None, want.get("repo_id"))}
    out = {}
    for k in STAMP_FIELDS:
        a, b = have.get(k), want.get(k)
        if k in ("revision", "index_total_size") and (a is None or b is None):
            continue
        if k == "low_rank_norm_eps" and a is not None and b is not None:
            if math.isclose(float(a), float(b), rel_tol=1e-9):
                continue
        if a != b:
            out[k] = (a, b)
    return out


def check_checkpoint_stamp(have: Optional[Mapping[str, Any]], want: Mapping[str, Any], where) -> None:
    """Refuse a converted file (``where``) whose stamp ``have`` names another checkpoint than ``want`` (the run's).
    An unstamped file (``have`` None) is from before the stamp existed: accepted for a preview run (with a warning),
    refused for Hy4."""
    if have is None:
        if family_of_stamp(want) == FAMILY_PREVIEW:
            from loguru import logger

            logger.warning(f"{where}: no checkpoint stamp (converted before #68944); read as Hy4-preview's")
            return
        raise CheckpointMismatch(
            f"{where} carries no checkpoint stamp, so it was converted before the stamp existed, i.e. from "
            f"Hy4-preview; this run reads {want.get('repo_id')} ({want.get('revision')}). Convert it again from "
            "that checkpoint (or point the run at the files converted from it)."
        )
    diff = stamp_difference(have, want)
    if diff:
        raise CheckpointMismatch(
            f"{where} was converted from another checkpoint than this run's, (file, run): {diff}. Convert it again "
            "from the run's checkpoint (or point the run at the files converted from it)."
        )


def write_stamp_file(path, stamp: Mapping[str, Any]) -> None:
    """``{STAMP_KEY: stamp}`` as JSON at ``path``, written to a temporary name first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({STAMP_KEY: dict(stamp)}, indent=1))
    os.replace(tmp, path)


def read_stamp_file(path) -> Optional[dict]:
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text()).get(STAMP_KEY)


# ------------------------------------------------------------------------------------------------ the run's checkpoint
def run_checkpoint_dir(env: Mapping[str, str] = os.environ, default: Optional[str] = None) -> Optional[str]:
    """The checkpoint directory of the run: ``PREFILL_HF_MODEL`` / ``HY4_HF_MODEL`` (if both are set they must hold
    the same checkpoint), else ``default``; None when nothing names one."""
    named = [(k, env.get(k)) for k in CHECKPOINT_ENVS if env.get(k)]
    if len(named) == 2:
        (ka, a), (kb, b) = named
        if Path(a).resolve() != Path(b).resolve():
            sa, sb = checkpoint_stamp(a), checkpoint_stamp(b)
            if stamp_difference(sa, sb):
                raise CheckpointMismatch(
                    f"{ka}={a} ({sa['repo_id']}) and {kb}={b} ({sb['repo_id']}) name different checkpoints: one run "
                    "reads one checkpoint"
                )
    if named:
        return named[0][1]
    return default


def run_checkpoint_stamp(env: Mapping[str, str] = os.environ, default: Optional[str] = None) -> Optional[dict]:
    d = run_checkpoint_dir(env, default)
    if d is None or not (Path(d) / "config.json").is_file():
        return None
    return checkpoint_stamp(d)


def run_family(env: Mapping[str, str] = os.environ, default: Optional[str] = None) -> str:
    """The run's checkpoint family; the preview when no checkpoint is named or readable (as every run before)."""
    stamp = run_checkpoint_stamp(env, default)
    return family_of_stamp(stamp) or FAMILY_PREVIEW


def eps_override(env: Mapping[str, str] = os.environ) -> Optional[float]:
    raw = env.get(EPS_OVERRIDE_ENV, "").strip()
    return float(raw) if raw else None


def low_rank_norm_eps(env: Mapping[str, str] = os.environ, default: Optional[str] = None) -> float:
    """The q_a / kv_a latent norm eps the device code uses in this run (module docstring)."""
    forced = eps_override(env)
    if forced is not None:
        _log_override(forced)
        return forced
    stamp = run_checkpoint_stamp(env, default)
    return PREVIEW_LOW_RANK_NORM_EPS if stamp is None else float(stamp["low_rank_norm_eps"])


@functools.lru_cache(maxsize=None)
def _log_override(eps: float) -> None:
    from loguru import logger

    logger.warning(f"{EPS_OVERRIDE_ENV}={eps!r}: the low-rank (q_a / kv_a) norm eps is forced (a control run)")


# ------------------------------------------------------------------------------------------------ config vs weights
def check_config_matches_weights(model_dir) -> str:
    """``_check_config_matches_weights`` once per checkpoint directory (the index of Hy4 is read once)."""
    return _check_config_matches_weights(str(Path(model_dir).resolve()))


@functools.lru_cache(maxsize=8)
def _check_config_matches_weights(model_dir: str) -> str:
    """The family of the checkpoint at ``model_dir``, after checking its config.json against its tensor names: a
    preview config must come with the MTP layer and no ViT / DFly tensors, a Hy4 config with ViT / DFly tensors and
    no MTP layer. Raises CheckpointMismatch otherwise (a config.json copied over another checkpoint's weights)."""
    d = Path(model_dir)
    cfg = read_config(d)
    family = family_of_config(cfg)
    weight_map = _index(d).get("weight_map")
    if not weight_map:
        return family  # (a single-file test checkpoint: nothing to cross-check)
    names = weight_map.keys()
    has_mtp = any(n.startswith("model.mtp_layers.") for n in names)
    has_vl = any(n.startswith(("vit.", "model.dfly_layers.")) for n in names)
    mtp_layers = int(text_config(cfg).get("num_nextn_predict_layers", 0) or 0)
    problems = []
    if family == FAMILY_PREVIEW and has_vl:
        problems.append("a Hy4-preview config.json over weights with vit.* / model.dfly_layers.* tensors (Hy4's)")
    if family == FAMILY_HY4 and not has_vl:
        problems.append("a Hy4 config.json over weights without vit.* / model.dfly_layers.* (Hy4-preview's?)")
    if bool(mtp_layers) != has_mtp:
        problems.append(f"num_nextn_predict_layers={mtp_layers} but model.mtp_layers.* tensors present={has_mtp}")
    if problems:
        raise CheckpointMismatch(f"{d}: config.json and weights disagree: " + "; ".join(problems))
    return family


def require_mtp_layer(model_dir, what: str = "the MTP layer") -> None:
    """Refuse to read or convert ``what`` from a checkpoint without an MTP layer (tencent/Hy4:
    ``num_nextn_predict_layers`` 0, no ``model.mtp_layers.*``)."""
    d = Path(model_dir)
    if not (d / "config.json").is_file():
        return  # (a test checkpoint without a config: the reader's own KeyError says what is missing)
    cfg = read_config(d)
    n = int(text_config(cfg).get("num_nextn_predict_layers", 0) or 0)
    if n == 0:
        raise CheckpointMismatch(
            f"{what}: the checkpoint at {d} ({REPO_IDS[family_of_config(cfg)]}) has no MTP layer "
            "(num_nextn_predict_layers 0); run without the MTP level / drafts"
        )
