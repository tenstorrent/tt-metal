# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""ONE prefill entry for every host path (demo, server, B7 evals): ``prefill_batch(model, prompts, driver=, io=)`` -> ``Prefilled``, consumed by
``model.generate(.., prefilled=pf)`` (plain ``Qwen4Model``) or ``model.generate_mtp(.., prefilled=pf)`` (``MtpV2Model``).

``QWEN4_PREFILL`` (default ``decode`` = OFF: the old prompt feed, bit-for-bit) | ``sp4``:
* plain: U serial SP4 prefills (``driver.prefill_forward(prompt[:p], .., user=lane)``) with the common prefix ``p = min(len)`` (``lockstep.choose_p``), then the lanes decode in
  lockstep from position ``p`` and teacher-force their remaining prompt tokens (``lockstep.decode`` semantics, inside ``Qwen4Model.generate``).  Under the flag EVERY ``n >= 1`` goes
  through SP4 (the driver pads the last chunk to 128 rows with ``n_real`` masking); ``QWEN4_PREFILL_MIN_N`` still wins when it is set (a floor, below it prefill-by-decode).
* MTP V2 (per-user advance): each user is handed off at ITS OWN ``n`` (mixed lengths are fine), the first round gets ``x`` = the SP4 first token, ``d`` = 0 (the draft layer has no prompt KV
  and no draft yet: a forced-reject round, D-152; acceptance is verified by the main model, so a wrong draft is lossless), ``pos`` = ``n``.
* an SP4 failure falls back to the old feed for the whole batch (event ``fallback``) unless ``QWEN4_PREFILL_STRICT=1`` (chip windows / gates: fail loud).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import lockstep

PREFILL_ENV, STRICT_ENV = "QWEN4_PREFILL", "QWEN4_PREFILL_STRICT"
MODES = ("decode", "sp4")


def mode(override: str | None = None) -> str:
    m = (override or os.environ.get(PREFILL_ENV, "decode")).lower()
    if m not in MODES:
        raise ValueError(f"{PREFILL_ENV} must be one of {MODES}, got {m!r}")
    return m


def floor() -> int | None:
    """The ``choose_p`` floor under ``QWEN4_PREFILL=sp4``: 0 (any n), unless ``QWEN4_PREFILL_MIN_N`` is set (then that value, via ``None``)."""
    return None if lockstep.MIN_N_ENV in os.environ else 0


@dataclass
class Prefilled:
    """What ``generate`` / ``generate_mtp`` need to continue after the prefill.  ``mode == "decode"`` and ``p == 0``: the old prompt feed (plain: ``generate`` does it itself)."""

    mode: str
    p: int = 0  # plain: the hand-off position (0 = prefill by decode)
    first: list | None = None  # plain: the SP4 head's token after the first p tokens of each user
    x: Any = None  # V2: the first round's current tokens [B], drafts [B], positions [B]
    d: Any = None
    pos: Any = None
    prefill_s: float = 0.0
    policy: dict = field(default_factory=dict)
    fell_back: bool = False


def _sync(io) -> None:
    if io is not None:
        io.sync()


def _old_feed(model, prompts, v2: bool, t0: float, policy: dict, fell_back: bool = False) -> Prefilled:
    if not v2:  # Qwen4Model.generate feeds the prompt itself
        return Prefilled("decode", policy=policy, fell_back=fell_back)
    x, d, pos, s = model.feed_prompts(prompts)  # needs B prompts of ONE length
    return Prefilled("decode", x=x, d=d, pos=pos, prefill_s=s, policy=policy, fell_back=fell_back)


def prefill_batch(
    model,
    prompts,
    *,
    driver=None,
    io=None,
    mode_: str | None = None,
    requested: int | None = None,
    floor_: int | None = None,
    strict: bool | None = None,
    rec=None,
    rid: str = "b",
) -> Prefilled:
    """Prefill ``prompts`` (one per lane, lane u = prompts[u]) into ``model``'s decode state; see the module doc.  ``requested``: plain only, a hand-off position <= min(len); ``floor_``: the n floor (default ``floor()``)."""
    rec = rec or (lambda **kw: None)
    v2 = hasattr(model, "feed_prompts")
    lens = [len(x) for x in prompts]
    if not lens or min(lens) == 0:
        raise ValueError("empty prompt")
    t0 = time.perf_counter()
    if mode(mode_) == "decode":
        return _old_feed(
            model, prompts, v2, t0, dict(ev="prefill_policy", mode="decode", reason=f"{PREFILL_ENV}=decode")
        )
    if driver is None:
        raise ValueError(f"{PREFILL_ENV}=sp4 needs the SP4 driver (entry.attach)")
    p, policy = lockstep.choose_p(lens, None if v2 else requested, floor() if floor_ is None else floor_)
    rec(**policy)
    if not p:
        return _old_feed(model, prompts, v2, t0, policy)
    for r in list(driver.slots.bound.values()):  # the lanes of the previous batch (its decode is over)
        driver.release(r)
    model.reset_state()
    _sync(io)
    tags = [f"{rid}{u}" for u in range(len(prompts))]
    try:
        first = [
            driver.prefill_forward(list(x) if v2 else list(x[:p]), tags[u], user=u).first_token
            for u, x in enumerate(prompts)
        ]
        _sync(io)
    except Exception as e:  # noqa: BLE001  host-side failure; a device hang / numerics failure is for the gates
        rec(
            ev="fallback",
            p=p,
            err=repr(e)[:400],
            note="*** SP4 prefill FAILED: this batch uses the old prompt feed ***",
        )
        for r in list(driver.slots.bound.values()):
            driver.release(r)
        if strict if strict is not None else os.environ.get(STRICT_ENV) == "1":
            raise
        model.reset_state()
        _sync(io)
        return _old_feed(model, prompts, v2, t0, policy, fell_back=True)
    s = time.perf_counter() - t0
    rec(ev="prefill", mode="sp4", p=p, n=lens, first=first, prefill_s=round(s, 3))
    if not v2:
        return Prefilled("sp4", p=p, first=first, prefill_s=s, policy=policy)
    import torch

    return Prefilled(
        "sp4",
        p=p,
        first=first,
        x=torch.tensor(first, dtype=torch.int64),
        d=torch.zeros(len(first), dtype=torch.int64),
        pos=np.asarray(lens, dtype=np.int64),
        prefill_s=s,
        policy=policy,
    )


def sp4_build_kw(ms, chips, *, draft: bool = False):
    """``Qwen4Model`` (``draft=True``: ``MtpV2Model``) keyword arguments of an SP4-capable ring build (``ms`` installed by the caller) + the holder ``attach`` fills."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev

    holder: dict = {}
    kw = dict(
        layer_factory=msl.layer_factory(ms, sp4_dev.sp4_layer_factory(mbd.default_layer_factory, list(chips), holder)),
        parts_factory=msl.parts_factory(ms, sp4_dev.sp4_parts_factory(mbd.default_parts_factory)),
    )
    if draft:
        kw["draft_factory"] = msl.draft_factory(ms)
    return kw, holder


def attach(model, mesh, ms, chips, holder, topo, *, chunk: int = 4096, g_offset=None):
    """After the model is built: the SP4 ``PrefillDriver`` (lanes = the model's live users) + its ``MeshIO``.  ``topo`` = the ring topology the decode hooks use.  -> (driver, io)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev

    io = sp4_dev.MeshIO(mesh, list(chips), ms.topology, topo)
    holder["io"] = io
    g = sp4_dev.PRODUCT_G_OFFSET if g_offset is None else g_offset
    driver, _, _ = sp4_dev.build_driver(model, io, chunk, lanes=model.opts.live, g_offset=g)
    return driver, io
