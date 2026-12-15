# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Hand-off contract checker: every decode state after SP4 prefill vs after prefill-by-decode of the SAME prompt (host side, no device import).

``snapshot(model, lane, n, read)`` pulls, for ONE user lane at prompt length ``n``, exactly the items of ``driver.HANDOFF_ITEMS`` out of a
decode ``Qwen4Model`` (any mesh: ``read(tensor, device) -> torch`` returns one device's copy; the per-device keys carry ``@d``):

    gdn_state[i]@d       fp32 [8,128,128]  recurrent state of the lane after token n-1
    gdn_conv_ring[i]@d   bf16 [3,2048]     raw qkv rows of tokens n-3..n-1 (ring slot t % 4: rotation-agnostic; the slot decode writes next is stale)
    qsa_kv_rows[i]@d     bf16 [n,2hd]      pool rows [0,n) of the user's slot            (chips of the user's pair only)
    qsa_index_keys[i]@d  bf16 [n//4,128]   compressed index keys of the complete blocks (QWEN4_PAGED_IDX: read through the lane's page row, ``PagedIdx.read_keys``)
    qsa_index_ring[i]@d  bf16 [32,128]     raw-key ring of the user's slot
    ple_ring@d           bf16 [9,4,2048]   normalized conv rows of tokens n-9..n-1 (slot t % 9)
    r_head_tap@d         bf16 [4,2048]     residual after the last layer of token n-1 (before the final mixer)
    first_token / ple_host_tail / position   host values

``compare(a, b)`` applies the per-item tolerance of ``TOLERANCES`` (C1 / C2 measured parity: GDN state PCC 0.99995, ring and pool bit-equal, outputs 0.9999)
and returns a report; ``ok(report)`` is the gate.  The tolerance table is the only place a documented deviation is allowed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from .. import ksplit as ksp

INDEX_RATIO = 4  # tokens per compressed index key (cfg.index_compress_ratio)
GDN_RING = 4
PLE_SLOTS = 9
CONV_HALO = 3


@dataclass(frozen=True)
class Tol:
    pcc: float  # minimum PCC (1.0 = bit-equal required)
    gain: tuple = (0.99, 1.01)  # <a,b>/<b,b> window (catches a scale error PCC does not see)


TOLERANCES = {
    # measured on the pair runs (b6/integ, random-token prompts, layers 0-3, n = 128 / 256 / 2304): layer 0 state PCC 0.9999 (the mixer / HC / embedding path alone),
    # deeper layers 0.994-0.9985 and QSA pool rows 0.995 because the MoE router is run with M = chunk rows instead of 32 (bf16 logits: near-tied top-8 members flip
    # for ~2 % of the tokens, C3 measured 98.4 % identical sets) and the matmul tilings differ; the follow-up decode from the prefilled state is teacher-forced
    # identical (n = 256: 6/6 tokens, R tap 0.997-0.9999).  Tighten with real-text prompts (sharper routing) before the ring runs.
    # n = 4096 real text, pair, layers 0-3: state PCC >= 0.9987 for every head, but the PER-HEAD amplitude differs by -3.5 .. +4 % in both signs (chunked bf16 prefill vs
    # the fp32 token-by-token decode state; the aggregate gain is dominated by the one or two heads with the largest state norm: 0.983 on layer 0 device 1), so the
    # state gain window is +-3 %; follow-ups from the prefilled state are token-identical.
    "gdn_state": Tol(0.99, gain=(0.97, 1.03)),
    "gdn_conv_ring": Tol(0.995),
    "qsa_kv_rows": Tol(0.99),
    "qsa_index_keys": Tol(0.995),
    "qsa_index_ring": Tol(0.99),
    "ple_ring": Tol(0.999),
    "r_head_tap": Tol(0.995),
}


# 40-layer ring NON-REGRESSION table (a tripwire, not a quality gate: decode-equality and the GSM8K gate are the quality metrics).  Extremes of every 40-layer ring run so
# far (n = 40 .. 8K, 1-4 users, stock + unified experts, g-offset on and off), deep-layer GDN state / conv ring carry the known stock-scan offset (D-67: TF32 truncation of the
# scan state + an unexplained extra loss):  gdn_state PCC >= 0.953, gain 0.910 .. 1.054 | conv ring 0.972, 0.967 .. 1.022 | qsa_kv_rows 0.982, 0.983 | qsa_index_keys 0.996 |
# qsa_index_ring 0.980, 0.965 .. 1.023 | r_head_tap 0.984, 0.989 .. 1.022 | ple_ring 1.0.  Each bound below sits ~0.01 PCC / ~0.015 gain outside those extremes.
TOLERANCES_RING40 = {
    "gdn_state": Tol(0.94, gain=(0.89, 1.07)),
    "gdn_conv_ring": Tol(0.96, gain=(0.95, 1.04)),
    "qsa_kv_rows": Tol(0.97, gain=(0.97, 1.03)),
    "qsa_index_keys": Tol(0.99),
    "qsa_index_ring": Tol(0.97, gain=(0.95, 1.04)),
    "ple_ring": Tol(0.999),
    "r_head_tap": Tol(0.975, gain=(0.975, 1.035)),
}
PROFILES = {"pair4": TOLERANCES, "ring40": TOLERANCES_RING40}


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    if torch.equal(a, b):
        return 1.0
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 0.0


def gain(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    d = float(b @ b)
    return float(a @ b) / d if d > 0 else 1.0


# ---------------------------------------------------------------------------------------------------------------- extraction
def _lane(t: torch.Tensor, rows_axis: int, lane: int) -> torch.Tensor:
    return t.select(rows_axis, lane)


def ring_rows(slots: list[torch.Tensor], n: int, lane: int, ring: int, count: int) -> torch.Tensor:
    """Rows of tokens n-count..n-1 from ``ring`` slots ``[.., rows, W]`` (slot t % ring holds token t); tokens < 0 are the zero row of a fresh sequence."""
    out = []
    for t in range(n - count, n):
        if t < 0:
            out.append(torch.zeros_like(slots[0].reshape(-1, slots[0].shape[-1])[lane]))
        else:
            out.append(slots[t % ring].reshape(-1, slots[t % ring].shape[-1])[lane])
    return torch.stack(out).float()


def ring_rows_roles(slots: list[torch.Tensor], lane: int) -> torch.Tensor:
    """V2 (per-user advance) conv ring: the roles ``ring[0..2]`` ARE the rows of tokens n-3, n-2, n-1 at a round boundary (no rotation), see ``GdnShard.enable_v2``."""
    return torch.stack([slots[j].reshape(-1, slots[j].shape[-1])[lane] for j in range(CONV_HALO)]).float()


def qsa_pool_users(model, read: Callable) -> int | None:
    """Pool users of the QSA chain as allocated (dim 1 of the kv pool of the first QSA layer): 16 (plain B = 32), 8 (V2, ``users // 4`` per pair) or the live users per pair (K-split pool)."""
    for layer in model.layers:
        if layer.kind != "gdn":
            if (
                getattr(layer.mix, "paged", None) is not None
            ):  # the paged KV pool is [1, 1, pages * 128, W]: dim 1 is not the users (the index slab / ring still have ``PagedKV.pool_users``)
                return layer.mix.paged.pool_users
            return int(ksp.strip_ones(read(layer.mix.chain.kv, 0)).shape[1])
    return None


def snapshot(
    model, lane: int, n: int, read: Callable, devices: int = 4, qusers: int = 16, p3: bool = True, *, v2: bool = False, pool_users: int | None = None
) -> dict:  # fmt: skip
    """The checklist items of ONE lane of a decode ``Qwen4Model`` (see the module docstring).  ``model.layers[i]`` are ``ConverterLayer``s
    (``.kind``, ``.mix``), ``model.parts.ple`` the PLE block (ring mode), ``model.R_head`` the tap, ``model.parts.ple_host`` the host contexts.

    ``v2`` (WP0b, an ``MtpV2Model`` build, state at a round boundary): ``qusers`` = users PER PAIR (B / 2, ``users_of_pair``), ``pool_users`` = the pool slots as allocated (None = ``qusers``,
    ``qsa_pool_users``); the GDN conv ring is role-keyed (``ring[0..2]`` = tokens n-3 .. n-1); the PLE ring is ``model.ple_lane.ring`` [9,4,32,2048] (slot t mod 9); ``position`` = n
    (the V2 model keeps no position counter).
    """
    snap: dict = {}
    pair, qslot = lane // qusers, lane % qusers
    pu = qusers if pool_users is None else pool_users
    for li, layer in zip(model.layer_ids, model.layers):
        for d in range(devices):
            if layer.kind == "gdn":
                s = layer.mix
                raw = read(
                    s.state, d
                ).float()  # p3: head-major [8, rows, 128, 128]; otherwise lane-major [rows, 8, 128, 128]
                snap[f"gdn_state[{li}]@{d}"] = (
                    raw.reshape(8, -1, 128, 128)[:, lane] if p3 else raw.reshape(-1, 8, 128, 128)[lane]
                ).clone()
                slots = [read(x, d) for x in s.ring]
                snap[f"gdn_conv_ring[{li}]@{d}"] = (
                    ring_rows_roles(slots, lane) if v2 else ring_rows(slots, n, lane, GDN_RING, CONV_HALO)
                )
            else:
                if d // 2 != pair:  # this chip serves the other pair's users
                    continue
                ch = layer.mix.chain
                kv = ksp.strip_ones(
                    read(ch.kv, d)
                )  # [1, pool users, ctx, 2hd] (the K-split pool's ones columns dropped)
                paged = getattr(layer.mix, "paged", None)
                if paged is None:
                    snap[f"qsa_kv_rows[{li}]@{d}"] = kv.reshape(pu, -1, kv.shape[-1])[qslot, :n].float()
                else:  # the lane's rows [0, n) are scattered over its pages: the pair's row map (strict: a position without a page raises)
                    rows = torch.from_numpy(paged.rowmaps[d // 2].rows(qslot, np.arange(n)))
                    snap[f"qsa_kv_rows[{li}]@{d}"] = kv.reshape(-1, kv.shape[-1])[rows].float()
                idx = read(ch.idx, d)  # [pool users, 1, blocks, 128]
                pidx = getattr(ch, "pidx", None)
                if pidx is None:
                    snap[f"qsa_index_keys[{li}]@{d}"] = idx.reshape(pu, -1, idx.shape[-1])[
                        qslot, : n // INDEX_RATIO
                    ].float()
                else:  # QWEN4_PAGED_IDX: ``ch.idx`` is the pool [pages, 1, 32, 128] addressed by the KV page id; the lane's keys are read through the owner pair's page row (strict: an unmapped block raises)
                    snap[f"qsa_index_keys[{li}]@{d}"] = pidx.read_keys(idx, d // 2, qslot, n // INDEX_RATIO)
                ring = read(ch.ring, d)  # [1, pool users, 32, 128]
                if getattr(
                    ch, "ring_pos", False
                ):  # K2: [1, 16 snapshot groups x pool users, 32, 128], group g of user u at g * pool + u: the ring AFTER position n - 1
                    snap[f"qsa_index_ring[{li}]@{d}"] = ring.reshape(-1, pu, ring.shape[-2], ring.shape[-1])[
                        (n - 1) % 16
                    ][qslot].float()
                else:
                    snap[f"qsa_index_ring[{li}]@{d}"] = ring.reshape(pu, -1, ring.shape[-1])[qslot].float()
    ple = getattr(model.parts, "ple", None)
    lane_ring = getattr(model, "ple_lane", None) if v2 else None
    for d in range(devices):
        if lane_ring is not None:
            ring9 = read(
                lane_ring.ring, d
            )  # [9,4,32,2048]: slot t mod 9 = the normalized conv row of token t (per-lane slot, V2)
            slots = [ring9[s : s + 1] for s in range(PLE_SLOTS)]
            rows = [
                torch.zeros(4, 2048) if t < 0 else slots[t % PLE_SLOTS].reshape(4, -1, 2048)[:, lane].float()
                for t in range(n - PLE_SLOTS, n)
            ]
            snap[f"ple_ring@{d}"] = torch.stack(rows)
        elif ple is not None and getattr(ple, "slots", None):
            slots = [read(x, d) for x in ple.slots]  # each [1,4,32,2048]
            rows = [
                torch.zeros(4, 2048) if t < 0 else slots[t % PLE_SLOTS].reshape(4, -1, 2048)[:, lane].float()
                for t in range(n - PLE_SLOTS, n)
            ]
            snap[f"ple_ring@{d}"] = torch.stack(rows)
        tap = getattr(model, "R_head", None)
        if tap is not None:
            snap[f"r_head_tap@{d}"] = read(tap, d).float().reshape(4, -1, 2048)[:, lane]
    host = getattr(model.parts, "ple_host", None)
    if host is not None:
        snap["ple_host_tail"] = host.contexts[lane].copy()
    snap["position"] = n if v2 else int(model.pos)
    return snap


def nonowner_max_abs(
    model, lane: int, read: Callable, devices: int = 4, qusers: int = 16, owners: Callable | None = None, pool_users: int | None = None
) -> dict:  # fmt: skip
    """Largest |value| in the QSA pool slot (kv / idx / ring) of ``lane % qusers`` on every device that must NOT hold the lane's pool (``owners(d)`` False;
    default: the chips of the other pair).  After ``reset_state`` + a masked SP4 prefill all of them are exactly 0."""
    owners = owners or (lambda d: d // 2 == lane // qusers)
    qslot, out, pu = lane % qusers, {}, (qusers if pool_users is None else pool_users)
    for li, layer in zip(model.layer_ids, model.layers):
        if layer.kind == "gdn":
            continue
        ch = layer.mix.chain
        if getattr(layer.mix, "paged", None) is not None:
            raise NotImplementedError(
                "nonowner_max_abs reads the lane's pool SLOT of the other pair, which a paged pool does not have: the paged check is the page canary (zero page, draft pages, free pages unchanged: P1 window G3)"
            )
        for d in range(devices):
            if owners(d):
                continue
            for name, t in (("kv", ch.kv), ("idx", ch.idx), ("ring", ch.ring)):
                if name == "ring" and getattr(ch, "ring_pos", False):  # K2: every snapshot group of the lane's slot
                    x = read(t, d).float().reshape(-1, pu, t.shape[-2] * t.shape[-1])[:, qslot]
                else:
                    x = ksp.strip_ones(read(t, d)).float().reshape(pu, -1)[qslot]
                out[f"{name}[{li}]@{d}"] = float(x.abs().max())
    return out


# ---------------------------------------------------------------------------------------------------------------- comparison
def _item(key: str) -> str:
    return key.split("[")[0].split("@")[0]


def compare(prefill: dict, oracle: dict, tolerances: dict | None = None) -> dict:
    """Per-key report ``{key: dict(pcc, gain, max_abs, ok, tol)}`` plus ``missing`` / ``extra`` key lists and the host-value checks."""
    tol = TOLERANCES if tolerances is None else tolerances
    rep, miss = {}, sorted(set(oracle) - set(prefill))
    for k in sorted(set(prefill) & set(oracle)):
        a, b = prefill[k], oracle[k]
        item = _item(k)
        if item in ("ple_host_tail", "position", "first_token"):
            eq = bool((a == b).all()) if hasattr(a, "all") else a == b
            rep[k] = dict(ok=eq, equal=eq)
            continue
        t = tol.get(item)
        if t is None:
            raise KeyError(f"no tolerance for {item}")
        if a.shape != b.shape:
            rep[k] = dict(ok=False, shape=(tuple(a.shape), tuple(b.shape)))
            continue
        p, g = pcc(a, b), gain(a, b)
        rep[k] = dict(
            pcc=p,
            gain=g,
            max_abs=float((a.float() - b.float()).abs().max()),
            ok=bool(p >= t.pcc and t.gain[0] <= g <= t.gain[1] and torch.isfinite(a.float()).all()),
            tol=t.pcc,
        )
    return dict(items=rep, missing=miss, extra=sorted(set(prefill) - set(oracle)))


def ok(report: dict) -> bool:
    return not report["missing"] and all(v["ok"] for v in report["items"].values())


def gain_skew(report: dict, kind: str) -> dict:
    """The <a,b>/<b,b> gain of every item of ``kind`` (per layer, per device) and its one-sidedness: gains that are ALL below (or all above) 1 would be a scale
    error hiding inside the gain window; scatter of both signs is rounding noise.  ``worst`` = per layer the gain farthest from 1.
    """
    per: dict = {}
    for k, v in report["items"].items():
        if _item(k) == kind and "gain" in v:
            per.setdefault(k.split("[")[1].split("]")[0], []).append(round(v["gain"], 4))
    gains = [g for gs in per.values() for g in gs]
    return dict(
        n=len(gains),
        below_1=sum(g < 1 for g in gains),
        above_1=sum(g > 1 for g in gains),
        mean=round(sum(gains) / len(gains), 4) if gains else None,
        worst={li: max(gs, key=lambda g: abs(g - 1)) for li, gs in per.items()},
    )


def summary(report: dict) -> dict:
    """Worst PCC / gain deviation per item kind, the failing keys, and the missing keys (one JSON line)."""
    kinds: dict = {}
    for k, v in report["items"].items():
        s = kinds.setdefault(_item(k), dict(n=0, min_pcc=1.0, worst_gain=1.0, fail=[]))
        s["n"] += 1
        if "pcc" in v:
            s["min_pcc"] = min(s["min_pcc"], v["pcc"])
            if abs(v["gain"] - 1) > abs(s["worst_gain"] - 1):
                s["worst_gain"] = v["gain"]
        if not v["ok"]:
            s["fail"].append(k)
    return dict(ok=ok(report), kinds=kinds, missing=report["missing"])


def expected_keys(
    layer_types, layer_ids, devices: int, lane: int, qusers: int = 16, with_ple: bool = True, with_tap: bool = True
) -> set[str]:
    """The keys a complete snapshot must have (the checklist as keys): CPU-testable completeness of ``snapshot``."""
    from models.demos.blackhole.qwen4_35b_a3b.config import LINEAR

    keys = {"position", "ple_host_tail"} if with_ple else {"position"}
    for li in layer_ids:
        for d in range(devices):
            if layer_types[li] == LINEAR:
                keys |= {f"gdn_state[{li}]@{d}", f"gdn_conv_ring[{li}]@{d}"}
            elif d // 2 == lane // qusers:
                keys |= {f"qsa_kv_rows[{li}]@{d}", f"qsa_index_keys[{li}]@{d}", f"qsa_index_ring[{li}]@{d}"}
    for d in range(devices):
        if with_ple:
            keys.add(f"ple_ring@{d}")
        if with_tap:
            keys.add(f"r_head_tap@{d}")
    return keys
