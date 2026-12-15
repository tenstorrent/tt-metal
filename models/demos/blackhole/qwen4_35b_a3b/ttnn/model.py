# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-MODEL: the Qwen4-35B-A3B decode model of the TP4 design, assembled from merged parts (no kernels, no sync code of its own).

    step(token_ids, positions) =
        embedding -> [ per layer:  HC-attn read -> (norm inside) -> mixer (GDN | QSA) -> ALLREDUCE -> HC-attn write
                                   HC-mlp read  -> MoE (router + shared + routed)     -> ALLREDUCE -> HC-mlp write ]
                  (+ PLE injection before layer ``cfg.ple_layers`` = 1)  -> final mixer -> LM head shard -> greedy tail
                  -> CANDIDATE GATHER -> resolve (global token ids)

THE ONLY RING-DEPENDENT SEAMS are ``Hooks.allreduce`` (80 per step) and ``Hooks.candidate_gather`` (1 per step); everything else is per-chip.
  * ``Hooks()``           single-chip slice mode: identity (the partial stays this chip's partial).
  * ``RingHooks(axis)``   ring mode: ``ttnn.all_reduce`` / ``ttnn.all_gather`` on a 1x4 FABRIC_1D_RING mesh (written, NOT TESTED: chip 1 is wedged).
  * ``lockstep_step``     host-summation harness: K slice models (chip slices 0..K-1 of the converter files) on ONE chip advance
                          together; at every seam the K partials are summed on the host (bf16, like the reduced tensor) and handed back,
                          candidates are concatenated (the all_gather). Eager only (a host sum cannot be traced).

The step body is a generator that yields a ``Seam`` at each hook point, so the traced/ring path (the hook is a device op inside the trace) and
the lockstep path (the hook is a host barrier across K models) share one body.

Trace plan (``ModelOptions.split_trace``): the host PLE lookup needs the token of THIS step, so the step is cut at the PLE layer into
    A = embedding + layers [0, ple)        trace variants by GDN conv-ring phase  pos mod 4   (all 32 lanes must share the position)
    P = PLE injection                      variants by PLE ring phase             pos mod 9
    B = layers [ple, N) + final mixer + head + tail   variants by pos mod 4
= 4 + 9 + 4 = 17 traces; the host n-gram lookup (0.3-0.5 ms) runs while A executes. ``split_trace=False``: ONE trace per (pos mod 4, pos mod 9)
= 36 variants, rows uploaded before the replay. Each variant is run eagerly once (compile; that call is a real step), then captured, then replayed.
RULE: every persistent buffer is allocated before the first capture (no persistent allocation between a capture and its replays).

Layers are built by ONE factory (``layer_factory(spec) -> DeviceLayer``; default ``model_build.default_layer_factory``, b4-layer0's pieces). The
``DeviceLayer`` contract (methods only, so a fake layer tests the model on the host):

    kind: 'gdn' | 'qsa'
    hc_read(which, R) -> (block, coef)          which = 'attn' | 'mlp'; R [1,4,32,2048] bf16 TILE
    mixer(block, ctx) -> partial                GDN/QSA body incl. its projections; partial [1,1,32,2048] bf16 (pre all-reduce)
    moe(block, ctx) -> partial                  router + shared + routed experts; partial [1,1,32,2048] bf16 (pre all-reduce)
    hc_write(which, reduced, R, coef) -> R'     R' [1,4,32,2048]
    set_position(pos)                           per-step host inputs written in place BEFORE the replay (QSA rows / masks; GDN: no-op)
    reset()                                     zero this layer's state (new batch)
``ctx`` = ``StepCtx(pos, gdn_phase = pos mod 4, ple_phase = pos mod 9, layer)``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Generator, Sequence

import torch

from models.demos.blackhole.qwen4_35b_a3b.config import LINEAR, Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.ttnn import page_cache, reset_fast
from models.demos.blackhole.qwen4_35b_a3b.ttnn.bconfig import pair_users
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import chunk_plan, wide_plan
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_chain import HcChain

USERS = 32  # one tile row of decode users
PAGED_IDX_ENV_NAME = "QWEN4_PAGED_IDX"  # == paged_idx.ENV (a test pins it; model.py imports paged_idx lazily)


# ------------------------------------------------------------------------------------------------ options, positions, stages
def _live_default() -> int:
    """``QWEN4_B``: number of live users B (1..``USERS``); default = every lane live = today's B=32 behaviour."""
    return int(os.environ.get("QWEN4_B", USERS))


# D-148: the levers whose ring window (v2_0645, S1) was bit-identical to the plain-ring reference are ON by default through ``ModelOptions.best()`` and the demo (the demo / server path); the raw class
# defaults, every test and every other script stay OFF.  Each is overridable to 0 by its env var.  K-split (``QWEN4_QSA_KSPLIT``) is NOT in the set: it is not bit-identical (it is a separate D-274 default at B = 4 in the V2 ring round, ``STACK_LEVERS``).
LEVER_DEFAULTS = (
    ("QWEN4_GDN_SNAPOUT", "1"),
    ("QWEN4_GDN_COMMIT", "1"),
    ("QWEN4_GDN_DEPTH_IN_ITEMS", "1"),
    ("QWEN4_GDN_OUTLINE", "2"),
    ("QWEN4_GDN_TAPS_PACKED", "1"),
    ("QWEN4_QSA_TAILFUSE", "1"),
    ("QWEN4_HC_GATE_ROWS", "1"),
    ("QWEN4_MF_DEAD_FOLD", "1"),
    (
        "QWEN4_V2_READ0",
        "8",
    ),  # D-162: the V2 verdict / draft rows come from device 0 only; the 4-device identity check runs on rounds 0..2, every 8th round and at the end of generate (mismatch aborts)
)
K1_LEVERS = frozenset(
    {"QWEN4_GDN_SNAPOUT", "QWEN4_GDN_COMMIT", "QWEN4_HC_GATE_ROWS", "QWEN4_MF_DEAD_FOLD", "QWEN4_V2_READ0"}
)  # the k = 1 round's levers (``QWEN4_MTP_K`` 2 | 3 is a different round: left alone)
# D-151: HC read absorb + R in L1 (F-HC; bit-identical) only for the batches whose L1 margin passes the 8,192 B rule: B <= 16 (136,256 / 70,720 B with DEPTH_IN_ITEMS, rung 0), NOT B = 32 (5,184 B).
HC_LEVERS = (("QWEN4_HC_ABSORB", "1"), ("QWEN4_HC_R_L1", "1"))
HC_LEVER_NAMES = tuple(n for n, _ in HC_LEVERS)
HC_MAX_LIVE = 16
# D-226: the V2 round's absorbed HC chain (``QWEN4_V2_ABSORB``: the HC writes ride on the next HC read, ``hc_chain.HcChain``) is ON by default for 2 <= B <= 16 at k = 1 only: D-85 M4 / M8 +299 / +291 us (gate 230),
# G1' bit-equal at B = 4 / 8 / 16 (traced L40, four draft variants), pre-capture canary intact, L1 margin 231,424 B (need 8,192).  B = 1 (no V2 round) and B = 32 (the HC pair is off there) stay as they were.
V2_ABSORB_LEVER = ("QWEN4_V2_ABSORB", "1")
V2_ABSORB_LIVE = (2, HC_MAX_LIVE)
# D-245: the QSA chain's pool / lanes = the LIVE users of the pair (``QWEN4_QSA_LIVE_LANES``, ``QsaShard.chain_users``; bit-identical, tokens equal in every ABBA cell) is ON by default for the V2 round only (``v2=True``),
# 2 <= B <= 16 at k = 1: D-85 ABBA B = 4 +168 us (estimate 105, gate 52), B = 8 +111 us (estimate 70, gate 35), tokens equal; at B = 16 every lane is live so the flag changes no program (host test), plain decode has no silicon evidence.
QSA_LL_LEVER = ("QWEN4_QSA_LIVE_LANES", "1")
QSA_LL_LIVE = (2, HC_MAX_LIVE)
# D-274: K-split (K = 8 from the lane table, sink X = 50) + the K2a stream pair (rows <= 8) are ON by default for B = 4 in the V2 ring round at k = 1, the configuration the GSM8K relative gate (D-254; 1319 questions, both arms
# the same 381 batches) covered: strict +1.14 pt CI [-1.29, +3.57], flexible -0.45 pt CI [-2.58, +1.67], McNemar p 0.39 / 0.72, OFF repeat bit-equal.  Not bit-identical to the old default (the tokens diverge from the stock ones), so the
# reverse switches are ``QWEN4_QSA_KSPLIT=0`` / ``QWEN4_MOE_STREAM=0`` (an explicit value, 0 included, always wins).  Every other B keeps K-split and the stream OFF (opt-in: B = 8 / 16 need their own relative gate; the stream
# path runs rows <= 8 only), the slice mode (no ring) and plain decode are untouched, K1 (``QWEN4_QSA_ONE_INDEX``) stays opt-in.  ``QWEN4_STREAM_CACHE`` (default on) is the stream weights' build cache, 0 = the legacy conversion.
STACK_LEVERS = (("QWEN4_QSA_KSPLIT", "1"), ("QWEN4_QSA_KSPLIT_X", "50"), ("QWEN4_MOE_STREAM", "1"))
STACK_LIVE = 4
STACK_NOTE = (
    "  [D-274: K-split (K = 8, X = 50) + K2a stream experts are ON by default at B = 4 in the V2 ring round (D-254 gate PASS); "
    "QWEN4_QSA_KSPLIT=0 / QWEN4_MOE_STREAM=0 turn them off, QWEN4_STREAM_CACHE=0 = the legacy stream-weight conversion]"
)
# D-292 / D-294: F1 (``QWEN4_GDN_FILL_UNROLL``: the gdn_step reader's fill loops store 16 words per pass; reader only, bit-identical) is ON by default for B = 4 and B = 8 in the V2 ring round at k = 1, the configuration of the
# D-292 model-level window: round -305 / -309 us at B = 4 / 8 (both ABBA pairs), tokens bit-equal ON vs OFF, G tracker max_buffers 5, canary margin 231,424 B.  B = 16 was NOT PASS (pair wall +268 us), so it stays opt-in, as do plain
# decode, the slice mode (no ring) and k = 2 | 3.  The reverse switch is ``QWEN4_GDN_FILL_UNROLL=0`` (an explicit value, 0 included, always wins).
F1_LEVER = ("QWEN4_GDN_FILL_UNROLL", "1")
F1_LIVE = (4, 8)
F1_NOTE = (
    "  [D-292/D-294: F1 (gdn_step reader fill unroll x16, bit-identical) is ON by default at B = 4 / 8 in the V2 ring round; "
    "QWEN4_GDN_FILL_UNROLL=0 turns it off, B = 16 / plain decode / slice mode / k >= 2 keep it opt-in]"
)
# D-310: U1 (``QWEN4_PLE_TAP_L1``: the 4.7 MB ``multiply`` output of ``PleLaneRing.tap`` in L1 instead of DRAM; placement only, no value changes) is ON by default for B = 4, 8 and 16 in the V2 ring round at k = 1.  Evidence: the D-310
# U1 window (B = 4 and 16, both ABBA pairs): P-trace -95.1 / -95.2 us (B = 4) and -96.1 / -96.2 us (B = 16), tokens bit-equal ON vs OFF, G tracker max_buffers 5, no L1 buffer allocated after a capture, canary margins 231,424 B
# (B <= 8, GDN CB end 642,048 B) / 165,888 B (B = 16, GDN CB end 707,584 B); B = 8 is bracketed by the two PASS cells (the mechanism and the 43,008 B transient per bank are flat in B, the margin at B = 8 equals B = 4's).  B = 2, plain decode,
# the slice mode (no ring), every other B and k = 2 | 3 (``PleLaneRingK`` never reads the flag) stay as before.  The reverse switch is ``QWEN4_PLE_TAP_L1=0`` (an explicit value, 0 included, always wins).
U1_LEVER = ("QWEN4_PLE_TAP_L1", "1")
U1_LIVE = (4, 8, 16)
U1_NOTE = (
    "  [D-310: U1 (PleLaneRing.tap product in L1, placement only) is ON by default at B = 4 / 8 / 16 in the V2 ring round at k = 1; "
    "QWEN4_PLE_TAP_L1=0 turns it off, B = 2 / plain decode / slice mode / k >= 2 keep DRAM]"
)
# D-318 / D-325: the device-side verdict advance (``QWEN4_VERDICT_ADVANCE`` = 2: P1 advances acc / next ids / positions / the PLE write mask 1 and P2 builds the 7 PLE masks + 8 QSA lane tables, inside the commit trace; fused/verdict_advance) is ON by default
# for the V2 ring round at k = 1 at the batch sizes of ``VA_LIVE``: the S2 silicon windows on the va2 tip 3d419b75bc2 (run_va_1208_0310Z, B = 4: tokens bit-equal flag on vs off, the per-round CHECK green on all 4 shards, [wall] saving 0.64-0.66 ms in both ABBA
# pairs, tracker max_buffers 5, canary margins unchanged; run_va_1208_0327Z, B = 8: all four D-290 gates PASS, [wall] saving 0.66 ms or more, tokens bit-equal; run_va_1208_0402Z, B = 16, the repeat on an idle host: all four gates PASS, [wall] saving 0.664 / 0.747 ms,
# accept_masks 0.109 / 0.113 ms flag off -> 0.032 / 0.031 ms flag on, tokens bit-equal, tracker 5; the first B = 16 run failed gate (3) with a foreign 100 % CPU process on the host and is superseded).  ``VA_LIVE`` is ONE constant (the B set is the
# coordinator's ruling per measured B; ``QWEN4_VERDICT_ADVANCE=2`` explicit at any other B in 1..16 still works).  Everything else keeps the host path: B outside ``VA_LIVE`` (2, 3, 5..7, 9..15, 24, 32), plain decode, the slice mode (no ring), k = 2 | 3.
# The reverse switch is ``QWEN4_VERDICT_ADVANCE=0`` (an explicit value, 0 | 1 | 2, always wins).  ``QWEN4_VERDICT_ADVANCE_STRICT`` and ``_CHECK`` (the gate-cell
# switches: a refusal raises / every round read back) are NEVER defaulted.  A configuration the device programs do not reproduce (``MtpV2Model.va_refusals``: a draft_hook, a mutation knob, K5, K1, GDN commit off, ...) falls back to the host
# path with a warning, exactly as flag 0 runs.
VA_LEVER = ("QWEN4_VERDICT_ADVANCE", "2")
VA_LIVE = (4, 8, 16)
VA_NOTE = (
    "  [D-318 / D-325: verdict advance (level 2: acc / ids / positions / PLE masks / QSA tables written by the commit trace, tokens bit-equal) is ON by default at B = "
    + " / ".join(str(b) for b in VA_LIVE)
    + " in the V2 ring round at k = 1; QWEN4_VERDICT_ADVANCE=0 turns it off, unsupported modes (draft_hook, mutation knobs, K5, K1, GDN commit off) fall back to the host path with a warning, "
    "STRICT / CHECK are never defaulted]"
)
_PRINTED: set = set()


def apply_lever_defaults(live: int | None = None, v2: bool = False, ring: bool = False) -> tuple:
    """``os.environ.setdefault`` of ``LEVER_DEFAULTS`` (an explicit value, 0 included, always wins), plus ``HC_LEVERS`` when the live batch ``live`` (default env ``QWEN4_B``, else 32) is <= 16 and
    ``QWEN4_GDN_DEPTH_IN_ITEMS`` is on (R in L1 needs the freed state-in CBs).  ``v2`` (the MTP V2 round: the demo's ``--mtp`` ring, ``best(mtp_lanes=True)``) also sets ``QWEN4_QSA_LIVE_LANES`` for 2 <= B <= 16 at k = 1 (D-245).  Skipped: the k = 1 levers when ``QWEN4_MTP_K`` is 2 | 3, ``QWEN4_GDN_TAPS_PACKED`` when the p3 preset is off
    (``QWEN4_GDN_P3=0``: packed taps need it).  ``v2`` + ``ring`` (the demo's ``--mtp --ring`` / ``ModelOptions(ring_devices > 1)``) at B = 4, k = 1 also set ``STACK_LEVERS`` (K-split X = 50 + the K2a stream, D-274), and ``v2`` + ``ring`` at B = 4 | 8, k = 1 set ``F1_LEVER`` (the gdn_step fill unroll, D-292 / D-294; ``QWEN4_GDN_FILL_UNROLL=0`` opts out), and ``v2`` + ``ring`` at B = 4 | 8 | 16, k = 1 set ``U1_LEVER`` (the PLE tap product in L1, D-310; ``QWEN4_PLE_TAP_L1=0`` opts out), and ``v2`` + ``ring`` at B in ``VA_LIVE``, k = 1 set ``VA_LEVER`` (the device-side verdict advance level 2, D-318; ``QWEN4_VERDICT_ADVANCE=0`` opts out; STRICT / CHECK never).  ``QWEN4_V2_ABSORB`` (``V2_ABSORB_LEVER``): only for 2 <= B <= 16 at k = 1 with DEPTH_IN_ITEMS on (D-226; B = 1 and B = 32 unchanged).  Idempotent; call before the model is built (the demo does, ``ModelOptions.best()`` does).  Prints the on-set once per process; returns it.
    """
    env = os.environ
    live = int(env.get("QWEN4_B", USERS)) if live is None else int(live)
    wide_plan.apply_env(
        env
    )  # K-H: QWEN4_WIDE / QWEN4_DFL_K -> QWEN4_WIDE + QWEN4_QSA_INDEX_K2=1 (K-D audit F1); {} and no change without the flag
    chunk_plan.apply_env(
        env
    )  # K-A (D-722): QWEN4_WIDE_GDN=chunk -> the chunked kernel's environment contract (DEPTH_OUT 1, packed taps, OPT 127, F1 ...); {} and no change without the flag
    k1 = env.get("QWEN4_MTP_K", "1") == "1" and not wide_plan.active(env)
    for name, value in LEVER_DEFAULTS:
        if (name in K1_LEVERS and not k1) or (name == "QWEN4_GDN_TAPS_PACKED" and env.get("QWEN4_GDN_P3", "1") != "1"):
            continue
        if name == "QWEN4_QSA_TAILFUSE" and env.get(PAGED_IDX_ENV_NAME) == "1":
            continue  # IDX (paged_idx.ENV): the fused tail program has no tile_ids writer, so the lever default is not applied under the flag (an explicit TAILFUSE=1 is refused by paged_idx.check_options)
        env.setdefault(name, value)
    depth = env.get("QWEN4_GDN_DEPTH_IN_ITEMS") == "1"
    if live <= HC_MAX_LIVE and depth:
        for name, value in HC_LEVERS:
            env.setdefault(name, value)
    if k1 and depth and V2_ABSORB_LIVE[0] <= live <= V2_ABSORB_LIVE[1]:
        env.setdefault(*V2_ABSORB_LEVER)
    if v2 and k1 and QSA_LL_LIVE[0] <= live <= QSA_LL_LIVE[1]:
        env.setdefault(*QSA_LL_LEVER)
    stack = v2 and ring and k1 and live == STACK_LIVE  # D-274: the gated configuration only
    if stack:
        for name, value in STACK_LEVERS:
            env.setdefault(name, value)
    f1 = (
        v2 and ring and k1 and live in F1_LIVE
    )  # D-292 / D-294: the tested configuration only (B = 4 and 8; not 5..7, not 16)
    if f1:
        env.setdefault(*F1_LEVER)
    u1 = (
        v2 and ring and k1 and live in U1_LIVE
    )  # D-310: the measured configuration only (B = 4 / 16 measured, 8 bracketed; not 2, not 5..7, not 9..15)
    if u1:
        env.setdefault(*U1_LEVER)
    va = (
        v2 and ring and k1 and live in VA_LIVE
    )  # D-318: the measured B set only (VA_LIVE); the model refuses (host path) what the device programs do not reproduce
    if va:
        env.setdefault(*VA_LEVER)
    on = tuple(
        f"{n}={env[n]}"
        for n, _ in (
            *LEVER_DEFAULTS,
            *HC_LEVERS,
            V2_ABSORB_LEVER,
            QSA_LL_LEVER,
            *STACK_LEVERS,
            F1_LEVER,
            U1_LEVER,
            VA_LEVER,
        )
        if env.get(n, "0") != "0"
    )
    f1_note = f1 and env.get(F1_LEVER[0], "0") != "0"
    u1_note = u1 and env.get(U1_LEVER[0], "0") != "0"
    va_note = va and env.get(VA_LEVER[0], "0") != "0"
    key = (live, on, stack, f1_note, u1_note, va_note)
    if key not in _PRINTED:
        _PRINTED.add(key)
        note = (
            (
                "  [HC_ABSORB / HC_R_L1: plain decode; on the MTP V2 round they act through QWEN4_V2_ABSORB (default on for 2 <= B <= 16 at k = 1, D-226)]"
                if any(n.startswith("QWEN4_HC_") and n.split("=")[0] in HC_LEVER_NAMES for n in on)
                else ""
            )
            + (STACK_NOTE if stack else "")
            + (F1_NOTE if f1_note else "")
            + (U1_NOTE if u1_note else "")
            + (VA_NOTE if va_note else "")
        )
        print(f"levers on (B={live}, D-148/D-151; env NAME=0 opts out): {' '.join(on) or 'none'}{note}", flush=True)
    return on


@dataclass
class ModelOptions:
    users: int = USERS  # rows of the carrier tile (the residual / every kernel is 32 rows wide)
    live: int = field(
        default_factory=_live_default
    )  # B live users (rows 0..B-1, the rest dead rows fed token 0): GDN state / ring / gdn_step lanes = B, QSA lanes beyond B masked to zero
    context: int = 8192  # QSA KV capacity per user = context + 128 (ttnn/state.py)
    split_trace: bool = True  # A | P | B traces (17 variants) vs one trace per (pos mod 4, pos mod 9) (36)
    use_trace: bool = True
    warm_calls: int = 1  # eager calls of a variant before it is captured (the first one is a real step)
    mixer: str = "p1"  # final mixer variant of embedding_head (MIXER_P0 | MIXER_P1)
    ple_wdtype: str = "bf16"
    lm_dtype: str = "bf8"
    trace_blocking_replay: bool = False
    share_qsa_inputs: bool = (
        True  # the 10 QSA layers of a chip alias ONE set of position-dependent step inputs (written once per step)
    )
    # ---- B5-HOSTGAP levers (all default off: the shipped step is unchanged) --------------------------------------------------------
    early_positions: bool = False  # enqueue the position-dependent inputs of step n+1 right after the launches of step n, before the token read
    device_feed: bool = False  # stage A embeds from the device ``token_row`` (resolve of the previous step, or a host write) instead of ``ids4``
    ple_mode: str = "pread"  # host PLE row gather: pread | mmap (ttnn/ple_host.py)
    ple_advise: bool = (
        True  # pread mode: posix_fadvise(WILLNEED) every row first (cold table; ~0.1 ms when the table is resident)
    )
    ple_warm: bool = False  # WP7a: make the whole PLE table page-cache resident before decode (``PleTable.warm``: a cold page is a serial ~0.04-0.4 ms disk read in an mmap gather)
    # ---- B5-RINGLITE: devices of the ring the candidate gather spans (4 = the TP4 design; 2 = the pair run, ttnn/mesh_slices.py) --------
    ring_devices: int = 4
    # ---- WP2b: MTP k=1 with per-user advance: the QSA layers take lane = (user, row) (b2-qsa WP3, 8 users x 2 rows per pair, balanced B / 2 users per pair)
    mtp_lanes: bool = False
    mtp_pair_users: int | None = None  # live users served by the slice's QSA pair: lanes mode default B / 2 (balanced), plain default B (pair 0 takes all)
    # ---- WP4: the converter chips of a multi-device mesh, in device order (None = one slice); the MTP round needs the QSA pair of every device
    mesh_chips: tuple | None = None
    # ---- WP5: the dead rows 2B..31 of the V2 round route like a live row (default moe for B < 16, no-op at B = 16; env QWEN4_V2_DEAD_ROWS = off | ple | moe, ``mtp_v2.DEAD_ROW_MODES``; QWEN4_HC_GATE_ROWS=1 needs ``moe``: ``ple`` raises)
    v2_dead_rows: str = field(default_factory=lambda: os.environ.get("QWEN4_V2_DEAD_ROWS", "moe"))
    # ---- WP6: drafts per round (env QWEN4_MTP_K = 1 | 2 | 3; 1 = the V2 round, bit-identical; >= 2 = ``mtp_vk.MtpVkModel``: k + 1 rows per user, B <= 16 | 10 | 8)
    mtp_k: int = field(
        default_factory=wide_plan.default_mtp_k
    )  # K-H: QWEN4_WIDE / QWEN4_DFL_K = W gives W - 1 (``dfl/wide_plan.py``); unset = the line above, byte for byte
    # ---- F-HC: the HC write of sub-block n is absorbed into the HC read of sub-block n + 1 (one program instead of two; bit-identical; default OFF,
    # env QWEN4_HC_ABSORB=1). The write stays a program at the stage / PLE / head boundaries. Needs a layer with ``hc_read_absorbed``.
    hc_absorb: bool = field(default_factory=lambda: os.environ.get("QWEN4_HC_ABSORB", "0") == "1")
    # ---- F-HC PACK: the GDN / QSA (and, with the R1 packing writer, MoE) partials go to the all-reduce as the packed payload [1,1,32,64 B] (B live users
    # in 2 / 4 / 8 / 16; ``ttnn/fused/ar_pack``); the HC write / absorbed read gather it. Default OFF, env QWEN4_AR_PACK=1. Plain decode only (not the MTP lanes).
    ar_pack: bool = field(default_factory=lambda: os.environ.get("QWEN4_AR_PACK", "0") == "1")
    # ---- P1 (LONG_CONTEXT_PLAN 4.3): the paged KV pool (``paged_kv.PagedKV``; env QWEN4_PAGED_KV=1 builds it, ``paged_kv.from_options``); None = the static slab.  One object for every layer and chip of the build.
    paged: object = field(default=None, repr=False, compare=False)
    # ---- IDX: the paged index pool (``paged_idx.PagedIdx``; env QWEN4_PAGED_IDX=1 builds it, needs ``paged``); None = the static per-lane index slab.  One object for every layer and chip
    pidx: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        wide_plan.check_mtp_k(
            self.mtp_k
        )  # 1 | 2 | 3, or W - 1 of the wide flag (K-H; the production message otherwise)
        w = wide_plan.width_from_env()
        if w is not None and self.mtp_lanes and self.mtp_k == w - 1:
            wide_plan.check_served(
                self.live, w
            )  # (B, W) is a compile target of the frozen contract (iface.SERVED), at option time
        if not 1 <= self.live <= self.users:
            raise ValueError(f"live users B must be in 1..{self.users}, got {self.live}")
        if self.mtp_lanes:
            pair_users(
                self.live, self.mtp_pair_users
            )  # B = 1 / odd B without mtp_pair_users: ValueError here, not a silently dropped user later
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv

        paged_kv.fold_enabled()  # QWEN4_PAGED_FOLD=1 without QWEN4_PAGED_KV=1 refuses HERE, at option time (P5 audit F3), not silently serving the static slab
        if self.paged is None and paged_kv.enabled():
            self.paged = paged_kv.from_options(self)
        if (
            self.paged is not None
        ):  # P1 audit R2 C3: refuse at option time, not at the first round after the multi-minute boot (the shipped lever default is level 2)
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import verdict_advance as va_mod

            if va_mod.level() == 2:
                raise ValueError(
                    f"paged KV needs {va_mod.ENV}=0 or 1: level 2 builds the QSA lane tables on device with static user * ctx rows (no page-table path); export {va_mod.ENV}=0 (the lever default is 2)"
                )
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx

        paged_idx.check_options(
            self
        )  # QWEN4_PAGED_IDX(_V2): every refusal at option time (a no-op with the flags unset)
        if self.pidx is None and paged_idx.enabled():
            self.pidx = paged_idx.PagedIdx(self.paged)

    def pack_users(self) -> int | None:
        """B when the packed all-reduce payload applies (``ar_pack``, B | 16, plain decode), else None."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import ar_pack

        return self.live if self.ar_pack and ar_pack.supported(self.live) and not self.mtp_lanes else None

    @property
    def bconfig(self):
        """b2-tinytile's :class:`BConfig` for the live users (``rows_tile`` / ``dead_rows`` / ``stock_mm_tile``); B in {1, 2, 4, 8, 16, 32} only."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.bconfig import BConfig

        return BConfig(users=self.live)

    @classmethod
    def best(cls, **kw) -> "ModelOptions":
        """The best known single-slice / ring decode config (b5-hostgap + the final validation): ``device_feed`` + ``early_positions`` + ``ple_mode=mmap``
        (bit-identical to the plain step; pair with ``SliceGatherHooks`` or ``RingHooks`` and ``generate(pipelined=True)``). Every field stays
        overridable: by keyword, or by env (``QWEN4_DEVICE_FEED`` / ``QWEN4_EARLY_POSITIONS`` = 0|1, ``QWEN4_PLE_MODE`` = pread|mmap).
        The class defaults stay OFF (lockstep harness, tests with fakes).  Also turns the D-148 lever set on (``LEVER_DEFAULTS``, env ``NAME=0`` opts out).
        """
        import os

        apply_lever_defaults(
            kw.get("live"), v2=bool(kw.get("mtp_lanes")), ring=(kw.get("ring_devices") or 1) > 1
        )  # D-148 / D-151: the bit-identical levers (``LEVER_DEFAULTS``; the HC pair for B <= 16) are on unless their env var says 0
        env = os.environ.get
        kw.setdefault("device_feed", env("QWEN4_DEVICE_FEED", "1") == "1")
        kw.setdefault("early_positions", env("QWEN4_EARLY_POSITIONS", "1") == "1")
        kw.setdefault("ple_mode", env("QWEN4_PLE_MODE", "mmap"))
        kw.setdefault("ple_warm", env("QWEN4_PLE_WARM", "1") == "1")
        return cls(**kw)


@dataclass(frozen=True)
class StepCtx:
    pos: int
    gdn_phase: int  # conv-ring rotation of every GDN layer (pos mod conv kernel)
    ple_phase: int  # PLE ring slot (pos mod 9)
    layer: int = -1


def phases(cfg: Qwen4Config, pos: int) -> StepCtx:
    """The static (per trace variant) phases of position ``pos``: all 32 lanes share ``pos``."""
    if pos < 0:
        raise ValueError(f"negative position {pos}")
    return StepCtx(pos=pos, gdn_phase=pos % cfg.gdn_conv_kernel, ple_phase=pos % cfg.ple_conv_state_len)


def check_positions(positions, users: int, default: int | None = None) -> int:
    """One shared position for the 32 lanes (the GDN conv ring and the PLE ring phase are static per trace)."""
    if positions is None:
        if default is None:
            raise ValueError("positions required")
        return default
    if isinstance(positions, int):
        return positions
    positions = [int(p) for p in positions]
    if len(positions) != users:
        raise ValueError(f"expected {users} positions, got {len(positions)}")
    if len(set(positions)) != 1:
        raise PhaseMisaligned(
            f"lanes at different positions {sorted(set(positions))}: the GDN conv ring (pos mod 4) and the PLE ring (pos mod 9) are static per trace, so all lanes must share the position"
        )
    return positions[0]


class PhaseMisaligned(ValueError):
    pass


@dataclass(frozen=True)
class Stage:
    name: str  # 'A' | 'P' | 'B' | 'ALL'
    layers: tuple[int, ...]  # backbone layer indices run here
    embed: bool
    ple: bool  # PLE injection runs in this stage (as the whole stage 'P', or inline before its layer in 'ALL')
    head: bool
    gdn: bool  # contains a GDN layer (-> ring phase in the variant key)

    def key(self, ctx: StepCtx) -> tuple:
        return (self.name, ctx.gdn_phase if self.gdn else None, ctx.ple_phase if self.ple else None)


def plan_stages(cfg: Qwen4Config, layer_ids: Sequence[int], *, split: bool, has_ple: bool = True) -> list[Stage]:
    """Cut the step at the PLE layer (``split``) or keep one stage. ``layer_ids`` = backbone layers actually built, in order."""
    ids = tuple(layer_ids)
    is_gdn = lambda i: cfg.layer_types[i] == LINEAR  # noqa: E731
    ple_at = [j for j, i in enumerate(ids) if i in cfg.ple_layers] if has_ple else []
    if len(ple_at) > 1:
        raise NotImplementedError("one PLE layer per model (the qwen4 config has one)")
    if not ple_at:
        return [Stage("ALL", ids, True, False, True, any(map(is_gdn, ids)))]
    j = ple_at[0]
    if not split:
        return [Stage("ALL", ids, True, True, True, any(map(is_gdn, ids)))]
    pre, post = ids[:j], ids[j:]
    return [
        Stage("A", pre, True, False, False, any(map(is_gdn, pre))),
        Stage("P", (), False, True, False, False),
        Stage("B", post, False, False, True, any(map(is_gdn, post))),
    ]


# ------------------------------------------------------------------------------------------------ hooks
@dataclass(frozen=True)
class Seam:
    kind: str  # 'allreduce' | 'candidate_gather'
    layer: int  # backbone layer (-1 for the gather)
    block: str  # 'attn' | 'mlp' | ''
    payload: Any


class Hooks:
    """Single-chip slice mode: both seams are identity (the partial is this chip's partial; candidates are the local ones)."""

    def allreduce(self, partial, seam: Seam):
        return partial

    def candidate_gather(self, candidates, seam: Seam):
        return candidates


class SliceGatherHooks(Hooks):
    """Single-chip slice mode that runs the ring's tail: the chip's candidate rows go to slot ``chip`` of the 4-chip gathered row (the other
    slots hold a value no logit beats), so ``resolve`` (the ring path's kernel) writes the global token row exactly as after the real
    all_gather. Needed by ``ModelOptions.device_feed`` (the next token is fed on the device). Costs one concat instead of the all_gather.
    """

    NEG = -1.0e30

    def __init__(self, chip: int, devices: int = 4):
        self.chip, self.devices, self._pad = chip, devices, None

    def candidate_gather(self, candidates, seam: Seam):
        import torch as _torch

        import ttnn

        if self._pad is None:  # first call is an eager step (before any capture): persistent from then on
            self._pad = ttnn.from_torch(
                _torch.full(tuple(candidates.shape), self.NEG), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=candidates.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )  # fmt: skip
        parts = [self._pad] * self.chip + [candidates] + [self._pad] * (self.devices - 1 - self.chip)
        return ttnn.concat(parts, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)


class RingHooks(Hooks):
    """Ring mode on a 1x4 ``FABRIC_1D_RING`` mesh (``ttnn.set_fabric_config`` before ``open_mesh_device``): stock all_reduce of the [32,2048] partial
    (15.4 us, b0) and all_gather of the candidate rows on dim 3. WRITTEN, NOT TESTED (chip 1 wedged: no ring)."""

    def __init__(self, cluster_axis: int = 1, topology=None, reduce_memory_config=None):
        import ttnn

        self.axis = cluster_axis
        self.topology = ttnn.Topology.Ring if topology is None else topology
        # output memory config of the all_reduce (None = the input's): the model's L1 is full (the GDN step's static CBs sit right above the
        # persistent buffers), so the reduced block of the ring (and the reduce's intermediates) go to DRAM (b0: DRAM 16.2 us vs L1 17.3 us)
        self.reduce_mc = reduce_memory_config

    def allreduce(self, partial, seam: Seam):
        import ttnn

        kw = {} if self.reduce_mc is None else dict(memory_config=self.reduce_mc)
        return ttnn.all_reduce(partial, cluster_axis=self.axis, topology=self.topology, **kw)

    def candidate_gather(self, candidates, seam: Seam):
        import ttnn

        return ttnn.all_gather(candidates, dim=3, cluster_axis=self.axis, topology=self.topology)


# ------------------------------------------------------------------------------------------------ trace driver
class TraceDriver:
    """begin/end capture + replay on ``mesh`` (``cq_id`` 0). Tests substitute a fake with the same four methods."""

    def __init__(self, mesh):
        self.mesh = mesh

    def capture(self, fn: Callable[[], Any]):
        import ttnn

        tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            out = fn()
        finally:
            ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
        return tid, out  # the outputs must outlive the capture (their buffers are read after every replay)

    def replay(self, handle, blocking: bool = False):
        import ttnn
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard

        persist_guard.replay()  # an SP4 request in flight (its carries are persistent) must not meet a replay
        ttnn.execute_trace(self.mesh, handle, cq_id=0, blocking=blocking)

    def sync(self):
        import ttnn

        ttnn.synchronize_device(self.mesh)

    def release(self, handle):
        import ttnn

        ttnn.release_trace(self.mesh, handle)


# ------------------------------------------------------------------------------------------------ result
@dataclass
class StepResult:
    tokens: (
        torch.Tensor
    )  # int64 [users] (resolve: global ids; slice mode: ids inside this chip's vocab shard, offset by the chip)
    pos: int
    wall_s: float
    host_s: float = 0.0  # PLE lookup + uploads + D2H as seen by the host (not the device time)
    traced: bool = False
    variants: tuple = ()


# ------------------------------------------------------------------------------------------------ the model
class Qwen4Model:
    """``Qwen4Model(mesh, cfg, weights_root, chip=k)``: chip slice ``k`` of the converter files on ``mesh`` (a 1x1 mesh = slice mode).

    ``layer_factory(spec)`` and ``parts_factory(build)`` default to ``model_build.default_layer_factory`` / ``default_parts_factory``; the host
    tests inject fakes (``mesh=None``)."""

    def __init__(
        self,
        mesh,
        cfg: Qwen4Config,
        weights_root=None,
        *,
        chip: int = 0,
        layer_ids: Sequence[int] | None = None,
        layer_factory: Callable | None = None,
        parts_factory: Callable | None = None,
        hooks: Hooks | None = None,
        options: ModelOptions | None = None,
        driver=None,
        log: Callable[[str], None] | None = None,
        shared: dict | None = None,
    ):
        self.mesh, self.cfg, self.chip = mesh, cfg, chip
        self.opts = options or ModelOptions()
        self.hooks = hooks or Hooks()
        self.layer_ids = tuple(range(cfg.num_hidden_layers) if layer_ids is None else layer_ids)
        self.log = log or (lambda s: None)
        self.driver = driver if driver is not None else (TraceDriver(mesh) if mesh is not None else None)
        if layer_factory is None or parts_factory is None:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd
        layer_factory = layer_factory or mbd.default_layer_factory
        parts_factory = parts_factory or mbd.default_parts_factory
        # ``shared``: resources every layer of every model on this mesh may alias (HC layout, routed-expert L1 workspace). Slice models of the
        # lockstep harness pass ONE dict: their workspaces are used one after the other, K of them would not fit the L1.
        build = BuildContext(
            mesh, cfg, weights_root, chip, self.opts, loader=None, shared={} if shared is None else shared
        )
        if weights_root is not None and mesh is not None:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.weights import WeightLoader

            build.loader = WeightLoader(mesh, cfg, weights_root, chip=chip)
        self.build = build
        t0 = time.perf_counter()
        self.parts = parts_factory(build)
        self.layers: list = []
        for i in self.layer_ids:
            t1 = time.perf_counter()
            self.layers.append(layer_factory(LayerSpec(i, cfg.layer_types[i], build)))
            page_cache.drop_noted()  # QWEN4_DROP_WEIGHT_CACHE=1: this layer's (and the parts') weight files leave the page cache, the PLE table stays
            self.log(f"layer {i} ({cfg.layer_types[i]}) built in {time.perf_counter() - t1:.2f}s")
        self.build_s = time.perf_counter() - t0
        if page_cache.enabled():
            self.log(f"weight page-cache drop-behind: {page_cache.stats}")
        self.stages = plan_stages(cfg, self.layer_ids, split=self.opts.split_trace, has_ple=self.parts.ple is not None)
        # persistent buffers (before any capture)
        self.uses_ple = any(st.ple for st in self.stages)  # the PLE layer is among the built layers
        self.ids4 = self.parts.alloc_ids()
        self.ple_rows = self.parts.alloc_ple_rows() if self.uses_ple else None
        self.R_buf = self.parts.alloc_residual()
        self.token_row = self.parts.alloc_token_row()
        self.pos = 0
        self._pos_fed: int | None = None  # position whose step inputs are already on the device (early_positions)
        self._traces: dict[tuple, Any] = {}  # variant key -> (trace handle, kept outputs)
        self._eager_calls: dict[tuple, int] = {}
        self._cand = None
        self.last_tokens: torch.Tensor | None = None
        self.stats = dict(steps=0, captures=0, replays=0, eager=0)

    # ---- state ------------------------------------------------------------------------------------------------------------
    RESET_DEFAULT = "device"  # what an unset QWEN4_RESET means for this model (ttnn/reset_fast.py); the MTP models override it with "host"

    def reset_state(self):
        """New batch: zero every layer's state, the PLE ring and the host n-gram contexts; position back to 0."""
        with reset_fast.model_default(self.RESET_DEFAULT):
            for layer in self.layers:
                layer.reset()
            if self.uses_ple:
                self.parts.reset_ple(torch.zeros(self.opts.users))
                self.parts.ple_host.reset()
            self.pos = 0
            self._pos_fed = None
            if (
                reset_fast.device() and self.driver is not None
            ):  # ttnn/reset_fast.py: the zeroing ran on the device queue; the batch starts after it
                self.driver.sync()

    # ---- one stage ---------------------------------------------------------------------------------------------------------
    def _stage_body(self, st: Stage, ctx: StepCtx) -> Generator[Seam, Any, None]:
        """Eager body of one stage; yields a seam at every all-reduce / candidate gather and receives the hook's result."""
        p = self.parts
        if st.embed:
            R = p.residual_from_token_row(self.token_row) if self.opts.device_feed else p.residual(self.ids4)
        else:
            R = self.R_buf
        if st.name == "P":
            R, _ = p.ple.step(self.ple_rows, R, phase=ctx.ple_phase)
        ids = st.layers
        absorb = self.opts.hc_absorb and all(hasattr(l, "hc_read_absorbed") for l in self.layers)
        pack = self.opts.pack_users() if all(getattr(l, "supports_pack", False) for l in self.layers) else None
        pk = (
            {"pack": pack} if pack else {}
        )  # the mixers hand the all-reduce the packed payload (the consumers detect it by its width)
        chain = HcChain(
            absorb
        )  # ONE implementation of the absorb / in-place privacy rule (also the V2 round body, ``mtp_v2``)
        for i in ids:
            if st.name == "ALL" and st.ple and i in self.cfg.ple_layers:
                R = chain.flush(R)
                R, _ = p.ple.step(self.ple_rows, R, phase=ctx.ple_phase)
            layer = self.layers[self.layer_ids.index(i)]
            lc = StepCtx(ctx.pos, ctx.gdn_phase, ctx.ple_phase, i)
            block, coef, R = chain.read(layer, "attn", R)
            partial = layer.mixer(block, lc, **pk)
            reduced = yield Seam("allreduce", i, "attn", partial)
            R = chain.write(layer, "attn", reduced, R, coef)
            block, coef, R = chain.read(layer, "mlp", R)
            partial = layer.moe(block, lc, **pk)
            reduced = yield Seam("allreduce", i, "mlp", partial)
            R = chain.write(layer, "mlp", reduced, R, coef)
        R = chain.flush(R)
        if st.head:
            self.R_head = (
                R  # the 4H residual after the last layer, BEFORE the final mixer (the MTP draft's hidden input)
            )
            logits = p.head_logits(R)
            cand = p.tail(logits)
            gathered = yield Seam("candidate_gather", -1, "", cand)
            self._cand = gathered
            if p.can_resolve(gathered):
                p.resolve(gathered, into=self.token_row)
            return
        p.copy_into(R, self.R_buf)  # stage output persists for the next stage

    def _hook(self, seam: Seam):
        if seam.kind == "allreduce":
            return self.hooks.allreduce(seam.payload, seam)
        return self.hooks.candidate_gather(seam.payload, seam)

    def _drive(self, gen):
        try:
            seam = next(gen)
            while True:
                seam = gen.send(self._hook(seam))
        except StopIteration as stop:
            return stop.value

    # ---- host feeds ---------------------------------------------------------------------------------------------------------
    def _feed_tokens(self, tokens: torch.Tensor):
        if self.opts.device_feed:
            self.parts.upload_token_row(tokens, self.token_row)
        else:
            self.parts.upload_ids(tokens, self.ids4)

    def _feed_positions(self, pos: int):
        for layer in self.layers:
            layer.set_position(pos)

    def _feed_ple(self, tokens: torch.Tensor):
        staging = self.parts.ple_host.step([int(t) for t in tokens])
        self.parts.upload_ple_rows(staging, self.ple_rows)

    @staticmethod
    def _timed(fn, *a) -> float:
        t = time.perf_counter()
        fn(*a)
        return time.perf_counter() - t

    # ---- running a stage (eager | capture | replay) -------------------------------------------------------------------------------
    def _run_stage(self, st: Stage, ctx: StepCtx):
        key = st.key(ctx)
        entry = self._traces.get(key)
        if entry is not None:
            self.driver.replay(entry[0], blocking=self.opts.trace_blocking_replay)
            self.stats["replays"] += 1
            if st.head:
                self._cand = entry[1]  # the tensor the trace writes (kept alive by the entry)
            return key, True
        self._drive(self._stage_body(st, ctx))  # eager: compile + a real step
        self.stats["eager"] += 1
        if self.opts.use_trace and self.driver is not None:
            n = self._eager_calls[key] = self._eager_calls.get(key, 0) + 1
            if n >= max(1, self.opts.warm_calls):
                self.driver.sync()
                eager_cand = (
                    self._cand
                )  # a capture only records: its output tensor is not computed until the first replay
                handle, _ = self.driver.capture(lambda: self._drive(self._stage_body(st, ctx)))
                self._traces[key] = (handle, self._cand if st.head else None)
                self._cand = eager_cand  # this step's result is the eager one
                self.stats["captures"] += 1
        return key, False

    def step(self, token_ids, positions=None) -> StepResult:
        """One decode step for the 32 lanes at the shared position (``positions`` None = the model's own counter)."""
        t0 = time.perf_counter()
        pos = check_positions(positions, self.opts.users, self.pos)
        tokens = torch.as_tensor(token_ids, dtype=torch.int64).reshape(-1)
        if tokens.numel() != self.opts.users:
            raise ValueError(f"expected {self.opts.users} token ids, got {tokens.numel()}")
        ctx = phases(self.cfg, pos)
        th = time.perf_counter()
        self._feed_tokens(tokens)
        if self._pos_fed != pos:  # early_positions already wrote this step's inputs behind the previous step
            self._feed_positions(pos)
        self._pos_fed = None
        host_s = time.perf_counter() - th
        keys, flags = [], []
        need_ple = self.uses_ple
        for st in self.stages:
            if need_ple and st.name == "ALL":  # fused trace: the rows must be on the device before the replay
                host_s += self._timed(self._feed_ple, tokens)
                need_ple = False
            k, replayed = self._run_stage(st, ctx)
            keys.append(k)
            flags.append(replayed)
            if need_ple and st.name == "A":  # split trace: the host lookup runs while stage A executes on the device
                host_s += self._timed(self._feed_ple, tokens)
                need_ple = False
        if self.opts.early_positions and pos + 1 < self.opts.context:
            # in-order queue: the writes execute after this step's traces, so the host work of the next step's inputs overlaps the device
            host_s += self._timed(self._feed_positions, pos + 1)
            self._pos_fed = pos + 1
        th = time.perf_counter()
        out = self.parts.read_tokens(self.token_row, self._cand, self.chip)
        host_s += time.perf_counter() - th
        self.pos = pos + 1
        self.stats["steps"] += 1
        self.last_tokens = out
        return StepResult(
            out, pos, time.perf_counter() - t0, host_s, all(flags), tuple(keys)
        )  # traced = every stage replayed

    # ---- pipelined decode (device-fed tokens, lagged token read) -----------------------------------------------------------------
    def _captured(self, pos: int) -> bool:
        ctx = phases(self.cfg, pos)
        return all(st.key(ctx) in self._traces for st in self.stages)

    def can_pipeline(self, pos: int, steps: int) -> bool:
        """Every variant of positions ``pos .. pos+steps-1`` is captured (a pipelined step only replays) and the tail feeds the next token."""
        cover = range(pos, pos + min(steps, 36))  # the variants repeat with period lcm(4, 9) = 36
        return (
            self.opts.device_feed
            and self.opts.use_trace
            and self.driver is not None
            and self.uses_ple
            and self.opts.split_trace
            and all(self._captured(p) for p in cover)
        )

    def decode_pipelined(self, tokens, pos0: int, steps: int, on_step=None) -> list:
        """``steps`` decode steps from position ``pos0`` where every input token after the first is fed ON THE DEVICE (the previous step's
        resolved ``token_row``) and the host reads token n only after step n+1's stage A is enqueued:

            B(n) enqueued -> D2H of token_row(n) + event -> position inputs(n+1) -> A(n+1) enqueued -> [host waits event(n)]
            -> PLE lookup/upload from token(n) (overlaps A(n+1)) -> P(n+1), B(n+1) enqueued -> ...

        Everything is queued on cq 0 in order, so the device runs B(n), the token copy, the (small) input writes and A(n+1) back to back and
        the host work (input build ~0.5-1 ms, PLE lookup ~0.5-0.9 ms) hides behind device time. Results are the same ops on the same data as
        ``step``: tokens and state are bit-identical. ``StepResult.wall_s`` = interval between consecutive token arrivals on the host.
        """
        if not self.can_pipeline(pos0, steps):
            raise RuntimeError("decode_pipelined needs device_feed, split traces and every variant of the run captured")
        tokens = torch.as_tensor(tokens, dtype=torch.int64).reshape(-1)
        if pos0 + steps > self.opts.context:
            raise ValueError(f"{pos0 + steps} positions exceed the allocated context {self.opts.context}")
        stA, stP, stB = self.stages
        res: list[StepResult] = []
        t_prev = time.perf_counter()

        def launch(st, pos):
            self._run_stage(st, phases(self.cfg, pos))

        self._feed_tokens(tokens)  # step 0: host token into token_row (teacher forced / first generated)
        if self._pos_fed != pos0:
            self._feed_positions(pos0)
        self._pos_fed = None
        launch(stA, pos0)
        pending, tokens_in = None, tokens
        for i in range(steps):
            pos = pos0 + i
            if (
                pending is not None
            ):  # token(i-1) = the input of this step: wait for it (the device is already running A(i))
                tokens_in = self.parts.read_tokens_finish(pending)
                now = time.perf_counter()
                r = StepResult(tokens_in, pos - 1, now - t_prev, 0.0, True, ())
                t_prev = now
                res.append(r)
                if on_step is not None:
                    on_step(pos - 1, r)
            self._feed_ple(tokens_in)
            launch(stP, pos)
            launch(stB, pos)
            pending = self.parts.read_tokens_async(self.token_row)
            if i + 1 < steps:
                self._feed_positions(pos + 1)
                launch(stA, pos + 1)
        tokens_out = self.parts.read_tokens_finish(pending)
        now = time.perf_counter()
        r = StepResult(tokens_out, pos0 + steps - 1, now - t_prev, 0.0, True, ())
        res.append(r)
        if on_step is not None:
            on_step(pos0 + steps - 1, r)
        self.pos = pos0 + steps
        self._pos_fed = None
        self.stats["steps"] += steps
        self.last_tokens = tokens_out
        return res

    # ---- generation ---------------------------------------------------------------------------------------------------------
    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        new_tokens: int,
        *,
        on_step=None,
        warmup: int = 3,
        pipelined: bool = False,
        prefilled=None,
    ):
        """Greedy decode of up to ``users`` prompts, ONE token per step for everyone: a prompt is fed token by token (teacher
        forcing, 'prefill by decode'; a real prefill is a later tier), then each lane generates ``new_tokens`` tokens. All lanes
        advance together, so they share the position (phase aligned). Dead lanes (fewer prompts than users) feed token 0.
        ``prefilled`` (``prefill.entry.Prefilled`` with ``p > 0``, the state is already filled by the SP4 prefill of the first ``p`` tokens of every prompt, ``p <= min(len)``):
        the loop starts at position ``p``; a lane of length ``p`` continues from the head's first token, a longer one teacher-forces its token ``p`` (``lockstep.decode``).
        """
        n = len(prompts)
        if not 0 < n <= self.opts.live:
            raise ValueError(f"1..{self.opts.live} prompts (live users B), got {n}")
        if any(len(p) == 0 for p in prompts):
            raise ValueError("empty prompt")
        longest = max(len(p) for p in prompts)
        total = longest + new_tokens - 1
        if total > self.opts.context:
            raise ValueError(f"{total} positions exceed the allocated context {self.opts.context}")
        p0 = prefilled.p if prefilled is not None else 0
        if p0 and not 0 < p0 <= min(len(p) for p in prompts):
            raise ValueError(f"hand-off position {p0} must be in [1, {min(len(p) for p in prompts)}]")
        if not p0:
            self.reset_state()
        cur = torch.zeros(self.opts.users, dtype=torch.int64)
        out = [[] for _ in range(n)]
        for u, p in enumerate(prompts):
            if not p0:
                cur[u] = int(p[0])
            elif len(p) == p0:  # the SP4 head's token after the whole prompt is this lane's first generated token
                cur[u] = int(prefilled.first[u])
                out[u].append(cur[u].item())
            else:
                cur[u] = int(p[p0])
        steps = []
        for pos in range(p0, total):
            if pipelined and pos + 1 >= longest and self.can_pipeline(pos, total - pos):
                # every lane generates from here on and every variant is captured: device-fed tokens, lagged read (``decode_pipelined``)
                for r in self.decode_pipelined(cur, pos, total - pos, on_step):
                    steps.append(r)
                    for u in range(n):
                        if len(out[u]) < new_tokens:
                            out[u].append(int(r.tokens[u]))
                break
            r = self.step(cur, pos)
            steps.append(r)
            for u in range(n):
                if pos + 1 < len(prompts[u]):
                    cur[u] = int(prompts[u][pos + 1])  # still inside the prompt
                else:
                    if len(out[u]) < new_tokens:
                        out[u].append(int(r.tokens[u]))
                    cur[u] = int(r.tokens[u])
            if on_step is not None:
                on_step(pos, r)
            if all(len(o) >= new_tokens for o in out):
                break
        return GenerateResult(out, steps, warmup)

    # ---- device-only figure --------------------------------------------------------------------------------------------------
    def replay_only_us(self, pos: int, reps: int = 20, windows: int = 5) -> dict:
        """Wall time of ``reps`` back-to-back replays of every stage of position ``pos`` (no host feeds): us per full step
        (median / min over windows). Needs every variant of ``pos`` captured (run steps at positions with these phases first).
        """
        ctx = phases(self.cfg, pos)
        handles = []
        for st in self.stages:
            entry = self._traces.get(st.key(ctx))
            if entry is None:
                raise KeyError(f"variant {st.key(ctx)} not captured yet")
            handles.append(entry[0])
        wins = []
        for _ in range(windows):
            self.driver.sync()
            t0 = time.perf_counter()
            for _ in range(reps):
                for h in handles:
                    self.driver.replay(h, blocking=False)
            self.driver.sync()
            wins.append((time.perf_counter() - t0) / reps * 1e6)
        wins.sort()
        return dict(
            median_us=round(wins[len(wins) // 2], 2),
            min_us=round(wins[0], 2),
            windows=windows,
            reps=reps,
            stages=len(handles),
        )

    def variant_count(self) -> int:
        """Traces a full run needs (split: 4 + 9 + 4 = 17; fused: lcm(4, 9) = 36)."""
        ctxs = [phases(self.cfg, p) for p in range(36)]
        return len({st.key(c) for st in self.stages for c in ctxs})

    def close(self):
        if self.driver is not None:
            for handle, _ in self._traces.values():
                self.driver.release(handle)
        self._traces.clear()


@dataclass
class GenerateResult:
    tokens: list  # per prompt: generated token ids
    steps: list  # StepResult per step
    warmup: int = 3

    def timings(self) -> dict:
        """Wall per step: first calls (compile / capture of up to 17 variants) separated from the steady state (replayed steps only)."""
        steady = sorted(s.wall_s for s in self.steps if s.traced)
        host = sorted(s.host_s for s in self.steps if s.traced)
        first = [s.wall_s for s in self.steps if not s.traced]
        out = dict(steps=len(self.steps), eager_or_capture_steps=len(first), eager_total_s=round(sum(first), 3))
        if steady:
            med = steady[len(steady) // 2]
            out.update(steady_steps=len(steady), steady_median_ms=round(med * 1e3, 3), steady_min_ms=round(steady[0] * 1e3, 3),
                       steady_host_median_ms=round(host[len(host) // 2] * 1e3, 3),
                       steady_q1_ms=round(steady[len(steady) // 4] * 1e3, 3), steady_q3_ms=round(steady[(3 * len(steady)) // 4] * 1e3, 3),
                       tok_s_user_wall=round(1.0 / med, 2))  # fmt: skip
            out["steady_walls_ms"] = [
                round(x * 1e3, 3) for x in (s.wall_s for s in self.steps if s.traced)
            ]  # in step order (the wall protocol pools them over processes)
        return out


# ------------------------------------------------------------------------------------------------ build context / specs
@dataclass
class BuildContext:
    mesh: Any
    cfg: Qwen4Config
    weights_root: Any
    chip: int
    opts: ModelOptions
    loader: Any = None
    shared: dict = field(
        default_factory=dict
    )  # resources shared by every layer (HC layout, experts workspace, QSA step inputs)


@dataclass(frozen=True)
class LayerSpec:
    index: int
    kind: str  # LINEAR | FULL (config.layer_types)
    build: BuildContext

    @property
    def unit(self) -> str:
        return f"layer{self.index:02d}"


# ------------------------------------------------------------------------------------------------ lockstep host-sum harness
def host_sum_reduce(payloads: Sequence[Any], seam: Seam):
    """K partials ``[1,1,32,2048]`` (same device) -> the bf16 host sum uploaded back with each partial's own memory config."""
    import ttnn

    total = sum(ttnn.to_torch(p).float() for p in payloads)
    tt = total.bfloat16()
    outs = []
    for p in payloads:
        outs.append(
            ttnn.from_torch(
                tt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=p.device(), memory_config=p.memory_config()
            )
        )
    return outs


def host_gather(payloads: Sequence[Any], seam: Seam):
    """K candidate rows fp32 RM ``[1,1,32,16]`` -> the concatenated ``[1,1,32,16K]`` on every model (the all_gather of dim 3)."""
    import ttnn

    cat = torch.cat([ttnn.to_torch(p).float() for p in payloads], dim=3)
    return [
        ttnn.from_torch(
            cat,
            dtype=ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=p.device(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for p in payloads
    ]


def lockstep_stage(
    models: Sequence[Qwen4Model], stage_index: int, ctxs, reduce=host_sum_reduce, gather=host_gather
) -> None:
    """Drive stage ``stage_index`` of K slice models in parallel; at every seam the K payloads go through ``reduce`` / ``gather`` and each
    model gets its own result back."""
    gens = [m._stage_body(m.stages[stage_index], c) for m, c in zip(models, ctxs)]
    vals = [None] * len(gens)
    while True:
        seams = []
        for g, v in zip(gens, vals):
            try:
                seams.append(g.send(v))
            except StopIteration:
                seams.append(None)
        done = [s is None for s in seams]
        if all(done):
            return
        if any(done):
            raise RuntimeError(
                f"slice models diverged: {sum(done)} of {len(done)} stages ended while the others hit a seam"
            )
        kinds = {(s.kind, s.layer, s.block) for s in seams}
        if len(kinds) != 1:
            raise RuntimeError(f"slice models diverged at a seam: {kinds}")
        vals = (reduce if seams[0].kind == "allreduce" else gather)([s.payload for s in seams], seams[0])


def lockstep_step(
    models: Sequence[Qwen4Model], token_ids, pos: int, reduce=host_sum_reduce, gather=host_gather
) -> list[StepResult]:
    """Advance K slice models one decode step together (eager) through ``lockstep_stage`` for every stage."""
    t0 = time.perf_counter()
    tokens = torch.as_tensor(token_ids, dtype=torch.int64).reshape(-1)
    ctxs = [phases(m.cfg, pos) for m in models]
    for m in models:
        m._feed_tokens(tokens)
        m._feed_positions(pos)
        if m.uses_ple:
            m._feed_ple(tokens)
    for st_i in range(len(models[0].stages)):
        lockstep_stage(models, st_i, ctxs, reduce, gather)
    results = []
    for m in models:
        out = m.parts.read_tokens(m.token_row, m._cand, m.chip)
        m.pos = pos + 1
        m.last_tokens = out
        results.append(StepResult(out, pos, time.perf_counter() - t0))
    return results
