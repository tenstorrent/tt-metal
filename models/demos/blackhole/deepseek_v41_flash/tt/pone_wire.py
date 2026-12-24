# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone wire (relpf/pone, track "wire"): ``DSV41_PONE=1`` end to end. Every prefill of the rel7 process runs on P
(models/demos/deepseek_v41_flash_d_p) through the pieces the pone tracks built; this module only composes them.

    PPrefill (sched, tt/pone_driver.py)           one prefill step: chunk plan, lifecycle, in-flight bound, first tokens
      ApcBackend (apc, tt/p_apc.py)               bind / publish around every chunk (rel7's paged APC on P's state)
        PoneBackend (here)                        the device work of one request on P:
          PInProc (store, pf_two_node/p7_inproc)  P's runtime + KV slot(s) on rel7's mesh (40 layers, DECODER_SKIP=exact)
          PagedPStore (store, tt/p_store.py)      every chunk's latents / keys into rel7's pool and key slabs (ST-1)
          PTail (tail, tt/p_tail.py)              layers 20-39 on the zone (R = 3072, D4) on rel7's dense / experts / rope,
                                                  the drafter taps, prev_cs, the first token from rel7's head
          the ring hand-off (here)                every layer's window rows [n - 128, n) -> rel7's rings
          the Engram history (here)               rel7's host n-gram history of the user (decode hashes from it)

Phase A (the first demo, coordinator 12-03): P still READS its own slab and window caches between chunks (one P slot =
one request in prefill at a time); it WRITES everything decode needs into rel7's store. ``resume_ok()`` is False, so the
APC publishes but plans no hits (store ST-2 / ST-3 and decision D1 come first: Phase B). rel7's own prefill is never
called on this path (``Model.rel7_prefill_calls`` stays 0).

Switches: ``DSV41_PONE=1`` (default off) composes the flags below with ``compose_env`` (setdefault: an explicit value in
the environment wins, a contradicting one is refused by ``check_env``). ``DSV41_PONE_P_SLOTS`` (1): P's KV slots (Phase
A: only 1 is supported, ST-5 binds the store per user). ``PONE_WIRE_RING`` (gather, default): the ring hand-off source.
``PONE_WIRE_WARM`` (1): the junk requests before rel7's first capture. ``DSV41_PONE_TRACE_B`` (default off, until the composition's
device checks): trace B composed (perf-trace's zone / final keys, ZONE_IX, END_MASK, RING_CARRY + tail's PONE_TAIL_TRACE): a replayed final
chunk's last_out is the trace's (never freed here), the tail's finish is its own trace per final key, the capture pass adds zone / final
junk requests. ``PONE_WIRE_ENGRAM`` (1): the Engram history.

The ring hand-off. Decode needs every layer's window rows of positions [n - 128, n) in rel7's ring slots p % R. P's
served snapshot (store_api.snapshot_carry, the store's default source) holds [cap - 128, cap) with cap = n // 64 x 64
(KV_BLOCK_SIZE, P's disaggregated-decode contract, where decode recomputes [cap, n) itself): rows [cap, n) are missing
for every n % 64 != 0. P's ring path (``TtWindowCache.carry``) builds programs per cap pattern and assumes a 32-aligned
end. So the wire reads the layer's 192-row ring (32-row blocks, each held by its owner chip or by every chip) with one
fixed-shape gather over the mesh and one embedding select through a persistent id table (host bookkeeping -> ids: the
owner's copy of position p is row owner x 192 + p % 192): the exact rows [n - 128, n), natural order, for any n, with
no program that depends on n (warmed before rel7's capture). Cost [E]: two all_gathers of 192 KiB a chip + a 6 MiB
untilize a layer, x 40 layers, once a request.

Allocation rule (TRACKS.md): P's build, the store, the tail, the APC stores, the select ids and every program (the junk
requests of ``warm``) exist before rel7's first trace capture (``generator_vllm.__init__`` builds the backend before
``warm_serving``); a chunk frees everything it made before it returns.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import time

import numpy as np
import torch

WINDOW = 128
RING = 192  # P's window ring rows (d_p tt/attention.RING)
EXACT_ROWS = 2668  # P's DECODER_SKIP=exact rule (20 decoder layers x 127 + 128): tt/p_tail.zone_plan

# ---- environment ------------------------------------------------------------------------------------------------------------------------


def enabled():
    return os.environ.get("DSV41_PONE", "0") == "1"


# Device-gated compositions (c3, coordinator 12-04): each item is composed ON by flipping its ONE line here once its device check passes; an
# explicit value in the environment always wins. Order of the composed rows stays flag-driven (composed_flags).
GATES = {
    "PONE_STORE_REBUILD_TRACE": True,  # (c9, USER 12-04 "all optimizations in rel8": store lever 1 + 3; the 4 s binds were the gate's trace
    # alloc tracker (wire sw_rtk vs sw_rt [M .46]: rb_ms_exec 2276 vs 0.19 ms): served gates run TRACE_TRACK=gate / NOGC (sched bca91b53530b))
    "PONE_WIRE_DEFER_REBUILD": True,  # (c9: store lever 4, the rebuild between D's replays; pre-bind / pre-unpark (sched's plugin emits them))
    "PONE_STORE_VIEW_PREFIX": True,  # (c9: a resume rebuilds only past the prefix its views hold (keys + src); bit-equal [M .46 rr_vp / sw_rt])
    "PONE_APC_CONTIG_ROWS": True,  # (c9: apc contig_c PASS [M .46]: ok on 32 chips; needs RING_PUT=0 + LOAD_BATCH + the contig_nl build)
    "DSV41_PONE_ENGRAM_PREPACK": True,  # (c9: the next chunk's Engram bytes prepacked (tail eop: bit-exact, speed neutral [M]); needs SHARE)
    "PONE_WIRE_CAPTURE_RESUME": True,  # (c9: the resumed chunk's class captured at boot; perf-trace: under PONE_P_TRACE_RING_CARRY=1 the capture
    # takes F-S10's fixed read with the carry ids prewritten (tb2b / tb4 / tbc21), so the page-copy refusal no longer applies)  # (c9 candidate: ONE staging for a hit's restored rows; ON when apc confirms its .46 contig check)
    "DSV41_PONE_TRACE_B": True,  # (USER 12-04: the traced final chunk in rel8; wire tb2 [M .46] on vs off bit-exact, perf-trace tbp / tbr1024
    # (PIN, near-max_seq guard 78e965198055))
    "PONE_APC_HALO_A": True,  # (c9, USER "all optimizations": with apc's crash fix f2a0cae13a6 (66f7cc9980f7); CPU only since the fix: the
    # c9 served smoke checks it (APC exceptions stop, halo_refused 0, taps missed 0); + DSV41_APC_PAGED_HALO_TIP (eviction order only)  # (apc 8b6f0b0c662's halo A records: g4e2 [M .44] engine died in halo_rows (a record at 1536, carry not kept): OFF)  # (trace B: ON after perf-trace's tb1 rerun (partial-zone rings) + tail's cl_ab2)
    "PONE_P_TRACE_LANE_RESUME": True,  # (c8 candidate (coordinator 12-04 ~09:50Z): the lane's APC hits traced, start classes scoped to 1024
    # (perf-trace c37b19672e5f); tag only after wire's .45 lr arm + perf-trace's .46 lane-hit check pass)
    "DSV41_PONE_LANE": True,  # (USER 12-04: the 1024 lane in rel8 (tail 3608caf60b26: P serves 5120 and 1024))
    # (c9, store 12-04 ~10:15Z + coordinator: store Z1 / Z5 / latent levers; every store G1 since g1_z15 [M .45] ran with Z1 + Z5)
    "PONE_P_SLABS_OFF": True,  # (Z1 a6c5057123f5: no P slot slab under the views (+25.6 MiB/bank); released in build_backend after the switch)
    "PONE_P_CROPE_SRC": True,  # (Z5: P's compressed-row RoPE rows = rel7's tables (+47.8 MiB/bank); bit-equal rows [M .45 g1_z15]; ROPE_SRC=rel7 only)
    "PONE_STORE_LAT_KERNEL": True,  # (=lut: bit-exact on all 65,536 bf16 patterns + chunk data [M .32 fp8_micro2]; conversion -23 / -40 %)
    "PONE_STORE_LAT_ONCE": True,  # (coordinator 12-04: ON; c9's ALL-ON vs ALL-OFF bitwise gate is its traced exactness check (eager g1_lat1 [M .32]))
}


def gate_on(name, environ=None) -> bool:
    """a device-gated item: the environment's explicit value, else its GATES line"""
    env = os.environ if environ is None else environ
    v = env.get(name)
    return (v == "1") if v is not None else bool(GATES.get(name, False))


def composed_flags(environ=None):
    """[(name, value, why)] the flags DSV41_PONE=1 turns on (Phase A). Values that depend on other settings are resolved here."""
    env = os.environ if environ is None else environ
    rope = "rel7" if env.get("DSV41_ROPE_SHARD", "1") == "0" else "own"
    out = [
        ("DS41_STORE", "paged", "P's chunk rows also go to rel7's pool / key slabs (store ST-1)"),
        ("DS41_TRACE_SAFE", "on", "nothing of a P chunk outlives it (rel7's decode replays run between P chunks)"),
        ("DS41_DECODER_SKIP", "exact", "layers 20-39 run on the zone chunks only (tail F-T1, D4)"),
        ("DS41_PREFILL_END", "end", "P computes through n - 1 (first token, taps)"),
        ("DS41_DENSE_SRC", "rel7", "layers 21-39 on rel7's dense shards (tail T3)"),
        (
            "DS41_TP_Q_CHAIN",
            "on",
            "tail T-tp: q in one rope-chain call on the rel7-dense TP path (bit-identical, -0.13 ms/layer)",
        ),
        (
            "DS41_TP_WO_A_K0",
            "on",
            "tail T-tp: wo_a reads rel7's weight from row 512, no zero-head concat (bit-identical, ~-0.15 ms/layer)",
        ),
        ("DS41_EXPERTS_SRC", "rel7", "ONE routed-expert copy: rel7's ring tensors (D5, share S1)"),
        ("DS41_ROPE_SRC", rope, "rel7's compact rope tables (tail T11; only with DSV41_ROPE_SHARD=0)"),
        ("DS41_HISTORY_GATHER", "rows_axes", "P's history gather on FABRIC_1D_RING (pfab)"),
        ("DS41_COMBINE_RELAY_DEPTH", "4", "relay depth 4 until the hang is closed (PLAN Ph4)"),
        ("P7_P_LAYERS", "40", "P builds every layer (the tail zone runs 20-39)"),
        ("PONE_TAIL", "1", "the APC's part B = the decoder layers (p_apc.part_layers)"),
        ("PONE_IDS_CALLER", "1", "the chunk's ids from the request, no device read-back (H1-1)"),
        (
            "DSV41_PONE_DEFER_READ",
            "1",
            "first token / logits read non-blocking behind the head, one wait at the step's end",
        ),
        (
            "PONE_STORE_IDS_DATA",
            "1",
            "every per-chunk value of the store's ops is device data; with it the k_head write is issued every chunk (23aa6ff85be)",
        ),
        (
            "PONE_WIRE_RING_LOADER",
            "1",
            "store ST-3: the resume carry loader built at boot (used only on a resume / switch)",
        ),
        (
            "PONE_STORE_CARRY_SRC",
            "auto",
            "final carries from the store: snapshot page copy at n % 64 == 0, else the mesh select",
        ),
        (
            "PONE_STORE_SNAP_AT",
            "n",
            "the carry for any n from the snapshot + the owner's rows [cap, n), per-layer scratch batches (g3e r4 vs r5 bit-exact)",
        ),
        (
            "PONE_WIRE_SNAP_FINAL",
            "1",
            "P writes the served snapshots on the request's final chunk only (not a zone chunk before)",
        ),
        (
            (
                "DSV41_PONE_SIZES",
                "1024,5120",
                "the 1024 lane: a request runs 1024 or 5120 end to end (pone_driver.request_size)",
            )
            if gate_on("DSV41_PONE_LANE", env)
            else ("DSV41_PONE_SIZES", "5120", "Phase A: P runs its 5120 geometry only (pad rows masked)")
        ),
        ("BRINGUP_CHUNK", "5120", "P's chunk"),
        (
            "DS41_TP_OUT_CHAIN",
            "bfp8",
            "tail T-tp: the attention output's rope chain on own rows, bfp8 on the wire (bit-identical)",
        ),
        (
            "PONE_TAIL_STAIR",
            "split",
            "tail T-stair step 0: a zone spanning two chunks becomes one (cut at floor512(n - R))",
        ),
        (
            "PONE_RESUME_ALIGN",
            "1",
            "perf-trace §14: the piece after an off-grid APC resume ends at the next 5120 boundary when that gains replays (plugin 06cc9d9; [M .46 ra_dev])",
        ),
        (
            "PONE_P_TRACE_RUN",
            "1",
            "P's non-zone 5120 chunks replay traces (perf-trace; captured after rel7's last capture)",
        ),
        ("PONE_P_TRACE", "1", "the traced chunk's inputs: chunk scalars, the Engram share (perf-trace)"),
        (
            "PONE_P_TRACE_HIST",
            "full",
            "a traced chunk's history: bring-up history (+4 % device) until store's D1 views land",
        ),
        (
            "PONE_P_IND_FABRIC",
            "1",
            "one 5120 trace for every start: the fabric programs' positions indirect (perf-trace)",
        ),
        ("PONE_P_IND_CARRY", "1", "one 5120 trace for every start: the ring carry's positions indirect (perf-trace)"),
        (
            "PONE_STORE_KEY_IDS",
            "refresh",
            "the store's key ids written per chunk into persistent tables (read by address in a replay)",
        ),
        (
            "DSV41_PONE_ENGRAM_SHARE",
            "1",
            "one Engram table + one history for rel7 and P (tail eo 02321465a62; coordinator 12-04 decision; [M .45] P chunk +0.8 %, decode identical, "
            "~196 GiB host RAM freed); PREPACK stays off",
        ),
        (
            "DSV41_ENGRAM_RAM_BG",
            "1",
            "rel7's Engram load_ram on a background thread from before the layer build (tail eo)",
        ),
        *(
            [
                (
                    "DSV41_PONE_ENGRAM_PREPACK",
                    "1",
                    "c9: the next chunk's Engram host bytes prepacked on P's worker (tail eop [M] bit-exact)",
                )
            ]
            if gate_on("DSV41_PONE_ENGRAM_PREPACK", env)
            else []
        ),
        (
            "PONE_STORE_CARRY_BATCH",
            "1",
            "the final carries of every layer as ONE put_carries (store 29223d90bac, g1_batch1: 10.12 -> 3.39 ms host / 5 layers)",
        ),
        (
            "PONE_STORE_LOAD_BATCH",
            "1",
            "a resume's ring / switch carry loads in sets of PONE_WIRE_LOAD_NL layers (store 29223d90bac: 7.91 -> 2.46 ms / 5 layers)",
        ),
    ]
    if env.get("PONE_WIRE_RESUME", "0") == "1":
        # Phase B (D1 (a)): P reads the store's replicated views (no slab history), a request may begin at an APC hit's h (store ST-2 / ST-3,
        # tail row 6, apc's resume contract); the views are built at boot (build_backend)
        out += [
            ("DS41_HISTORY_SRC", "view", "Phase B: P's compressed layers read the store's KV view (KVCache)"),
            (
                "DS41_INDEX_K_SOURCE",
                "store",
                "Phase B: P's indexer reads the store's block-cyclic key cache (BlockKeyCache)",
            ),
            ("PONE_STORE_RESUME", "1", "Phase B: the store answers resume_ok (both views attached, gathers set)"),
            (
                "PONE_STORE_REBUILD_BATCH",
                "1",
                "Phase B: the views' rebuild at a bind at h packed into shared pieces (store 626c0ca78fa / eecd176d709, g1_rbatch1: KV 12.91 -> 2.62 ms host at h 6144)",
            ),
            (
                "PONE_STORE_REBUILD_SEL",
                "1",
                "Phase B: rebuild_all's sel tables precomputed at warm (store c464f390d36; [M .45] 512k bind 319 -> 166 ms; exact by construction)",
            ),
            (
                "PONE_STORE_SWITCH_HALO",
                "1",
                "Phase B: exact user switches, per-user bf16 switch halos (store g1_switch4)",
            ),
            (
                "PONE_TAIL_RESUME_B",
                "1",
                "Phase B: a resumed zone at the request's start reads the restored decoder carry (tail row 6)",
            ),
            (
                "DSV41_APC_PAGED_XROW",
                "1",
                "Phase B: cross-row hits (PoneXrow, d2d rows mode, built by PoneApc.build before rel7's capture); apc 12-03 23:19Z: g4b lost "
                "5.71 % of prompt tokens to busy home rows with them off (replay 94.82 -> 97.40 % on)",
            ),
            ("DSV41_APC_PAGED_XROW_MIN", "2048", "Phase B: the catalog's cross-row minimum hit"),
            ("DSV41_APC_PAGED_XROW_MAX", "1048576", "Phase B: the catalog's cross-row maximum hit (1M per user)"),
            (
                "PONE_APC_RING_PUT",
                "0",
                "Phase B: a hit loads P's carry from the restored rows and skips the resume-time ring write (apc 57dd95318ef; the final "
                "carries write the rings before decode reads them); rp_a [M .45]: resume / traced bit-exact, ~50-70 ms host a hit saved",
            ),
            (
                "PONE_WIRE_RESUME_EAGER_CHUNKS",
                "0",
                "Phase B: a resumed / unparked request's chunks replay from h + 1 (TraceKey.win keys the chunk at h apart; pb6 / pb7 [M .46]: "
                "traced == eager, 0 mismatches; g4b_b8_44g [M .44]: the eager 2nd piece cost 314 ms of host enqueue)",
            ),
        ]
        if gate_on("PONE_APC_HALO_A", env):
            # (apc 8b6f0b0c662, halo A records behind resident blocks; g4c_b16_44 [M]: branch points inside long prompts had no record.
            # GATED OFF: g4e2 [M .44] died in halo_rows (APC commit asked the carry at 1536, not kept by the ring))
            out += [
                (
                    "PONE_APC_DENSE_HEAD",
                    "65536",
                    "Phase B (gated): a halo record at every chunk end in a request's first 64k tokens",
                ),
                (
                    "PONE_APC_BRANCH_RECORD",
                    "1",
                    "Phase B (gated): a lookup past its deepest record over resident blocks leaves a record there",
                ),
                (
                    "PONE_APC_TOUCH_PATH",
                    "1",
                    "Phase B (gated): a hit refreshes the records of its whole path (BlockIndex.touch_path)",
                ),
                (
                    "DSV41_APC_PAGED_HALO_TIP",
                    "1",
                    "Phase B (gated, c9): the tip records evicted last (eviction order only; apc 12-04)",
                ),
            ]
        if gate_on("PONE_STORE_REBUILD_TRACE", env):
            out.append(
                (
                    "PONE_STORE_REBUILD_TRACE",
                    "1",
                    "Phase B (gated): the rebuild at bind replays captured fixed-shape pieces (store lever 1 07acaeda25c; captured after rel7's last capture)",
                )
            )
            out.append(
                (
                    "PONE_STORE_REBUILD_KEYS_LOCALSEL",
                    "1",
                    "Phase B (with REBUILD_TRACE): traced key pieces select before the SP gather (store lever 3 9185fe0f89b; [M .45] 8/8 bit-equal, keys trace 76.8 -> 41.4 MiB/chip)",
                )
            )
            if gate_on("PONE_WIRE_DEFER_REBUILD", env):
                out.append(
                    (
                        "PONE_WIRE_DEFER_REBUILD",
                        "1",
                        "Phase B (gated, c9): a resume's rebuild only planned at bind, its pieces between D's replays (store lever 4; pre-bind / pre-unpark)",
                    )
                )
        if gate_on("PONE_WIRE_CAPTURE_RESUME", env) and gate_on("DSV41_PONE_TRACE_B", env):
            out.append(
                (
                    "PONE_WIRE_CAPTURE_RESUME",
                    "1",
                    "Phase B (gated, c9, with trace B's RING_CARRY): the capture pass parks / unparks its junk request, so a resumed chunk replays too",
                )
            )
        if gate_on("PONE_STORE_VIEW_PREFIX", env):
            out.append(
                (
                    "PONE_STORE_VIEW_PREFIX",
                    "1",
                    "Phase B (gated, c9): a resume rebuilds only past the prefix its views hold (keys + src: apc 42b33b7b02c; exact either way)",
                )
            )
        if gate_on("PONE_APC_CONTIG_ROWS", env):
            out.append(
                (
                    "PONE_APC_CONTIG_ROWS",
                    "1",
                    "Phase B (gated, c9): one staging tensor for a hit's restored halo rows (apc e7ee25608df)",
                )
            )
        if gate_on("PONE_P_SLABS_OFF", env):
            out.append(
                (
                    "PONE_P_SLABS_OFF",
                    "1",
                    "Phase B (gated, c9, store Z1): P keeps no slot slab of its compressed KV / index keys (released after the view switch)",
                )
            )
        if gate_on("PONE_P_CROPE_SRC", env) and rope == "rel7":
            out.append(
                (
                    "PONE_P_CROPE_SRC",
                    "rel7",
                    "Phase B (gated, c9, store Z5): P's compressed-row RoPE rows read rel7's compact tables",
                )
            )
        if gate_on("PONE_STORE_LAT_KERNEL", env):
            out.append(
                (
                    "PONE_STORE_LAT_KERNEL",
                    "lut",
                    "Phase B (gated, c9): the latent fp8 conversion by the LUT scatter (store 0116db39fea)",
                )
            )
        if gate_on("PONE_STORE_LAT_ONCE", env):
            out.append(
                (
                    "PONE_STORE_LAT_ONCE",
                    "1",
                    "Phase B (gated, c9): a latent write converts once (into the view), the pool filled by a raw copy (store de6ed6beb3a)",
                )
            )
    if gate_on("DSV41_PONE_TRACE_B", env):
        out.append(("DSV41_PONE_TRACE_B", "1", "trace B (gated): the zone / final chunks replay too (the rows below)"))
        # trace B (perf-trace audit_trace §13-15 + tail): the zone / final chunks replay too; DEFAULT OFF until the composition's device checks
        # (perf-trace tb1 / tb2; tail t_ab / c_ab passed). The order is perf-trace's (state/pone_trace_to_wire.md 02:30Z).
        out += [
            (
                "PONE_P_TRACE_B",
                "1",
                "trace B: zone / final chunk keys (zone / zone_p, '+out': the final chunk keeps its last layer's output)",
            ),
            ("PONE_P_TRACE_ZONE_IX", "1", "trace B: the L20 / re-index indexers' metadata form inside a zone capture"),
            (
                "PONE_P_TRACE_END_MASK",
                "1",
                "trace B: a partial final chunk's pad masks against a device scalar (one zone_p trace for every end)",
            ),
            (
                "PONE_P_TRACE_RING_CARRY",
                "1",
                "trace B: ring-carry chunks captured on F-S10's fixed read, their carry ids written in the host half",
            ),
            (
                "PONE_TAIL_TRACE",
                "1",
                "trace B: the tail sink's host half in begin_chunk; finish's device half captured and replayed per final key",
            ),
            (
                "PONE_P_TRACE_PIN",
                "1",
                "trace B: the window pin's copies indirect (device data), so a replayed final chunk fills the APC tip tap (perf-trace tbp 388/388)",
            ),
        ]
    if env.get("DSV41_APC_PAGED", "0") == "1":
        out.append(
            ("DSV41_PONE_APC", "1", "the paged APC on P's state (tt/p_apc.py); rel7's PagedApc expects rel7's prefill")
        )
    if env.get("DSV41_PONE_IMAGES", "0") == "1":
        # (image prefill on P, tail track (coordinator 12-03): pone_driver.vision_install_hook installs P's VisionP only with P_VIS=1)
        out.append(
            (
                "P_VIS",
                "1",
                "image prefill on P: VisionP installed at P's build, warmed before rel7's captures, attached to rel7's tower",
            )
        )
    if env.get("DSV41_CKPT"):
        out.append(("BRINGUP_HF", env["DSV41_CKPT"], "P reads the same checkpoint"))
    out += _lane_flags(env)
    return out


# rel7-prefill-era values of the catalog env the composed path overrides (logged): Phase A plans no prefix hit, so no cross-row copy
# (PoneXrow and rel7's d2d buffers are not composed yet); rel7's prefill-only unified expert copy costs DRAM P needs (P reads the decode
# ring tensors: audit-base's single-process config).
PHASE_A_FORCE = (
    # (Phase A only: dropped under PONE_WIRE_RESUME=1, where cross-row hits are composed on (apc 12-03 23:19Z: g4b's busy-row losses))
    ("DSV41_APC_PAGED_XROW", "0", "Phase A plans no hits: no cross-row copies"),
    ("DSV41_UNI_COPY_LAYERS", "", "rel7's prefill-only expert copy off (P reads the decode ring tensors)"),
)


# forces of PHASE_A_FORCE that Phase B (PONE_WIRE_RESUME=1) does not apply
PHASE_B_DROPS_FORCE = ("DSV41_APC_PAGED_XROW",)


# DSV41_PONE_ENGRAM_SHARE=1 (default off; tail 12-03, relpf/pone/audit_tail.md "Engram sharing"): one Engram table and one history for rel7 and P.
# P reads rel7's raw host table per chunk (its load_ram copy; bit-exact for both: P's packed bytes are pack_rows of the same bytes) and
# takes its n-gram tails from rel7's history (st.cache) of the request's user. Overrides the catalog's P table mode (logged).
ENGRAM_SHARE_FORCE = (
    ("DS41_ENGRAM_TABLE", "shared", "P holds no Engram table: rel7's host table, read per chunk (Engram sharing)"),
)
# DSV41_PONE_ENGRAM_PREPACK=1 (with SHARE; default off; tail 12-03): the next chunk's Engram host bytes (gather + pack from the raw table) on
# P's engram worker while this chunk runs (the es A/B: SHARE alone made P's chunk host-bound, +35 %)
ENGRAM_PREPACK_FORCE = (
    (
        "DS41_ENGRAM_PREPACK",
        "on",
        "the next chunk's Engram host bytes computed ahead on P's engram worker (Engram sharing)",
    ),
)


def engram_prepack_on(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return engram_share_on(env) and env.get("DSV41_PONE_ENGRAM_PREPACK", "0") == "1"


def engram_share_on(environ=None) -> bool:
    return (os.environ if environ is None else environ).get("DSV41_PONE_ENGRAM_SHARE", "0") == "1"


def rel7_tail(cache, user: int, start: int, n: int, dead: int = -1) -> torch.Tensor:
    """the compressed ids of the ``n`` positions before ``start`` from rel7's n-gram history row of ``user`` (``cache``: hasher.st.cache,
    written by the wire's chunk writes, the APC restore and decode; DEAD at image positions), DEAD where a position does not exist: P's
    engram tail under DSV41_PONE_ENGRAM_SHARE=1 (P's DS41DeviceState.tail_src)."""
    out = torch.full((int(n),), int(dead), dtype=torch.int64)
    a, start = max(0, int(start) - int(n)), int(start)
    if start > a:
        out[int(n) - (start - a) :] = torch.as_tensor(cache[int(user), a:start]).long()
    return out


def bind_engram_tail(pst, writes: bool, st, user: int, check: bool = False) -> None:
    """P's slot state ``pst`` (DS41DeviceState) for the next chunk of rel7 user ``user``: ``writes`` (the wire writes rel7's n-gram history
    ``st`` (hasher.st) of the user after every chunk) -> P's tails from that history (one history; ``check``: also P's own, raise on a
    difference); else P's own tails (warm's / the trace capture's junk requests write no rel7 history)."""
    if writes:
        pst.tail_src = lambda start, n, _c=st.cache, _u=int(user), _d=int(st.DEAD): rel7_tail(_c, _u, start, n, _d)
        pst.tail_check = bool(check)
    else:
        pst.tail_src, pst.tail_check = None, False


def install_shared_engram(m, log=print) -> None:
    """DSV41_PONE_ENGRAM_SHARE=1, before P is built: P's engram rows read rel7's host tables (``m.host_rows.tables``: the load_ram copy,
    or the checkpoint mapping with DSV41_ENGRAM_RAM=0; read at every gather, so a table that moves into RAM later is followed).
    """
    from models.demos.deepseek_v41_flash_d_p.tt import engram as PE

    hr = getattr(m, "host_rows", None)
    if hr is None or getattr(m, "hasher", None) is None:
        raise ValueError("pone wire: DSV41_PONE_ENGRAM_SHARE=1 but rel7 has no host Engram table (host_rows / hasher)")
    if int(m.hasher.st.DEAD) != -1:
        raise ValueError(
            f"pone wire: rel7's n-gram DEAD is {m.hasher.st.DEAD}, P's is -1: the histories do not share an encoding"
        )
    tabs = hr.tables

    def provider(layer):
        t = tabs[int(layer)]
        return t.w.view(torch.uint8), t.s.view(torch.uint8)

    PE.install_shared(provider)
    log(
        f"pone wire: Engram sharing ON: P reads rel7's host tables (layers {sorted(tabs)}, in RAM "
        f"{[bool(getattr(t, 'in_ram', False)) for t in tabs.values()]}), P's tails from rel7's n-gram history"
    )


# a value the composed path cannot run with (refused when set explicitly)
_REQUIRED = {
    "DS41_STORE": "paged",
    "DS41_DECODER_SKIP": "exact",
    "DS41_PREFILL_END": "end",
    "DS41_TRACE_SAFE": "on",
    "P7_P_LAYERS": "40",
}


def _lane_flags(env):
    """the 1024 lane's composed rows (DSV41_PONE_LANE, gated; tail 12-04): P builds the 1024 sibling (its KV slots, warm-up, traces) and the
    driver runs a request whose computed part is at most DSV41_PONE_LANE_MAX on it, end to end; under trace B its partial chunks replay too
    """
    if not gate_on("DSV41_PONE_LANE", env):
        return []
    out = [
        (
            "DSV41_PONE_LANE",
            "1",
            "the 1024 lane (gated): short requests run P's 1024 sibling end to end (the rows below)",
        ),
        # (NO DS41_L1_SMALL row: that is P's own mesh setting (spec | 20480; any other value raises at P's settings read, sched g4i). The
        #  lane needs the MESH's l1_small_size >= 24576, set by the process that opens it (the server's device params / the demo's
        #  P7_L1_SMALL); build_backend checks the opened mesh (check_mesh_l1_small))
        (
            "PONE_P_SIZES",
            "5120,1024",
            "the 1024 lane: P builds the 1024 sibling (every weight shared; own geometry, tables, KV slots)",
        ),
        (
            "DSV41_PONE_LANE_MAX",
            "1024",
            "the 1024 lane: requests computing <= this many tokens run at 1024 (sched 12-04)",
        ),
        (
            "PONE_P_SHARE_KBUF",
            "1",
            "the 1024 lane: its indexers use the main model's 1M-capacity gathered-key buffers (score scratch; 110 MiB/bank, g4i2 B=16 OOM)",
        ),
    ]
    if gate_on("DSV41_PONE_TRACE_B", env):
        out.append(
            (
                "PONE_P_TRACE_RING_REP",
                "1",
                "the 1024 lane under trace B: the replicated ring write by P's words, its pad mask by the device threshold (tail cl_ln1 [M .45])",
            )
        )
        if gate_on("PONE_P_TRACE_LANE_RESUME", env) and env.get("PONE_WIRE_RESUME", "0") == "1":
            # (c8: the lane's APC hits traced (tail 90b07ba6af48); start classes for the 1024 size only (perf-trace c37b19672e5f): 5120
            #  stays as c7 (its off-grid zone_p@q finals are not device-validated))
            out += [
                (
                    "PONE_P_TRACE_LANE_RESUME",
                    "1",
                    "c8: the 1024 lane's APC hits replay their resumed keys (captured at boot)",
                ),
                (
                    "PONE_P_TRACE_START_CLASS",
                    "1",
                    "c8: start classes (h mod 1024 x h mod 192) for the lane's resumed chunks",
                ),
                (
                    "PONE_P_TRACE_START_CLASS_SIZES",
                    "1024",
                    "c8: start classes scoped to the 1024 size (5120 off-grid finals stay eager)",
                ),
            ]
    return out


def compose_env(environ=None, log=print):
    """``DSV41_PONE=1``: set every composed flag that is not set yet (``setdefault``). -> {name: value} set here. A no-op when off."""
    env = os.environ if environ is None else environ
    if env.get("DSV41_PONE", "0") != "1":
        return {}
    done = {}
    for name, val, why in composed_flags(env):
        if name not in env:
            env[name] = val
            done[name] = val
    forced = {}
    phase_b = env.get("PONE_WIRE_RESUME", "0") == "1"
    for name, val, why in (
        PHASE_A_FORCE
        + (ENGRAM_SHARE_FORCE if engram_share_on(env) else ())
        + (ENGRAM_PREPACK_FORCE if engram_prepack_on(env) else ())
    ):
        if phase_b and name in PHASE_B_DROPS_FORCE:
            continue
        if env.get(name, val) != val:
            forced[name] = (env[name], val)
        env[name] = val
    if done:
        log(f"pone wire: DSV41_PONE=1 composed {done}")
    if forced:
        log(f"pone wire: DSV41_PONE=1 (Phase A) overrides {forced} (old -> new)")
    apply_final_sizes(env, log=log)
    if environ is None and env.get("PONE_TRACE_OVERLAP", "off") in ("log", "strict"):
        # (perf-trace §12's scratch-overlap logger wraps ttnn's trace entry points; compose_env runs before rel7's first capture, so every
        # trace (rel7's and P's) is covered. pb7 [M .46]: nothing installed it and it logged nothing)
        from models.demos.deepseek_v41_flash_d_p.tt import trace_overlap

        trace_overlap.install(log=log)
    return done


# ---- DSV41_RFP2_FINAL_SIZES (rel11 rf-pstep2 option A, default off): one more traced final size ------------------------------------------
# Off (empty): every list and check below is the two-size one, unchanged. "3072": P serves 1024 (the lane), 3072 and 5120; a request runs the
# smallest size its computed span fits (pone_driver.request_size), so a 3072 request is ONE final chunk. Its traces (PoneBackend._size_key_plan),
# each with its +fin, 18 keys at 3072:
#   cold  (junk n = 3072 / 2560 / 2600):  zone_cold+out r0, zone_p_cold+out r0, zone_p_cold+out+pin r0
#   hits  (SIZE_HIT_CLASSES: a hit at h runs class q = h mod 3072, ring h mod 192, determined by q since 3072 = 16 x 192): the +pin finals
#         of all six classes, in served-ask order: zone_p@2560+out+pin r64, zone_p@1024+out+pin r64, zone_p@2048+out+pin r128,
#         zone_p@512+out+pin r128, zone_p@1536+out+pin r0, zone_p+out+pin r0
# Not captured: zone_p_cold+out+s0 / +s64 (a span < 128 always runs on the lane), the non-pin hit finals (the tip at the end: n % 512 == 0)
# and a full-span zone@q hit (eager; the boot warm still builds their programs). The keys are captured last, after the main size's APC-hit
# keys (which keep their free_min stop); when what is left of the trace region cannot hold all of them the boot fails
# (check_size_trace_budget) instead of dropping any.


def apply_final_sizes(env, log=print):
    """DSV41_RFP2_FINAL_SIZES on: its sizes added to DSV41_PONE_SIZES (the driver's), PONE_P_SIZES (P's build; appended, so the main size
    stays first) and a non-empty PONE_P_TRACE_START_CLASS_SIZES ("" = every size already), also where the catalog sets them explicitly.
    -> {name: (old, new)}; {} when off"""
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

    fs = PD.final_sizes(env)
    if not fs:
        return {}
    out = {}
    for name in ("DSV41_PONE_SIZES", "PONE_P_SIZES", "PONE_P_TRACE_START_CLASS_SIZES"):
        old = env.get(name)
        if old is None or not old.strip():
            continue
        cur = [int(x) for x in old.split(",") if x.strip()]
        new = ",".join(str(x) for x in cur + [s for s in fs if s not in cur])
        if new != old:
            env[name] = new
            out[name] = (old, new)
    if out:
        log(f"pone wire: DSV41_RFP2_FINAL_SIZES={','.join(map(str, fs))} sets {out} (old -> new)")
    return out


def final_sizes_errors(env, sizes, step, max_seq):
    """[reasons] the DSV41_RFP2_FINAL_SIZES sizes cannot be served with the driver's ``sizes`` (ascending), step ``step`` and P's ``max_seq``"""
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

    fs, sizes, bad = PD.final_sizes(env), tuple(int(s) for s in sizes), []
    if not fs:
        return bad
    lane = sizes[0] if len(sizes) > 1 else None
    if lane is None or lane in fs:
        bad.append(f"needs the 1024 lane on (DSV41_PONE_LANE=1) and the lane below every added size; sizes {sizes}")
    for s in fs:
        if lane is not None and not lane < s < int(step):
            bad.append(f"{s} is not between the lane {lane} and the step {step}")
        if int(max_seq) % s:
            bad.append(f"P's max_seq {max_seq} is not a multiple of {s} (add_size)")
    want = tuple(sorted({*(sizes[:1]), *fs, int(step)}))
    if not bad and sizes != want:
        bad.append(f"the driver's sizes {sizes} are not {want} (DSV41_PONE_SIZES)")
    return bad


# MiB a DRAM bank of one P trace key (body or +fin) at chunk size S: measured where KEY_MIB_MEASURED has it (3072: 18 keys, sz_b8 [M]), else
# [C, DESIGN_FINAL_TAIL.md section 7] the 1024 lane's 34 keys ~0.40 each, 5120's body + fin pair ~1.77 (0.885 each), linear between.
# DSV41_RFP2_KEY_MIB overrides it (the capture pass logs "measured ... MiB a key" for the added sizes).
KEY_MIB_MEASURED = {3072: 0.773}


def key_mib(size, environ=None):
    env = os.environ if environ is None else environ
    v = env.get("DSV41_RFP2_KEY_MIB", "")
    if v.strip():
        return float(v)
    return KEY_MIB_MEASURED.get(int(size), 0.28 + 0.12 * int(size) / 1024)


def size_trace_budget(plan, trace_free_mib, dram_free_mib, margin_mib, environ=None):
    """``plan`` {size: keys} -> dict(need, free, short, ok, msg): the MiB a bank the keys need (key_mib) against the trace region's free MiB a
    bank less ``margin_mib``; when short, whether the free DRAM could hold a trace region raised by the shortfall. An unreadable region
    (inf / nan): ok, not checked."""
    need = sum(n * key_mib(s, environ) for s, n in plan.items())
    keys = sum(plan.values())
    sizes = ",".join(str(s) for s in sorted(plan))
    if not math.isfinite(trace_free_mib):
        return dict(need=need, free=trace_free_mib, short=0.0, ok=True,
                    msg=f"DSV41_RFP2_FINAL_SIZES={sizes}: trace region not readable, {keys} keys (~{need:.1f} MiB/bank) not checked")  # fmt: skip
    short = max(0.0, need - (trace_free_mib - margin_mib))
    msg = (
        f"DSV41_RFP2_FINAL_SIZES={sizes}: {keys} trace keys need {need:.1f} MiB/bank ({', '.join(f'{n} at {s}: {key_mib(s, environ):.2f} a key' for s, n in sorted(plan.items()))}), "
        f"the trace region has {trace_free_mib:.1f} MiB/bank free (margin {margin_mib:.1f})"
    )
    if short <= 0:
        return dict(need=need, free=trace_free_mib, short=0.0, ok=True, msg=msg + ": fits")
    fits = math.isfinite(dram_free_mib) and dram_free_mib >= short
    msg += f": short by {short:.1f} MiB/bank; " + (
        f"free DRAM {dram_free_mib:.1f} MiB/bank holds it: raise the trace region (the server's trace_region_size) by at least "
        f"{short:.1f} MiB a bank, or boot without DSV41_RFP2_FINAL_SIZES"
        if fits
        else f"free DRAM {dram_free_mib:.1f} MiB/bank cannot hold it at this B: boot without DSV41_RFP2_FINAL_SIZES"
    )
    return dict(need=need, free=trace_free_mib, short=short, ok=False, msg=msg)


def check_size_trace_budget(plan, trace_free_mib, dram_free_mib, margin_mib, log=print):
    """size_trace_budget, raising RuntimeError with its message when the keys do not fit (a boot failure, not keys dropped). -> the dict"""
    b = size_trace_budget(plan, trace_free_mib, dram_free_mib, margin_mib)
    if not b["ok"]:
        raise RuntimeError(f"pone wire: {b['msg']}")
    log(f"pone wire: {b['msg']}")
    return b


def check_env(environ=None, layers=None):
    """Refuse a contradicting explicit value (-> ValueError naming it). ``layers``: P's layer count when it is not 40 (the
    ladder's rungs: P7_P_LAYERS=4 / 21 run P on layers 0..k-1 only)."""
    env = os.environ if environ is None else environ
    bad = []
    for name, want in _REQUIRED.items():
        if name == "P7_P_LAYERS" and layers is not None:
            continue
        if env.get(name) != want:
            bad.append(f"{name}={env.get(name)!r} (needs {want})")
    if env.get("DS41_ROPE_SRC") == "rel7" and env.get("DSV41_ROPE_SHARD", "1") != "0":
        bad.append("DS41_ROPE_SRC=rel7 needs DSV41_ROPE_SHARD=0")
    if env.get("PONE_STORE_SNAP_AT") == "n" and (
        env.get("DS41_POS_DYNAMIC") == "off" or env.get("DS41_CHEAP_CCL") == "legacy"
    ):
        bad.append(
            "PONE_STORE_SNAP_AT=n needs DS41_POS_DYNAMIC=on and DS41_CHEAP_CCL=on (one owner-only send program for every pattern)"
        )
    if (
        env.get("PONE_WIRE_CAPTURE_RESUME") == "1"
        and env.get("DS41_RING_CARRY_FIXED", "1") != "0"
        and env.get("PONE_P_TRACE_RING_CARRY", "0") != "1"
    ):  # (stale under PONE_P_TRACE_RING_CARRY=1: the capture reads the carry on F-S10's fixed path, ids prewritten (perf-trace 16117e7962ed))
        # (perf-trace audit_trace §14.1 [C]: since tail's 59f320e77d7 an eager carry read takes _ring_carry_fixed and only a capture takes the
        # page-copy path, whose programs nothing builds before rel7's capture: capturing the resumed chunk (it reads its carry from the ring)
        # would hit "Cannot load new binaries during trace capture". Off until those programs are built at boot.)
        bad.append(
            "PONE_WIRE_CAPTURE_RESUME=1 with DS41_RING_CARRY_FIXED on: the resumed chunk's capture needs the ring carry's page-copy programs "
            "built before rel7's capture (perf-trace §14.1)"
        )
    if env.get("PONE_WIRE_RESUME") == "1" and env.get("PONE_STORE_IDS_DATA") != "1":
        bad.append("PONE_WIRE_RESUME=1 (Phase B) needs PONE_STORE_IDS_DATA=1 (the store's trace-ready ids)")
    if env.get("PONE_WIRE_DEFER_REBUILD", "0") == "1" and not (
        env.get("PONE_WIRE_RESUME") == "1"
        and env.get("PONE_STORE_REBUILD_TRACE") == "1"
        and env.get("PONE_STORE_REBUILD_BATCH") == "1"
    ):
        # (store's lever 4: bind(defer_rebuild=True) replays lever 1's captured pieces; the store raises at bind otherwise)
        bad.append(
            "PONE_WIRE_DEFER_REBUILD=1 needs PONE_WIRE_RESUME=1 + PONE_STORE_REBUILD_TRACE=1 + PONE_STORE_REBUILD_BATCH=1 (store lever 4 on lever 1)"
        )
    if env.get("DS41_L1_SMALL", "spec") not in ("spec", "20480"):
        # (P's own setting: P-in-rel7 never opens the mesh; the lane's 24576 is the mesh's l1_small_size (check_mesh_l1_small at boot))
        bad.append(
            f"DS41_L1_SMALL={env.get('DS41_L1_SMALL')!r} (P's setting takes spec | 20480; the lane's 24576 is the mesh's l1_small_size, set "
            "by the process that opens the mesh)"
        )
    if env.get("PONE_P_CROPE_SRC") == "rel7" and (
        env.get("DS41_ROPE_SRC") != "rel7"
        or env.get("DS41_ROPE_IMPL", "on") != "on"
        or env.get("DS41_POS_DYNAMIC", "on") != "on"
    ):  # (store Z5: P's model raises at load otherwise; refused here, before P is built)
        bad.append(
            "PONE_P_CROPE_SRC=rel7 needs DS41_ROPE_SRC=rel7, DS41_ROPE_IMPL=on and DS41_POS_DYNAMIC=on (store Z5)"
        )
    if env.get("PONE_P_SLABS_OFF") == "1" and (
        env.get("PONE_WIRE_RESUME") != "1" or env.get("DS41_STATIC_TABLES", "off") != "off"
    ):
        # (store Z1: store_api.p_slabs_off() is true only with the views (Phase B) and STATIC_TABLES=off; silently slab-ful otherwise)
        bad.append(
            "PONE_P_SLABS_OFF=1 needs PONE_WIRE_RESUME=1 (the store's views) and DS41_STATIC_TABLES=off (store Z1)"
        )
    if env.get("PONE_STORE_LAT_ONCE") == "1" and env.get("PONE_WIRE_RESUME") != "1":
        bad.append("PONE_STORE_LAT_ONCE=1 needs PONE_WIRE_RESUME=1 (a KVCache attached: the pool copy reads the view)")
    if env.get("PONE_P_TRACE", "0") == "1":
        # (store's direct-int sweep 12-04 after Z5: position values passed to a device op as a plain int are baked into a capture; these
        #  are safe only because of the composition, so a catalog that changes one of them must not replay P's chunk traces)
        if env.get("PONE_P_IND_FABRIC", "0") != "1":
            bad.append(
                "PONE_P_TRACE=1 needs PONE_P_IND_FABRIC=1 (window_send / snapshot_send take direct position values without it: a "
                "replay would use the capture's positions)"
            )
        slabs_off = (
            env.get("PONE_P_SLABS_OFF") == "1"
            and env.get("PONE_WIRE_RESUME") == "1"
            and env.get("DS41_STATIC_TABLES", "off") == "off"
        )
        if not slabs_off and env.get("PONE_P_TRACE_HIST", "") != "full":
            bad.append(
                "PONE_P_TRACE=1 with P's slabs kept needs PONE_P_TRACE_HIST=full (the slab history reads take direct positions "
                "otherwise: a replay would read the capture's rows)"
            )
        if env.get("DS41_ENGRAM_DEVICE", "off") == "on":
            bad.append(
                "PONE_P_TRACE=1 with DS41_ENGRAM_DEVICE=on: the device Engram path takes direct position values (a replay would "
                "use the capture's)"
            )
    if env.get("PONE_STORE_CARRY_SRC") == "ring":
        bad.append(
            "PONE_STORE_CARRY_SRC=ring builds programs per cap pattern on the request path, after rel7's captures (F-S10)"
        )
    if env.get("DSV41_APC_PAGED", "0") == "1" and env.get("DSV41_PONE_APC", "0") != "1":
        bad.append("DSV41_APC_PAGED=1 needs DSV41_PONE_APC=1 (rel7's PagedApc commits rel7's prefill state)")
    if env.get("DSV41_PONE_ENGRAM_PREPACK", "0") == "1" and not engram_share_on(env):
        bad.append(
            "DSV41_PONE_ENGRAM_PREPACK=1 needs DSV41_PONE_ENGRAM_SHARE=1 (the packed resident table needs no prepack)"
        )
    if engram_share_on(env):
        if env.get("DS41_ENGRAM_TABLE") != "shared":
            bad.append("DSV41_PONE_ENGRAM_SHARE=1 needs DS41_ENGRAM_TABLE=shared (P holds no table of its own)")
        if env.get("DS41_ENGRAM_DEVICE", "off") == "on" or env.get("DS41_ENGRAM_DEVICE_TABLES", "off") == "on":
            bad.append(
                "DSV41_PONE_ENGRAM_SHARE=1 with DS41_ENGRAM_DEVICE / _TABLES=on: the device tables are P's own copy"
            )
    if env.get("DSV41_PONE_IMAGES", "0") == "1":
        if env.get("DSV41_VISION", "0") != "1":
            bad.append("DSV41_PONE_IMAGES=1 needs DSV41_VISION=1 (rel7's vision tower makes P's image rows)")
        if env.get("P_VIS", "1") != "1":
            bad.append("DSV41_PONE_IMAGES=1 needs P_VIS=1 (P's VisionP: the image rows' override and bias_vl routing)")
    if bad:
        raise ValueError("DSV41_PONE=1: " + "; ".join(bad))
    return True


# ---- host math (torch only) -----------------------------------------------------------------------------------------------------------------


def ring_select_ids(ring, n, chips):
    """int64 [128]: carry row i (position p = n - 128 + i) -> its row of the mesh-gathered ring (owner x 192 + p % 192). The store's
    ``store_api.ring_select_ids`` (F-W1, moved there with the carry path, ssinghal/pone-store 94bb72edbf3); kept here for the wire's G0.
    """
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    return store_api.ring_select_ids(ring, n, chips)


def zone_plan(total, R, start=0, chunk=5120):
    """the request's P chunks [(lo, hi, last)] when it is cut on P's own grid = tail's ``p_tail.zone_plan`` (PONE_TAIL_STAIR read per
    call: split = a zone that would span two chunks is one, the chunk before it ends at floor512(n - R))"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT

    return PT.zone_plan(int(total), int(chunk), R=int(R), start=int(start))


def zone_flag(lo, hi, total, R, start=0, chunk=5120, carry_from=None):
    """P's begin_chunk ``last`` for chunk [lo, hi) of a request [start, total) that someone else chunked: tail's ``p_tail.zone_flag`` (one
    source: None = a zone chunk, False = layers 0-19 + layer 20's KV head; refuses a zone that starts too late unless the decoder carry
    was restored at the request's start, ``carry_from``, PONE_TAIL_RESUME_B=1). ``chunk``: unused (any chunking)."""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT

    return PT.zone_flag(int(lo), int(hi), int(total), R=int(R), start=int(start), carry_from=carry_from)


def piece_ends(total, R, start=0, chunk=5120):
    """the ends of the request's prefill pieces when the caller cuts them (the demo; the plugin cuts its own through
    pone_driver.plan_chunks): steps of ``chunk`` with tail's ``p_tail.piece_end`` (PONE_TAIL_STAIR=split: the piece before the zone ends
    at floor512(n - R))"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT

    out, pos, total = [], int(start), int(total)
    while pos < total:
        pos = PT.piece_end(pos, min(pos + int(chunk), total), total, int(chunk), R=int(R), start=int(start))
        out.append(pos)
    return out


# ---- the inner backend -----------------------------------------------------------------------------------------------------------------------


class _Req:
    __slots__ = (
        "rid",
        "slot",
        "total",
        "pos",
        "nocommit",
        "ids",
        "zone_lo",
        "last_lo",
        "chunks",
        "t0",
        "tail_bound",
        "start",
        "carry_b",
        "eager_left",
        "img",
        "park_mode",
        "size",
        "unpark_pending",
        "sw_parts",
        "sw_t0",
    )

    def __init__(self, rid, slot, total, nocommit, start=0):
        self.rid, self.slot, self.total, self.pos, self.nocommit = (
            rid,
            int(slot),
            int(total),
            int(start),
            bool(nocommit),
        )
        self.ids, self.zone_lo, self.last_lo, self.chunks = None, None, None, 0
        self.t0, self.tail_bound = time.perf_counter(), False
        # (the request's start, 0 in Phase A; carry_b: h when the APC restored the decoder layers' carry (part B) at h, apc row 6)
        self.start, self.carry_b = int(start), None
        # (chunks left to run EAGER: a resumed request's chunk at h and the next (PONE_WIRE_RESUME_EAGER_CHUNKS), also after an unpark;
        # img: an image chunk ran (never parked))
        self.eager_left = int(os.environ.get("PONE_WIRE_RESUME_EAGER_CHUNKS", "2")) if int(start) > 0 else 0
        self.img = False
        self.park_mode = None  # ("halo": wire's switch halos; "apc": a halo record through ApcBackend.park)
        self.size = (
            None  # (the request's ONE P chunk size, set at begin: pone_driver.request_size under DSV41_PONE_LANE)
        )
        # (an unpark's second half (seed + carry restore) still to run at the next chunk: preunpark bound it at a decode step)
        self.unpark_pending, self.sw_parts, self.sw_t0 = False, {}, None


class _SwitchClock:
    """per-switch timing parts (rr park / unpark, coordinator 12-04 ~06:40Z): ``with clock("part"):`` adds the part's host ms (and, under
    PONE_WIRE_SWITCH_SYNC=1, a device sync before and after it: synced ms, measurement runs only) to ``parts`` and to the backend's
    stats host_ms_switch_<part>; ``line`` logs one 'pone wire switch:' line per park / unpark (the rr sweep parses it)
    """

    def __init__(self, be, parts):
        self.be, self.parts = be, parts
        self.sync = os.environ.get("PONE_WIRE_SWITCH_SYNC", "0") == "1"

    def _sync(self):
        if self.sync:
            self.be.tt.synchronize_device(self.be.md)

    def __call__(self, part):
        import contextlib

        @contextlib.contextmanager
        def cm():
            self._sync()
            t = time.perf_counter()
            try:
                yield
            finally:
                self._sync()
                ms = 1e3 * (time.perf_counter() - t)
                self.parts[part] = round(self.parts.get(part, 0.0) + ms, 2)
                k = f"host_ms_switch_{part}"
                self.be.stats[k] = self.be.stats.get(k, 0.0) + ms

        return cm()

    def line(self, what, u, rid, c, total, mode, t0):
        st = getattr(self.be.store, "stats", {}) or {}
        extra = {}
        if what == "unpark":
            extra = {k: round(float(st.get(k, 0.0)), 2) for k in ("host_ms_bind_rebuild",) if k in st}
            extra.update(rebuild_kv_from=st.get("rebuild_kv_from"), rebuild_keys_from=st.get("rebuild_keys_from"))
        self.be.log(
            f"pone wire switch: {what} user {u} (request {rid}) at {c} of {total} ({mode}){' synced' if self.sync else ''}: "
            f"total {round(1e3 * (time.perf_counter() - t0), 2)} ms, parts {dict(self.parts)}{', ' + str(extra) if extra else ''}"
        )


class HaloRowsRefused(ValueError):
    """halo_rows could not read the carry at the asked position (no window holds [at - 128, at) any more): the APC record is skipped"""


class PoneBackend:
    """``PBackend`` (tt/pone_driver.py) of Phase A: the device work of a request on P, written into rel7's store.

    ``m``: rel7's model (md, U, pool, hasher / host_rows, sink.taps, tap_n). ``p``: P's in-process runner (``runtime``, ``kv``,
    ``chunk``, ``sp``, ``ids_ctx``, ``model``). ``store``: the PagedPStore. ``tail``: the PTail (taps, prev_cs, the first token from
    rel7's head on P's last layer output; with fewer than 21 P layers (the ladder's rungs 0-3 / 0-20) there is no decoder and every
    chunk runs every built layer). ``tt``: ttnn (a fake in the CPU tests). ``payload``: (ids np int64, lo, hi) -> P's device input
    (tests inject one).
    """

    def __init__(
        self,
        m,
        p,
        store,
        tail,
        *,
        slots=1,
        R=None,
        log=print,
        tt=None,
        payload=None,
        engram=None,
        carry=None,
        snap_scratch=None,
    ):
        if tt is None:
            import ttnn as tt
        self.tt, self.m, self.p, self.store, self.tail, self.log = tt, m, p, store, tail, log
        self.md = m.md
        self.csize = int(p.chunk)  # (P's chunk geometry: the main size)
        # (the 1024 lane: every chunk size P serves (its runtime's lanes, PONE_P_SIZES), ascending; a request runs one of them end to end)
        rt_sizes = getattr(p.runtime, "sizes", None)
        self.sizes = tuple(sorted({int(s) for s in (rt_sizes() if callable(rt_sizes) else [self.csize])}))
        self.last_size = {}  # (user -> the size of its last request: its slot's windows are that size's)
        self._inps = {}  # (the lane sizes' persistent P inputs, as _inp is the main size's)
        self.slots = int(slots)
        if self.slots != 1:
            raise ValueError(
                f"DSV41_PONE_P_SLOTS={slots}: Phase A runs one request in prefill at a time (the store binds one request; ST-5)"
            )
        if R is None:
            from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT

            R = PT.zone_rows()
        self.R = int(R)
        self.free_slots = list(range(self.slots))
        # (P's decoder layers 20-39 built: the zone flags of DECODER_SKIP=exact; none (the ladder's rungs): every chunk runs every layer)
        self.decoder = bool(getattr(p.model, "decoder", None))
        self.req = {}
        self.parked = {}  # (user -> its _Req, P slot given up at a chunk end: park / unpark, coordinator 12-03 ~17:45Z)
        # PONE_WIRE_SPLIT_LOG=1 (default off): one log line per request (at its end) with the host time of its parts: the store's bind (pages /
        # table / view rebuild), the APC restore's hooks (seed_history / put_carry / carry_restored / halo_rows), and per chunk (the first
        # 3 in full) ids / store.chunk / input / prefill_chunk call (traced or eager) / Engram / the final part (carries, tail, store finish)
        self.split_on = os.environ.get("PONE_WIRE_SPLIT_LOG", "0") == "1"
        self._splits = {}
        self.last_slot = {}
        self.done = {}
        self.last = {}
        self._payload = payload
        self._inp = None  # (the persistent P input: _input)
        self._apc = None  # (ApcBackend, via set_apc: rr parks through the APC where the switch halos cannot)
        self.engram = (os.environ.get("PONE_WIRE_ENGRAM", "1") == "1") if engram is None else bool(engram)
        rows, cols = (int(v) for v in tuple(self.md.shape))
        self.chips = rows * cols
        # the request's final carries: the store's (store_api.final_carry, PONE_STORE_CARRY_SRC; tests pass a stand-in). PONE_STORE_SNAP_AT=n:
        # the persistent 128-row scratch of store_api.snapshot_n_carry (allocated here, before rel7's captures)
        self._final_carry = carry
        # (always under PONE: the switch is read per call). P's served-slab geometry: [1, 1, 128, 512] bf16 ROW_MAJOR, DRAM ND-sharded in
        # 32-row shards (served.alloc_served): SnapshotSend's port cores write whole rows of one shard per packet; an interleaved target (one row
        # a page) is mis-addressed (g3c [M]: the owned blocks' rows wrong, local blocks right)
        self.snap_scratch = snap_scratch if snap_scratch is not None else self._new_scratch()
        # DSV41_RFP2_APC_HALO (tt/apc_halo_send.py): the APC halo records' owner-only rows, their own scratch (before rel7's captures)
        self.halo_send = None
        if snap_scratch is None and self.chips > 1:
            from models.demos.blackhole.deepseek_v41_flash.tt import apc_halo_send

            if apc_halo_send.mode() != "0":
                self.halo_send = apc_halo_send.HaloSend(self.md, self.p.runtime.layer_ids)
        # PONE_WIRE_SNAP_FINAL=1: P's served snapshots only on the request's final chunk (a zone chunk before it would write all 40, rewritten)
        self.snap_final = os.environ.get("PONE_WIRE_SNAP_FINAL", "0") == "1"
        # (Engram sharing: P's tails from rel7's history of the chunk's user; _CHECK = also P's own, raise on a difference)
        self.engram_share = engram_share_on()
        self.engram_share_check = os.environ.get("DSV41_PONE_ENGRAM_SHARE_CHECK", "0") == "1"
        self.stats = dict(
            requests=0, chunks=0, zone_chunks=0, carries=0, aborts=0, host_ms_chunk=0.0, host_ms_final=0.0,
            inflight_wait_ms=0.0, first_wait_ms=0.0,
        )  # fmt: skip
        self.prepack = engram_prepack_on()
        # (per layer: the sums of P's engram job times, live: hash / lookup / pack / upload / wait, prepacked / prepack_miss counts)
        self.stats["engram_ms"] = getattr(getattr(p, "model", None), "engram_acc", None)
        self.stats["prepack_calls"] = 0

    # ---- PBackend --------------------------------------------------------------------------------------------------------------------------
    def resume_ok(self):
        """Phase A (default): P reads its own slab between chunks, so a start at h > 0 cannot read [0, h) from the store: no hits.
        PONE_WIRE_RESUME=1 (Phase B: store's views + ST-3 carries + tail's row 6; default off): a request begins at the hit's h, when the
        store says so too (both views attached with their gathers, PONE_STORE_RESUME=1).
        """
        if os.environ.get("PONE_WIRE_RESUME", "0") != "1":
            return False
        ok = getattr(self.store, "resume_ok", None)
        return bool(ok()) if callable(ok) else True

    def begin(self, user, rid, start, total, nocommit, keys=None, src=None, image=False):
        u, start, total = int(user), int(start), int(total)
        if u in self.req:
            raise RuntimeError(f"pone wire: user {u} begins request {rid} while it holds request {self.req[u].rid}")
        # (resume_ok: the request begins at the hit's h (the store bound at h, r.start = h for tail's zone_flag with carry_from, apc row 6);
        # else a start > 0 the APC did not honour as a hit: Phase A computes from 0, PPrefill re-plans a text request from 0 (A-10))
        h = start if (start > 0 and self.resume_ok()) else 0
        if start > 0 and h == 0:
            self.log(f"pone wire: request {rid} on user {u} asked to start at {start}: Phase A computes it from 0")
        if u in self.parked:
            raise RuntimeError(
                f"pone wire: user {u} begins request {rid} while its request {self.parked[u].rid} is parked"
            )
        self._free_a_slot(u, rid)
        maxp = int(self.p.runtime.config.max_seq_len)
        if total > maxp:
            raise ValueError(f"pone wire: request {rid} has {total} tokens, P is built for {maxp} (P7_P_MAXSEQ)")
        slot = self.free_slots.pop(0)
        sp = self._sp(u)
        if sp is not None:
            sp.clear()
            sp.update(rid=rid, start=h, total=total, chunks=[], n_chunks=0)
            st0 = {k: v for k, v in getattr(self.store, "stats", {}).items() if str(k).startswith("host_ms_bind")}
        t_b = time.perf_counter()
        defer = h > 0 and os.environ.get("PONE_WIRE_DEFER_REBUILD", "0") == "1"
        # (an image request: the main size, P's VisionP is the main model's)
        size = self._request_size(h, total, image=image)
        try:
            # (VIEW_PREFIX: a cold bind's bytes are its own; a hit's are the APC entry's creator's (src from ApcBackend), unknown -> None)
            self._bind_store(
                u,
                h,
                total,
                rid,
                defer=defer,
                keys=keys,
                src=src if src is not None else (rid if h == 0 else None),
                size=size,
            )
        except BaseException:
            self.free_slots.insert(0, slot)
            raise
        if defer:
            self.stats["rebuild_deferred"] = self.stats.get("rebuild_deferred", 0) + int(self.rebuild_pending())
        if h > 0:
            self._bind_line("resume bind", u, rid, h, total)
        if sp is not None:
            sp["bind_ms"] = round(1e3 * (time.perf_counter() - t_b), 2)
            if defer:
                sp["rebuild_deferred"] = self.rebuild_pending()
            st1 = getattr(self.store, "stats", {})
            sp["bind_store"] = {
                k: round(float(st1.get(k, 0.0)) - float(st0.get(k, 0.0)), 2)
                for k in st1
                if str(k).startswith("host_ms_bind")
            }
        self.req[u] = _Req(rid, slot, total, nocommit, start=h)
        self.req[u].size = size
        if h > 0 and lane_resume_on() and size != self.csize:
            self.req[
                u
            ].eager_left = 0  # (PONE_P_TRACE_LANE_RESUME: a lane hit's chunks replay their resumed keys, captured in capture_traces)
        self.last_size[u] = size
        self.last_slot[
            u
        ] = slot  # (the APC's halo hooks read the slot's windows right after the final chunk released it)
        self.stats["requests"] += 1
        return h

    def _request_size(self, h, total, image=False):
        """the request's ONE chunk size (the driver's plan uses the same rule from the same (h, total, image): pone_driver.request_size); the
        main size without the lane, and for an image request (begin(image=True) from the driver: VisionP is the main model's)
        """
        from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

        if len(self.sizes) > 1 and PD.lane_on():
            return PD.request_size(h, total, self.sizes, image=image)
        return self.csize

    def _sized(self, size):
        """context: P at chunk size ``size`` (its lane's model, KV slots and runtime members: PInProc.as_size); the main size: nothing"""
        import contextlib

        if size is None or int(size) == self.csize or not hasattr(self.p, "as_size"):
            return contextlib.nullcontext()
        return self.p.as_size(int(size))

    def _model_of(self, size):
        """P's model at ``size`` (the lane's sibling, build_size; the main model otherwise)"""
        with self._sized(size):
            return self.p.model

    def _state_of(self, slot, size):
        """P's slot state of ``slot`` at ``size`` (the lane's states live in its lane; the object outlives the context)"""
        with self._sized(size):
            return self.p.runtime.state(self.p.kv, slot)

    def _ids(self, r, tokens):
        if r.ids is None:
            t = tokens.reshape(-1) if hasattr(tokens, "reshape") else np.asarray(tokens).reshape(-1)
            t = t[: r.total]
            r.ids = (t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t)).astype(np.int64)
            if r.ids.size < r.total:
                raise ValueError(f"pone wire: request {r.rid}: {r.ids.size} tokens given for a sequence of {r.total}")
        return r.ids

    def _input(self, ids, lo, hi, size=None):
        size = self.csize if size is None else int(size)
        if self._payload is not None:
            return self._payload(ids, lo, hi) if size == self.csize else self._payload(ids, lo, hi, size)
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as SR

        pay = SR.server_payload(ids[lo : lo + size], lo, hi, chunk=size, sp=int(self.p.sp))
        if os.environ.get("PONE_WIRE_PERSIST_INPUT", "1") != "1":
            return C.payload_tensor(self.md, pay)
        # (one persistent input, made at the first chunk (the warm, before rel7's and P's captures) and rewritten in place: the server's
        # Phase B boot [M .44 ~18:30Z] died on ttnn's trace allocation tracker, a per-chunk ttnn.to_device payload alive across P's replay;
        # the 1024 lane: one a size, each made by that size's first warm chunk)
        if size != self.csize:
            cur = self._inps.get(size)
            if cur is None or not cur.is_allocated():
                self._inps[size] = C.payload_tensor(self.md, pay)
                return self._inps[size]
            inp_ = cur
        elif self._inp is None or not self._inp.is_allocated():
            self._inp = C.payload_tensor(self.md, pay)
            return self._inp
        else:
            inp_ = self._inp
        tt = self.tt
        host = tt.from_torch(
            torch.from_numpy(np.asarray(pay).astype(np.int64)).to(torch.uint32),
            dtype=tt.uint32,
            layout=tt.ROW_MAJOR_LAYOUT,
            mesh_mapper=tt.create_mesh_mapper(
                self.md, tt.MeshMapperConfig(placements=[tt.PlacementShard(0), tt.PlacementReplicate()])
            ),
        )  # (the same layout as payload_tensor's, on the host: one h2d into the persistent input)
        tt.copy_host_to_device_tensor(host, inp_)
        return inp_

    def chunk(self, user, tokens, lo, hi, size, final, vis, want_logits):
        from models.demos.deepseek_v41_flash_d_p.tt import store_api, tail_api

        tt = self.tt
        u, lo, hi = int(user), int(lo), int(hi)
        if u in self.parked or getattr(self.req.get(u), "unpark_pending", False):
            # (its next piece: P's slot back, the request re-bound at its position; pre-unparked: only the seed + carry restore)
            self._unpark(u, tokens, lo)
        r = self.req.get(u)
        if r is None:
            raise RuntimeError(f"pone wire: chunk [{lo}, {hi}) of user {u} with no request bound (begin first)")
        if lo != r.pos:
            raise RuntimeError(
                f"pone wire: chunk [{lo}, {hi}) of user {u} (request {r.rid}): its P state ends at {r.pos}"
            )
        rs = self.csize if r.size is None else int(r.size)
        if int(size) != rs or not lo < hi <= lo + rs:
            raise ValueError(
                f"pone wire: chunk [{lo}, {hi}) as size {size}: request {r.rid} runs P's {rs} geometry only, end to end "
                f"(sizes {self.sizes}; DSV41_PONE_SIZES / pone_driver.request_size)"
            )
        if bool(final) != (hi == r.total):
            raise ValueError(f"pone wire: chunk [{lo}, {hi}) final={final}, the request ends at {r.total}")
        maxp = int(self.p.runtime.config.max_seq_len)
        if lo + rs > maxp:
            raise ValueError(
                f"pone wire: chunk [{lo}, {hi}) of request {r.rid} (began at {r.start}, {r.total} tokens) as size {rs} needs rows up to "
                f"{lo + rs}, past P's slot of {maxp}: its start does not fit (pone_driver.resume_fits caps APC hits)"
            )
        if vis is not None and getattr(self.p.runtime, "vision", None) is None:
            raise RuntimeError(
                "pone wire: an image chunk, but P has no VisionP (P_VIS=1 + DSV41_VISION=1 install it at P's build)"
            )
        if vis is not None and rs != self.csize:
            # (tail 12-04, c9z g4k2 [M]: VisionP is the main model's; an image request runs at the main size: begin(image=True))
            raise RuntimeError(
                f"pone wire: an image chunk [{lo}, {hi}) of request {r.rid} on the {rs} lane: image requests run at P's main size "
                f"{self.csize} (the driver's begin(image=True))"
            )
        t0 = time.perf_counter()
        ids = self._ids(r, tokens)
        t_ids = time.perf_counter()
        last = zone_flag(lo, hi, r.total, self.R, start=r.start, carry_from=r.carry_b) if self.decoder else None
        if last is None and r.zone_lo is None:
            r.zone_lo = lo
        if final:
            r.last_lo = lo
        rt = self.p.runtime
        if self.engram_share and getattr(self.m, "hasher", None) is not None:
            # (one history only while this wire writes rel7's history of u after every chunk (self.engram); warm / the trace capture
            #  pass turn that off for their junk requests, so P keeps its own tails there: es 12-03 18:42Z, CHECK caught it)
            bind_engram_tail(self._state_of(r.slot, rs), self.engram, self.m.hasher.st, u, self.engram_share_check)
        if self.tail is not None and not r.tail_bound:
            self.tail.bind(
                u, r.total, bool(want_logits), chunk=rs
            )  # (the request's P size: the lane's geometry under the 1024 lane)
            r.tail_bound = True
        prev_s = store_api.install(self.store)
        prev_t = tail_api.install(self.tail) if self.tail is not None else None
        inp = None
        # (PONE_WIRE_SNAP_FINAL: a zone chunk that is not the final one writes no served snapshot; the final chunk rewrites all of them)
        pm = self._model_of(rs)  # (the request's size's P model: the lane's sibling under the 1024 lane)
        no_snap = self.snap_final and last is None and not final and hasattr(pm, "_snapshot")
        if no_snap:
            pm._snapshot = _no_snapshot
            self.stats["snap_skipped_chunks"] = self.stats.get("snap_skipped_chunks", 0) + 1
        # (a resumed request's chunk at h and the one after it run EAGER, PONE_WIRE_RESUME_EAGER_CHUNKS (default 2): each layer's window
        # carry class at a resume (masked carry / rtail_end) is a host choice a capture would bake in; until perf-trace keys it)
        # (an armed APC tap (halo_tap.arm: the window pins pointed at the tap position on the host) is filled only by an EAGER chunk: a
        # replayed trace writes the capture's pin rows, so the tip record would be refused (apc f2a0cae13a6 / coordinator 12-04 ~06:00Z);
        # until the pin position is device data in the trace, a chunk with an armed tap runs eager)
        # (PONE_P_TRACE_PIN=1: the pin's position is device data inside the trace (perf-trace 825c6fc960c9): a replay fills the tap; no eager)
        tap_armed = (
            getattr(rt, "ptraces", None) is not None
            and os.environ.get("PONE_P_TRACE_PIN", "0") != "1"
            and any(hasattr(w, "_tap_pin_at") for w in self._windows_of(u).values())
        )
        pt_off = (r.eager_left > 0 or tap_armed) and getattr(rt, "ptraces", None) is not None
        pt_saved = rt.ptraces if pt_off else None
        if pt_off:
            rt.ptraces = None
            k_ = "resume_eager_chunks" if r.eager_left > 0 else "tap_eager_chunks"
            self.stats[k_] = self.stats.get(k_, 0) + 1
        why0 = sum(getattr(rt, "ptrace_why", {}).values()) if self.split_on else 0
        t_pre = time.perf_counter()
        try:
            self.store.chunk(lo, hi, rs)
            t_sc = time.perf_counter()
            inp = self._input(ids, lo, hi, rs)
            t_in = time.perf_counter()
            rt.keep_last_out = bool(final)
            kw = {"req_ids": ids} if getattr(self.p, "ids_ctx", None) is not None else {}
            with self._sized(
                rs
            ):  # (the 1024 lane: P's sibling, its KV slots and runtime lane for this request's chunks)
                rt.prefill_chunk(
                    inp,
                    self.p.kv,
                    slot_id=r.slot,
                    actual_start=lo,
                    actual_end=hi,
                    request_id=0,
                    last=last,
                    global_write_start=lo,
                    vis=vis,
                    **kw,
                )
        except BaseException:
            rt.keep_last_out = False
            self._drop_last_out()
            raise
        finally:
            if pt_off:
                rt.ptraces = pt_saved
            if no_snap:
                pm.__dict__.pop("_snapshot", None)
            if inp is not None and inp is not self._inp and inp is not self._inps.get(rs):
                tt.deallocate(inp)
            store_api.install(prev_s)
            if self.tail is not None:
                tail_api.install(prev_t)
        t_pc = time.perf_counter()
        if self.engram:
            self._engram(u, ids, lo, hi, vis)
        t_en = time.perf_counter()
        if (
            self.prepack and not final and rs == self.csize
        ):  # (prepack: the main size's engram worker; a lane chunk computes its own)
            self._prepack_next(r, ids, hi)
        t_pp = time.perf_counter()
        sp = self._sp(u)
        if sp is not None:
            ms = lambda a, b: round(1e3 * (b - a), 2)  # noqa: E731
            ch = dict(lo=lo, hi=hi, size=int(size), final=bool(final), zone=last is None, eager=pt_off or getattr(rt, "ptraces", None) is None
                      or sum(getattr(rt, "ptrace_why", {}).values()) > why0,
                      ids=ms(t0, t_ids), pre=ms(t_ids, t_pre), store_chunk=ms(t_pre, t_sc), input=ms(t_sc, t_in),
                      prefill=ms(t_in, t_pc), engram=ms(t_pc, t_en), prepack=ms(t_en, t_pp))  # fmt: skip
            sp["n_chunks"] += 1
            sp["chunks_ms"] = round(sp.get("chunks_ms", 0.0) + ms(t0, t_pp), 2)
            if len(sp["chunks"]) < 3:
                sp["chunks"].append(ch)
        r.pos = hi
        r.chunks += 1
        r.eager_left = max(0, r.eager_left - 1)
        r.img = r.img or vis is not None
        self.stats["chunks"] += 1
        self.stats["zone_chunks"] += last is None
        self.stats[f"chunks_{int(size)}"] = (
            self.stats.get(f"chunks_{int(size)}", 0) + 1
        )  # (sched: the lane's chunk count)
        ev = tt.record_event(self.md, 0)
        self.stats["host_ms_chunk"] += 1e3 * (time.perf_counter() - t0)
        if final:
            self.done[u] = self._final(u, r, bool(want_logits))
            if os.environ.get("DSV41_RFP2_SNAP_ML") in (
                "check",
                "checkstock",
            ):  # (rf-pstep2: the multi-layer snapshot sends vs the stock ones)
                same, diff = self._model_of(size).snap_ml_check()
                self.stats["rfp2_snap_same"] = self.stats.get("rfp2_snap_same", 0) + same
                self.stats["rfp2_snap_diff"] = self.stats.get("rfp2_snap_diff", 0) + diff
                print(
                    f"RFP2 snap ML check same {self.stats['rfp2_snap_same']} diff {self.stats['rfp2_snap_diff']}",
                    flush=True,
                )
        return ev

    def epre_first(self, user, tokens, lo, hi, size) -> int:
        """DSV41_PFINT_EEARLY=1 (pone_driver.PPrefill.run, right after a new request's bind): its first chunk [lo, hi) at ``size`` handed to
        P's engram prepack now, so the hash / gather / pack run on the engram workers while the host binds, restores and builds the chunk.
        The tail is the compressed ids of the request's own tokens [lo - 3, lo), what its history holds there once bound; the chunk's
        fill_tp uses the bytes only for exactly these ids and tail (else recomputes). -> engram layers queued (0: not applicable)
        """
        from models.demos.deepseek_v41_flash_d_p.tt.engram import tail_from_history
        from models.demos.deepseek_v41_flash_d_p.tt.settings import settings as SETTINGS
        from pf_two_node.ids_from_request import natural_ids

        r = self.req.get(int(user))
        if r is None or r.chunks or int(lo) != r.pos:
            return 0
        pm = self._model_of(int(size))
        if (
            SETTINGS.get("ENGRAM_PREPACK") != "on"
            or getattr(pm, "_engram_pool", None) is None
            or not getattr(pm, "_host_hide", False)
            or not getattr(pm, "engram", None)
        ):
            return 0
        ids = self._ids(r, tokens)
        toks = torch.from_numpy(natural_ids(ids, int(lo), int(hi), int(size)))
        hist = torch.from_numpy(ids[: int(lo)])
        epar = pm._epar() if hasattr(pm, "_epar") else {}
        n = 0
        for i, rows in pm.engram.items():
            if i not in pm._engram_full or rows._packed is not None:
                continue
            tail = tail_from_history(hist, int(lo), rows.new_tail(), rows.hasher.token_map)
            rows.prepack_submit(epar.get(int(i), pm._engram_pool), toks, tail, pm._hide_threads)
            n += 1
        return n

    def epre_at(self, user, tokens, lo, hi, size) -> int:
        """DSV41_PH_EARLY (lane rf-phost, default off; pone_driver.PPrefill.run, BEFORE a new request's bind): ``epre_first`` from the
        piece's own token ids, so the first chunk's Engram host bytes start on the engram workers at the start of the P call instead of
        after the bind / restore (~10 ms later on a hit). Its tail is the request's own tokens [lo - 3, lo), as epre_first's; the chunk's
        fill_tp uses the bytes only for exactly these ids and tail (else recomputes). -> engram layers queued (0: not applicable)
        """
        from models.demos.deepseek_v41_flash_d_p.tt.engram import tail_from_history
        from models.demos.deepseek_v41_flash_d_p.tt.settings import settings as SETTINGS
        from pf_two_node.ids_from_request import natural_ids

        u, lo, hi, size = int(user), int(lo), int(hi), int(size)
        if u in self.req or u in self.parked or size not in self.sizes:
            return 0
        pm = self._model_of(size)
        if (
            SETTINGS.get("ENGRAM_PREPACK") != "on"
            or getattr(pm, "_engram_pool", None) is None
            or not getattr(pm, "_host_hide", False)
            or not getattr(pm, "engram", None)
        ):
            return 0
        t = tokens.reshape(-1) if hasattr(tokens, "reshape") else np.asarray(tokens).reshape(-1)
        ids = (t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t)).astype(np.int64)
        if ids.size < hi:
            return 0
        toks = torch.from_numpy(natural_ids(ids, lo, hi, size))
        hist = torch.from_numpy(ids[:lo])
        epar = pm._epar() if hasattr(pm, "_epar") else {}
        n = 0
        for i, rows in pm.engram.items():
            if i not in pm._engram_full or rows._packed is not None:
                continue
            tail = tail_from_history(hist, lo, rows.new_tail(), rows.hasher.token_map)
            rows.prepack_submit(epar.get(int(i), pm._engram_pool), toks, tail, pm._hide_threads)
            n += 1
        return n

    def _prepack_next(self, r, ids, hi) -> int:
        """DSV41_PONE_ENGRAM_PREPACK=1: the request's next piece as the plugin cuts it (tail's piece_end on P's grid) handed to P's
        engram_prepack in P's host-id form (natural order, pad past its end: ids_from_request.natural_ids). A different next chunk (a
        user switch, another cut, image rows: the sentinel ids) is a miss: P recomputes, the same bytes either way."""
        from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
        from pf_two_node.ids_from_request import natural_ids

        nxt = PT.piece_end(hi, min(hi + self.csize, r.total), r.total, self.csize, R=self.R, start=r.start)
        if nxt <= hi:
            return 0
        toks = torch.from_numpy(natural_ids(ids, hi, nxt, self.csize))
        n = self.p.model.engram_prepack(toks, hi)
        self.stats["prepack_calls"] += 1 if n else 0
        return n

    def _engram(self, u, ids, lo, hi, vis=None):
        """rel7's host n-gram history of user u, positions [lo, hi) (decode hashes the new token with it); positions inside an image span
        (``vis.mask``, the chunk's VisChunk) are DEAD, as rel7's own hash writes them (token_mask: no n-gram spans an image)
        """
        m = self.m
        if getattr(m, "host_rows", None) is None or getattr(m, "hasher", None) is None:
            return
        st = m.hasher.st
        cap = int(st.cache.shape[1])
        if hi > cap:
            raise ValueError(f"pone wire: Engram history capacity {cap} < {hi}")
        row = st.token_map[torch.from_numpy(ids[lo:hi])]
        if vis is not None and bool(vis.mask.any()):
            m = vis.mask[: hi - lo]
            row = torch.where(m, torch.full_like(row, int(st.DEAD)), row)
        st.cache[u, lo:hi] = row

    def _free(self, *ts, keep=()):
        """free each distinct buffer once, never one of ``keep`` (a reshape / layout no-op may alias its input)"""
        kept = {k.buffer_address() for k in keep if k is not None and k.is_allocated()}
        for t in ts:
            if t is None or not t.is_allocated():
                continue
            a = t.buffer_address()
            if a in kept:
                continue
            kept.add(a)
            self.tt.deallocate(t)

    def carries(self, u, r, n=None, layers=None):
        """every built layer's window rows [n - 128, n) -> rel7's rings of user u (the store's put_carry: ring slots p % R, the rest zeroed).
        The rows come from the store's ``final_carry`` (ssinghal/pone-store 94bb72edbf3, PONE_STORE_CARRY_SRC, composed auto): the served
        snapshot by one page copy when it holds exactly [n - 128, n) (n a multiple of 64), else the ring gathered over the mesh + one select
        through the store's persistent id table (exact for any n, F-W1). Fixed shapes either way: warmed by ``warm``'s requests (17,920 and
        2,560 end on a block, 6,000 does not)."""
        from models.demos.deepseek_v41_flash_d_p.tt import store_api

        fc = self._final_carry or store_api.final_carry
        src = store_api.carry_source()
        st = self._state_of(r.slot, r.size)
        n = r.total if n is None else int(n)  # (a park: the carry at the request's position)
        layers = list(self.p.runtime.layer_ids) if layers is None else [int(L) for L in layers]
        if store_api.carry_batch_on() and getattr(self.store, "carry_all", None) is not None:
            # (PONE_STORE_CARRY_BATCH=1: every layer's rows into the store's carry_all at block carry_index(L) (= k: attached in
            # layer_ids order), then ONE put_carries; fc keeps snapshot_n with this layer's scratch batch)
            orders = store_api.final_carries(
                st.window,
                layers,
                n,
                self.store,
                src,
                fc=fc,
                fc_kw=lambda k: {"scratch": self.snap_scratch, "batch": k},
                free=self._free_carry,
            )
            self.stats["carries"] += len(orders)
            for order in orders.values():
                self.stats[f"carry_{order}"] = self.stats.get(f"carry_{order}", 0) + 1
            return
        kof = {int(L): k for k, L in enumerate(self.p.runtime.layer_ids)}  # (block k = layer k's scratch batch)
        for L in layers:
            k = kof[int(L)]
            wc = st.window[L]
            rows, order, owned = fc(wc, n, self.store, src, scratch=self.snap_scratch, batch=k)
            try:
                self.store.put_carry(int(L), rows, n, order=order)
            finally:
                if owned:
                    self._free_carry(wc, rows)
            self.stats["carries"] += 1
            self.stats[f"carry_{order}"] = self.stats.get(f"carry_{order}", 0) + 1

    def _free_carry(self, wc, rows):
        """free a carry the caller owns unless it aliases the window cache's own buffers (the ring path's shared zero carry or a full-range
        slice of its kept tail; p7_inproc._free_carry's rule)"""
        own = [getattr(getattr(wc, "tables", None), "zero_carry", None), getattr(getattr(wc, "ring", None), "t", None)]
        tail = getattr(wc, "_tail", None)
        if tail is not None:
            own.append(tail[1])
        self._free(rows, keep=tuple(x for x in own if x is not None))

    def _final(self, u, r, want_logits):
        """after the request's last chunk: rings, first token / taps / prev_cs (the tail), the store's finish; the slot is free again"""
        t0 = time.perf_counter()
        rt = self.p.runtime
        try:
            self.carries(u, r)
            self._sp_add(u, "final_carries_ms", t0)
            t_t = time.perf_counter()
            res = (None, None)
            if self.tail is not None:
                # (the chunk holding position n - 1: P's last layer output kept by keep_last_out; want_logits of the final chunk.
                # DSV41_PONE_DEFER_READ=1: a p_tail.PendingFirst, its reads queued behind the head; ``first`` waits for it)
                self.tail.req["want_logits"] = bool(want_logits)
                res = self._tail_finish(rt, r)
                r.tail_bound = False
            self._sp_add(u, "final_tail_ms", t_t)
            t_f = time.perf_counter()
            sstats = self.store.finish()
            self._sp_add(u, "final_store_finish_ms", t_f)
        finally:
            rt.keep_last_out = False
            self._drop_last_out()
        self._sp_flush(u, "final")
        self._release(u, r)
        self._stats_line()
        self.stats["host_ms_final"] += 1e3 * (time.perf_counter() - t0)
        self.last = dict(user=u, rid=r.rid, total=r.total, chunks=r.chunks, zone_lo=r.zone_lo, store=sstats,
                         s=round(time.perf_counter() - r.t0, 4))  # fmt: skip
        return res

    def _tail_finish(self, rt, r):
        """the tail's finish of a request. Trace B (PONE_TAIL_TRACE with PONE_P_TRACE_B): after a REPLAYED final chunk (rt.last_out_traced:
        last_out is that key's kept output) the finish's device half is its own trace per final key, captured right after the key's capture
        (boot capture pass) and replayed right after every replay of it, then the host half (reads; the outputs are the trace's). A final key
        without its finish trace (captured after the freeze is impossible) or an eager final chunk: PTail.finish as before (it never frees
        last_out)."""
        tail = self.tail
        ts = getattr(rt, "ptraces", None)
        if not (getattr(tail, "trace", False) and getattr(rt, "last_out_traced", False) and ts is not None):
            return tail.finish(rt.last_out, r.last_lo)
        # (perf-trace keepbuf: the replayed final's key; its kept output is the size's persistent buffer, rec.out is None)
        key = getattr(rt, "last_out_key", None)
        if key is None:  # (a runtime without it: the key whose kept output last_out is)
            key = next((k for k, rec in ts.traces.items() if rec.out is not None and rec.out is rt.last_out), None)
        if key is None or key not in ts.traces:
            return tail.finish(rt.last_out, r.last_lo)
        fkey = dataclasses.replace(key, kind=f"{key.kind}+fin")
        tail.finish_check(r.last_lo)
        if fkey not in ts.traces:
            if not (getattr(rt, "ptrace_capture", False) and not getattr(ts, "frozen", False)):
                self.stats["finish_eager"] = self.stats.get("finish_eager", 0) + 1
                return tail.finish(rt.last_out, r.last_lo)
            out = rt.last_out
            ts.capture(
                fkey, lambda: None, lambda: tail.finish_device(out), graph_check=getattr(ts, "graph_check", False)
            )
        ts.run(fkey, lambda: None)
        self.stats["finish_traced"] = self.stats.get("finish_traced", 0) + 1
        return tail.finish_host(*ts.traces[fkey].out, own=False)

    def _drop_last_out(self):
        """the final chunk's kept output: freed when it is P's (eager); a replayed final chunk's (rt.last_out_traced) is the trace's: only
        dropped (trace B: the next replay of that key writes the same buffers)"""
        rt = self.p.runtime
        lo = getattr(rt, "last_out", None)
        if lo is not None:
            if not getattr(rt, "last_out_traced", False):
                self.p.model.free(lo)
            rt.last_out = None
        rt.last_out_traced = False
        if hasattr(rt, "last_out_key"):
            rt.last_out_key = None

    def _release(self, u, r):
        self._drop_halos(u)
        self.req.pop(u, None)
        if r.slot not in self.free_slots:
            self.free_slots.append(r.slot)
            self.free_slots.sort()

    # ---- park / unpark (coordinator 12-03 ~17:45Z: rr with MAX_PARTIAL 0 on one P slot) ------------------------------------------------------
    def set_apc(self, apc_backend):
        """ApcBackend calls it at construction (apc e3554cfdba6): parks of requests the switch halos cannot carry (image requests, no halos)
        go through ``apc_backend.park`` (a halo record at c) / ``unpark``"""
        self._apc = apc_backend

    def _park_mode(self, u):
        """-> (mode, why): how user u's request can give up its P slot at its position: "halo" (a partial text request with the store's switch
        halos: the exact bf16 carry), "apc" (ApcBackend.park: a halo record at c; it may still refuse at park time: nocommit, not a 512 end,
        no slot), or (None, why not). Common: not final, no tail zone bound, the tail holding no taps / prev_cs, Phase B (resume_ok).
        """
        r = self.req.get(int(u))
        if r is None:
            return None, "no request"
        if r.pos >= r.total or int(u) in self.done:
            return None, "final"
        if r.zone_lo is not None:
            return None, "inside the tail zone"
        if r.size is not None and int(r.size) != self.csize:
            return None, "a 1024-lane request (its windows are the lane's replicated format: no park until checked)"
        tr = getattr(self.tail, "req", None) if r.tail_bound else None
        if tr is not None and (tr.get("tap_chunks") or tr.get("cs")):
            return None, "the tail holds taps / prev_cs of this request"
        if not self.resume_ok():
            return None, "not Phase B (resume_ok False)"
        # (PONE_WIRE_PARK_MODE (rr switch cost, coordinator 12-04 ~06:40Z): auto (default: halo for text, the APC for images) | apc (the
        # APC record first, halo as the fallback) | halo (text only): which path parks a text holder, for the switch-cost sweep)
        pm = os.environ.get("PONE_WIRE_PARK_MODE", "auto")
        apc_ok = self._apc is not None and hasattr(self._apc, "park")
        if pm == "apc" and apc_ok:
            return "apc", None
        if not r.img and getattr(self.store, "switch_halos", None) is not None:
            return "halo", None
        if apc_ok:
            return "apc", None
        if r.img:
            return None, "an image request and no APC park (set_apc)"
        return None, "no switch halos (PONE_STORE_SWITCH_HALO) and no APC park"

    def can_park(self, u):
        """-> None when user u's request can give up its P slot at its position, else why not (``_park_mode``)"""
        return self._park_mode(u)[1]

    def _free_a_slot(self, u, rid):
        """a P slot for user u's request: a free one, else the slot of a partial request parked first (one at most; the oldest binding)"""
        if self.free_slots:
            return
        why = {}
        for v in sorted(self.req, key=lambda b: self.req[b].t0):
            why[v] = self.can_park(v)
            if why[v] is None:
                why[v] = self.park(v, refusable=True)  # (None: parked; else the APC's reason, the next holder is tried)
                if why[v] is None:
                    return
        busy = {b: (r.rid, why.get(b)) for b, r in self.req.items()}
        from models.demos.blackhole.deepseek_v41_flash.tt.pone_driver import PBusy

        # (PBusy: PPrefill hands the request back to the plugin to retry later (rr: no RAISE out of the step); without the plugin's hook it stays loud)
        raise PBusy(
            f"pone wire: no free P slot for request {rid} (user {u}): {self.slots} P slot(s), busy (rid, why not parked) {busy}"
        )

    def park(self, u, refusable=False):
        """user u's partial request gives up its P slot at its position c (a chunk end). "halo": its window carries at c through the store
        (put_carry(s): rel7's rings + the switch halos, exact bf16). "apc": ApcBackend.park records P's carry at c as a halo record (BEFORE
        the slot goes: P's window still holds it). Then the store's binding finishes and the slot is freed. Nothing on the device is lost:
        the store holds [0, c) (pool, key slabs); ``_unpark`` binds it again at c. -> None (parked), or with ``refusable`` the APC's reason
        (nothing changed)."""
        u = int(u)
        mode, why = self._park_mode(u)
        if mode is None:
            raise RuntimeError(f"pone wire: user {u} cannot park: {why}")
        t0 = time.perf_counter()
        parts = {}
        sw = _SwitchClock(self, parts)
        if mode == "apc":
            with sw("apc_record"):
                why = self._apc.park(u)
            if why is not None:
                if refusable:
                    return f"APC park refused: {why}"
                raise RuntimeError(f"pone wire: user {u} cannot park through the APC: {why}")
        r = self.req.pop(u)
        r.park_mode = mode
        try:
            if mode == "halo":
                with sw("carries"):
                    self.carries(u, r, n=r.pos, layers=self._part_a())
            with sw("store_finish"):
                self.store.finish()
            if r.tail_bound:  # (nothing tapped yet (can_park): the binding goes, the next chunk binds the tail again)
                self.tail.req = None
                r.tail_bound = False
        finally:
            self.p.runtime.keep_last_out = False
            self._drop_last_out()
            if r.slot not in self.free_slots:
                self.free_slots.append(r.slot)
                self.free_slots.sort()
        self.parked[u] = r
        self._sp_add(u, "park_ms", t0)
        self.stats["parks"] = self.stats.get("parks", 0) + 1
        self.stats[f"parks_{mode}"] = self.stats.get(f"parks_{mode}", 0) + 1
        self.stats["host_ms_park"] = self.stats.get("host_ms_park", 0.0) + 1e3 * (time.perf_counter() - t0)
        self.log(f"pone wire: parked user {u} (request {r.rid}) at {r.pos} of {r.total} ({mode})")
        sw.line("park", u, r.rid, r.pos, r.total, mode, t0)
        return None

    def _bind_store(self, u, h, total, rid, defer=False, keys=None, src=None, size=None):
        """the store's binding of user u's request (store fa884eed7fc): tag = the request id on EVERY bind (its first and each unpark / resume),
        so its switch halos load only for the same request; a store without tags (Phase A fakes) is bound as before. ``defer`` (a resume at
        h > 0 under PONE_WIRE_DEFER_REBUILD=1, store lever 4 36985561a19): the rebuild at h is only planned; rebuild_step enqueues it a piece
        at a time between D's replays and the store's first chunk() drains what is left"""
        import inspect

        params = inspect.signature(self.store.bind).parameters
        kw = {"tag": rid} if "tag" in params else {}
        if defer and int(h) > 0 and "defer_rebuild" in params:
            kw["defer_rebuild"] = True
        if keys is not None and "keys" in params:
            # (PONE_STORE_VIEW_PREFIX, store 60ac9510753: the request's keys + the rid whose pool rows its [0, h) are; the store keeps each
            # view's prefix only when src matches the view's content; keys None: nothing tracked, a resume rebuilds in full)
            kw["keys"], kw["src"] = keys, src
        if size is not None and len(self.sizes) > 1 and "size" in params:
            # (the 1024 lane: a store with a block key cache per P size (store d0dfc6b0afc) writes the request's keys into its size's)
            kw["size"] = int(size)
        return self.store.bind(u, None, int(h), int(total), True, **kw)

    def _stats_line(self):
        """sched's c7 report: one 'pone wire stats:' line every PONE_WIRE_STATS_EVERY finished requests (default 50): finish traced / eager,
        halo rows refused (wire) / halo refused (APC), chunks per P size, tap-eager / resume-eager chunks"""
        self._n_final = getattr(self, "_n_final", 0) + 1
        every = int(os.environ.get("PONE_WIRE_STATS_EVERY", "50"))
        if every <= 0 or self._n_final % every:
            return
        st = self.stats
        apc = getattr(getattr(self, "_apc", None), "apc", None)
        keys = (
            "finish_traced",
            "finish_eager",
            "halo_rows_refused",
            "tap_eager_chunks",
            "resume_eager_chunks",
            "parks",
            "unparks",
        )
        d = {k: st.get(k, 0) for k in keys}
        d.update({k: v for k, v in st.items() if str(k).startswith("chunks_")})
        if apc is not None:
            d["apc_halo_refused"] = (getattr(apc, "stats", {}) or {}).get("halo_refused", 0)
        if (
            "ptrace_skipped_low_dram" in st
        ):  # (DSV41_PH_DRAM_MARGIN skipped every P chunk trace at boot: the free MiB/bank it saw)
            d["ptrace_skipped_low_dram"] = st["ptrace_skipped_low_dram"]
        self.log(f"pone wire stats: requests {self._n_final}: {d}")

    def _bind_line(self, what, u, rid, h, total):
        """one log line per resume bind / unpark (sched's rr report counts them): the store's rebuild of this bind, kv_from / keys_from ==
        h means nothing was rebuilt (VIEW_PREFIX kept the views)"""
        st = getattr(self.store, "stats", {}) or {}
        self.log(
            f"pone wire: {what} user {u} (request {rid}) at {h} of {total}: rebuild kv_from {st.get('rebuild_kv_from')} keys_from "
            f"{st.get('rebuild_keys_from')} h {st.get('rebuild_h')}{' deferred' if self.rebuild_pending() else ''}"
        )

    def rebuild_pending(self):
        """a deferred rebuild (bind(defer_rebuild=True)) still has pieces to enqueue"""
        f = getattr(self.store, "rebuild_pending", None)
        return bool(f()) if f is not None else False

    def rebuild_step(self, k=None):
        """store lever 4: enqueue up to ``k`` (PONE_WIRE_REBUILD_K, default 2) more pieces of the bound request's deferred rebuild; called
        between D's decode replays (PPrefill.rebuild_tick). -> True while pieces remain. No-op without a pending rebuild.
        """
        if not self.rebuild_pending():
            return False
        k = int(os.environ.get("PONE_WIRE_REBUILD_K", "2")) if k is None else int(k)
        t0 = time.perf_counter()
        more = bool(self.store.rebuild_step(k))
        self.stats["rebuild_ticks"] = self.stats.get("rebuild_ticks", 0) + 1
        dt = 1e3 * (time.perf_counter() - t0)
        self.stats["host_ms_rebuild_ticks"] = self.stats.get("host_ms_rebuild_ticks", 0.0) + dt
        b = getattr(self.store, "binding", None)
        if b is not None:
            sp = self._sp(b.user)
            if sp is not None:
                sp["rebuild_ticks"] = sp.get("rebuild_ticks", 0) + 1
                if not more:
                    sp["rebuild_done_in_ticks"] = True
        return more

    def _part_a(self):
        """the layers with a window carry at a chunk end outside the zone (p_apc.part_layers "A", the built ones; every built layer without
        P's decoder): what a park saves and an unpark loads (the decoder layers run only in the zone, their carry there is masked)
        """
        from models.demos.blackhole.deepseek_v41_flash.tt.p_apc import part_layers

        built = [int(L) for L in self.p.runtime.layer_ids]
        if not self.decoder:
            return built
        a = set(part_layers()["A"])
        return [L for L in built if L in a]

    def _unpark(self, u, tokens, lo, restore=None):
        """the parked request of user u back on a P slot at its position c (lo): the store bound at c (write_from = c: the views
        rebuilt), P's Engram history [0, c) seeded, the window carry of the part-A layers loaded from the switch halos (store_api.
        load_window_carry with rows None: exact), the chunk at c and the next eager (as a resume). A request pre-unparked at a decode
        step (preunpark: the slot + the bind, its rebuild deferred) only runs the second half here. ``restore``: unpark_with's.
        """
        r = self.parked.get(u)
        if r is None:  # (pre-unparked: bound already)
            r = self.req[u]
            if int(lo) != r.pos:
                raise RuntimeError(
                    f"pone wire: pre-unparked user {u} (request {r.rid}) is at {r.pos}, its next chunk starts at {lo}"
                )
            return self._unpark_finish(u, tokens, restore=restore)
        if int(lo) != r.pos:
            raise RuntimeError(
                f"pone wire: parked user {u} (request {r.rid}) is at {r.pos}, its next chunk starts at {lo}"
            )
        self._unpark_bind(u, defer=False)
        return self._unpark_finish(u, tokens, restore=restore)

    def unpark_with(self, user, lo, restore):
        """parkfix (g4k5_b16_43 [M], 12-05: 'user 13 holds no request in prefill'): user's request parked (or pre-unparked) BEFORE ITS FIRST
        CHUNK while its APC hit restore is still pending (a pre-bound resume that srpt's next pick parked: ApcBackend.chunk, before the
        pending restore's seed_history, which needs P's slot bound). The unpark's bind (P's slot, the store at c = the hit h), then
        ``restore()`` (ApcBackend: the hit's carry again from its records, part A and part B, pinned until its restored_done) in place of the
        switch halos' part-A load, and no seed here (ApcBackend seeds next, as at a first chunk): P's state at c is then the one the first
        chunk has without the park, bit for bit (the switch halos never held part B, the decoder carry a zone at the request's start reads
        through carry_from). -> True, or False when the user's request is neither parked nor pre-unparked (nothing done).
        """
        u = int(user)
        r = self.parked.get(u)
        if r is None:
            r = self.req.get(u)
            if r is None or not r.unpark_pending:
                return False
        if r.chunks or r.pos != r.start:
            raise RuntimeError(
                f"pone wire: unpark_with of user {u} (request {r.rid}): it ran {r.chunks} chunk(s) to {r.pos} from {r.start} (a hit's "
                "carry is the state at its start only)"
            )
        self._unpark(u, None, lo, restore=restore)
        return True

    def preunpark(self, u):
        """switch pre-bind (rr, coordinator 12-04 ~06:40Z; PONE_WIRE_DEFER_REBUILD=1): at a DECODE step before user u's parked request takes
        its next P step: P's slot (parking the holder if it must), the store bound at c with its rebuild DEFERRED (the pieces run between
        D's replays: rebuild_tick); the Engram history seed and the carry restore stay for the first chunk. -> c, or None (declined: not
        parked, DEFER off, no slot without a park the holder refuses)."""
        u = int(u)
        r = self.parked.get(u)
        if r is None or os.environ.get("PONE_WIRE_DEFER_REBUILD", "0") != "1":
            return None
        from models.demos.blackhole.deepseek_v41_flash.tt.pone_driver import PBusy

        try:
            self._unpark_bind(u, defer=True)
        except PBusy:
            self.stats["preunpark_declined_busy"] = self.stats.get("preunpark_declined_busy", 0) + 1
            return None
        self.stats["preunparks"] = self.stats.get("preunparks", 0) + 1
        return int(r.pos)

    def _unpark_bind(self, u, defer=False):
        """the first half of an unpark: a P slot (parking the oldest holder if it must) and the store bound at c"""
        r = self.parked[u]
        t0 = time.perf_counter()
        parts = r.sw_parts = {}
        r.sw_t0 = t0
        sw = _SwitchClock(self, parts)
        with sw("free_slot"):
            self._free_a_slot(u, r.rid)
        self.parked.pop(u)
        slot = self.free_slots.pop(0)
        try:
            # (VIEW_PREFIX: an unpark's [0, c) are the request's own bytes: with its keys a view that still holds them rebuilds nothing)
            # (apc 42b33b7b02c: the views are keyed by APC key tokens at every bind; the unpark passes the same keys (ApcBackend.view_keys),
            # else the request's ids (safe: they only stop the kept prefix at its first image span))
            keys = None
            if os.environ.get("PONE_STORE_VIEW_PREFIX", "0") == "1":
                vk = getattr(self._apc, "view_keys", None) if self._apc is not None else None
                keys = vk(u) if vk is not None else None
                if keys is None and r.ids is not None:
                    keys = torch.as_tensor(r.ids)
            with sw("bind"):
                self._bind_store(u, r.pos, r.total, r.rid, defer=defer, keys=keys, src=r.rid, size=r.size)
        except BaseException:
            self.free_slots.insert(0, slot)
            self.parked[u] = r
            raise
        r.slot = slot
        r.unpark_pending = True
        self.req[u] = r
        self.last_slot[u] = slot

    def _unpark_finish(self, u, tokens, restore=None):
        """the second half: P's Engram history [0, c) seeded, the part-A carry restored (switch halos, or the APC record); with ``restore``
        (unpark_with: a request parked before its first chunk) only ``restore()``, the caller seeds"""
        r = self.req[u]
        if not getattr(r, "unpark_pending", False):
            return None
        parts = getattr(r, "sw_parts", {})
        sw = _SwitchClock(self, parts)
        t1 = time.perf_counter()
        try:
            if restore is None:
                with sw("seed"), self._sized(
                    r.size
                ):  # (a lane request never parks today (can_park); its size's state if it ever does)
                    self.p.seed_history(r.slot, tokens, r.pos)
            with sw("restore"):
                if restore is not None:
                    restore()
                elif (
                    r.park_mode == "apc"
                ):  # (the record's carry -> put_carry (rel7's rings) + carry_restored(rows=): ApcBackend.unpark)
                    self._apc.unpark(u)
                else:
                    with self._sized(r.size):
                        self.p.carry_restored(self.store, r.slot, "A", r.pos, self._part_a())
        except BaseException:
            self.drop(u)
            raise
        r.unpark_pending = False
        r.eager_left = int(os.environ.get("PONE_WIRE_RESUME_EAGER_CHUNKS", "2"))
        t0 = getattr(r, "sw_t0", t1)
        self._sp_add(u, "unpark_ms", t0)
        self._bind_line(f"unparked ({r.park_mode})", u, r.rid, r.pos, r.total)
        if restore is not None:
            self.stats["unparks_hit_restore"] = self.stats.get("unparks_hit_restore", 0) + 1
            self.log(
                f"pone wire: user {u} (request {r.rid}) parked before its first chunk: unparked at {r.pos} with its APC hit's carry (A + B)"
            )
        self.stats["unparks"] = self.stats.get("unparks", 0) + 1
        self.stats["host_ms_unpark"] = self.stats.get("host_ms_unpark", 0.0) + 1e3 * (time.perf_counter() - t0)
        sw.line("unpark", u, r.rid, r.pos, r.total, r.park_mode, t0)
        return None

    def _sp(self, u):
        return self._splits.setdefault(int(u), {"chunks": [], "n_chunks": 0}) if self.split_on else None

    def _sp_add(self, u, key, t0):
        d = self._sp(u)
        if d is not None:
            d[key] = round(d.get(key, 0.0) + 1e3 * (time.perf_counter() - t0), 2)

    def _sp_flush(self, u, why):
        d = self._splits.pop(int(u), None) if self.split_on else None
        if d is not None:
            import json

            d["end"] = why
            self.log("pone wire split: " + json.dumps(d, default=str))

    def _drop_halos(self, u):
        """store 17:25Z (a latent wrong output): a user's switch halos never outlive its request (finish, abort, preempt: every _release;
        and the warm user's after warm), so no later request of that user id loads another request's window rows at a matching h. Store's
        SwitchHalos.drop when it has one, else its host bookkeeping (held[(user, layer)])."""
        sh = getattr(self.store, "switch_halos", None)
        if sh is None:
            return
        if hasattr(sh, "drop"):
            sh.drop(int(u))
            return
        held = getattr(sh, "held", None)
        if isinstance(held, dict):
            for k in [k for k in held if int(k[0]) == int(u)]:
                del held[k]

    def wait(self, ev):
        t0 = time.perf_counter()
        self.tt.event_synchronize(ev)
        self.stats["inflight_wait_ms"] += 1e3 * (time.perf_counter() - t0)

    @staticmethod
    def resolve(v):
        """(token, logits row) of a final chunk: a tuple, or a p_tail.PendingFirst (DSV41_PONE_DEFER_READ=1) waited for here"""
        return v.result() if hasattr(v, "result") else v

    def first(self, users, want_logits):
        """the step's one wait (DSV41_PONE_DEFER_READ=1: the reads were queued behind each final user's head; the carries' / prev_cs' work
        and the store's finish were enqueued before it)"""
        out = {}
        for u in users:
            if int(u) not in self.done:
                raise RuntimeError(f"pone wire: no first token for user {u} (its last chunk did not run)")
            t0 = time.perf_counter()
            out[int(u)] = self.resolve(self.done.pop(int(u)))
            self.stats["first_wait_ms"] += 1e3 * (time.perf_counter() - t0)
        return out

    def drop(self, user):
        """finish / abort / preempt (host only; pages and the APC binding go back through Model.release_user): the store's and the
        tail's binding, the P slot and a kept last output. P's slot state needs nothing: the next request starts at 0 there.
        """
        u = int(user)
        self.resolve(self.done.pop(u, None))  # (a pending read's host copies must land before they go)
        if u in self.parked:  # (an abort of a parked request: nothing bound, its halos go)
            self.parked.pop(u)
            self.stats["aborts"] += 1
            self._drop_halos(u)
            self._sp_flush(u, "abort (parked)")
            return
        r = self.req.get(u)
        if r is None:
            return
        self._sp_flush(u, "abort")
        self.stats["aborts"] += 1
        try:
            if r.tail_bound and self.tail is not None:
                self.tail.unbind()
            if self.store.binding is not None and self.store.binding.user == u:
                # (store: an aborted request's last chunk is not committed to the views (VIEW_PREFIX) and a deferred rebuild's plan goes)
                (getattr(self.store, "abort", None) or self.store.finish)()
        finally:
            self.p.runtime.keep_last_out = False
            self._drop_last_out()
            self._release(u, r)

    # ---- before rel7's first capture ---------------------------------------------------------------------------------------------------------
    WARM_REQUESTS = (
        3 * 5120
        + 2560,  # cold / continued non-zone chunks, a continued first zone chunk, a continued partial zone chunk
        2560,  # a cold partial zone chunk (the whole request in the zone)
        6000,  # a cold full zone chunk, then a continued partial one
    )
    SPLIT_WARM = (
        10317  # (PONE_TAIL_STAIR=split: [0, 5120) / [5120, 7168) a partial non-zone chunk / [7168, 10317) the zone)
    )

    # ---- P's chunk traces (perf-trace, ssinghal/pone-trace; PONE_P_TRACE_RUN=1, composed) ----------------------------------------------
    TRACE_REQUEST = None  # (None: 3 full chunks + half of one = cold [0, c) and continued [c, 2c) non-zone chunks; the zone / final eager)
    TRACE_B_REQUESTS = (
        None  # (PONE_P_TRACE_B: the extra junk request lengths of the capture pass; None: _trace_b_requests())
    )
    # (perf-trace's c7 served list (state/pone_trace_to_wire.md 09:05Z), c = 5120: 3c + 4000 -> zone_p+out+pin (tip 18944 inside the on-grid
    #  final), 3c + 3584 -> zone_p+out (tip = n), 2c -> zone+out, c / 2 + 40 -> zone_p_cold+out+pin (tip 2560), c / 2 -> zone_p_cold+out,
    #  c -> zone_cold+out; each final key's +fin right after it. The 1024 lane (requests the driver sizes 1024, cold n <= 2048): 1000 ->
    #  zone_p_cold+out+pin, 512 -> zone_p_cold+out, 1024 -> zone_cold+out, 1800 -> zone_cold r0 + zone_p+out+pin r64, 1536 -> zone_cold r0 +
    #  zone_p+out r64, 2048 -> zone_cold r0 + zone+out r64. The same lengths run in the boot warm before rel7's captures (F-S10: the pin's /
    #  ring_rep's programs built there))
    LANE_TRACE_REQUESTS = (1000, 512, 1024, 1800, 1536, 2048)

    def _trace_b_requests(self):
        c = self.csize
        five = (3 * c + 4000, 3 * c + 3584, 2 * c, c // 2 + 40, c // 2, c)
        if not self._added():
            return tuple(self.TRACE_B_REQUESTS or five) + (
                tuple(self.LANE_TRACE_REQUESTS) if self._lane_requests() else ()
            )
        # (DSV41_RFP2_FINAL_SIZES: each length still lands on the size whose keys it is for: c // 2 (+ 40) would run at 3072 now, so the main
        #  size's cold partial keys come from 3584 / 3624; the lane list keeps its lane lengths only (1800 / 1536 / 2048 ran at 5120 before,
        #  at 3072 now: the added size's keys come from _size_requests, after the budget check))
        lane = tuple(n for n in self.LANE_TRACE_REQUESTS if self._request_size(0, n) == self.sizes[0])
        return tuple(self._main_len(n) for n in (self.TRACE_B_REQUESTS or five)) + (
            lane if self._lane_requests() else ()
        )

    # ---- DSV41_RFP2_FINAL_SIZES: the added sizes' junk requests (the key list: the comment above apply_final_sizes) -------------------------
    SIZE_HIT_SUFFIX = (2048, 2000)  # (the tip at the end: no tap; a tap at the tip h + 1536 inside the chunk: "+pin")

    def _added(self):
        """the DSV41_RFP2_FINAL_SIZES sizes P serves (between the lane and the main size); () when the flag is off"""
        from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

        fs = set(PD.final_sizes())
        return tuple(s for s in self.sizes[1:-1] if s in fs) if fs and len(self.sizes) > 2 and PD.lane_on() else ()

    def _main_len(self, n):
        """a junk request length meant for the main size: unchanged, or (it would land on an added size) moved above the largest added size
        with the same offset on the 512 grid (2560 -> 3584, 2600 -> 3624 at 3072: a cold partial zone chunk, tip at / inside the end)
        """
        a = max(self._added(), default=0)
        if not a or self._request_size(0, n) == self.csize:
            return n
        return a + 512 + n % 512

    def _warm_requests(self):
        """WARM_REQUESTS, each on the size it was meant for (_main_len)"""
        return tuple(self._main_len(n) for n in self.WARM_REQUESTS) if self._added() else tuple(self.WARM_REQUESTS)

    def _size_requests(self):
        """the added sizes' cold junk requests: S (zone_cold+out), S - 512 (zone_p_cold+out, tip at the end), S - 472 (zone_p_cold+out+pin, the
        tip S - 512 inside); () when off"""
        return tuple(n for S in self._added() for n in (S, S - 512, S - 472) if self._request_size(0, n) == S)

    # (the capture pass's hit classes at an added size S, "q/pin" or "q/nopin" in capture order: q = h mod S on the 512 grid, its ring
    #  h mod 192 follows from q (3072 = 16 x 192): @0 r0, @512 r128, @1024 r64, @1536 r0, @2048 r128, @2560 r64. Default at 3072: the six
    #  classes' +pin finals (a hit's tip floor512(n) is almost always inside its final chunk), ordered by the served B=4 asks
    #  (szon_b4 [M], 118 finals at 3072: @2560 27, @1024 25, @2048 19, @512 16, @1536 16, @0 14; no non-pin zone_p final asked).
    #  DSV41_RFP2_SIZE_HIT_CLASSES overrides, e.g. "2560/pin,1024/pin,0/nopin")
    SIZE_HIT_CLASSES = {3072: ("2560/pin", "1024/pin", "2048/pin", "512/pin", "1536/pin", "0/pin")}

    def _size_hit_classes(self, S):
        """[(q, pin)] the capture pass's hit classes at added size S (SIZE_HIT_CLASSES, DSV41_RFP2_SIZE_HIT_CLASSES; another S: every
        class on the 512 grid, +pin, ascending)"""
        v = os.environ.get("DSV41_RFP2_SIZE_HIT_CLASSES", "").strip()
        spec = [x.strip() for x in v.split(",") if x.strip()] if v else list(self.SIZE_HIT_CLASSES.get(int(S), ()))
        if not spec:
            spec = [f"{q}/pin" for q in range(0, int(S), 512)]
        out = []
        for x in spec:
            q, _, kind = x.partition("/")
            q, kind = int(q), (kind or "pin")
            if kind not in ("pin", "nopin") or q % 512 or not 0 <= q < int(S):
                raise ValueError(
                    f"DSV41_RFP2_SIZE_HIT_CLASSES: {x!r} is not q/pin or q/nopin with q = h mod {S} on the 512 grid"
                )
            if (q, kind == "pin") not in out:
                out.append((q, kind == "pin"))
        return out

    def _size_hits(self, grid=None):
        """[(h, n)] of the added sizes' APC-hit junk requests. grid None (the capture pass): one request a planned class
        (_size_hit_classes, in its order): h = the smallest position of class q (q, or S for q 0), suffix 2000 for a +pin final (the tip
        h + 1536 inside the chunk), 2048 without (the tip at the end). grid 512 (the boot warm): every class on the grid with both suffixes,
        so an eager hit of any class finds its programs built. Needs what a lane hit needs (_lane_hits); without start classes at S only
        the aligned class. [] when off"""
        from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
        from models.demos.blackhole.deepseek_v41_flash.tt.p_apc import part_layers
        from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PTS

        if not self._added():
            return []
        resume_b = not self.decoder or (PT.resume_b_on() and bool(part_layers()["B"]))
        if not (lane_resume_on() and self.resume_ok() and resume_b):
            return []
        maxp = int(self.p.runtime.config.max_seq_len)
        out = []
        for S in self._added():
            if grid is not None:  # (the boot warm: every class, both suffixes)
                pairs = [(h, h + s) for h in [S] + list(range(int(grid), S, int(grid))) for s in self.SIZE_HIT_SUFFIX]
            else:
                classes = os.environ.get("PONE_P_TRACE_START_CLASS", "0") == "1" and PTS.start_class_on(S)
                pairs = [
                    (q or S, (q or S) + (2000 if pin else 2048))
                    for q, pin in self._size_hit_classes(S)
                    if classes or q == 0
                ]
            out += [(h, n) for h, n in pairs if n <= maxp and self._request_size(h, n) == S]
        return out

    def _size_key_plan(self, S):
        """the trace keys the capture pass plans at added size S (kind + ring, each + its "+fin"; the list above apply_final_sizes): the
        cold finals of _size_requests and the hit finals of _size_hits. "+pin" only where a tap arms (DSV41_PONE_APC=1 with PONE_P_TRACE_PIN=1);
        [] without trace B (no final keys at all)"""
        from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PTS

        if os.environ.get("PONE_P_TRACE_B", "0") != "1":
            return []
        pin = os.environ.get("DSV41_PONE_APC", "0") == "1" and os.environ.get("PONE_P_TRACE_PIN", "0") == "1"
        bodies = []

        def add(kind, h):
            ring = h % PTS.RING if (h % S or PTS.ring_bucketed(S, self.chips)) else -1
            if (kind, ring) not in bodies:
                bodies.append((kind, ring))

        cold = [n for n in self._size_requests() if self._request_size(0, n) == S]
        for n in cold:
            tip = n // 512 * 512
            add(
                "zone_cold+out"
                if n == S
                else "zone_p_cold+out" + ("+pin" if pin and 0 < tip < n and tip >= WINDOW else ""),
                0,
            )
        for h, n in self._size_hits():
            if self._request_size(h, n) != S:
                continue
            tip, q = n // 512 * 512, h % S
            tag = f"@{q}" if q else ""
            add(
                ("zone" if n - h == S else "zone_p")
                + tag
                + "+out"
                + ("+pin" if pin and h < tip < n and tip - WINDOW >= h else ""),
                h,
            )
        return [f"{k}{f} r{r}" for k, r in bodies for f in ("", "+fin")]

    def _warm_size_hits(self, user, halos, grid=512, prefix_capture=True):
        """the added sizes' APC-hit junk requests (_size_hits on ``grid``) through _warm_hit_list. -> requests run"""
        return self._warm_hit_list(
            user, halos, self._size_hits(grid), "size_hits", "added-size APC-hit requests", 900, "pone-wire-shit",
            prefix_capture=prefix_capture,
        )  # fmt: skip

    def _size_keys_held(self, S, pt):
        """the trace keys of size S already captured (a hit's prefix [0, h) at S may have captured its cold keys earlier in the pass)"""
        return sum(1 for k in (getattr(pt, "traces", None) or {}) if getattr(k, "chunk", None) == int(S))

    def _size_reserve_mib(self):
        """DSV41_RFP2_FINAL_SIZES: the trace region (MiB a bank) the added sizes' planned keys need; the main size's hit captures (and
        DSV41_PH_HIT_BUDGET's pairs) stop this much earlier, so the added sizes' keys, captured after them, still fit. 0 when off
        """
        return sum(len(self._size_key_plan(S)) * key_mib(S) for S in self._added())

    def _capture_sizes(self, user):
        """capture_traces, DSV41_RFP2_FINAL_SIZES: the added sizes' planned keys (_size_key_plan) checked against the trace region
        (check_size_trace_budget: the boot fails naming the shortfall), then their cold and hit junk requests captured (the hits' prefixes
        capture nothing); logs the measured MiB a key. -> stats dict"""
        pt = getattr(self.p.runtime, "ptraces", None)
        plan = {S: max(0, len(self._size_key_plan(S)) - self._size_keys_held(S, pt)) for S in self._added()}
        plan = {S: n for S, n in plan.items() if n}
        if not plan:
            return None
        margin = float(os.environ.get("DSV41_PFOPT_HIT_FREE_MIN", "4"))
        free0, dram0 = self._trace_free_mib(), self._dram_free_mib()
        stats = dict(
            planned=plan,
            need_mib_bank=sum(n * key_mib(S) for S, n in plan.items()),
            free_mib_bank=free0,
            dram_free_mib_bank=dram0,
        )
        self.stats["size_traces"] = stats
        check_size_trace_budget(plan, free0, dram0, margin, log=self.log)
        pt = getattr(self.p.runtime, "ptraces", None)
        before = set(getattr(pt, "traces", {}) or {})
        mib0 = self._trace_mib()
        halos = os.environ.get("DSV41_PONE_APC", "0") == "1"
        self.warm(user, sizes=self._size_requests(), park=False)
        eng, self.engram = self.engram, False
        try:
            self._warm_size_hits(user, halos, grid=None, prefix_capture=False)
            self._drop_halos(user)
        finally:
            self.engram = eng
        mib1 = self._trace_mib()
        new = [k for k in getattr(pt, "traces", {}) or {} if k not in before]
        got = {S: sum(1 for k in new if getattr(k, "chunk", None) == S) for S in plan}
        stats.update(captured=got, trace_mib_bank=(mib0, mib1))
        n_new = sum(got.values())
        if n_new and math.isfinite(mib1 - mib0):
            stats["measured_mib_key"] = round((mib1 - mib0) / n_new, 3)
        self.log(
            f"pone wire: DSV41_RFP2_FINAL_SIZES keys planned {plan}, captured {got}; trace region {mib0:.1f} -> {mib1:.1f} MiB/bank "
            f"(measured {stats.get('measured_mib_key', float('nan'))} MiB a key: DSV41_RFP2_KEY_MIB)"
        )
        return stats

    # (the 1024 lane: requests the lane runs (pone_driver.request_size) in the boot warm and, under trace B, in the capture pass: a cold full
    #  lane chunk (zone, the whole request), a cold partial one with its served snapshot inside it (zone_p_cold; trace B's chunk key refuses a
    #  partial chunk whose snapshot starts before it) and a short one (eager under trace B: its snapshot starts before the chunk). Under trace
    #  B the partial one also declares P's ring_rep words (PONE_P_TRACE_RING_REP) before the freeze.)
    LANE_REQUESTS = (1024, 724, 100)
    # (DSV41_PFSHORT_TRACE: a cold lane request whose cap is 0 (n < 64); LANE_REQUESTS' 100 is the cap-64 one. Under trace B both are
    #  captured as their "+s<cap>" keys; the boot warm builds their programs before rel7's captures)
    SHORT_REQUESTS = (40,)

    def _warm_pieces(self, user, ids, start, n, want_logits, halos, park_warm=False, one_chunk=False):
        """a junk request's chunks [start, n) at its ONE size (begun by the caller): the APC's halo path as ApcBackend._one runs it (a tap armed
        at the tip inside the final chunk, the carry rows at every 512-grid chunk end and at the tap, freed), the park / unpark warm once.
        -> park_warm left"""
        cs = int(self.req[int(user)].size or self.csize)  # (the request's ONE size: the 1024 lane's for a short one)
        lo = int(start)
        ends = piece_ends(n, self.R, start=lo, chunk=cs) if self.decoder else range(lo + cs, n + cs, cs)
        if one_chunk and n - lo <= cs:
            # (DSV41_PH_HIT_PAIRS: a served hit whose suffix fits one chunk is ONE final piece [h, n) (pone_driver.plan_chunks splits only a
            # piece longer than a chunk), also above R: its key is the served one (zone_p@q with the decoder windows and the tip's pin), not
            # the tail split's two pieces)
            ends = [n]
        for hi in ends:
            hi = min(hi, n)
            # (the APC's halo path as ApcBackend._one runs it: a tap armed at the tip inside the final chunk, the carry rows at every chunk end
            # and at the tap, freed; builds those programs before rel7's captures, F-S10)
            tip = n // 512 * 512
            tap = tip if (halos and hi == n and lo < tip < hi and tip - WINDOW >= lo) else None
            armed = tap is not None and bool(self.tap_arm(user, tap))
            try:
                self.chunk(user, ids, lo, hi, cs, hi == n, None, want_logits)
                # (only where the APC asks: a chunk end on the 512 grid (p_apc.block_ends), the armed tip; pb4 [M .32]: the rows at a warm
                # request's end 6000 are not kept under snapshot128 and the APC never asks for them)
                for at in [x for x in (hi, tap if armed else None) if x is not None and x % 512 == 0] if halos else ():
                    self.free_rows(user, self.halo_rows(user, at, list(self.p.runtime.layer_ids)))
            finally:
                if armed:
                    self.tap_disarm(user)
            if park_warm and hi < n and self.can_park(user) is None:
                self.park(user)  # (the next chunk unparks it: bind at hi, the halos' load, Engram seed)
                park_warm = False
            lo = hi
        return park_warm

    # ---- the 1024 lane's APC hits traced (PONE_P_TRACE_LANE_RESUME, default off; coordinator 12-04, perf-trace's key list) ------------------
    # (the 6 classes of a lane hit's chunk at h: h mod 1024 in {0, 512} (START_CLASS "@512") x h mod 192 in {0, 64, 128} (ring); suffix 700: a
    # tap at the tip h + 512 inside the final chunk (zone_p+out+pin), 512: the tip at the end (no tap); 1700 / 1536: two-chunk lane hits,
    # only when DSV41_PONE_LANE_MAX > 1024 (a request runs one size: the rule decides)
    LANE_HIT_H = (1024, 1536, 2048, 2560, 3072, 3584)
    LANE_HIT_SUFFIX = (700, 512)
    LANE_HIT_SUFFIX_2 = (1700, 1536)

    def _lane_hits(self):
        """[(h, n)] of the lane APC-hit junk requests: PONE_P_TRACE_LANE_RESUME=1, the lane on, a resumable store (Phase B); [] otherwise. Only
        pairs the size rule puts on the lane (pone_driver.request_size)"""
        from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
        from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
        from models.demos.blackhole.deepseek_v41_flash.tt.p_apc import part_layers

        # (a lane hit's zone starts at h: tail's zone_flag needs the decoder carry restored there (PONE_TAIL_RESUME_B, part B = the APC's
        #  PONE_TAIL layers; both composed in Phase B); without them no lane hit can run at all)
        resume_b = not self.decoder or (PT.resume_b_on() and bool(part_layers()["B"]))
        if not (lane_resume_on() and len(self.sizes) > 1 and PD.lane_on() and self.resume_ok() and resume_b):
            return []
        sfx = self.LANE_HIT_SUFFIX + (self.LANE_HIT_SUFFIX_2 if PD.lane_max() > 1024 else ())
        maxp = int(self.p.runtime.config.max_seq_len)
        return [
            (h, h + s)
            for h in self.LANE_HIT_H
            for s in sfx
            if h + s <= maxp and self._request_size(h, h + s) == self.sizes[0]
        ]

    # ---- the main size's APC hits traced (DSV41_PFOPT_HIT_TRACES, default off) --------------------------------------------------------------
    # (an APC hit at h on the 512 grid whose suffix is above the lane runs its chunk at h on the main size; its key is the start class
    # (h mod chunk, h mod 192) with the resumed window pattern, and without a capture of that key the chunk runs eager. One h per class,
    # the smallest on the grid: chunk / 512 x 3 classes off the grid (27 at 5120) + the aligned one. Suffix 2000: one partial zone chunk
    # with the tip tap inside it, the served first-piece final (zone_p@q+out+pin, + its +fin))
    MAIN_HIT_SUFFIX = (2000,)

    def _main_hits(self):
        """[(h, n)] of the main size's APC-hit junk requests: DSV41_PFOPT_HIT_TRACES=1 with trace B, start classes for the main size and a
        resumable store (Phase B); [] otherwise. DSV41_PFOPT_HIT_SUFFIX (comma list) overrides MAIN_HIT_SUFFIX; DSV41_PFOPT_HIT_MAX caps the
        number of classes (in the order below); DSV41_PFOPT_HIT_CLASSES ("q/r,..." with r -1 for the aligned class) picks and orders them. Each h is above twice the lane's maximum, so the hit's prefix runs on the main size too.
        """
        from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
        from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
        from models.demos.blackhole.deepseek_v41_flash.tt.p_apc import part_layers
        from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PTS

        resume_b = not self.decoder or (PT.resume_b_on() and bool(part_layers()["B"]))
        c = int(self.csize)
        if not (
            hit_traces_on()
            and os.environ.get("PONE_P_TRACE_B", "0") == "1"
            and PTS.start_class_on(c)
            and self.resume_ok()
            and resume_b
        ):
            return []
        a = max(self._added(), default=0)
        sfx = [int(v) for v in os.environ.get("DSV41_PFOPT_HIT_SUFFIX", "").split(",") if v.strip()] or (
            list(self.MAIN_HIT_SUFFIX) if not a else [a + 928]
        )  # (DSV41_RFP2_FINAL_SIZES: a 2000 suffix runs at 3072 now; a + 928 (4000) keeps the tip tap inside the main-size chunk)
        cap = int(os.environ.get("DSV41_PFOPT_HIT_MAX", "0"))
        maxp = int(self.p.runtime.config.max_seq_len)
        period = c * PTS.RING // math.gcd(c, PTS.RING)
        if ph_hit_budget_on():
            # (DSV41_PH_HIT_BUDGET: every class x suffix pair in served-benefit order; _warm_hit_list stops at the budget. The > R pairs restore
            # part A only (DSV41_PFINT_HIT_NOB_SUFFIX's rule, the key the served > R hits ask); they are the extras of the A/B switch
            # DSV41_PH_KEYS_BASE_ONLY (the release plan captures <= R pairs only))
            lo_h0 = (2 * (PD.lane_max() if PD.lane_on() else 0)) // 512 * 512 + 512
            first = {}
            for h in range(lo_h0, lo_h0 + period + 1, 512):
                first.setdefault((h % c, h % PTS.RING if h % c else -1), h)
            pairs = ph_budget_pairs(first, lambda h, n: n <= maxp and self._request_size(h, n) == c)
            self._ph_extra_idx = {k for k, p in enumerate(pairs) if p[2] > 2688}
            self._ph_nob = {p[2] for p in pairs if p[2] > 2688}
            self._ph_budget = True
            return [(h, n) for h, n, _ in pairs]
        hp = [v.strip() for v in os.environ.get("DSV41_PH_HIT_PAIRS", "").split(",") if v.strip()]
        if hp:
            # (lane rf-phost lever c, default off: the (start class, suffix) pairs to capture, in this order (served frequency of the eager
            # hit finals); "q/r/s", r -1 for the aligned class; a trailing "*" marks a pair beyond the release plan (its keys are listed in
            # runtime.ph_extra_keys: DSV41_PH_KEYS_BASE_ONLY=1 then runs them eager, the A/B's base arm in one boot). Each class's first h
            # of the scan below, as the groups use)
            lo_h0 = (2 * (PD.lane_max() if PD.lane_on() else 0)) // 512 * 512 + 512
            first = {}
            for h in range(lo_h0, lo_h0 + period + 1, 512):
                first.setdefault((h % c, h % PTS.RING if h % c else -1), h)
            out, extra = [], set()
            for v in hp:
                ex = v[-1:] in ("*", "+")  # ("+": the same mark, safe in an unquoted shell word)
                q, r, sx = (int(x) for x in v.rstrip("*+").split("/"))
                h = first.get((q, r))
                if h is None or h + sx > maxp or self._request_size(h, h + sx) != c:
                    continue
                if ex:
                    extra.add(len(out))
                out.append((h, h + sx))
            self._ph_extra_idx = extra
            return out
        seen, groups = set(), []
        lo_h = (
            max(2 * (PD.lane_max() if PD.lane_on() else 0), a) // 512 * 512 + 512
        )  # (a: the prefix [0, h) above the added sizes too)
        for h in range(lo_h, lo_h + period + 1, 512):
            cls = (h % c, h % PTS.RING if h % c else -1)
            if cls in seen:
                continue
            pairs = [(h, h + s) for s in sfx if h + s <= maxp and self._request_size(h, h + s) == c]
            if pairs:
                seen.add(cls)
                groups.append((cls, pairs))
        # (the aligned class first: one class, ~14 % of the eager first-piece finals at B=16 [M rel10 AgentX]; the off-grid classes are
        # ~2-5 % each. A capture pass the trace region cuts short keeps the most frequent class)
        groups.sort(key=lambda g: g[0][0] != 0)
        want = [v.strip() for v in os.environ.get("DSV41_PFOPT_HIT_CLASSES", "").split(",") if v.strip()]
        if want:  # ("q/r" in capture order, r -1 for the aligned class: only these classes)
            rank = {tuple(int(x) for x in v.split("/")): k for k, v in enumerate(want)}
            groups = sorted((g for g in groups if g[0] in rank), key=lambda g: rank[g[0]])
        if cap:
            groups = groups[:cap]
        return [pr for _, pairs in groups for pr in pairs]

    def _warm_main_hits(self, user, halos, free_min=None):
        """the main size's APC-hit junk requests (_main_hits) through _warm_hit_list: every program in the boot warm, the resumed keys of each
        start class (+ their +fin) in capture_traces. -> requests run"""
        return self._warm_hit_list(
            user,
            halos,
            self._main_hits(),
            "main_hits",
            "main-size APC-hit requests",
            600,
            "pone-wire-mhit",
            free_min,
            os.environ.get("DSV41_PFOPT_HIT_PREFIX_CAPTURE", "1") == "1",
        )

    def _warm_lane_hits(self, user, halos):
        """each lane APC-hit junk request (_lane_hits): its prefix [0, h) cold (its pool pages stay; its final carries put rel7's rings at h),
        then a request begun AT h as an APC hit begins it (Phase B: the store bound at h, the views rebuilt from the pool, the lane's key cache by
        bind(size=)), the Engram history and parts A / B carried at h (seed_history, carry_restored from the rings: the APC's restore; the same
        host state as its halo rows), its lane chunk(s) [h, n) with the tap as tap_at; released. In the boot warm: every program; in
        capture_traces: the resumed lane keys (+ their +fin). -> requests run"""
        # (DSV41_RFP2_FINAL_SIZES: the prefixes [0, h) of 1536 / 2048 / 2560 / 3072 run at 3072 now; they capture nothing, so every 3072 key
        #  comes from _capture_sizes after its budget check. The lane / 5120 keys those prefixes captured are the warm list's anyway)
        return self._warm_hit_list(
            user, halos, self._lane_hits(), "lane_hits", "lane APC-hit requests", 300, "pone-wire-hit",
            prefix_capture=not self._added(),
        )  # fmt: skip

    def _warm_hit_list(self, user, halos, hits, stat, label, id0, rid, free_min=None, prefix_capture=True):
        """the APC-hit junk requests ``hits`` [(h, n)] as _warm_lane_hits describes, for any size. ``free_min`` (MiB a bank): stop before a
        request once the trace region has less free (the capture pass of a size whose keys may not all fit). ``prefix_capture`` False: the
        prefix requests capture nothing. -> requests run"""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_apc import part_layers

        if not hits:
            return 0
        m = self.m
        built = [int(L) for L in self.p.runtime.layer_ids]
        part_b = [L for L in built if L in set(part_layers()["B"])] if self.decoder else []
        # DSV41_PFINT_HIT_NOB_SUFFIX (comma list, default empty): hit requests with these suffixes restore part A only, as a served hit
        # whose APC record has no part B: its zone then starts at n - R, not at h, and its chunk replays the key with the decoder layers'
        # windows masked, which the part-B junk requests never capture
        nob = {int(v) for v in os.environ.get("DSV41_PFINT_HIT_NOB_SUFFIX", "").split(",") if v.strip()}
        budget = stat == "main_hits" and getattr(self, "_ph_budget", False)
        if budget:  # (DSV41_PH_HIT_BUDGET: the > R pairs part A only, as served)
            nob |= set(getattr(self, "_ph_nob", ()))
        b_margin = float(os.environ.get("DSV41_PH_DRAM_MARGIN", "66"))
        b_key = float(os.environ.get("DSV41_PH_KEY_MIB", "1.9"))
        b_cap = float(os.environ.get("DSV41_PH_HIT_MAX_MIB", "0"))
        b_dram0, b_why, b_keys0 = (
            self._dram_free_mib(),
            None,
            len(getattr(getattr(self.p.runtime, "ptraces", None), "traces", {}) or {}),
        )
        mib0 = self._trace_mib()
        ran = 0
        extra = getattr(self, "_ph_extra_idx", set()) if stat == "main_hits" else set()
        ts_ = getattr(self.p.runtime, "ptraces", None)
        for k, (h, n) in enumerate(hits):
            if budget and getattr(self.p.runtime, "ptrace_capture", False):
                b_why = ph_budget_stop(self._trace_free_mib(), self._dram_free_mib(), b_key, free_min or 0.0, b_margin,
                                       self._trace_mib() - mib0, b_cap)  # fmt: skip
                if b_why is not None:
                    self.log(f"pone wire: {label}: hit budget stop before pair {k} of {len(hits)} ({h} x {n}): {b_why}")
                    break
            keys0 = set(ts_.traces) if (k in extra and ts_ is not None) else None
            mibk = self._trace_mib()
            if free_min is not None and self._trace_free_mib() < free_min:
                self.log(
                    f"pone wire: {label}: trace region free {self._trace_free_mib():.1f} < {free_min} MiB/bank, "
                    f"{len(hits) - k} of {len(hits)} requests not captured (their chunks stay eager)"
                )
                break
            ids = torch.full((n,), id0 + k, dtype=torch.long)
            rt = self.p.runtime
            cap0 = getattr(rt, "ptrace_capture", False)
            if cap0 and not prefix_capture:
                rt.ptrace_capture = (
                    False  # (the prefix's chunks replay or run eager; only the hit's keys take trace memory)
                )
            try:
                self.begin(user, f"{rid}-{k}-prefix", 0, h, True)
                self._warm_pieces(user, ids, 0, h, False, halos)
                self.first([user], False)  # (the prefix's pages stay: the hit's bind at h rebuilds the views from them)
            finally:
                rt.ptrace_capture = cap0
            got = self.begin(user, f"{rid}-{k}", h, n, True)
            if got != h:
                raise RuntimeError(
                    f"pone wire: {label}: junk request at {h} began at {got} (resume_ok {self.resume_ok()})"
                )
            self.seed_history(user, ids, h)
            self.carry_restored(user, "A", h, self._part_a())
            if part_b and (n - h) not in nob:
                self.carry_restored(user, "B", h, part_b)  # (a lane hit's zone starts at h: zone_flag needs carry_from)
            elif part_b:
                # (a served hit without part B binds a slot whose decoder windows never computed [h - 128, h): their carry is masked at h.
                #  This junk request's own prefix just computed those rows, so mark them skipped, as the served state has them)
                wins = self._windows_of(user)
                for L in sorted(set(getattr(self.p.model, "decoder", None) or part_b)):
                    w = wins.get(int(L))
                    if w is not None and hasattr(w, "skip"):
                        w.skip(0, h)
            self._warm_pieces(
                user,
                ids,
                h,
                n,
                k % 2 == 1,
                halos,
                one_chunk=bool(extra) or stat == "main_hits" and hasattr(self, "_ph_extra_idx"),
            )
            self.first([user], False)
            m.release_user(user)
            getattr(m, "tap_n", {}).pop(int(user), None)
            ran += 1
            if keys0 is not None:  # (DSV41_PH_HIT_PAIRS: the keys this extra pair captured)
                new = set(ts_.traces) - keys0
                rt_ = self.p.runtime
                rt_.ph_extra_keys = getattr(rt_, "ph_extra_keys", set()) | new
                self.log(
                    f"pone wire: {label}: extra pair {h} x {n}: {len(new)} keys, {self._trace_mib() - mibk:.2f} MiB/bank"
                )
        mib1 = self._trace_mib()
        if budget and getattr(self.p.runtime, "ptrace_capture", False):
            nk = len(getattr(getattr(self.p.runtime, "ptraces", None), "traces", {}) or {}) - b_keys0
            self.log(
                f"pone wire: hit budget: captured {ran} of {len(hits)} pairs ({nk} keys, extras {len([x for x in extra if x < ran])}), skipped "
                f"{len(hits) - ran} ({b_why or 'none'}); trace region {mib1 - mib0:.1f} MiB/bank used, free {self._trace_free_mib():.1f}; DRAM free "
                f"{b_dram0:.1f} -> {self._dram_free_mib():.1f} MiB/bank (margin {b_margin}, cap {b_cap or 'none'})"
            )
        self.stats[stat] = dict(requests=ran, trace_mib_bank=(mib0, mib1))
        self.log(f"pone wire: {label} {ran} (h x n {hits[:ran]}); trace region {mib0:.1f} -> {mib1:.1f} MiB/bank")
        return ran

    def _dram_free_mib(self):
        """the DRAM's free MiB a bank (inf where it cannot be read)"""
        try:
            tt = self.tt
            return float(tt.get_memory_view(self.md, tt.BufferType.DRAM).total_bytes_free_per_bank) / 2**20
        except Exception:  # noqa: BLE001
            return float("inf")

    def _trace_free_mib(self):
        """the trace region's free MiB a DRAM bank (inf where it cannot be read: no stop)"""
        try:
            tt = self.tt
            return float(tt.get_memory_view(self.md, tt.BufferType.TRACE).total_bytes_free_per_bank) / 2**20
        except Exception:  # noqa: BLE001
            return float("inf")

    def _trace_mib(self):
        """the trace region's allocated MiB a DRAM bank (ttnn's TRACE memory view; nan where it cannot be read)"""
        try:
            tt = self.tt
            return float(tt.get_memory_view(self.md, tt.BufferType.TRACE).total_bytes_allocated_per_bank) / 2**20
        except Exception:  # noqa: BLE001
            return float("nan")

    def _lane_requests(self):
        """the 1024 lane's junk request lengths (LANE_REQUESTS) when P serves a lane and the lane is on; () otherwise"""
        from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

        if not (len(self.sizes) > 1 and PD.lane_on()):
            return ()
        return tuple(self.LANE_REQUESTS) + (self.SHORT_REQUESTS if pfshort_trace_boot() else ())

    def capture_store_traces(self):
        """store lever 1, late capture (g4e trackgate): the views' rebuild pieces warmed eagerly in build_backend are captured here, once, AFTER
        rel7's last capture (no program is built after this point: nothing lands on their scratch). -> the number of views captured
        """
        if getattr(self, "_store_traces_done", False):
            return 0
        self._store_traces_done = True
        st = self.store
        views, seen = [
            getattr(st, "kv_cache", None),
            getattr(st, "key_block", None),
            *(getattr(st, "key_blocks", None) or {}).values(),
        ], set()
        views = [v for v in views if v is not None and not (id(v) in seen or seen.add(id(v)))]
        if not any(getattr(v, "_late_capture", False) for v in views):
            return 0
        if hasattr(
            st, "capture_rebuild_traces"
        ):  # (store bee5e67b60b: every attached view, the per-size key caches included; idempotent)
            n = int(st.capture_rebuild_traces() or 0)
        else:
            n = 0
            for v in views:
                if getattr(v, "_late_capture", False):
                    n += int(v.capture_rebuild_trace() or 0)
        mib = {
            type(v).__name__ + (f"@{v.S}" if hasattr(v, "S") else ""): round(v.trace_bytes_per_chip() / 2**20, 1)
            for v in views
            if hasattr(v, "trace_bytes_per_chip")
        }  # (c9: one entry a grid: the 1024 lane's key cache has its own pieces)
        mib["total"] = round(sum(mib.values()), 1)
        self.log(f"pone wire: store rebuild traces captured after rel7's last capture ({n} captures; MiB a chip {mib})")
        return n

    def capture_traces(self, user):
        """once, AFTER rel7's last capture (generator_vllm: after the vision tower's): a junk request through ``warm`` while P's runtime
        captures the chunks its trace set keys (the non-final, non-zone 5120 chunks: cold at 0, continued at a multiple), then the set is
        frozen. Every program was built by ``warm`` before rel7's first capture: the capture pass must build none (F-S10), counted with the
        device program cache (P's prepared programs live in Python dicts: perf-trace asserts those). -> dict(traces, why, new_programs, s)
        """
        self.capture_store_traces()  # (store lever 1's pieces first: after rel7's last capture, before P's chunk traces)
        rt = self.p.runtime
        pt = getattr(rt, "ptraces", None)
        if pt is None or getattr(pt, "frozen", False):
            return None
        t0 = time.perf_counter()
        c0 = int(self.md.num_program_cache_entries()) if hasattr(self.md, "num_program_cache_entries") else None
        n = self.TRACE_REQUEST or 3 * self.csize + self.csize // 2
        sizes = (n,)
        if os.environ.get("PONE_P_TRACE_B", "0") == "1":
            # (trace B: the zone / final keys before the freeze: n's own continued zone chunk + partial final chunk ('+out'), then a final
            #  FULL zone chunk at a continued start, a cold partial zone request (zone_p_cold, the whole request in one chunk), and a cold full
            #  zone chunk followed by a continued partial final; one zone_p trace serves every end (END_MASK). The tail's finish traces are
            #  captured right after each final key's capture (_tail_finish).)
            sizes += (
                self._trace_b_requests()
            )  # (perf-trace's c7 list: the 5120 finals incl. +pin, the lane's r0 / r64 keys)
            sizes += self._lane_requests()  # (the 1024 lane's zone / zone_p_cold keys, each request one lane chunk)
        if ph_hit_budget_on() and self._dram_free_mib() < float(os.environ.get("DSV41_PH_DRAM_MARGIN", "66")):
            # (DSV41_PH_HIT_BUDGET: below the capture pass's measured transient the pass would run out of DRAM (c16: 59.2 MiB/bank free, OOM in its
            # first request): no P chunk trace this boot, loudly (an ERROR line now, and a field in every 'pone wire stats' line); P runs eager,
            # the server still comes up)
            msg = ph_low_dram_message(
                self._dram_free_mib(), float(os.environ.get("DSV41_PH_DRAM_MARGIN", "66")), len(sizes)
            )
            self.log(msg)
            from loguru import logger as _lg

            _lg.error(msg)
            self.stats["ptrace_skipped_low_dram"] = round(self._dram_free_mib(), 1)
            pt.freeze()
            return None
        rt.ptrace_capture = True
        p0 = self.stats.get("parks", 0)
        # (PONE_WIRE_CAPTURE_RESUME=1, default off until its device check: the capture's junk request parks / unparks so the resumed class
        # is captured too)
        cap_resume = os.environ.get("PONE_WIRE_CAPTURE_RESUME", "0") == "1"
        mib0 = self._trace_mib()
        try:
            self.warm(user, sizes=sizes, park=cap_resume)
            if self._lane_hits():  # (PONE_P_TRACE_LANE_RESUME: the resumed lane keys, captured on the same pass)
                eng, self.engram = self.engram, False
                try:
                    self._warm_lane_hits(user, os.environ.get("DSV41_PONE_APC", "0") == "1")
                    self._drop_halos(user)  # (the junk requests' halos: never loaded by a real request of this user)
                finally:
                    self.engram = eng
            if os.environ.get(
                "DSV41_PH_ONE_KEYS", ""
            ):  # (lane rf-phost: single served non-final keys, before the hit extras)
                from models.demos.blackhole.deepseek_v41_flash.tt import ph_keys as PK

                eng, self.engram = self.engram, False
                try:
                    PK.run(self, user, os.environ.get("DSV41_PONE_APC", "0") == "1")
                    self._drop_halos(user)
                finally:
                    self.engram = eng
            if (
                self._main_hits()
            ):  # (DSV41_PFOPT_HIT_TRACES: the main size's resumed keys per start class, while the region has room)
                eng, self.engram = self.engram, False
                try:
                    self._warm_main_hits(
                        user,
                        os.environ.get("DSV41_PONE_APC", "0") == "1",
                        free_min=float(os.environ.get("DSV41_PFOPT_HIT_FREE_MIN", "4")) + self._size_reserve_mib(),
                    )
                    self._drop_halos(user)
                finally:
                    self.engram = eng
            if self._added():
                # (DSV41_RFP2_FINAL_SIZES: the added sizes' keys AFTER the main size's hits (the budget rule: at B=8 / 16 a 5120 hit pair
                #  is worth more a MiB); all of them or the boot fails (check_size_trace_budget), never a partial set)
                self._capture_sizes(user)
        finally:
            rt.ptrace_capture = False
            pt.freeze()
        self.stats["trace_mib_bank"] = (mib0, self._trace_mib())
        c1 = int(self.md.num_program_cache_entries()) if c0 is not None else None
        out = dict(traces=[str(k) for k in getattr(pt, "traces", {})], why=dict(getattr(rt, "ptrace_why", {}) or {}),
                   new_programs=None if c0 is None else c1 - c0, s=round(time.perf_counter() - t0, 2),
                   resumed_class=self.stats.get("parks", 0) > p0)  # fmt: skip
        self.stats["trace_capture"] = out
        self.log(f"pone wire: P traces captured {out}")
        if out["new_programs"]:
            self.log(
                f"pone wire: WARNING: the trace capture built {out['new_programs']} device programs after rel7's captures (F-S10)"
            )
        if (
            self._added()
        ):  # (DSV41_RFP2_FINAL_SIZES: the L1_SMALL left at the end of the boot: the reserve the headroom check needs)
            log_mem_after_sizes(self.md, log=self.log, tag="after P's captures")
        if hasattr(
            self.m, "mem_report"
        ):  # (perf-trace c7: the trace region after P's traces (~14 MiB/bank [E] for trace B + the lane))
            self.m.mem_report(f"pone wire: after P's chunk traces ({len(out['traces'])} keys)")
        return out

    # ---- the resume hooks (store ST-3 / apc's contract rows 4, 5, 6, 8: forwards to PInProc; ssinghal/pone-store 9577e30bce6) ------------
    def _req_of(self, user):
        r = self.req.get(int(user))
        if r is None:
            raise RuntimeError(f"pone wire: user {user} holds no request in prefill (no P slot bound)")
        return r

    def seed_history(self, user, tokens, h, image_spans=None, sentinel=None):
        """row 8: P's slot id history [0, h) from the request's tokens (the Engram tails of the chunk at h)"""
        t0 = time.perf_counter()
        r = self._req_of(user)
        try:
            with self._sized(
                r.size
            ):  # (the 1024 lane: the request's size's slot state, PInProc reads runtime.state(self.kv, slot))
                return self.p.seed_history(r.slot, tokens, int(h), image_spans, sentinel)
        finally:
            self._sp_add(user, "seed_history_ms", t0)

    def put_carry(self, user, layer, rows, end):
        """row 4: a layer's window rows [end - 128, end) (natural order) -> the bound user's rings"""
        b = getattr(self.store, "binding", None)
        if b is not None and int(b.user) != int(user):
            raise RuntimeError(f"pone wire: put_carry for user {user}, the store is bound to user {b.user}")
        t0 = time.perf_counter()
        try:
            return self.p.put_carry(self.store, int(layer), rows, int(end))
        finally:
            self._sp_add(user, "put_carry_ms", t0)

    # ---- the APC's halo hooks (apc A-9 row 1, state/pone_apc_to_wire.md: no halo record = no hit at that block; pb3 [M .32]: without
    # them every turn-2 lookup missed, "halo records 0 taps 0 (missed 8)"): d_p tt/halo_tap over the user's P slot's window caches
    # ({layer: TtWindowCache}, the pins of WINDOW_KV_KEEP=snapshot128)
    def _windows_of(self, user):
        # (the request's slot, or the slot its just-finished request ran in: ApcBackend commits the final chunk after inner.chunk, whose
        # _final released the request; the slot's windows hold its rows until the next begin)
        r = self.req.get(int(user))
        slot = r.slot if r is not None else self.last_slot.get(int(user))
        if slot is None:
            raise RuntimeError(f"pone wire: user {user} has no P slot (no request began)")
        size = r.size if r is not None else self.last_size.get(int(user))
        return self._state_of(slot, size).window

    def halo_rows(self, user, at, layers):
        """{layer: the window rows [at - 128, at)}. Where the layer's ring holds them (a chunk end): the store's select_carry, every op
        fixed-shape (one program set, warmed with the final carries; pb5 [M .44] F-S10: wc.carry's ring read sliced the gathered rings
        at owner / slot offsets, a new program per offset at serve time). Elsewhere (the tip tap: P's pin; a masked layer: the zero
        carry): halo_tap's wc.carry."""
        from models.demos.deepseek_v41_flash_d_p.tt import halo_tap, store_api

        t0 = time.perf_counter()
        wins, at = self._windows_of(user), int(at)
        out, other = {}, []
        hs = self.halo_send  # (DSV41_RFP2_APC_HALO: the owner-only send where it serves, the stock path elsewhere)
        hmode = apc_halo_send_mode() if hs is not None else "0"
        epoch = self.stats.get("chunks", 0)
        pre = {}
        if hmode in ("2", "check2"):  # (one multi-layer send for every layer it serves; the rest per layer below)
            pre = hs.batch(
                wins,
                layers,
                at,
                epoch,
                lambda wc: getattr(wc, "ring", None) is not None
                and not getattr(wc, "carry_masked", lambda a: False)(at)
                and at >= WINDOW
                and wc.ring.holds(at - WINDOW, at),
            )
        for L in layers:
            wc = wins[int(L)]
            ring = getattr(wc, "ring", None)
            masked = getattr(wc, "carry_masked", lambda a: False)(at)
            if ring is not None and not masked and at >= WINDOW and ring.holds(at - WINDOW, at):
                got = pre.pop(int(L), None)
                if got is None and hmode != "0":
                    got = hs.try_rows(wc, int(L), at, "select", epoch)
                if got is not None and hmode in ("check", "check2"):
                    ref = store_api.select_carry(wc, at, self.store)
                    hs.check(int(L), at, got, ref)
                    halo_tap.free(wins, {int(L): got})
                    got = ref
                out[int(L)] = got if got is not None else store_api.select_carry(wc, at, self.store)
            else:
                got = pre.pop(int(L), None)
                if got is None and hmode != "0":
                    got = hs.try_rows(wc, int(L), at, "tap", epoch)
                if got is not None and hmode in ("check", "check2"):
                    ref = halo_tap.rows(wins, at, [int(L)])[int(L)]
                    hs.check(int(L), at, got, ref)
                    halo_tap.free(wins, {int(L): got})
                    got = ref
                if got is not None:
                    out[int(L)] = got
                else:
                    other.append(int(L))
        if other:
            try:
                out.update(halo_tap.rows(wins, at, other))
            except ValueError as e:
                # (g4e2: an APC record asked a position whose carry no window holds any more: refused, never fatal by itself; the APC
                # skips the record when it catches HaloRowsRefused (apc's side); the rows already selected for this call are freed)
                self.stats["halo_rows_refused"] = self.stats.get("halo_rows_refused", 0) + 1
                self.free_rows(user, out)
                raise HaloRowsRefused(f"pone wire: halo rows of user {user} at {at} refused: {e}") from e
        if hs is not None:
            self.stats.update(hs.stats)
        self._sp_add(user, "halo_rows_ms", t0)
        return {int(L): out[int(L)] for L in layers}

    def free_rows(self, user, got):
        from models.demos.deepseek_v41_flash_d_p.tt import halo_tap

        halo_tap.free(self._windows_of(user), got)

    def tap_arm(self, user, at):
        from models.demos.deepseek_v41_flash_d_p.tt import halo_tap

        return halo_tap.arm(list(self._windows_of(user).values()), int(at))

    def tap_disarm(self, user):
        from models.demos.deepseek_v41_flash_d_p.tt import halo_tap

        halo_tap.disarm(list(self._windows_of(user).values()))

    def carry_restored(self, user, part, h, layers, rows=None):
        """rows 4-6: P's window caches of ``layers`` load the carry at h from the rings on device (store ST-3); part "B" (the decoder
        layers 20-39) also records carry_from = h on the request, so tail's zone_flag accepts a zone at the request's start (row 6)
        """
        r = self._req_of(user)
        t0 = time.perf_counter()
        with self._sized(r.size):  # (the 1024 lane: the request's size's window caches load the carry)
            if rows is not None:
                out = self.p.carry_restored(self.store, r.slot, part, int(h), layers, rows)
            else:
                out = self.p.carry_restored(self.store, r.slot, part, int(h), layers)
        self._sp_add(user, f"carry_restored_{part}_ms", t0)
        if str(part) == "B":
            r.carry_b = int(h)
        return out

    def _new_scratch(self):
        from models.demos.deepseek_v41_flash_d_p.tt.served import alloc_served

        # (one 128-row batch a P layer: see store_api.snapshot_n_carry, the sender-ahead race g3d found with one shared batch)
        return alloc_served(self.md, 512, WINDOW, 32, len(self.p.runtime.layer_ids), dedup=False)

    def _warm_snapshot_n(self):
        """build store_api.snapshot_n_carry's programs (the owner-only send into the scratch's geometry, the scratch -> carry_buf page copy)
        before rel7's captures, whatever PONE_STORE_SNAP_AT is now (it is read per call); junk rows into the store's carry_buf
        """
        from models.demos.deepseek_v41_flash_d_p.tt import store_api

        rt = self.p.runtime
        wc = rt.state(self.p.kv, 0).window[rt.layer_ids[0]]
        if (
            self.snap_scratch is None
            or getattr(wc, "snap", None) is None
            or getattr(wc.tables, "snapshot_send", lambda: None)() is None
        ):
            return False
        store_api.snapshot_n_carry(wc, 0, self.store.carry_buf, self.snap_scratch, warm=True)
        return True

    def warm(self, user, sizes=None, park=None):
        """junk requests on a FREE user (no APC binding: the pool's anonymous one, released afterwards) through the whole path: every
        program of P's chunk kinds, the store's writes, the ring gather, the tail (taps, prev_cs, head greedy + logits) is built
        before rel7's first capture. Nothing is published. -> seconds."""
        t0 = time.perf_counter()
        m = self.m
        # (park: the first request parks after its first chunk and unparks at the next (Phase B: can_park): the boot warm (default) builds
        # those programs before rel7's captures; capture_traces (park=True) captures the resumed chunk's own class, so a chunk at an APC
        # hit's h or an unpark's c replays too (perf-trace 6197ba9da92's recipe: a resumed junk request in the capture pass))
        park_warm = (sizes is None) if park is None else bool(park)
        sizes_default = sizes is None
        if sizes is None:
            from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT

            # (PONE_TAIL_STAIR=split: + a request whose cut chunk is a partial non-zone chunk, programs no other grid builds; tail 12:43Z)
            sizes = self._warm_requests() + ((self.SPLIT_WARM,) if PT.stair_mode() == "split" else ())
            sizes += self._lane_requests()
            sizes += self._size_requests()  # (DSV41_RFP2_FINAL_SIZES: the added sizes' cold finals; () when off)
            if (
                os.environ.get("PONE_P_TRACE_B", "0") == "1"
            ):  # (the capture pass's lengths, eager here: their programs before rel7's captures)
                sizes += self._trace_b_requests()
        eng = self.engram
        self.engram = False
        halos = os.environ.get("DSV41_PONE_APC", "0") == "1"  # (the APC's halo hooks run only under it)
        try:
            for k, n in enumerate(sizes):
                if n > int(self.p.runtime.config.max_seq_len):
                    continue
                ids = torch.full((n,), 100 + k, dtype=torch.long)
                self.begin(
                    user, f"pone-wire-warm-{k}", 0, n, True
                )  # (a request id: the store's halo tag, the park / unpark warm)
                park_warm = self._warm_pieces(user, ids, 0, n, k % 2 == 1, halos, park_warm)
                self.first([user], False)
                m.release_user(user)
                getattr(m, "tap_n", {}).pop(int(user), None)
            if sizes_default:
                self._warm_lane_hits(
                    user, halos
                )  # (PONE_P_TRACE_LANE_RESUME: the lane APC-hit requests' programs, before rel7's captures)
                if (
                    self._added()
                ):  # (DSV41_RFP2_FINAL_SIZES: every start class of the added sizes' hits, before rel7's captures)
                    self._warm_size_hits(user, halos)
                self._warm_main_hits(
                    user, halos
                )  # (DSV41_PFOPT_HIT_TRACES: the main-size hits' programs, before rel7's captures)
            self.stats["snapshot_n_warm"] = self._warm_snapshot_n()
            if (
                self.halo_send is not None
            ):  # (DSV41_RFP2_APC_HALO: the send into its scratch + the page copy, before rel7's captures)
                rt = self.p.runtime
                self.stats["rfp2_halo_warm"] = self.halo_send.warm(rt.state(self.p.kv, 0).window[rt.layer_ids[0]])
            self._drop_halos(
                user
            )  # (the warm requests' junk ends: never a halo a real request of this user could load)
            self.tt.synchronize_device(self.md)
        finally:
            self.engram = eng
        return time.perf_counter() - t0


# ---- DSV41_PH_HIT_BUDGET (lane rf-phost, default off): the main size's hit-final traces captured by DRAM budget, in served-benefit order ----------
# The demand share of each hit final's (start class q = h % 5120, ring r = h % 192 (-1 for q = 0), suffix class) among the AgentX hit finals:
# 2000 = a suffix <= R with the decoder windows restored (part B record), 3300 = a suffix > R whose hit restores part A only (decoder windows
# masked: the key the served > R hits ask). Source: DSV41_PH_TL timelines of served AgentX runs, B=8 r2_b8 and B=16 r3_b16 (every asked key,
# traced or not), the two B's shares averaged. A pair's benefit is its share x (eager - traced wall), the same saving for every pair, and every
# pair costs the same trace region (~1.73 MiB/bank with its +fin [M c16e]): the order is the share's.
PH_HIT_PRIOR = {
    (0, -1, 2000): 0.0805,
    (0, -1, 3300): 0.0496,
    (4096, 64, 2000): 0.0368,
    (4096, 0, 2000): 0.0358,
    (3072, 64, 2000): 0.0341,
    (1024, 128, 2000): 0.0304,
    (512, 128, 2000): 0.0301,
    (2560, 128, 2000): 0.0280,
    (3072, 128, 2000): 0.0257,
    (4608, 0, 3300): 0.0243,
    (3072, 128, 3300): 0.0243,
    (4608, 64, 2000): 0.0236,
    (3072, 0, 2000): 0.0207,
    (1536, 0, 2000): 0.0198,
    (4096, 128, 2000): 0.0195,
    (2048, 64, 2000): 0.0189,
    (4608, 0, 2000): 0.0186,
    (512, 64, 2000): 0.0183,
    (4608, 64, 3300): 0.0180,
    (2560, 0, 2000): 0.0176,
    (3072, 0, 3300): 0.0175,
    (1536, 64, 2000): 0.0174,
    (4096, 64, 3300): 0.0173,
    (2048, 0, 2000): 0.0172,
    (2048, 0, 3300): 0.0168,
    (512, 64, 3300): 0.0168,
    (3584, 64, 3300): 0.0164,
    (1024, 0, 2000): 0.0159,
    (1536, 64, 3300): 0.0153,
    (3584, 0, 2000): 0.0147,
    (2560, 64, 2000): 0.0147,
    (1536, 128, 2000): 0.0143,
    (2560, 128, 3300): 0.0143,
    (2048, 128, 3300): 0.0136,
    (3584, 64, 2000): 0.0133,
    (2560, 0, 3300): 0.0129,
    (2048, 128, 2000): 0.0126,
    (512, 0, 2000): 0.0106,
    (512, 0, 3300): 0.0106,
    (3584, 0, 3300): 0.0104,
    (3584, 128, 2000): 0.0104,
    (2560, 64, 3300): 0.0104,
    (3584, 128, 3300): 0.0103,
    (1536, 128, 3300): 0.0102,
    (1024, 64, 3300): 0.0101,
    (2048, 64, 3300): 0.0096,
    (1024, 0, 3300): 0.0096,
    (4608, 128, 3300): 0.0094,
    (3072, 64, 3300): 0.0091,
    (1536, 0, 3300): 0.0075,
    (1024, 64, 2000): 0.0074,
    (4096, 0, 3300): 0.0073,
    (4096, 128, 3300): 0.0067,
    (4608, 128, 2000): 0.0059,
    (1024, 128, 3300): 0.0057,
    (512, 128, 3300): 0.0034,
}


def ph_hit_budget_on() -> bool:
    return os.environ.get("DSV41_PH_HIT_BUDGET", "0") == "1"


def ph_low_dram_message(free_mib, margin_mib, n_requests) -> str:
    """The boot's ERROR line when DSV41_PH_DRAM_MARGIN skips P's whole capture pass (every P chunk eager for the life of the server)."""
    return (
        f"pone wire: ERROR: DRAM free {free_mib:.1f} < DSV41_PH_DRAM_MARGIN {margin_mib:g} MiB/bank at P's capture pass: ALL P chunk traces "
        f"skipped (0 captured; {n_requests} capture requests + the lane / one-key / hit-pair passes not run), every prefill runs eager "
        f"(P wall ~+60 %); lower the trace region by {margin_mib - free_mib:.1f} MiB/bank or more"
    )


def ph_budget_pairs(first, fits, prior=None, suffixes=(2000, 3300)):
    """the hit requests [(h, n, suffix)] of every class in ``first`` ({(q, r): its first h of the scan}) and suffix, highest prior first (ties:
    scan order, the smaller suffix first); ``fits(h, n)``: the pair runs at the main size and fits P's slot"""
    prior = PH_HIT_PRIOR if prior is None else prior
    order = []
    for k, (cls, h) in enumerate(first.items()):
        for j, sx in enumerate(suffixes):
            if fits(h, h + sx):
                order.append((-float(prior.get((int(cls[0]), int(cls[1]), int(sx)), 0.0)), k, j, int(h), int(sx)))
    order.sort()
    return [(h, h + sx, sx) for _, _, _, h, sx in order]


def ph_budget_stop(trace_free, dram_free, key_mib, free_min, margin, used, cap):
    """why the next hit pair is not captured (None: capture it): the trace region would fall below ``free_min`` after a pair of ``key_mib``,
    the DRAM free is below the capture pass's transient ``margin`` (MiB a bank), or the pairs would pass the ``cap`` (MiB a bank, 0 = none)
    """
    if float(trace_free) - float(key_mib) < float(free_min):
        return f"trace region free {float(trace_free):.1f} - {float(key_mib):.2f} < {float(free_min):.1f} MiB/bank"
    if float(dram_free) < float(margin):
        return f"DRAM free {float(dram_free):.1f} < margin {float(margin):.1f} MiB/bank"
    if float(cap) > 0 and float(used) + float(key_mib) > float(cap):
        return f"cap {float(cap):.1f} MiB/bank reached ({float(used):.1f} used)"
    return None


def apc_halo_send_mode() -> str:
    from models.demos.blackhole.deepseek_v41_flash.tt import apc_halo_send

    return apc_halo_send.mode()


def pfshort_trace_boot(environ=None) -> bool:
    """DSV41_PFSHORT_TRACE=1 at boot: the short cold keys are warmed and captured (p_trace_set.pfshort_trace_on decides per chunk)"""
    env = os.environ if environ is None else environ
    return env.get("DSV41_PFSHORT_TRACE", "0") == "1"


def hit_traces_on(environ=None) -> bool:
    """DSV41_PFOPT_HIT_TRACES=1 (default off): the boot warm and capture_traces run one main-size APC-hit junk request per start class
    (PoneBackend._main_hits), so a served hit's chunk at h replays its resumed key instead of running eager"""
    env = os.environ if environ is None else environ
    return env.get("DSV41_PFOPT_HIT_TRACES", "0") == "1"


def lane_resume_on(environ=None) -> bool:
    """PONE_P_TRACE_LANE_RESUME=1 (default off; coordinator 12-04, rel8 candidate): the 1024 lane's APC hits traced. 91 / 92 lane-sized AgentX
    requests are hits [M sched g4g]; without it their chunks run eager (PONE_WIRE_RESUME_EAGER_CHUNKS). On: capture_traces captures resumed
    lane chunks at h (perf-trace's 6 classes x tap / no tap, + their +fin), the boot warm builds their programs, a lane hit runs eager_left 0
    """
    env = os.environ if environ is None else environ
    return env.get("PONE_P_TRACE_LANE_RESUME", "0") == "1"


def _no_snapshot(*a, **k):
    """P's TtDS41Model._snapshot for a zone chunk that is not the request's final one (PONE_WIRE_SNAP_FINAL=1): no served snapshot"""
    return None


def inner_of(backend):
    """the PoneBackend under the APC wrapper (or the backend itself)"""
    return getattr(backend, "inner", backend)


def attach_vision(gen, log=None):
    """P_VIS device path (vision track): rel7's tower ``gen.vision`` (built by init_vision after P, on the model's own CCL) hands each wave's
    aligner rows to P's VisionP (``attach_tower``: the wave slot pool, allocated now, before rel7's first capture). No-op without P's VisionP
    (P_VIS off) or without a tower. -> True when attached."""
    pp = getattr(gen, "pp", None)
    if pp is None or getattr(gen, "vision", None) is None:
        return False
    rt = getattr(getattr(inner_of(pp.backend), "p", None), "runtime", None)
    V = getattr(rt, "vision", None)
    if V is None:
        return False
    from models.demos.blackhole.deepseek_v41_flash.tt import p_vision as PV

    PV.check_shared_ccl(gen.vision, gen.m)
    V.attach_tower(gen.vision)
    (log or print)("pone wire: P's VisionP attached to rel7's tower (device path) before the captures")
    return True


# ---- P's in-process runner with the vision hook -------------------------------------------------------------------------------------------


def _pinproc_cls():
    from pf_two_node.p7_inproc import PInProc

    class WirePInProc(PInProc):
        """PInProc (store track) with the vision track's install hook between P's ``build_runtime`` and its compile (before rel7's
        first capture): ``vision_install(runtime)`` (pone_driver.vision_install_hook, P_VIS=1)."""

        vision_install = None

        def _build(self, mesh_device, nslot, max_seq, n_layers):
            hook = type(self).vision_install
            if hook is None:
                return super()._build(mesh_device, nslot, max_seq, n_layers)
            from models.demos.common.prefill import adapter as AD

            orig = AD.get_adapter

            def patched(name):
                a = orig(name)
                b0 = a.build_runtime

                def build_runtime(**kw):
                    rt = b0(**kw)
                    rt.vision = hook(rt)
                    return rt

                a.build_runtime = build_runtime
                return a

            AD.get_adapter = patched
            try:
                return super()._build(mesh_device, nslot, max_seq, n_layers)
            finally:
                AD.get_adapter = orig

    return WirePInProc


# ---- the factory (Model.pone_backend) -----------------------------------------------------------------------------------------------------


def apc_of(m):
    """rel7's paged APC when it runs on P's state (PoneApc), None without the paged APC; rel7's own PagedApc is refused (it commits
    rel7's prefill state and its supported() needs rel7's prefill trace)."""
    pa = m.__dict__.get("apc_paged") if hasattr(m, "__dict__") else None
    if pa is None:
        return None
    from models.demos.blackhole.deepseek_v41_flash.tt.p_apc import PoneApc

    if not isinstance(pa, PoneApc):
        raise ValueError(
            "pone wire: rel7's PagedApc is on (DSV41_APC_PAGED=1 without DSV41_PONE_APC=1): it commits rel7's prefill state"
        )
    return pa


def wrap_apc(m, inner, sizes, log=print):
    """the APC around the inner backend (ApcBackend: bind before the store's bind, publish after each chunk, A-10 starts), its stores
    built now (before rel7's capture; idempotent: rel7's warm_serving calls build() again). No paged APC: the inner backend.
    """
    pa = apc_of(m)
    if pa is None:
        return inner
    from models.demos.blackhole.deepseek_v41_flash.tt.p_apc import ApcBackend

    # (apc e7ee25608df, PONE_APC_CONTIG_ROWS: the one restore staging is sized for the store's load batch, which attach_load_batch sets
    # later in build_backend: the same value here (PONE_WIRE_LOAD_NL, else every built layer))
    rt = getattr(getattr(inner, "p", None), "runtime", None)
    nl = int(os.environ.get("PONE_WIRE_LOAD_NL", str(len(rt.layer_ids)))) if rt is not None else None
    pa.build(contig_nl=nl)
    return ApcBackend(inner, pa, sizes=sizes, log=log)


LANE_L1_SMALL = 24576  # (the 1024 lane: its sibling's MoE words slab, ~2.3 KB a bank of persistent sync counters; c7 ON at 20480 [M .45]:
# TT_FATAL L1_SMALL OOM; coordinator 12-04 ~09:50Z: rel8 opens the mesh at 24576)


def _mesh_l1_small(md):
    """the opened mesh's L1_SMALL bank size, or None"""
    try:
        import ttnn

        mv = ttnn.get_memory_view(md, ttnn.BufferType.L1_SMALL)
        return int(mv.total_bytes_allocated_per_bank) + int(mv.total_bytes_free_per_bank)
    except Exception:  # noqa: BLE001
        return None


def check_mesh_l1_small(md, lane, log=print):
    """-> the opened mesh's L1_SMALL bank size (allocated + free, from ttnn's memory view), or None when it cannot be read. The 1024 lane
    refuses a mesh opened below LANE_L1_SMALL (fails here, before P's build, not as an L1_SMALL OOM in the sibling's MoE build).
    """
    try:
        import ttnn

        mv = ttnn.get_memory_view(md, ttnn.BufferType.L1_SMALL)
        size = int(mv.total_bytes_allocated_per_bank) + int(mv.total_bytes_free_per_bank)
        assert size > 0, "an empty L1_SMALL view"
    except Exception as e:  # noqa: BLE001 (a build without the view: not checked, said so)
        log(
            f"pone wire: the mesh's L1_SMALL bank size not readable ({type(e).__name__}): the lane's {LANE_L1_SMALL} not checked"
        )
        return None
    log(
        f"pone wire: the mesh's L1_SMALL {size} B a bank (lane {'on' if lane else 'off'}; the lane needs {LANE_L1_SMALL})"
    )
    if lane and size < LANE_L1_SMALL - 2048:  # (2 KiB slack for any allocator reserve; 20480 is far below)
        raise ValueError(
            f"pone wire: the 1024 lane needs the mesh opened with l1_small_size >= {LANE_L1_SMALL} (it has {size} B a bank): the server's "
            f"device params / the demo's P7_L1_SMALL, not DS41_L1_SMALL (P's own setting)"
        )
    return size


def release_p_slabs_all(p, sizes, slots, log=print):
    """store Z1 (PONE_P_SLABS_OFF=1), its 19:10Z recipe: P was built and compiled on its slabs; once it reads the store's views (Phase B's
    switch in build_backend), every slot state's non-shared compressed caches release their slabs and the engine's compress_kv / index_k
    tensors are freed (0_window_kv stays). Every P size: the 1024 lane's slot states and KV caches are its own (PInProc.as_size). A later
    read of a released slab raises. -> [counts a size]"""
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    out = []
    for S_ in sizes:
        with p.as_size(S_) if hasattr(p, "as_size") else contextlib.nullcontext():
            out.append(store_api.release_p_slabs([p.runtime.state(p.kv, s) for s in range(int(slots))], p.kv, log=log))
    return out


def log_mem_after_sizes(md, stages=None, log=print, tag="after P's sizes"):
    """DSV41_RFP2_FINAL_SIZES: the L1_SMALL and DRAM a bank left (after P built every size, and at the end of the boot's captures), each
    MoE block's persistent words slab (used / capacity, bytes a core) and P7's per-size DRAM stages. -> dict"""
    out = {}
    try:
        import ttnn

        for name, bt in (("l1_small", ttnn.BufferType.L1_SMALL), ("dram", ttnn.BufferType.DRAM)):
            mv = ttnn.get_memory_view(md, bt)
            out[name] = dict(allocated=int(mv.total_bytes_allocated_per_bank), free=int(mv.total_bytes_free_per_bank))
    except Exception as e:  # noqa: BLE001
        out["unreadable"] = type(e).__name__
    try:
        from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as MBA

        out["words_slabs"] = MBA.words_slabs()
    except Exception as e:  # noqa: BLE001
        out["words_slabs"] = type(e).__name__
    log(f"pone wire: DSV41_RFP2_FINAL_SIZES: {tag}, a bank: {out}; P stages {sorted(stages or {})}")
    return out


# L1_SMALL a bank the serving warm after P's build still allocates (the APC's slots, 16 B a bank, and the rest of the boot): >= 144 B
# measured (szs_b4: 128 B taken after P's sizes, then the APC's 16 B failed); a working two-size boot leaves 2432 B there (128 + one
# 2304 B slab). DSV41_RFP2_L1_SMALL_RESERVE overrides; the end-of-boot log ("after P's captures") gives the real figure.
L1_SMALL_RESERVE = 512


def l1_small_headroom(free_bytes, reserve=None, slabs=None, l1_small_size=None, environ=None):
    """DSV41_RFP2_FINAL_SIZES: the mesh's L1_SMALL left after P's sizes (``free_bytes`` a bank) against what the serving warm still takes
    (``reserve``; DSV41_RFP2_L1_SMALL_RESERVE, else L1_SMALL_RESERVE). -> (ok, message)"""
    env = os.environ if environ is None else environ
    r = int(env.get("DSV41_RFP2_L1_SMALL_RESERVE", "") or (L1_SMALL_RESERVE if reserve is None else reserve))
    if free_bytes is None:
        return True, "L1_SMALL not readable: headroom not checked"
    if int(free_bytes) >= r:
        return True, f"L1_SMALL {free_bytes} B a bank free after P's sizes (reserve {r} B): fits"
    short = r - int(free_bytes)
    grow = -(-short // 64) * 64
    want = f"{int(l1_small_size) + grow}" if l1_small_size else f"its size + {grow}"
    msg = (
        f"DSV41_RFP2_FINAL_SIZES: after P's sizes the mesh's L1_SMALL has {free_bytes} B a bank free, the serving warm still allocates "
        f"about {r} B (the APC's slots and the rest of the boot; DSV41_RFP2_L1_SMALL_RESERVE): short by {short} B. Open the mesh with "
        f"l1_small_size >= {want}, or trim the added sizes' MoE words slab (DSV41_RFP2_SIZE_WORDS_SLAB, bytes a core; the blocks "
        f"use {slabs or 'see the block logs'} (used, capacity)), or boot without DSV41_RFP2_FINAL_SIZES"
    )
    return False, msg


def check_l1_small_headroom(mem, l1_small_size=None, log=print):
    """raise ValueError (the boot fails here, before the warm) when l1_small_headroom refuses ``mem`` (log_mem_after_sizes' dict)"""
    l1 = mem.get("l1_small") if isinstance(mem, dict) else None
    slabs = mem.get("words_slabs") if isinstance(mem, dict) else None
    ok, msg = l1_small_headroom(None if l1 is None else l1.get("free"), slabs=slabs, l1_small_size=l1_small_size)
    if not ok:
        raise ValueError(f"pone wire: {msg}")
    log(f"pone wire: {msg}")
    return msg


def build_backend(m, vision_install=None, log=print):
    """-> the PBackend of ``DSV41_PONE=1`` on rel7's model ``m``: ApcBackend(PoneBackend) when rel7 runs the paged APC (PoneApc), else
    the PoneBackend. Builds P (40 layers, or P7_P_LAYERS for the ladder), the store, the tail and warms every program; call it
    before rel7's first trace capture (generator_vllm.__init__ does, through pone_driver.build)."""
    t0 = time.perf_counter()
    compose_env(log=log)
    nl = int(os.environ.get("P7_P_LAYERS", "40"))
    check_env(layers=None if nl == 40 else nl)
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
    from models.demos.deepseek_v41_flash_d_p.tt import ccl as PCCL
    from models.demos.deepseek_v41_flash_d_p.tt import weight_source
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS

    cap = PD.PCapacity.from_env()
    lane = PD.lane_on()
    if not lane and cap.sizes != (cap.step_tokens,):
        raise ValueError(
            f"pone wire: Phase A runs P's {cap.step_tokens} geometry only, DSV41_PONE_SIZES gives {cap.sizes}"
        )
    added = PD.final_sizes()
    if added:  # (DSV41_RFP2_FINAL_SIZES: the lane, the added sizes and the step; the two-size rule below otherwise)
        bad = final_sizes_errors(os.environ, cap.sizes, cap.step_tokens, PD.p_max_seq())
        if not lane or bad:
            raise ValueError(
                f"pone wire: DSV41_RFP2_FINAL_SIZES={','.join(map(str, added))}: {bad or ['needs the 1024 lane on']}"
            )
        log(f"pone wire: DSV41_RFP2_FINAL_SIZES: P serves {cap.sizes} (PONE_P_SIZES {os.environ.get('PONE_P_SIZES')})")
    elif lane and (len(cap.sizes) != 2 or cap.sizes[-1] != cap.step_tokens):
        raise ValueError(
            f"pone wire: the 1024 lane serves two sizes, the lane and the step {cap.step_tokens}: DSV41_PONE_SIZES gives {cap.sizes}"
        )
    apc_of(m)  # (refuse rel7's own PagedApc before P is built)
    if hasattr(m, "md"):
        check_mesh_l1_small(m.md, lane, log=log)
    weight_source.install(PT.Rel7Weights(m))
    slots = int(os.environ.get("DSV41_PONE_P_SLOTS", "1"))
    max_seq = PD.p_max_seq()
    if engram_share_on():
        install_shared_engram(m, log=log)
    Cls = _pinproc_cls()
    Cls.vision_install = vision_install
    # (Phase B: P's own build compiles / warms its chunk with no store installed and no views yet: it runs on its slab history and served
    # keys; the store's views are attached below and the composed view / store sources switched on before PoneBackend.warm, which builds
    # the store-path programs (before rel7's captures). pb1 [M .32 15:16Z]: "INDEX_K_SOURCE=store but no store is installed" in compile)
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings as PSET

    phase_b = os.environ.get("PONE_WIRE_RESUME", "0") == "1"
    pb_env = {k: os.environ.get(k) for k in ("DS41_HISTORY_SRC", "DS41_INDEX_K_SOURCE")} if phase_b else {}
    if phase_b:
        os.environ["DS41_HISTORY_SRC"], os.environ["DS41_INDEX_K_SOURCE"] = "slab", "served"
        PSET.refresh()
    p = Cls(m.md, nslot=slots, max_seq=max_seq, log=log, n_layers=nl)
    if (
        added
    ):  # (each added size's MoE block took one more L1_SMALL words slab: what is left, and the DRAM, after P's build)
        mem = log_mem_after_sizes(m.md, getattr(p, "mem_stages", None), log=log)
        check_l1_small_headroom(mem, l1_small_size=_mesh_l1_small(m.md), log=log)
    if os.environ.get("PONE_P_TRACE_RUN", "0") == "1":
        # (perf-trace: the trace set + the pinned persistent ids input: a persistent allocation, before the warm and rel7's captures;
        # PoneBackend.capture_traces captures after rel7's LAST capture)
        p.runtime.enable_ptraces()
    t_p = time.perf_counter()
    V = getattr(p.runtime, "vision", None)
    if (
        V is not None
    ):  # (P_VIS: the override's programs before rel7's capture; the tower's device path is attached by generator_vllm right after init_vision)
        V.warm()
    sizes_of = getattr(
        p.runtime, "sizes", None
    )  # (the 1024 lane, when P is built with several sizes: one sink, bind(chunk=) per request)
    tail = PT.PTail(m, p.chunk, sizes=sizes_of() if callable(sizes_of) else None)
    p_sizes = tuple(sorted(int(s) for s in sizes_of())) if callable(sizes_of) else (int(p.chunk),)
    if lane and p_sizes != tuple(cap.sizes):
        raise ValueError(
            f"pone wire: the 1024 lane: P serves {p_sizes} (PONE_P_SIZES at its build), the driver plans {cap.sizes} (DSV41_PONE_SIZES)"
        )
    store = PS.PagedPStore(m, chunk_sizes=p_sizes if lane else (p.chunk,))
    from models.demos.deepseek_v41_flash_d_p.tt import store_api as _sa

    if _sa.carry_batch_on():  # (carry_all + ids, before store.warm() builds put_carries; block k = layer_ids[k])
        store.attach_carry_batch(list(p.runtime.layer_ids))
    store.warm()
    if os.environ.get("PONE_WIRE_RESUME", "0") == "1":
        # (Phase B: the store's read views, built + warmed (incl. the rebuild at a resume's bind) before rel7's captures; store's recipe,
        # state/pone_store_to_apc.md 12:41Z)
        kvc = PV.KVCache(store)
        kvc.set_broadcast(lambda t: PCCL.all_gather(t, 2, SP_AXIS))
        kvc.warm()
        kvc.warm_rebuild()
        if (
            PV.rebuild_batch_on()
        ):  # (PONE_STORE_REBUILD_BATCH=1: the packed rebuild's programs, every staging size; store 17:00Z)
            kvc.warm_rebuild_all()
        store.attach_kv_cache(kvc)
        kb = PV.BlockKeyCache(store, p.chunk, max_seq)
        kb.set_gathers(lambda t: PCCL.all_gather(t, 2, TP_AXIS), lambda t: PCCL.all_gather(t, 2, SP_AXIS))
        kb.warm()
        kb.warm_rebuild()
        if PV.rebuild_batch_on():  # (the owners of a ratio rebuilt together: every group x piece size)
            kb.warm_rebuild_all()
        if PV.rebuild_batch_on() and PV.rebuild_trace_on():
            # (store lever 1 07acaeda25c: the rebuild at bind as replays of captured fixed-shape pieces; captured here, after warm_rebuild_all
            # and before rel7's first capture; lever 4 (PONE_WIRE_DEFER_REBUILD) replays them a piece at a time between D's replays)
            def ag_sp(t, out):
                return PCCL.all_gather(t, 2, SP_AXIS, out=out)

            def ag_tp(t, out):
                return PCCL.all_gather(t, 2, TP_AXIS, out=out)

            # (g4e [M .44] trackgate: traces captured here, before rel7's warm-up, had program-cache buffers allocated over their scratch
            # afterwards: with the store's split API (warm_rebuild_trace(capture=False) + capture_rebuild_trace) the persistent buffers and the
            # eager programs stay here and the capture moves after rel7's LAST capture (PoneBackend.capture_store_traces))
            import inspect

            late = "capture" in inspect.signature(kvc.warm_rebuild_trace).parameters and hasattr(
                kvc, "capture_rebuild_trace"
            )
            kw_ = {"capture": False} if late else {}
            kvc.set_broadcast_out(ag_sp)
            kvc.warm_rebuild_trace(**kw_)
            kb.set_gathers_out(ag_tp, ag_sp)
            kb.warm_rebuild_trace(**kw_)
            kvc._late_capture = kb._late_capture = late
            log(f"pone wire: store rebuild pieces warmed (lever 1, capture {'after rel7' if late else 'now'})")
        for S_ in (s for s in p_sizes if lane and s != int(p.chunk)):
            # (the 1024 lane: a block key cache a P size (store d0dfc6b0afc); a request's bind(size=) makes its size's active; the lane's
            # rebuild pieces follow the late capture too (store.warm_rebuild_traces / capture_store_traces cover every attached cache))
            kl = PV.BlockKeyCache(store, S_, max_seq)
            kl.set_gathers(lambda t: PCCL.all_gather(t, 2, TP_AXIS), lambda t: PCCL.all_gather(t, 2, SP_AXIS))
            kl.warm()
            kl.warm_rebuild()
            if PV.rebuild_batch_on():
                kl.warm_rebuild_all()
            store.attach_key_block(kl)
            log(f"pone wire: the 1024 lane's block key cache attached (grid {S_})")
        store.attach_key_block(kb)  # (the main size's attached last: the store's default)
        if lane and PV.rebuild_batch_on() and PV.rebuild_trace_on() and hasattr(store, "warm_rebuild_traces"):
            store.warm_rebuild_traces(
                lambda t, out: PCCL.all_gather(t, 2, TP_AXIS, out=out),
                lambda t, out: PCCL.all_gather(t, 2, SP_AXIS, out=out),
                capture=False,
            )  # (the lane's key cache's rebuild pieces, warmed now, captured after rel7's last capture; the warmed views are skipped)
            for v in getattr(store, "key_blocks", {}).values():
                v._late_capture = True
        if os.environ.get("PONE_STORE_SWITCH_HALO", "0") == "1":
            # (exact user switches: per-user bf16 halos of every carried layer, B x NL x 128 KiB a chip; store's device-test recipe)
            import torch

            import ttnn

            sh = PV.SwitchHalos(store, layers=list(p.runtime.layer_ids), users=int(m.B))
            rep = ttnn.ReplicateTensorToMesh(store.md)
            zs = [
                ttnn.from_torch(
                    torch.zeros(1, 1, w, 512),
                    device=store.md,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=rep,
                )
                for w in (128, 192)
            ]
            sh.warm(*zs)
            for z in zs:
                ttnn.deallocate(z)
            store.attach_switch_halos(sh)
            if getattr(store, "carry_all", None) is not None:
                sh.warm_batch(store.carry_all)
            log(f"pone wire: switch halos attached ({sh.bytes_per_chip() / 2**20:.1f} MiB a chip)")
        for k_, v_ in pb_env.items():  # (the composed Phase B sources back on: P reads the views from here on)
            if v_ is None:
                os.environ.pop(k_, None)
            else:
                os.environ[k_] = v_
        PSET.refresh()
        log(
            f"pone wire: Phase B store views attached (KVCache + BlockKeyCache); store resume_ok {store.resume_ok()}; P reads {pb_env}"
        )
        if _sa.p_slabs_off():
            release_p_slabs_all(p, p_sizes if lane else (int(p.chunk),), slots, log=log)
    if os.environ.get("PONE_WIRE_RING_LOADER", "0") == "1" and hasattr(store, "attach_ring_loader"):
        # (store ST-3: P's window carry at a resume point from the user's rings on device; buffers + programs here, before rel7's captures)
        ld = PV.RingCarryLoader(store, lambda t, out: PCCL.all_gather(t, 2, SP_AXIS, out=out))
        st0 = p.runtime.state(p.kv, 0)
        ld.warm(st0.window[p.runtime.layer_ids[0]].ring.t)
        store.attach_ring_loader(ld)
        if (
            _sa.load_batch_on()
        ):  # (after the loader / halos: their batched buffers, then the programs, before rel7's captures)
            store.attach_load_batch(int(os.environ.get("PONE_WIRE_LOAD_NL", str(len(p.runtime.layer_ids)))))
            store.warm_load_batch(st0.window[p.runtime.layer_ids[0]].ring.t)
    inner = PoneBackend(m, p, store, tail, slots=slots, log=log)
    t_w = 0.0
    if os.environ.get("PONE_WIRE_WARM", "1") == "1":
        u = int(os.environ.get("PONE_WIRE_WARM_USER", str(int(m.B) - 1)))
        t_w = inner.warm(u)
    be = wrap_apc(m, inner, cap.sizes, log)
    if hasattr(m, "mem_report"):
        m.mem_report("pone wire: P + store + tail built and warmed (before rel7's captures)")
    log(
        f"pone wire: backend {type(be).__name__}({type(inner).__name__}) ready: P {nl} layers x {slots} slot(s) at {max_seq} "
        f"(build {t_p - t0:.1f} s, warm {t_w:.1f} s, total {time.perf_counter() - t0:.1f} s); tail R {inner.R}, decoder {inner.decoder}"
    )
    return be
