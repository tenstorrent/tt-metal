# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Serving contract, part test: the input layout and every served cache written at the starts tt-d-gen sends
(serving_contract.md "Input", "KV cache", "Attention and cache writes").

The device model (hooks.device_model) runs the server's chunk plans (server_rules.chunk_plan / follow_up_resident) at
R.CHUNK / R.MAX_SEQ (the spec's golden rung: 2048 / 4096 on the seed, 5120 / 10240 on galaxy_8x4), one state per
scenario (one slot), for the layers of the gate's block type (parts.run_layers: at C.<block type>.attention its
representative and that layer's state sources; by hand every spec layer). Layer 0 starts from model.embed(tokens,
start) (the server's ids, PAD_ID past actual_end), every other layer from its golden block input, or, where the golden
has none (a full run dumps its step layers only), from the previous layer's device output (parts.run_chunk). The KV
is compared through caches.golden_failures (a layer without dumps: its window KV at the ring snapshots' positions).

Scenarios (server_rules.SCENARIOS; seed numbers):
  cold_mid_end   cold 3017: (0, 2048), (2048, 3017): a chunk ending mid-record, inside a ratio-2 group
  follow_block   1000, then 3000 over the 960 resident prefix: (960, 3000), a start off the SP period
  follow_tile    kv_block_size 32: 1330, then 3001 over 1312: (1312, 3001), a start that is not a multiple of 64
  pulled_back    1000, then 4000 over 960: (960, 3008), then (2048, 4000) pulled back over rows already written

Pass, for every served cache of every layer run (caches.layer_configs: window_kv; compress_kv / index_k on a KV
source), after every turn: rows of [0, actual_start) bit-identical to what the state held before the turn; rows of
[actual_start, actual_end) vs the golden with the server's per-channel PCC (kv_dump_compare.tensor_pcc) >= max(0.93
server, spec state 0.97); the pad rows of the last 32-token record exactly zero. Pulled back: rows of [960, 2048)
unchanged by the pulled-back chunk and layer 0's window_kv rows of [2048, 3008) rewritten with the same bytes.

WINDOW_KV_KEEP=snapshot128 (P.42, the default; FIX.48, owner-approved edit 2026-12-02): 0_window_kv is the 128-row
snapshot (caches.served_configs ``snapshot``); the model keeps a 192-row ring for its own attention, which evicts by
design and serves no per-position window rows. The three per-position window rules (rows below actual_start unchanged,
rows of [actual_start, actual_end) vs the golden, the pulled-back chunk's rows and layer 0's same-bytes rewrite) are
then n/a (logged), as in test_runner_contract; after every turn each layer's served snapshot (every chip, chip 0's
bytes as the table's 4 records, parts.snapshot_records) is compared instead: caches.snapshot_failures at decode's cap
of the turn's end (position p at row p % 128 for p in [cap - 128, cap) vs the golden, rows of no position < cap
zero), written at that cap, no missing rows, the same bytes on every chip. The compressed KV and index K rules are
unchanged (per-position caches). Golden coverage (every served (config, layer) compared at least once) leaves out a
layer without dumps whose golden holds no window row in the snapshot ranges checked (galaxy_8x4: its ring snapshots
hold [4992, 5120) and [10016, 10240) only) and the fp8 index config's re-index layers (P.39: their rows are the key
source's; state.served gives them none), each printed.
"""

import pytest

from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import parts
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R

S = spec()
pytestmark = device_timeout(S)


def coverage_configs(gk: C.GoldenKV, layers: list[int], caps: set, scenario: str) -> list[dict]:
    """The (config, layer) pairs this test compares with the golden (FIX.48): caches.served_configs, without
    - a snapshot config's layers whose golden holds no window row in any snapshot range checked ([cap - 128, cap) of
      each turn's end): a layer without dumps has window rows only where the golden's ring snapshots are;
    - an fp8 index config's re-index layers (``of``, P.39): they serve their key source's rows (alias), state.served
      returns none for them, and their source's rows are compared (layer_configs gives them no index config)."""
    out = []
    for cfg in C.served_configs(layers):
        drop = {}
        if cfg.get("snapshot"):
            for i in cfg["layers"]:
                if not any(len(gk.select(cfg, i, max(0, c - C.SNAP), c)[0]) for c in caps if c > 0):
                    drop[i] = f"no golden window row in the snapshot ranges of caps {sorted(caps)}"
        for j, src in cfg.get("of", {}).items():
            drop[j] = f"re-index layer: serves layer {src}'s keys (compared there)"
        if drop:
            for why in sorted(set(drop.values())):
                ids = sorted(i for i, w in drop.items() if w == why)
                print(f"[cache starts] {scenario}: {cfg['name']} golden coverage n/a for layers {ids}: {why}")
        out.append(dict(cfg, layers=[i for i in cfg["layers"] if i not in drop]))
    return out


@pytest.mark.parametrize("scenario", list(R.SCENARIOS))
@mesh_parametrize
def test_cache_starts(mesh_device, scenario):
    if mesh_device is None:
        pytest.skip("device test")
    _, kvc, _ = R.harness()
    gk = C.GoldenKV()
    thr = R.state_threshold()
    bt, layers = parts.run_layers(S)
    turns = R.scenario_plan(scenario)
    print(f"[cache starts] {scenario}: block type {bt}, layers {layers}, SP {R.SP} (W {R.W}), turns {turns}")
    model = parts.build_model(mesh_device, S, layers)
    snap = [c for c in C.served_configs(layers) if c.get("snapshot")]
    if snap:  # FIX.48: (P.42) no per-position window KV is served
        print(
            f"[cache starts] {scenario}: {snap[0]['name']}: per-position rules (rows below actual_start, rows vs the "
            "golden, pulled-back rewrite) n/a under WINDOW_KV_KEEP=snapshot128; the served snapshot is checked at "
            "decode's cap after every turn"
        )
    state = parts.new_state(model)
    fails, held, prev_end, caps = [], None, 0, set()
    for t, (resident, plan) in enumerate(turns):
        start, end = plan[0][0], plan[-1][1]
        assert start == R.align_down(resident, R.TILE)
        before_last = None
        for k, (lo, hi) in enumerate(plan):
            if k == len(plan) - 1 and k > 0:
                before_last = {i: parts.served(state, i, plan[k - 1][1]) for i in layers}
            parts.run_chunk(model, state, gk, layers, lo, hi)
        for i in layers:
            got = parts.served(state, i, end)
            sn = None
            if snap:
                sn, f = parts.snapshot_records(state, i, snap[0], end)
                caps.add(C.snapshot_cap(end))
                fails += [f"turn {t} {plan}: {x}" for x in f]
            fails += [
                f"turn {t} {plan}: {f}"
                for f in parts.check_turn(kvc, gk, i, got, held and held[i], start, end, thr, snapshot=sn)
            ]
            if before_last is not None:  # the pulled-back last chunk (prefill_writer.cpp:63-67)
                lo, prev_hi = plan[-1][0], plan[-2][1]
                for cfg in C.layer_configs(i):
                    if cfg.get("snapshot"):  # (FIX.48: n/a, the snapshot is checked above)
                        continue
                    a = C.rows_of(cfg, start, lo)
                    old, new = before_last[i][cfg["name"]], got[cfg["name"]]
                    if not parts.bits(new[a[0] : a[1]]).equal(parts.bits(old[a[0] : a[1]])):
                        fails.append(
                            f"{cfg['name']} layer {i}: rows of [{start}, {lo}) changed by the pulled-back chunk "
                            f"({lo}, {end}), which starts after them"
                        )
                if i == 0 and not snap:  # (FIX.48: n/a under snapshot128)
                    old, new = before_last[0][C.CONFIG_ORDER[0]][lo:prev_hi], got[C.CONFIG_ORDER[0]][lo:prev_hi]
                    if not parts.bits(new).equal(parts.bits(old)):
                        n = (parts.bits(new) != parts.bits(old)).any(dim=1).sum().item()
                        fails.append(
                            f"window_kv layer 0: the pulled-back chunk rewrote {n} rows of [{lo}, {prev_hi}) with other "
                            "bytes (layer 0's KV depends on the token alone: a rewrite must give the same bytes)"
                        )
        held = {i: parts.served(state, i, end) for i in layers}
        prev_end = end
    fails += gk.coverage_failures(coverage_configs(gk, layers, caps, scenario), "golden")
    if hasattr(state, "free"):
        state.free()
    print(f"[cache starts] {scenario}: golden comparison per config and mode: {gk.coverage_summary()}")
    print(f"[cache starts] {scenario}: {len(fails)} failures (end {prev_end})")
    assert not fails, "\n".join(fails[:40])
