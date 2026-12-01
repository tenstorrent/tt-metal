# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The GDN verify pass as one program (tt/fused/gdn_rows_scan.py, QWEN38_VERIFY_GDN_ROWS_SCAN) on the Galaxy (8, 4),
against the chain it replaces (the prefix-scan path: conv_verify_rows, verify_rows_inputs, gdn_verify, rms_norm, gate).
Ordered so a wrong kernel stops the run early. Galaxy 2026-12-01: (a) 4 / 4 pass (k = 0..3: layer output PCC >=
0.99995, every written slot >= 0.99998, held users and the conv state bit for bit); (b) pass (held users' GDN state
bit for bit, off and on; recurrent state worst PCC 0.999932; picks agreement 0.917 / 1.000).

(a) test_rows_scan_layer_vs_chain[k]: one GDN layer of the bounded random stack (tests/test_galaxy_slots._model) after
    a prefill, one verify pass of k + 1 inputs per user from mixed slots (sel) with two of the four users of every mesh
    row held, the program vs the chain from the same state: the layer output (after the TP all-reduce) PCC, every
    written prefix slot PCC, the held users' recurrent state in every written slot bit for bit their start state, the
    conv window and conv ahead slots bit for bit the chain's (data moves only), the slots past the pass untouched;
    prints GDN_ROWS_SCAN lines (PCCs, max differences, the eager layer time off / on).
(b) test_rows_scan_stack_two_steps: the 4-layer stack, two one-pass verify steps at k = 3 (users hold in the second),
    the program on vs off on the same inputs: the picks agreement (printed, not asserted: not bitwise), the GDN
    recurrent state PCC after settling, the held users' GDN state bit for bit unchanged by the step they hold in.
"""

import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.gdn import verify_keep_rows
from models.demos.qwen38_flash_next.tt.slots import DecodeKeep, per_chip_local

MAX_K = 3
MIN_PCC = 0.999  # the host emulation's floor (tests/test_gdn_rows_scan.py) less a margin for the device's rounding
TIMED_CALLS = 10


def _chips(t):
    return torch.stack([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)])


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def _setup(mesh_device):
    """The random stack after a prefill of every user, the prefix slots prepared for k <= MAX_K (with the program's
    gate constants: the switch is read when the slots are prepared, then per pass)."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _model
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator
    from models.demos.qwen38_flash_next.tt.spec_verify import OnePassVerifier

    model, _, cfg = _model(mesh_device)
    model.args.verify_gdn_rows_scan = True
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(41))
    first = gen.prefill_forward(prompts).argmax(dim=-1)
    OnePassVerifier(model, MAX_K)
    gdn = [layer.attention for layer in model.layers if layer.is_linear]
    assert all(m.scan_ready for m in gdn), "the prefix scan must be on (QWEN38_SPEC_GDN_SCAN)"
    return model, gen, cfg, prompts, first, gdn


def _snapshot(m):
    return [ttnn.clone(t) for t in (m._row_rec, m._row_ahead, m._conv_ahead, *m._row_conv)]


def _restore(m, saved, keep=True):
    for src, dst in zip(saved, (m._row_rec, m._row_ahead, m._conv_ahead, *m._row_conv)):
        ttnn.copy(src, dst)
    if not keep:
        for t in saved:
            ttnn.deallocate(t)


def _host_state(m):
    return {
        "live": _chips(m._row_rec),
        "ahead": _chips(m._row_ahead),
        "conv_ahead": _chips(m._conv_ahead),
        "conv": [_chips(w) for w in m._row_conv],
    }


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_rows_scan_layer_vs_chain(mesh_device, k):
    model, _, _, _, _, gdn = _setup(mesh_device)
    m = gdn[0]
    n, users = k + 1, m.n_users
    rows, cols = mesh_device.shape
    sel_row = [0, min(1, k), 0, min(2, k)]  # mixed start slots (slot s holds whatever the prepared slots hold)
    model.gdn_selection.write(torch.tensor([sel_row] * rows))
    active = torch.tensor([[True, False, True, False]] * rows)
    keep = DecodeKeep(**{name: per_chip_local(mesh_device, v, dt) for name, (v, dt) in DecodeKeep.host(active).items()})
    keep.verify_rows = verify_keep_rows(ttnn, keep, m.K, n)
    x = ttnn.from_torch(
        torch.randn(1, 1, n * users, model.args.dim, generator=torch.Generator().manual_seed(7 + k)) * 0.5,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    saved = _snapshot(m)
    before = _host_state(m)

    def run(on):
        m.args.verify_gdn_rows_scan = on
        assert m.rows_scan_ready == on
        out = m.forward_verify_row(x, keep, n, record=None)
        ttnn.synchronize_device(mesh_device)
        host = _chips(out)
        ttnn.deallocate(out)
        return host, _host_state(m)

    def timed(on):
        m.args.verify_gdn_rows_scan = on
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(TIMED_CALLS):
            ttnn.deallocate(m.forward_verify_row(x, keep, n, record=None))
        ttnn.synchronize_device(mesh_device)
        _restore(m, saved)
        return 1e3 * (time.perf_counter() - t0) / TIMED_CALLS

    off_out, off = run(False)
    _restore(m, saved)
    on_out, on = run(True)
    _restore(m, saved)

    pcc = _pcc(on_out, off_out)
    print(
        f"GDN_ROWS_SCAN k={k} layer output PCC {pcc:.6f}, max |diff| {(on_out - off_out).abs().max():.3e} "
        f"(max |off| {off_out.abs().max():.3e})"
    )
    assert pcc > MIN_PCC, f"layer output PCC {pcc:.6f}"
    # prefix slots: slot t = the state after input t (t < n); the rest untouched
    on_slots = [on["live"]] + list(on["ahead"].split(users, dim=1))
    off_slots = [off["live"]] + list(off["ahead"].split(users, dim=1))
    before_slots = [before["live"]] + list(before["ahead"].split(users, dim=1))
    for t in range(len(on_slots)):
        if t >= n:
            assert torch.equal(on_slots[t], before_slots[t]), f"slot {t} past the pass was written"
            continue
        live_users = [b for b in range(users) if active[0, b]]
        p = _pcc(on_slots[t][:, live_users], off_slots[t][:, live_users])
        print(f"GDN_ROWS_SCAN k={k} slot {t} PCC {p:.6f}")
        assert p > MIN_PCC, f"slot {t} PCC {p:.6f}"
        for b in range(users):
            if not active[0, b]:
                start = before_slots[sel_row[b]][:, b]
                assert torch.equal(on_slots[t][:, b], start), f"held user {b}: slot {t} is not its start state"
    for j, (a, b) in enumerate(zip(on["conv"], off["conv"])):
        assert torch.equal(a, b), f"conv tap {j}: program path vs chain"
    assert torch.equal(on["conv_ahead"], off["conv_ahead"]), "conv ahead slots"
    print(f"GDN_ROWS_SCAN k={k} held users bitwise, conv state bitwise")

    off_ms, on_ms = timed(False), timed(True)
    print(f"GDN_ROWS_SCAN k={k} forward_verify_row eager synced: chain {off_ms:.3f} ms, program {on_ms:.3f} ms")
    _restore(m, saved, keep=False)
    model.gdn_selection.write(torch.zeros(rows, cols, dtype=torch.long))


@torch.no_grad()
@parametrize_galaxy()
def test_rows_scan_stack_two_steps(mesh_device):
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _restore_state, _save_state, _session_state
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _grid
    from models.demos.qwen38_flash_next.tt.spec_verify import OnePassVerifier

    k = MAX_K
    model, gen, cfg, prompts, first, gdn = _setup(mesh_device)
    users = len(prompts)
    slots = list(gen.slots)
    saved = _save_state(model)
    g = torch.Generator().manual_seed(43)
    drafts = [torch.randint(10, min(cfg.vocab_size, 2000), (users, k), generator=g) for _ in range(2)]
    kept = [torch.tensor([1 + (u + s) % (k + 1) for u in range(users)]) for s in range(2)]
    actives = [torch.ones(users, dtype=torch.bool), torch.tensor([u % 3 != 1 for u in range(users)])]

    def settled_view():
        """The users' state as settled (step 0's commit is lazy: sel still points into the prefix slots and the live
        slot holds the state after input 0, not the kept one), with the unsettled state put back, so step 1 still
        starts each user at its slot sel."""
        sel = model.gdn_selection.values.clone()
        unsettled = _save_state(model)
        model.settle_gdn_slots()
        view = _session_state(model, slots)
        _restore_state(model, unsettled)
        model.gdn_selection.write(sel)
        return view

    def run(on, fed=None):
        """fed: the first input of each step (default: the picks this run commits); the on run takes the off run's,
        so both see the same inputs although their picks may differ."""
        model.args.verify_gdn_rows_scan = on
        verifier = OnePassVerifier(model, k)
        assert all(m.rows_scan_ready == on for m in gdn)
        picks, moved, used = [], [], []
        prev = first
        for s in range(2):
            prev = prev if fed is None else fed[s]
            used.append(prev)
            before = settled_view() if s == 1 else None
            inputs = torch.cat([prev[:, None], drafts[s]], dim=1)
            p = verifier.verify(
                _grid(model, gen, inputs, 0, shape=(k + 1,)), _grid(model, gen, actives[s], False, torch.bool)
            )
            p_users = torch.stack([p[divmod(sl, model.cols)] for sl in slots])
            picks.append(p_users)
            keep_count = torch.where(actives[s], kept[s], torch.zeros_like(kept[s]))
            verifier.commit(_grid(model, gen, keep_count, 0))
            prev = torch.stack([p_users[u, max(int(keep_count[u]), 1) - 1] for u in range(users)])
            if before is not None:
                model.settle_gdn_slots()
                after = _session_state(model, slots)
                for u, sl in enumerate(slots):
                    if not actives[s][u]:
                        names = [n for n in after if n.startswith(f"slot {sl} ") and ("recurrent" in n or "conv" in n)]
                        assert names
                        moved += [n for n in names if not torch.equal(after[n], before[n])]
        model.settle_gdn_slots()
        return picks, _session_state(model, slots), moved, used

    off_picks, off_state, off_moved, fed = run(False)
    _restore_state(model, saved)
    on_picks, on_state, on_moved, _ = run(True, fed)

    agree = [(on_picks[s] == off_picks[s]).float().mean().item() for s in range(2)]
    print(f"GDN_ROWS_SCAN_STACK picks agreement step 0 {agree[0]:.3f}, step 1 {agree[1]:.3f} (not bitwise by design)")
    names = [n for n in off_state if "recurrent" in n]
    worst = min(_pcc(on_state[n], off_state[n]) for n in names)
    print(f"GDN_ROWS_SCAN_STACK GDN recurrent state worst PCC {worst:.6f} over {len(names)} (slot, layer) entries")
    print(f"GDN_ROWS_SCAN_STACK held users' GDN state moved: off {len(off_moved)}, on {len(on_moved)} entries")
    assert not off_moved and not on_moved, f"a held user's GDN state moved: off {off_moved[:4]}, on {on_moved[:4]}"
    assert worst > MIN_PCC
