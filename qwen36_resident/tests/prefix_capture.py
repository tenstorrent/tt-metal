# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""(M1) a prompt's prefix-cache boundary stored on the way (vllm_rows RESIDENT_STORE_CAPTURE, PPPrefill capture_at), on
the real engine (vllm_rows.RowsEngine through the host prefix cache). Per --lengths P, a P-token prompt that misses:
  - captured (one pass, the boundary captured) vs drained (the drain + store + reload of before): the host entries at
    the boundary H must be byte for byte the same (conv history, every KV piece), and the GDN states too except on
    the stages that idle after their last chunk in the drained pass (chips 0 .. n - 2: a stage's idle tick still runs
    the delta-rule op, g = beta = 0, which leaves its state rounded to the op's precision — the captured state is the
    one before that; any later tick rounds it alike, so a hit through either entry is the same, checked below);
  - its next-token logits captured vs no cache at all: bit for bit the same (one uncached pass and its handoff), and
    drained vs no cache reported (its tokens past H attend to the reloaded 2-bit V: near ties);
  - a later prompt of H + --tail tokens hits each entry: the two hits' next-token logits bit for bit the same;
  - the prefill's time (synchronized; medians of --reps fresh prompts after a first pass that compiles) captured,
    drained and uncached: what storing costs a prompt's own prefill, both ways.
usage: python -m qwen36_resident.tests.prefix_capture [--lengths 2600,12288,32768] [--reps 3] [--tail 500]
"""

import os

os.environ.setdefault(
    "RESIDENT_PREFIX_CAPTURE", "1"
)  # (the PP's capture buffers; the batch profile has them by default)

import argparse  # noqa: E402
import faulthandler  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

import ttnn  # noqa: E402
from qwen36_resident import vllm_rows as VR  # noqa: E402
from qwen36_resident import weights as Q  # noqa: E402
from qwen36_resident.generator_vllm import PREFILL_CHUNKS  # noqa: E402
from qwen36_resident.model import Dims, ResidentModel, State, is_attn  # noqa: E402
from qwen36_resident.prefill.pp_prefill import PPPrefill  # noqa: E402
from qwen36_resident.prefix_cache import PrefixCache  # noqa: E402
from qwen36_resident.tests.e0_bringup import shuffled_tables  # noqa: E402
from qwen36_resident.tests.long_ctx import close_mesh, open_mesh  # noqa: E402
from qwen36_resident.vllm_rows import RowsEngine  # noqa: E402

B = 8


def main():
    faulthandler.enable()
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/home/ttuser/experiments/qwen38/results/native/corpus_ids_40k.pt")
    ap.add_argument("--lengths", default="2600,12288,32768")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tail", type=int, default=500)
    a = ap.parse_args()
    lengths = [int(x) for x in a.lengths.split(",")]
    ids = torch.load(a.corpus)["ids"]
    ids = ids.repeat(-(-(max(lengths) + 5000 * (3 * a.reps + 8)) // len(ids)) + 1)
    mesh = open_mesh()
    ok = True
    try:
        ck = Q.Checkpoint(Q.checkpoint_dir())
        cfg = ck.config
        layers, interval, vocab = cfg["num_hidden_layers"], cfg["full_attention_interval"], cfg["vocab_size"]
        d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=vocab)
        emb = Q.embedding(ck)
        C = max(PREFILL_CHUNKS)
        max_len = -(-(max(lengths) + a.tail + 64) // C) * C
        max_pos = max_len + 64
        n_attn = sum(is_attn(l, interval) for l in range(layers))
        pp = PPPrefill(mesh, ck, layers, interval, chunk=list(PREFILL_CHUNKS), max_len=max_len)
        assert pp.can_capture, "the PP has no capture buffers"
        blocks, tables = shuffled_tables(B, max_pos, seed=43)
        m = ResidentModel(
            mesh,
            d,
            Q.load(ck, d, layers, interval),
            [State(d, layers - n_attn, n_attn, 0, max_pos=max_pos, zero=True, kv=False) for _ in range(B)],
            layers,
            interval,
            lm_head=True,
            kv_pool_blocks=blocks,
            block_tables=tables,
            rows=True,
        )
        m.capture_trace()
        pp.capture()
        m.reset()
        eng = RowsEngine(m, pp, emb, vocab, d.vocab_chip, B, 1024, mesh=mesh)
        comp = ttnn.ConcatMeshToTensor(mesh, dim=0)
        tt = lambda t: ttnn.to_torch(t, mesh_composer=comp)  # noqa: E731

        def step(slot, tok, pos):
            x0 = torch.zeros(B, 5120)
            x0[slot] = emb[int(tok)].float()
            p = [0] * B
            p[slot] = pos
            m.step(m.token_state(x0, p, active=[s == slot for s in range(B)], preserve=True))
            ttnn.synchronize_device(mesh)
            return m.logits()[slot, :, : d.vocab_chip].reshape(-1)[:vocab].float().clone()

        state = dict(slot=0)
        deferred, rows_ok = [], []

        def prefill(toks, mode, cache=None):
            """toks (all but the last prefilled) in a fresh slot; mode captured / drained / none -> (ms, logits, slot)"""
            VR.STORE_CAPTURE = mode == "captured"
            eng.prefix_cache = None if mode == "none" else cache
            slot = state["slot"] = (state["slot"] + 1) % B
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            eng.prefill_whole(toks[:-1], slot, tables[slot], eng.pick_chunk(len(toks) - 1))
            ttnn.synchronize_device(mesh)
            ms = 1000 * (time.perf_counter() - t0)
            lg = step(slot, toks[-1], len(toks) - 1)
            # (다-3 RESIDENT_LOGITS_ROWS: the engine's read of one row, as a first token's, against the whole launch's)
            rows_ok.append(bool(torch.equal(eng._logits([slot])[0], lg)))
            # (다-3 RESIDENT_DEFER_HOST: the entry's host copy queued for after the first token — built here, outside
            # the prefill's time, as the next engine call would)
            t1 = time.perf_counter()
            eng.flush_stores()
            deferred.append(1000 * (time.perf_counter() - t1))
            return ms, lg

        def entry_tensors(e):
            out = [("state", tt(e["state"])), ("hist", tt(e["hist"]))]
            for t0, nt, hk, hv in sorted(e["kv_host"], key=lambda p: p[0]):
                out += [(f"K {t0}+{nt}", tt(hk)), (f"V {t0}+{nt}", tt(hv))]
            return out

        def raw(x):  # (bits: a float compare would call -0.0 and 0.0 equal)
            return x.contiguous().view({torch.float32: torch.int32, torch.bfloat16: torch.int16}.get(x.dtype, x.dtype))

        def same(x, y):
            return x.shape == y.shape and torch.equal(raw(x), raw(y))

        base, diag = 0, {}
        for P in lengths:
            times = {"captured": [], "drained": [], "none": []}
            for rep in range(a.reps + 1):
                caches = {k: PrefixCache(int(60e9)) for k in ("captured", "drained")}
                toks = ids[base : base + P].tolist()
                base += 5000
                res = {mode: prefill(toks, mode, caches.get(mode)) for mode in ("captured", "drained", "none")}
                if rep:
                    for mode, (ms, _) in res.items():
                        times[mode].append(ms)
                if rep != 1:
                    continue
                # (checks on the first measured rep)
                H = max(caches["captured"].boundaries(P - 1), default=0)
                hs = {k: c.peek(toks[:-1] + [0]) for k, c in caches.items()}
                assert hs == {"captured": H, "drained": H}, (H, hs)
                ents = {k: c.lookup(toks[: H + 1])[1] for k, c in caches.items()}
                tc, td = entry_tensors(ents["captured"]), entry_tensors(ents["drained"])
                bad = [n for (n, x), (_, y) in zip(tc, td) if not same(x, y)] + (
                    ["pieces"] if len(tc) != len(td) else []
                )
                for n_, x, y in [(n, x, y) for (n, x), (_, y) in zip(tc, td) if n in bad]:
                    # (bits that differ: which values, and whether they are equal as numbers — a drained pass's idle
                    # ticks (g = beta = 0) may turn a -0.0 state value into +0.0)
                    nb = int((raw(x) != raw(y)).sum())
                    feq = bool(torch.equal(x.float(), y.float()))
                    zs = bool(((raw(x) != raw(y)) <= ((x.float() == 0) & (y.float() == 0))).all())
                    print(
                        f"  {n_}: {nb} of {x.numel()} values differ in their bits; as numbers {'EQUAL' if feq else 'DIFFER'}"
                        f" (max|diff| {float((x.float() - y.float()).abs().max()):.3g}); every differing value a signed zero:"
                        f" {zs}",
                        flush=True,
                    )
                    if feq and zs:
                        bad.remove(n_)  # (the same state: zeros of another sign)
                    elif n_ == "state":
                        # (per GDN layer copy g — stage g // (G / chips) — which differ, and whether the drained value is
                        # the captured one rounded to bf16: a drained pass's idle ticks after a chip's last chunk)
                        nc = mesh.get_num_devices()
                        G = m._gdn_copies
                        xs, ys = x.reshape(nc, G, -1), y.reshape(nc, G, -1)
                        diff_g = [g for g in range(G) if not torch.equal(raw(xs[:, g]), raw(ys[:, g]))]
                        per = G // pp.n
                        stages = sorted({g // per for g in diff_g})
                        rnd = x.to(torch.bfloat16).float()
                        dmask = raw(x) != raw(y)
                        frac = float((rnd[dmask] == y[dmask]).float().mean()) if bool(dmask.any()) else 1.0
                        print(
                            f"  state: GDN layers that differ {len(diff_g)} of {G} (stages {stages}); of the differing "
                            f"values the drained one is the captured one rounded to bf16 in {frac:.4f}",
                            flush=True,
                        )
                        diag[P] = (stages, frac)
                        if stages and max(stages) < pp.n - 1:
                            bad.remove(n_)  # (only the drained pass's idling stages: see the docstring)
                lc, ld, ln = res["captured"][1], res["drained"][1], res["none"][1]
                eq_none = bool(torch.equal(lc, ln))
                print(
                    f"{P} tokens, boundary {H}: entries captured vs drained {'EQUAL' if not bad else 'DIFFER ' + str(bad[:6])}"
                    f"{' (GDN states of the idling stages %s aside)' % diag[P][0] if P in diag and not bad else ''}"
                    f" ({len(tc)} tensors); next-token logits captured vs uncached {'BIT-EQUAL' if eq_none else 'DIFFER'}"
                    f" (max|diff| {float((lc - ln).abs().max()):.4f}, argmax {'=' if int(lc.argmax()) == int(ln.argmax()) else '!='}),"
                    f" drained vs uncached max|diff| {float((ld - ln).abs().max()):.4f} (argmax "
                    f"{'=' if int(ld.argmax()) == int(ln.argmax()) else '!='})",
                    flush=True,
                )
                ok &= not bad and eq_none
                # a later prompt that hits each entry (no new boundary: H + tail stays below the next one)
                tail = min(a.tail, 1023)
                p2 = toks[:H] + ids[base + 900 : base + 900 + tail].tolist()
                hit = {}
                for k in ("captured", "drained"):
                    VR.STORE_CAPTURE = k == "captured"
                    eng.prefix_cache = caches[k]
                    hits0 = caches[k].stats["hit_tokens"]
                    _, lg = prefill(p2, k, caches[k])
                    assert caches[k].stats["hit_tokens"] - hits0 == H, ("not a hit at", H, caches[k].stats)
                    hit[k] = lg
                _, ln2 = prefill(p2, "none")
                print(
                    f"{P} tokens: the hit vs the same prompt uncached: max|diff| {float((hit['captured'] - ln2).abs().max()):.4f}"
                    f", argmax {'=' if int(hit['captured'].argmax()) == int(ln2.argmax()) else '!='}",
                    flush=True,
                )
                eq_hit = bool(torch.equal(hit["captured"], hit["drained"]))
                print(
                    f"{P} tokens: a hit at {H} + {tail} tokens through each entry: logits "
                    f"{'BIT-EQUAL' if eq_hit else 'DIFFER (max|diff| %.4f)' % float((hit['captured'] - hit['drained']).abs().max())}",
                    flush=True,
                )
                ok &= eq_hit
            med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
            print(
                f"{P} tokens: prefill captured {med['captured']:.0f} ms, drained {med['drained']:.0f}, uncached "
                f"{med['none']:.0f}: the store costs {med['captured'] - med['none']:.0f} ms captured vs "
                f"{med['drained'] - med['none']:.0f} drained (medians of {a.reps}; "
                f"{ {k: [round(x) for x in v] for k, v in times.items()} })",
                flush=True,
            )
        print(f"engine logits rows vs the whole launch: {sum(rows_ok)} of {len(rows_ok)} bit-equal", flush=True)
        ok &= all(rows_ok)
        print(f"prefix capture: {'PASS' if ok else 'FAIL'}", flush=True)
    finally:
        close_mesh(mesh)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
