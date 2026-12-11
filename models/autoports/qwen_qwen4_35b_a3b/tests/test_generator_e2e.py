# SPDX-License-Identifier: Apache-2.0
"""The whole generator (tt/generator.py) on device without vLLM: the plugin's calls replayed with a fake block
allocator and fake mamba_state, the checks of the served-check skill done offline first.

  solo     : prompt (golden decode_P3000_T8 ids, or --prompt-len tokens of it) prefilled in 1024-token chunks (each chunk
             resumes from the GDN state block the previous one wrote), then --steps greedy decode steps; top-1 of the
             prefill logits vs the golden next token; tokens printed (and as text when the tokenizer loads)
  batched  : the same prompt in rows 0 and 2 of a B-row batch (rows 1, 3.. inactive) == solo, token for token
  reuse    : prefix-cache hit: a new request in another slot starts at 2048 from the kept state block (no recompute of
             the first 2048 tokens) == the cold chunked prefill's logits (pcc) and greedy tokens
  seeds    : T=1 top_k 20 top_p 0.95: same seed twice == identical, other seed differs

Run: SNAPSHOT=1 tools/devjob.sh gen_e2e 3600 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e
"""

import argparse
import json
import os
import time
from dataclasses import dataclass

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import QSA_LAYERS, Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

GROOT = "/home/ubuntu/bringup/ref/goldens"
GDN = [L for L in range(40) if L not in QSA_LAYERS]
GROUPS = [GDN[10 * g : 10 * g + 10] for g in range(3)]


@dataclass
class Grp:
    layer_names: list
    start_blocks: torch.Tensor
    windows: torch.Tensor
    checkpoint_blocks: torch.Tensor | None = None


@dataclass
class MS:
    groups: list
    checkpoint_positions: torch.Tensor | None = None
    intermediate_prefill_mask: torch.Tensor | None = None


@dataclass
class SP:
    temperature: list
    top_k: list
    top_p: list
    seed: list


def specs(nvb):
    out = []
    for L in range(40):
        if L in QSA_LAYERS:
            out.append(((nvb, 1, GC.VB, 256), torch.bfloat16, QSA_LAYERS.index(L)))
        else:
            j = [g.index(L) for g in GROUPS if L in g][0]
            out.append((((8, 128, 128), (3, 2048)), (torch.float32, torch.bfloat16), j))
    return out


class Alloc:
    """vLLM-like block ids: attention blocks per request + one state block per group per state"""

    def __init__(self, nvb):
        self.free = list(range(1, nvb))

    def take(self, n=1):
        out, self.free = self.free[:n], self.free[n:]
        return out


def mstate(B, rows):
    """rows {i: (start_blocks [3], windows [3], ckpt_blocks [3] | None)}"""
    gs = []
    for g in range(3):
        sb = torch.zeros(B, dtype=torch.int32)
        w = torch.zeros(B, 1, dtype=torch.int32)
        for i, (s, wb, _) in rows.items():
            sb[i], w[i, 0] = s[g], wb[g]
        gs.append(Grp([f"model.layers.{L}.linear_attn" for L in GROUPS[g]], sb, w))
    return MS(gs)


class Req:
    def __init__(self, ids, alloc, B, max_blocks=64):
        self.ids = ids
        self.blocks = alloc.take(-(-(len(ids) + 64) // GC.VB))
        self.pt = torch.zeros(1, max_blocks, dtype=torch.int32)
        self.pt[0, : len(self.blocks)] = torch.tensor(self.blocks)
        self.state = [0, 0, 0]  # current state block per group
        self.alloc = alloc


def prefill(gen, B, req, slot, start, end, sampling=None, final=True, new_win=True):
    win = req.alloc.take(3) if new_win else req.state
    ms = mstate(B, {0: (req.state if start > 0 else [0, 0, 0], win, None)})
    ms.intermediate_prefill_mask = torch.tensor([not final])
    toks = torch.tensor(req.ids[:end]).reshape(1, -1)
    out = gen.prefill(toks, [start], [end], req.pt, [slot], ms, sampling, [not final])
    req.state = win
    return out[0]


def decode_run(gen, B, rows, steps, sampling=None):
    """rows {slot: (req, first token, position)} -> {slot: [tokens]}"""
    tok = torch.zeros(B, 1, dtype=torch.int64)
    pos = torch.full((B,), -1, dtype=torch.int64)
    pt = torch.zeros(B, 64, dtype=torch.int32)
    for s, (req, t, p) in rows.items():
        tok[s, 0], pos[s], pt[s] = t, p, req.pt[0]
    sp = sampling or SP([0.0] * B, [1] * B, [1.0] * B, [None] * B)
    out = {s: [] for s in rows}
    t0 = time.time()
    hs = []
    for k in range(steps):
        h = gen.decode(tok, pos, pt, sp, reload_inputs=k == 0, reload_page_table=False, reload_sampling_params=k == 0,
                       reset_sampling_state=k == 0)  # fmt: skip
        hs.append(h)
        if len(hs) > 2:  # async-like: read step N after step N + 1 was submitted
            t = gen.read_tokens(hs.pop(0))
            for s in rows:
                out[s].append(int(t[s]))
    for h in hs:
        t = gen.read_tokens(h)
        for s in rows:
            out[s].append(int(t[s]))
    dt = time.time() - t0
    return out, dt / steps


def restore(gen, slot, req, P, ids):
    """slot back to the state after the prompt (the final chunk's window blocks, PLE kept under group 0's block)"""
    for g in range(3):
        gen._gdn_xfer(GROUPS[g], slot, req.state[g], to_block=False)
    gpl = [g for g in range(3) if 1 in GROUPS[g]][0]
    gen._ring_rmw({slot: gen.ple_store[req.state[gpl]][1]})
    gen.fresh[slot] = (P, GC.ngram_ctx(ids, P))


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=8)  # a supported decode bucket (1 / 8 / 16 / 32)
    ap.add_argument("--prompt-len", type=int, default=2600)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--nvb", type=int, default=64)
    ap.add_argument("--cases", default="recapture,solo,batched,reuse,seeds")
    ap.add_argument("--cont-full", action="store_true", help="case cont: the whole prompt (KL vs golden at P 3000)")
    a = ap.parse_args()
    cases = a.cases.split(",")
    gold = f"{GROOT}/decode_P3000_T8"
    idx = json.load(open(f"{gold}/index.json"))
    ids = idx["token_ids"][: a.prompt_len]
    # the golden's own top-1 at the last prompt token (final.pt logits row 0, position P-1); token_ids[P:] are the
    # teacher-forced TEXT tokens, not the model's predictions
    gold_next = None
    if a.prompt_len == int(idx["P"]):
        gold_next = int(torch.load(f"{gold}/final.pt")["logits"][0].argmax())
    tok = None
    try:
        from transformers import AutoTokenizer

        from models.autoports.qwen_qwen4_35b_a3b.reference.common import CKPT

        tok = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)
    except Exception as e:  # noqa: BLE001
        print(f"[gen_e2e] no tokenizer ({type(e).__name__}): token ids only")
    B = a.B
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    res, fails = {}, []
    try:
        t0 = time.time()
        gen = Qwen4Generator(mesh, max_batch_size=B, max_seq_len=8192)
        gen.allocate(specs(a.nvb), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        print(f"[gen_e2e] generator ready in {time.time() - t0:.0f} s")
        alloc = Alloc(a.nvb)
        alloc_m = Alloc(a.nvb)  # case mix: block ids 1.. again (the earlier requests using them are done)
        P = len(ids)
        cuts = list(range(0, P, GC.VB)) + [P]

        def cold(slot):
            r = Req(ids, alloc, B)
            lg = None
            t0 = time.time()
            for s0, e in zip(cuts[:-1], cuts[1:]):
                lg = prefill(gen, B, r, slot, s0, e, final=e == P)
            return r, lg, time.time() - t0

        r0, lg0, ttft = cold(0)
        first = int(lg0.argmax())
        if gold_next is not None:  # the golden's last-prompt-token logits (fp32 reference, final.pt row 0)
            gl = torch.load(f"{gold}/final.pt")["logits"][0].double()
            dl = lg0.double().flatten()[: gl.numel()]
            kl = float(torch.sum(torch.softmax(gl, -1) * (torch.log_softmax(gl, -1) - torch.log_softmax(dl, -1))))
            print(f"[gen_e2e] prefill logits vs golden: pcc {pcc(dl, gl):.4f} KL {kl:.4f} top-1 {first} vs "
                  f"{int(gl.argmax())}")  # fmt: skip
        print(f"[gen_e2e] prefill {P} tokens: {ttft:.2f} s; first token {first} (golden {gold_next})")
        if gold_next is not None and first != gold_next:
            print("[gen_e2e] NOTE: prefill top-1 differs from the golden next token")
        if "recapture" in cases:
            # the generator re-captures the decode trace after every prefill (interim): a capture must execute
            # nothing -- every slot's GDN state, QSA kv / kc / tail and decode rows bitwise unchanged
            st = gen.state

            def snap():
                ttnn.synchronize_device(mesh)
                g = {L: [st.read_gdn(L, c) for c in range(st.ndev)] for L in list(st.gdn)[::6]}
                q = {L: [st.read_qsa(L, k) for k in ("kv", "kc", "tail")] for L in list(st.qsa)[::3]}
                return g, q, st.decode.get(0).clone()

            def bits(t):  # bitwise (torch.equal says NaN != NaN)
                t = t.contiguous()
                return (
                    t.view(torch.int16)
                    if t.element_size() == 2
                    else t.view(torch.int32)
                    if t.element_size() == 4
                    else t
                )

            def diff(x, y, path=""):
                if isinstance(x, torch.Tensor):
                    return [] if torch.equal(bits(x), bits(y)) else [path]
                if isinstance(x, dict):
                    return [d for k in x for d in diff(x[k], y[k], f"{path}/{k}")]
                return [d for i, (u, v) in enumerate(zip(x, y)) for d in diff(u, v, f"{path}[{i}]")]

            s0 = snap()
            ctl = diff(s0, snap())  # control: two reads with nothing in between
            if ctl:
                print(f"[gen_e2e] recapture control: state reads differ with nothing run: {ctl[:12]}")
            t0 = time.time()
            gen.ds.capture()
            ttnn.synchronize_device(mesh)
            tc = time.time() - t0
            d = diff(s0, snap())
            ok = not d and not ctl
            if d:
                print(f"[gen_e2e] recapture changed: {d[:12]} ({len(d)} parts)")
            print(f"[gen_e2e] recapture: {1e3 * tc:.1f} ms, state unchanged: {'PASS' if ok else 'FAIL'}")
            if not ok:
                fails.append("recapture changed device state")
        if "solo" in cases or "batched" in cases:
            out, step_s = decode_run(gen, B, {0: (r0, first, P)}, a.steps)
            res["solo"] = [first] + out[0]
            print(f"[gen_e2e] solo: {res['solo']} ({1e3 * step_s:.1f} ms/step at B={B})")
            if tok is not None:
                print(f"[gen_e2e] solo text: {tok.decode(res['solo'])!r}")
        if "batched" in cases and B >= 3:
            r2, lg2, _ = cold(2)
            if int(lg2.argmax()) != first:
                fails.append("batched: prefill in slot 2 differs")
            restore(gen, 0, r0, P, ids)
            out, _ = decode_run(gen, B, {0: (r0, first, P), 2: (r2, first, P)}, a.steps)
            ok = [first] + out[0] == res["solo"] and [first] + out[2] == res["solo"]
            print(f"[gen_e2e] batched == solo: {'PASS' if ok else 'FAIL'} {out}")
            if not ok:
                fails.append("batched != solo")
        if "reuse" in cases and P > 2 * GC.VB:
            # the cold request's state block after 2048 tokens: rerun its first two chunks into a kept block
            rk = Req(ids, alloc, B)
            prefill(gen, B, rk, min(1, B - 1), 0, GC.VB, final=False)
            prefill(gen, B, rk, min(1, B - 1), GC.VB, 2 * GC.VB, final=False)
            kept = list(rk.state)
            # hit: new request (slot 3 if B > 3 else 1) shares the first two attention blocks, starts at 2048
            slot = 3 if B > 3 else min(1, B - 1)  # B=1: slot 0 (the solo case is done)
            rh = Req(ids, alloc, B)
            rh.pt[0, :2] = rk.pt[0, :2]
            rh.state = kept
            t0 = time.time()
            lgh = prefill(gen, B, rh, slot, 2 * GC.VB, P, final=True)
            th = time.time() - t0
            p_ = pcc(lgh, lg0)
            ok = int(lgh.argmax()) == first and p_ > 0.999
            print(f"[gen_e2e] reuse: suffix prefill {P - 2 * GC.VB} tokens {th:.2f} s (cold {ttft:.2f}); logits pcc "
                  f"{p_:.6f}, top-1 {int(lgh.argmax())} vs {first}: {'PASS' if ok else 'FAIL'}")  # fmt: skip
            if not ok:
                fails.append("reuse != cold")
            # the kept block must be unchanged: a second hit gives the same logits
            rh2 = Req(ids, alloc, B)
            rh2.pt[0, :2] = rk.pt[0, :2]
            rh2.state = kept
            lgh2 = prefill(gen, B, rh2, slot, 2 * GC.VB, P, final=True)
            if not torch.equal(lgh2, lgh):
                fails.append("second hit differs (start block modified?)")
            print(f"[gen_e2e] second hit identical: {torch.equal(lgh2, lgh)}")
        if "ckpt" in cases and P > 2 * GC.VB:
            # prefill checkpoint (vLLM align mode with one checkpoint block): the whole prompt in one call with the
            # state after 2048 tokens written to a checkpoint block; a hit from that block == cold. Both generator
            # paths: the split (two device runs) and QWEN4_PF_CKPT_ONE (one run + snapshot)
            slot = 3 if B > 3 else min(1, B - 1)
            hits = {}
            for mode in ("split", "one"):
                os.environ["QWEN4_PF_CKPT_ONE"] = "1" if mode == "one" else "0"
                rc = Req(ids, alloc, B)
                win, cb = alloc.take(3), alloc.take(3)
                ms = mstate(B, {0: ([0, 0, 0], win, None)})
                for g in range(3):
                    ms.groups[g].checkpoint_blocks = torch.zeros(B, 1, dtype=torch.int32)
                    ms.groups[g].checkpoint_blocks[0, 0] = cb[g]
                ms.checkpoint_positions = torch.zeros(B, 1, dtype=torch.int64)
                ms.checkpoint_positions[0, 0] = 2 * GC.VB
                ms.intermediate_prefill_mask = torch.tensor([False])
                t0 = time.time()
                lgc = gen.prefill(torch.tensor(ids[:P]).reshape(1, -1), [0], [P], rc.pt, [slot], ms, None, [False])[0]
                tc = time.time() - t0
                rh = Req(ids, alloc, B)
                rh.pt[0, :2] = rc.pt[0, :2]
                rh.state = list(cb)
                lgh = prefill(gen, B, rh, slot, 2 * GC.VB, P, final=True)
                hits[mode] = lgh
                pc_, ph_ = pcc(lgc, lg0), pcc(lgh, lg0)
                ok = int(lgc.argmax()) == first and int(lgh.argmax()) == first and pc_ > 0.999 and ph_ > 0.999
                print(f"[gen_e2e] ckpt {mode}: prefill with checkpoint {tc:.2f} s, logits pcc vs cold {pc_:.6f}; hit "
                      f"from the checkpoint block pcc {ph_:.6f}, top-1 {int(lgh.argmax())} vs {first}: "
                      f"{'PASS' if ok else 'FAIL'}")  # fmt: skip
                if not ok:
                    fails.append(f"ckpt {mode}: checkpoint hit != cold")
            os.environ["QWEN4_PF_CKPT_ONE"] = "0"
            d = (hits["split"].float() - hits["one"].float()).abs().max().item()
            print(f"[gen_e2e] ckpt split vs one hit logits: pcc {pcc(hits['split'], hits['one']):.6f}, max |d| {d:.4g}, "
                  f"bitwise {torch.equal(hits['split'], hits['one'])}")  # fmt: skip
        if "seeds" in cases:
            sp = SP([1.0] * B, [20] * B, [0.95] * B, [1234] * B)
            outs = []
            for seed in (1234, 1234, 99):
                sp.seed = [seed] * B
                gen.book.admit(0, 1.0, 20, 0.95, seed)
                first_s = GC.sample_device_rule(lg0, 1.0, 20, 0.95, gen.book.seed[0], P - 1)
                restore(gen, 0, r0, P, ids)
                o, _ = decode_run(gen, B, {0: (r0, first_s, P)}, 8, sp)
                outs.append([first_s] + o[0])
            ok = outs[0] == outs[1] and outs[0] != outs[2]
            print(f"[gen_e2e] seeds: {outs} {'PASS' if ok else 'FAIL'}")
            if not ok:
                fails.append("seeded determinism")
        if "slots" in cases and "solo" in res:
            # the same request alone in other decode slots (B 16: rows 8..15 untested by batched), and a fresh cold
            # prefill + decode in slot 0 after everything above (served solo_repeat_equal failed at B 16)
            for s_ in [x for x in (1, 7, 8, 15, 0) if x < B]:
                rs, lgs, _ = cold(s_)
                o_, _ = decode_run(gen, B, {s_: (rs, int(lgs.argmax()), P)}, a.steps)
                got = [int(lgs.argmax())] + o_[s_]
                ok = got == res["solo"]
                print(f"[gen_e2e] slots: slot {s_} {'PASS' if ok else 'FAIL'} {got}")
                if not ok:
                    fails.append(f"slot {s_} != solo slot 0")
        if "mix" in cases and "solo" in res and B >= 16:
            # batch-content dependence: the solo request in slot 0 with 15 OTHER distinct requests decoding in slots
            # 1..15 (300-token prompts: rotations of the golden text) vs alone (MoE expert union / QSA batch variance)
            rows = {}
            for s_ in range(1, B):
                ids_s = (ids[100 * s_ :] + ids[: 100 * s_])[:300]
                rq = Req(ids_s, alloc_m, B)
                lg_s = prefill(gen, B, rq, s_, 0, len(ids_s), final=True)
                rows[s_] = (rq, int(lg_s.argmax()), len(ids_s))
            rm, lgm, _ = cold(0)
            rows[0] = (rm, int(lgm.argmax()), P)
            o_, _ = decode_run(gen, B, rows, a.steps)
            got = [int(lgm.argmax())] + o_[0]
            ok = got == res["solo"]
            print(f"[gen_e2e] mix: slot 0 with 15 other requests {'PASS' if ok else 'FAIL'} {got}")
            if not ok:
                fails.append("mix: slot 0 output depends on the other 15 requests")
        if "history0" in cases and "solo" in res:
            # after mix: slot 0 (its previous occupant was this same request) alone, the other 15 slots idle but
            # holding mix's requests: FAIL here = the active row depends on idle rows' stale content
            rz, lgz, _ = cold(0)
            o_, _ = decode_run(gen, B, {0: (rz, int(lgz.argmax()), P)}, a.steps)
            got = [int(lgz.argmax())] + o_[0]
            ok = got == res["solo"]
            print(f"[gen_e2e] history0: slot 0 alone, idle rows stale {'PASS' if ok else 'FAIL'} {got}")
            if not ok:
                fails.append("history0: slot 0 depends on idle rows' stale state")
        if "history" in cases and "solo" in res:
            # the same request twice in a row in the same slot (state left by the previous occupant)
            s_ = min(3, B - 1)
            outs_h = []
            for _ in range(2):
                rh_, lgh_, _ = cold(s_)
                o_, _ = decode_run(gen, B, {s_: (rh_, int(lgh_.argmax()), P)}, a.steps)
                outs_h.append([int(lgh_.argmax())] + o_[s_])
            ok = outs_h[0] == outs_h[1] == res["solo"]
            print(f"[gen_e2e] history: slot {s_} twice {'PASS' if ok else 'FAIL'} {outs_h}")
            if not ok:
                fails.append("history: same slot twice differs")
        if "history_tz" in cases and "solo" in res:
            # bisect for history: zero slot s_'s QSA tail rows (every QSA layer, host RMW) before each cold prefill;
            # PASS here and FAIL in history = a stale tail from the previous occupant
            s_ = min(3, B - 1)
            outs_t = []
            for _ in range(2):
                gen._clear_tails([s_])  # device page copy (the host RMW corrupted the batch)
                rh_, lgh_, _ = cold(s_)
                o_, _ = decode_run(gen, B, {s_: (rh_, int(lgh_.argmax()), P)}, a.steps)
                outs_t.append([int(lgh_.argmax())] + o_[s_])
            ok = outs_t[0] == outs_t[1] == res["solo"]
            print(f"[gen_e2e] history_tz: slot {s_} tail zeroed {'PASS' if ok else 'FAIL'} {outs_t}")
            if not ok:
                fails.append("history_tz: differs with the tail zeroed")
        if "zero" in cases:
            # vLLM's zero_kv_cache_blocks with 1 / 3 / 11 blocks (11 = two table groups): no program compiled after
            # the warm-up, and the zeroed kv / kc pages read back zero
            pc0 = mesh.num_program_cache_entries()
            for ids_z in ([5], [6, 7, 8], list(range(10, 21))):
                gen.zero_blocks(ids_z)
            ttnn.synchronize_device(mesh)
            pc1 = mesh.num_program_cache_entries()
            kvt = gen.state.qsa[QSA_LAYERS[0]]["kv"]
            nz = []
            if kvt.layout == ttnn.ROW_MAJOR_LAYOUT and kvt.shape[-1] * kvt.element_size() == 4096:  # row = 4 KiB page
                pg = ttnn.to_torch(ttnn.get_device_tensors(kvt)[0]).float().reshape(-1, kvt.shape[-1])
                R = GC.PAGES_PER_VB
                nz = [b for b in (5, 8, 20) if pg[b * R : (b + 1) * R].abs().sum() != 0]
            else:
                print(f"[gen_e2e] zero: kv layout {kvt.layout} row {kvt.shape[-1]}: content check skipped")
            ok = pc1 == pc0 and not nz
            print(f"[gen_e2e] zero: program cache {pc0} -> {pc1}, non-zero blocks {nz}: {'PASS' if ok else 'FAIL'}")
            if not ok:
                fails.append("zero_blocks compiled after warm-up or left data")
        if "cont" in cases:
            # chunked prefill at 512-row chunks (a full bucket at a nonzero position: 512 at 512 / 1024 / 1536, then
            # a 164-row tail) and a 512 chunk at a deep position (4096); with the strict check on, a program missing
            # from the warm-up raises here. Runs last on a fresh block allocator (earlier requests are done).
            ac = Alloc(a.nvb)
            n1 = P if a.cont_full else min(1700, P)
            rc = Req(ids[:n1], ac, B)
            cs = list(range(0, n1, 512)) + [n1]
            t0 = time.time()
            try:
                for s0, e in zip(cs[:-1], cs[1:]):
                    lgc = prefill(gen, B, rc, 0, s0, e, final=e == n1)
                rr = Req(ids[:n1], ac, B)  # the same prompt in 1024-token chunks
                cr = list(range(0, n1, GC.VB)) + [n1]
                for s0, e in zip(cr[:-1], cr[1:]):
                    lgr = prefill(gen, B, rr, 0, s0, e, final=e == n1)
                p_ = pcc(lgc, lgr)
                ok = p_ > 0.99
                if gold_next is not None and n1 == P:  # each chunking vs the fp32 golden (final.pt row 0 = pos P-1)
                    gl = torch.load(f"{gold}/final.pt")["logits"][0].double()

                    def kl_(lg):
                        d = lg.double().flatten()[: gl.numel()]
                        return float(
                            torch.sum(torch.softmax(gl, -1) * (torch.log_softmax(gl, -1) - torch.log_softmax(d, -1)))
                        )

                    print(f"[gen_e2e] cont: KL vs golden: 512 chunks {kl_(lgc):.4f}, 1024 chunks {kl_(lgr):.4f}, "
                          f"cold (bucket chunks) {kl_(lg0):.4f}")  # fmt: skip
                print(f"[gen_e2e] cont: {n1} tokens in 512 chunks vs 1024 chunks: logits pcc {p_:.5f}, top-1 "
                      f"{int(lgc.argmax())} vs {int(lgr.argmax())} ({time.time() - t0:.1f} s): {'PASS' if ok else 'FAIL'}")  # fmt: skip
                if not ok:
                    fails.append("cont: 512-chunk logits differ from 1024-chunk logits")
                g_ = torch.Generator().manual_seed(7)
                deep = ids + torch.randint(0, 1000, (4096 + 512 - P,), generator=g_).tolist() if P < 4096 else ids
                rd = Req(deep[: 4096 + 512], ac, B)
                cd = list(range(0, 4096, GC.VB)) + [4096, 4096 + 512]
                for s0, e in zip(cd[:-1], cd[1:]):
                    lgd = prefill(gen, B, rd, 0, s0, e, final=e == 4096 + 512)
                ok = bool(torch.isfinite(lgd).all())
                print(f"[gen_e2e] cont: 512 rows at position 4096: finite logits {ok}: {'PASS' if ok else 'FAIL'}")
                if not ok:
                    fails.append("cont: deep 512 chunk logits not finite")
            except RuntimeError as e:
                print(f"[gen_e2e] cont: FAIL {e}")
                fails.append(f"cont: {str(e)[:120]}")
        print(f"[gen_e2e] timing {gen.timing}")
    finally:
        try:
            gen.release()
        except Exception:  # noqa: BLE001
            pass
        close_mesh(mesh)
    print("[gen_e2e] ALL PASS" if not fails else f"[gen_e2e] FAIL: {fails}")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
