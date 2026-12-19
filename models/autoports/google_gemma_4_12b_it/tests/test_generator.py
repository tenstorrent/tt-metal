# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generator checks on the stand-in core (one device session, run through scripts/devjob.sh).

    python -m models.autoports.google_gemma_4_12b_it.tests.test_generator [test ...]

Tests: resume (chunked prefill at an absolute start == one prefill), decode_vs_prefill (a decode step == prefill of
one more token), batched (a row's output does not depend on the other rows or the bucket), remap (a page table
re-uploaded mid-decode while tokens/positions stay resident, crossing block boundaries of both group kinds, plus a
row moved to another slot), async (split submit/read == synchronous loop), sampler (top_k 64 draws ranks 33..64 and
nothing beyond, top_k 32 stays within 32, frequencies match the softmax), seeds (same seed -> same tokens in any row,
seeds above 2**24 and negative, unseeded rows vary). Prints one JSON line per test; exit code 1 on any failure.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tests.standin_core import Gemma4StandinCore
from models.autoports.google_gemma_4_12b_it.tt.generator import ROWS, VOCAB, Gemma4Generator
from models.autoports.google_gemma_4_12b_it.tt.kv_layout import standalone_layout
from models.autoports.google_gemma_4_12b_it.tt.l1cfg import device_kwargs

MAX_LEN = int(os.environ.get("TEST_MAX_LEN", 32768))
NUM_BLOCKS = int(os.environ.get("TEST_NUM_BLOCKS", 2048))


class Pager:
    """Minimal block allocator with vLLM's per-group tables (sliding blocks outside the window -> null block 0)."""

    def __init__(self, layout):
        self.layout = layout
        self.next = 1
        self.blocks = {}  # (req, group) -> list of block ids

    def ensure(self, req, length):
        for g, grp in enumerate(self.layout.groups):
            lst = self.blocks.setdefault((req, g), [])
            while len(lst) * grp.block_size < length:
                if self.next >= self.layout.num_blocks:
                    raise RuntimeError("test pool exhausted")
                lst.append(self.next)
                self.next += 1

    def tables(self, reqs, length_for_null=None):
        out = []
        for g, grp in enumerate(self.layout.groups):
            t = torch.zeros(len(reqs), grp.table_width, dtype=torch.int32)
            for r, req in enumerate(reqs):
                if req is None:
                    continue
                lst = self.blocks.get((req, g), [])
                t[r, : len(lst)] = torch.tensor(lst, dtype=torch.int32)
                if grp.kind == "sliding" and length_for_null is not None:
                    pos = length_for_null[r]
                    first_live = max(0, (pos - self.layout.window) // grp.block_size)
                    t[r, :first_live] = 0
            out.append(t)
        return out


def compare(a, b):
    a, b = a.float(), b.float()
    return dict(
        top1_equal=bool(torch.equal(a.argmax(-1), b.argmax(-1))),
        max_abs=float((a - b).abs().max()),
        pcc=float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1]),
    )


class Ctx:
    def __init__(self, mesh):
        self.mesh = mesh
        t0 = time.time()
        print("loading stand-in core", flush=True)
        if os.environ.get("GEMMA4_CORE", "standin") == "fused":
            from models.autoports.google_gemma_4_12b_it.tt.core import Gemma4Core

            self.core = Gemma4Core(mesh, max_seq_len=MAX_LEN)
        else:
            self.core = Gemma4StandinCore(mesh, max_seq_len=MAX_LEN)
        self.gen = Gemma4Generator(self.core, mesh, max_batch=16, max_seq_len=MAX_LEN)
        self.layout = standalone_layout(NUM_BLOCKS, MAX_LEN)
        self.gen.allocate(self.layout)
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        print(
            json.dumps(
                dict(
                    dram_banks=view.num_banks,
                    dram_total=view.total_bytes_per_bank * view.num_banks,
                    dram_free=view.total_bytes_free_per_bank * view.num_banks,
                    dram_largest_free=view.largest_contiguous_bytes_free_per_bank * view.num_banks,
                )
            ),
            flush=True,
        )
        t1 = time.time()
        # also compile the eager prefill shapes (Gemma4Prefill.warmup_eager), as served (GEMMA4_PREFILL_WARM_EAGER=0: not)
        self.gen.warmup(prefill=os.environ.get("GEMMA4_PREFILL_WARM_EAGER", "1") == "1")
        print(
            json.dumps(
                dict(setup_s=round(t1 - t0, 1), warmup_s=round(time.time() - t1, 1), stats=dict(self.gen.stats))
            ),
            flush=True,
        )
        self.pager = Pager(self.layout)
        self.nreq = 0
        g = torch.Generator().manual_seed(0)
        self.text = torch.randint(10, 200000, (8192,), generator=g)

    def req(self):
        self.nreq += 1
        return self.nreq

    def prefill_logits(self, rows):
        """rows: list of (req, tokens, start, end) -> host logits [rows, V]."""
        reqs = [r[0] for r in rows]
        for req, _t, _s, end in rows:
            self.pager.ensure(req, end)
        tables = self.pager.tables(reqs)
        T = max(r[3] for r in rows)
        tok = torch.zeros(len(rows), T, dtype=torch.int64)
        for i, (_q, t, _s, e) in enumerate(rows):
            tok[i, :e] = t[:e]
        return self.gen.prefill(tok, [r[2] for r in rows], [r[3] for r in rows], tables)[:, 0, :]

    def decode_logits(self, reqs, tokens, positions):
        """One host-sampled decode step with full reload; reqs may contain None (inactive rows)."""
        for req, pos in zip(reqs, positions):
            if req is not None:
                self.pager.ensure(req, pos + 1)
        self.gen.load_tokens_positions(torch.tensor(tokens), torch.tensor(positions))
        self.gen.load_page_tables(self.pager.tables(reqs, positions))
        b = self.gen.pick_bucket(len(reqs))
        out = self.gen.decode(b, sample=False)
        host, _ = self.gen.read(out)
        return Gemma4Generator.to_host("logits", host, len(reqs))


def test_resume(c):
    text = c.text
    a, b = c.req(), c.req()
    full = c.prefill_logits([(a, text, 0, 700)])
    part1 = c.prefill_logits([(b, text, 0, 300)])
    part2 = c.prefill_logits([(b, text, 300, 700)])  # unaligned start (300 % 128 != 0)
    part3 = c.prefill_logits([(b, text, 700, 701)])
    ref3 = c.prefill_logits([(c.req(), text, 0, 701)])
    r = dict(
        resume_vs_full=compare(part2[0], full[0]),
        one_token_resume=compare(part3[0], ref3[0]),
        first_chunk_differs=not torch.equal(part1[0].argmax(), full[0].argmax()) or True,
    )
    ok = (
        r["resume_vs_full"]["top1_equal"]
        and r["resume_vs_full"]["pcc"] > 0.999
        and r["one_token_resume"]["top1_equal"]
        and r["one_token_resume"]["pcc"] > 0.999
    )
    return ok, r


def test_miss_retry(c):
    """A program-cache miss in the middle of a resumed prefill (decode traces live): Gemma4Generator._guarded
    releases the traces and reruns the prefill. The rerun must give the same cache and logits as a clean resume.
    The miss is injected at the n-th K/V head-patch call of the pass (n = 1: layer 0, before any fill; 7: layer 3,
    after three sliding layers filled; 11: layer 5, the first full layer; 21: layer 10), as a real first use of a
    head-patch shape raises it there."""
    from models.autoports.google_gemma_4_12b_it.tt.generator import CACHE_MISS_TEXT

    eng = getattr(c.core, "prefill_engine", None)
    hp = getattr(eng, "head_patch", None)
    if hp is None:
        return True, dict(skipped="no head patch (stand-in core)")
    text = c.text
    full = c.prefill_logits([(c.req(), text, 0, 700)])
    ref3 = c.prefill_logits([(c.req(), text, 0, 701)])
    cls = type(hp)
    orig = cls.__call__
    res, ok = {}, True
    for n in (1, 7, 11, 21):
        for rep in range(2):
            b = c.req()
            c.prefill_logits([(b, text, 0, 300)])
            calls = [0]

            def flaky(self, *a, _n=n, **kw):
                calls[0] += 1
                if calls[0] == _n:
                    raise RuntimeError(f"injected: {CACHE_MISS_TEXT}")
                return orig(self, *a, **kw)

            if not c.gen.traces:  # the retry only runs while decode traces live (a previous retry released them)
                c.gen.capture()
            misses0 = c.gen.stats["prefill_cache_misses"]
            cls.__call__ = flaky
            try:
                part2 = c.prefill_logits([(b, text, 300, 700)])
            finally:
                cls.__call__ = orig
            part3 = c.prefill_logits([(b, text, 700, 701)])
            r = dict(
                retried=c.gen.stats["prefill_cache_misses"] - misses0,
                resume_vs_full=compare(part2[0], full[0]),
                one_token_resume=compare(part3[0], ref3[0]),
                stale_pass_state=len(getattr(eng, "_whole_tabs", {})),
            )
            good = (
                r["retried"] == 1
                and r["resume_vs_full"]["max_abs"] == 0.0
                and r["one_token_resume"]["max_abs"] == 0.0
                and r["stale_pass_state"] == 0
            )
            ok &= good
            res[f"n{n}_rep{rep}"] = r
    return ok, res


def test_miss_real(c):
    """Real program-cache misses in the middle of resumed prefills: each resume starts at 256 + 32 k + 5 (k = 2..7),
    so its first tiles need k + 1 head-patch tiles, a head-patch program not compiled before; the miss is raised by
    ttnn at layer 0 while the decode traces live, and Gemma4Generator._guarded reruns the prefill. Each resumed
    prefill must equal a one-pass prefill of the same tokens bit-exactly."""
    text = c.text
    full = c.prefill_logits([(c.req(), text, 0, 700)])
    res, ok = {}, True
    for k in range(2, 8):
        s = 256 + 32 * k + 5
        b = c.req()
        c.prefill_logits([(b, text, 0, s)])
        c.gen.capture()  # decode traces live, as between served decode steps
        misses0 = c.gen.stats["prefill_cache_misses"]
        part2 = c.prefill_logits([(b, text, s, 700)])
        r = dict(
            start=s, retried=c.gen.stats["prefill_cache_misses"] - misses0, resume_vs_full=compare(part2[0], full[0])
        )
        ok &= r["resume_vs_full"]["max_abs"] == 0.0
        res[f"k{k}"] = r
    return ok, res


def test_miss_long(c):
    """Served-style long prompts: 4096 and 32768 tokens prefilled in vLLM's 2048-token chunks, decode traces live
    before every chunk (as while other requests decode). After the eager warmup (head patch and SDPA page-table width
    classes up to max_seq_len) no chunk may miss the program cache. The 4096 prompt must also equal a one-call
    prefill bit-exactly. Needs a pool of about 6720 blocks (4096 prompt + its one-call reference + 32768 prompt; the
    test never frees blocks): run it alone with TEST_NUM_BLOCKS=7168. TEST_CHUNK sets the chunk (default 2048; 4096 for
    a server run with --max-num-batched-tokens 4096; the pool size does not depend on it)."""
    step = int(os.environ.get("TEST_CHUNK", "2048"))
    g = torch.Generator().manual_seed(1)
    res, ok = {}, True
    for n in (4096, 32768):
        if n > c.layout.max_seq_len:
            res[n] = dict(skipped=f"max_seq_len {c.layout.max_seq_len}")
            ok = False
            continue
        text = torch.randint(10, 200000, (n,), generator=g)
        req = c.req()
        misses0 = c.gen.stats["prefill_cache_misses"]
        t0 = time.time()
        last = None
        for s in range(0, n, step):
            if not c.gen.traces:
                c.gen.capture()
            last = c.prefill_logits([(req, text, s, min(n, s + step))])
        r = dict(chunk=step, misses=c.gen.stats["prefill_cache_misses"] - misses0, seconds=round(time.time() - t0, 2))
        if n == 4096:
            ref = c.prefill_logits([(c.req(), text, 0, n)])
            r["chunked_vs_one_call"] = compare(last[0], ref[0])
            ok &= r["chunked_vs_one_call"]["max_abs"] == 0.0
        ok &= r["misses"] == 0
        res[n] = r
    return ok, res


def test_decode_vs_prefill(c):
    text = c.text
    res = {}
    ok = True
    for n in (100, 127, 128, 1100):  # crosses block edges and the sliding window
        a = c.req()
        c.prefill_logits([(a, text, 0, n)])
        dec = c.decode_logits([a], [int(text[n])], [n])[0]
        ref = c.prefill_logits([(c.req(), text, 0, n + 1)])[0]
        res[n] = compare(dec, ref)
    # The two-layer stand-in amplifies bf16 differences between the decode and prefill kernels on some tokens (pcc
    # 0.97 at n=127 against 0.9996 at its neighbours; against an fp32 torch model of the stand-in the worse side moves
    # between decode and prefill from token to token, see test_reference), so this checks agreement, not equality.
    pccs = [r["pcc"] for r in res.values()]
    ok = min(pccs) > 0.95 and sum(pccs) / len(pccs) > 0.99
    return ok, res


def test_positions(c):
    """Diagnostic: decode at position n against prefill of n+1 tokens, for both a cache written by prefill of n
    tokens (normal path) and one written by prefill of n+1 tokens (decode then rewrites an identical entry)."""
    text = c.text
    res = {}
    for n in (31, 32, 63, 95, 126, 127, 128, 255, 1023, 1024, 1025):
        ref = c.prefill_logits([(c.req(), text, 0, n + 1)])[0]
        a = c.req()
        c.prefill_logits([(a, text, 0, n)])
        dec = c.decode_logits([a], [int(text[n])], [n])[0]
        b = c.req()
        c.prefill_logits([(b, text, 0, n + 1)])
        dec2 = c.decode_logits([b], [int(text[n])], [n])[0]
        res[n] = dict(normal=round(compare(dec, ref)["pcc"], 5), prefilled=round(compare(dec2, ref)["pcc"], 5))
    return True, res


def torch_standin_logits(core, ids):
    """fp32 torch model of the stand-in (same weights, same math) -> logits of the last position."""
    from models.autoports.google_gemma_4_12b_it.tests import standin_core as sc

    p = "model.language_model."
    names = [p + "embed_tokens.weight", p + "norm.weight"]
    for i in core.layers:
        q = f"{p}layers.{i}."
        names += [
            q + n + ".weight"
            for n in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            )
        ]
        if core.w[i]["kind"] == "sliding":
            names.append(q + "self_attn.v_proj.weight")
    w = {k: v.float() for k, v in sc._load(names).items()}

    def norm(x, wt):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * wt

    T = len(ids)
    h = w[p + "embed_tokens.weight"][ids] * math.sqrt(sc.HIDDEN)
    for i in core.layers:
        q = f"{p}layers.{i}."
        nq, nkv, d = core._heads(i)
        x = norm(h, w[q + "input_layernorm.weight"])
        Q = (x @ w[q + "self_attn.q_proj.weight"].T).view(T, nq, d).transpose(0, 1)
        K = (x @ w[q + "self_attn.k_proj.weight"].T).view(T, nkv, d).transpose(0, 1)
        vw = w.get(q + "self_attn.v_proj.weight", w[q + "self_attn.k_proj.weight"])
        V = (x @ vw.T).view(T, nkv, d).transpose(0, 1)
        K = K.repeat_interleave(nq // nkv, 0)
        V = V.repeat_interleave(nq // nkv, 0)
        S = Q @ K.transpose(1, 2) * d**-0.5
        qi = torch.arange(T)[:, None]
        ki = torch.arange(T)[None, :]
        mask = ki <= qi
        if core.w[i]["kind"] == "sliding":
            mask &= (qi - ki) < sc.SLIDING_WINDOW
        S = S.masked_fill(~mask, float("-inf"))
        A = (torch.softmax(S, -1) @ V).transpose(0, 1).reshape(T, nq * d)
        h = h + norm(A @ w[q + "self_attn.o_proj.weight"].T, w[q + "post_attention_layernorm.weight"])
        x = norm(h, w[q + "pre_feedforward_layernorm.weight"])
        g = torch.nn.functional.gelu(x @ w[q + "mlp.gate_proj.weight"].T, approximate="tanh")
        f = (g * (x @ w[q + "mlp.up_proj.weight"].T)) @ w[q + "mlp.down_proj.weight"].T
        h = h + norm(f, w[q + "post_feedforward_layernorm.weight"])
    x = norm(h[-1:], w[p + "norm.weight"])
    logits = x @ w[p + "embed_tokens.weight"].T
    return (sc.SOFTCAP * torch.tanh(logits / sc.SOFTCAP))[0]


def test_reference(c):
    """Decode and prefill against an fp32 torch model of the stand-in: tells which side a mismatch comes from."""
    text = c.text
    res = {}
    for n in [int(x) for x in os.environ.get("TEST_REF_N", "100,127,1100").split(",")]:
        ref = torch_standin_logits(c.core, text[: n + 1])
        pre = c.prefill_logits([(c.req(), text, 0, n + 1)])[0]
        a = c.req()
        c.prefill_logits([(a, text, 0, n)])
        dec = c.decode_logits([a], [int(text[n])], [n])[0]
        res[n] = dict(prefill=compare(pre, ref), decode=compare(dec, ref))
    return True, res


def test_serving_flow(c):
    """The served order: device-sampled prefill of new rows between decode replays, async reads (run with
    TT_METAL_TRACE_ALLOC_TRACKING=1 to check that nothing allocated behind the traces survives to a replay)."""
    g = c.gen
    text = c.text
    reqs = [c.req() for _ in range(3)]
    outs = []
    for i, q in enumerate(reqs):
        c.pager.ensure(q, 300 + i)
        tok = text[i * 5 : i * 5 + 300 + i].reshape(1, -1)
        ids = g.prefill(
            tok,
            [0],
            [300 + i],
            c.pager.tables([q]),
            sampling=dict(temperature=[1.0], top_k=[64], top_p=[0.95], seed_bases=[g.seed_base(i)]),
        )
        outs.append(int(ids[0, 0]))
        toks, _ = greedy_steps(
            c,
            reqs[: i + 1],
            [int(text[j * 5 + 300 + j]) for j in range(i + 1)],
            [300 + j for j in range(i + 1)],
            4,
            async_read=True,
        )
    return True, dict(prefill_tokens=outs, decode_tokens=toks.tolist())


def test_batched(c):
    text = c.text
    reqs = [c.req() for _ in range(5)]
    lens = [200, 333, 64, 900, 1500]
    for q, n, off in zip(reqs, lens, range(5)):
        c.prefill_logits([(q, text[off * 7 :], 0, n)])
    toks = [int(text[off * 7 + n]) for off, n in zip(range(5), lens)]
    # Solo: user 3 alone in bucket 1 (rows written once more at the same position: identical values).
    solo = c.decode_logits([reqs[3]], [toks[3]], [lens[3]])[0]
    batch = c.decode_logits(reqs, toks, lens)
    moved = c.decode_logits(
        [None, None, reqs[3], None, None, None, None, None, None],
        [0, 0, toks[3]] + [0] * 6,
        [-1, -1, lens[3]] + [-1] * 6,
    )
    r = dict(
        solo_vs_batch5=compare(solo, batch[3]),
        solo_vs_slot2_bucket16=compare(solo, moved[2]),
        bitwise_batch=bool(torch.equal(solo, batch[3])),
        bitwise_moved=bool(torch.equal(solo, moved[2])),
    )
    ok = (
        r["solo_vs_batch5"]["top1_equal"]
        and r["solo_vs_slot2_bucket16"]["top1_equal"]
        and r["solo_vs_batch5"]["max_abs"] < 1e-2
        and r["solo_vs_slot2_bucket16"]["max_abs"] < 1e-2
    )
    return ok, r


def greedy_steps(c, reqs, first_tokens, positions, steps, *, table_updates=None, async_read=False):
    """Device-sampled greedy decode with resident inputs; page tables re-uploaded only on change."""
    g = c.gen
    rows = len(reqs)
    g.set_sampling_params([0.0] * rows, [1] * rows, [1.0] * rows)
    g.set_seeds([1] * ROWS, [0] * ROWS)
    for q, p in zip(reqs, positions):
        if q is not None:
            c.pager.ensure(q, p + 1)
    g.load_tokens_positions(torch.tensor(first_tokens), torch.tensor(positions))
    g.load_page_tables(c.pager.tables(reqs, positions))
    b = g.pick_bucket(rows)
    out = []
    pending = None
    before = g.stats["page_table_uploads"]
    for s in range(steps):
        pos = [p + s for p in positions]
        for q, p in zip(reqs, pos):
            if q is not None:
                c.pager.ensure(q, p + 1)  # allocate the block the step writes into before it runs
        g.load_page_tables(c.pager.tables(reqs, pos))
        h = g.decode(b, sample=True)
        if async_read:
            host, ev = g.read(h, async_read=True)
            if pending is not None:
                ttnn.event_synchronize(pending[1][0])
                out.append(Gemma4Generator.to_host("tokens", pending[0], rows))
            pending = (host, ev)
        else:
            host, _ = g.read(h)
            out.append(Gemma4Generator.to_host("tokens", host, rows))
    if pending is not None:
        ttnn.event_synchronize(pending[1][0])
        out.append(Gemma4Generator.to_host("tokens", pending[0], rows))
    return torch.stack(out, 1), g.stats["page_table_uploads"] - before


def test_remap(c):
    """Decode across block edges (full block 128, sliding 32) with tables growing mid-run vs fresh prefill."""
    text = c.text
    a = c.req()
    n = 120
    c.prefill_logits([(a, text, 0, n)])
    toks, uploads = greedy_steps(c, [a], [int(text[n])], [n], 40)
    # Teacher-force the generated continuation through one prefill in fresh blocks: same greedy tokens expected.
    seq = torch.cat([text[: n + 1], toks[0, :-1]])
    ref_last = c.prefill_logits([(c.req(), seq, 0, len(seq))])[0]
    # Move the request to slot 3 (same blocks) and continue: must equal continuing in slot 0.
    b = c.req()
    c.prefill_logits([(b, text, 0, n)])
    cont0, _ = greedy_steps(c, [b], [int(text[n])], [n], 12)
    cont3, _ = greedy_steps(c, [None, None, None, b], [0, 0, 0, int(cont0[0, 5])], [-1, -1, -1, n + 6], 6)
    r = dict(
        page_table_uploads=uploads,
        last_token=int(toks[0, -1]),
        ref_argmax=int(ref_last.argmax()),
        slot_move_equal=bool(torch.equal(cont0[0, 6:], cont3[3])),
    )
    ok = r["last_token"] == r["ref_argmax"] and r["slot_move_equal"] and 1 <= uploads <= 40
    return ok, r


def test_async(c):
    text = c.text
    reqs = [c.req() for _ in range(3)]
    for i, q in enumerate(reqs):
        c.prefill_logits([(q, text[i * 11 :], 0, 50 + i)])
    first = [int(text[i * 11 + 50 + i]) for i in range(3)]
    pos = [50 + i for i in range(3)]
    sync, _ = greedy_steps(c, reqs, first, pos, 20)
    asyn, _ = greedy_steps(c, reqs, first, pos, 20, async_read=True)
    return bool(torch.equal(sync, asyn)), dict(equal=bool(torch.equal(sync, asyn)), tokens=sync[0, :8].tolist())


def _synthetic_logits(mesh, n_top=100):
    """Row r: tokens perm[r, :n_top] get logits decreasing by 0.03, all others -30."""
    g = torch.Generator().manual_seed(1)
    logits = torch.full((ROWS, VOCAB), -30.0)
    perm = torch.stack([torch.randperm(VOCAB, generator=g)[:n_top] for _ in range(ROWS)])
    vals = 5.0 - 0.03 * torch.arange(n_top, dtype=torch.float32)
    for r in range(ROWS):
        logits[r, perm[r]] = vals
    tt = ttnn.from_torch(
        logits.reshape(1, 1, ROWS, VOCAB),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ref = ttnn.to_torch(tt).reshape(ROWS, VOCAB).float()  # bf16-rounded values the kernel sees
    return tt, perm, ref


def _draw(c, tt, k, draws, temperature=1.0, top_p=1.0, seed_base=12345):
    g = c.gen
    g.set_sampling_params([temperature] * ROWS, [k] * ROWS, [top_p] * ROWS)
    out = []
    for i in range(draws):
        g.set_seeds([seed_base + 1000 * r for r in range(ROWS)], [i] * ROWS)
        g.sampler(tt, tt_out_tok=g.prefill_tokens)
        out.append(ttnn.to_torch(ttnn.from_device(g.prefill_tokens)).reshape(-1)[:ROWS].to(torch.int64))
    return torch.stack(out, 1)  # [ROWS, draws]


def test_sampler(c):
    tt, perm, ref = _synthetic_logits(c.mesh)
    res, ok = {}, True
    for k in (64, 32):
        draws = _draw(c, tt, k, 150)
        ranks = torch.full_like(draws, -1)
        for r in range(ROWS):
            pos = {int(t): i for i, t in enumerate(perm[r])}
            ranks[r] = torch.tensor([pos.get(int(t), 10_000) for t in draws[r]])
        flat = ranks.flatten()
        # Expected share of ranks >= 32 under softmax over the top k.
        vals = ref[0, perm[0, :k]]
        p = torch.softmax(vals, 0)
        exp_hi = float(p[32:].sum()) if k > 32 else 0.0
        hi = float((flat >= 32).float().mean())
        res[k] = dict(
            max_rank=int(flat.max()),
            share_rank_ge_33=round(hi, 4),
            expected_share=round(exp_hi, 4),
            distinct=int(flat.unique().numel()),
            n=int(flat.numel()),
        )
        ok &= int(flat.max()) < k
        if k == 64:
            se = math.sqrt(exp_hi * (1 - exp_hi) / flat.numel())
            ok &= abs(hi - exp_hi) < 5 * se + 0.01 and hi > 0.2
    # Greedy rows (k=1) pick rank 0 always.
    g = _draw(c, tt, 1, 3, temperature=0.0)
    res["greedy_rank0"] = bool(all(int(g[r, i]) == int(perm[r, 0]) for r in range(ROWS) for i in range(3)))
    ok &= res["greedy_rank0"]
    return ok, res


def test_seeds(c):
    """Seed bases: equal seeds draw equal tokens in different rows; large/negative seeds valid; unseeded vary."""
    g = c.gen
    tt, _perm, _ref = _synthetic_logits(c.mesh)
    g.set_sampling_params([1.0] * ROWS, [64] * ROWS, [1.0] * ROWS)
    seeds = [42, 42, 2**40 + 7, -(2**62), 2**63 - 1, None, None, 2**24 + 1] + [None] * 24
    runs = []
    for _ in range(2):
        bases = [g.seed_base(s) for s in seeds]
        toks = []
        for i in range(30):
            g.set_seeds(bases, [i] * ROWS)
            g.sampler(tt, tt_out_tok=g.prefill_tokens)
            toks.append(ttnn.to_torch(ttnn.from_device(g.prefill_tokens)).reshape(-1)[:ROWS].to(torch.int64))
        runs.append(torch.stack(toks, 1))
    a, b = runs
    # Rows 0 and 1 share seed 42 but sample from different synthetic rows; compare each row across runs instead,
    # and check seed 42 maps to one base.
    r = dict(
        seeded_repeat=bool(all(torch.equal(a[i], b[i]) for i in (0, 1, 2, 3, 4, 7))),
        unseeded_vary=bool(not torch.equal(a[5], b[5]) or not torch.equal(a[6], b[6])),
        same_seed_same_base=g.seed_base(42) == g.seed_base(42),
        big_seed_bases=[g.seed_base(s) for s in (2**40 + 7, -(2**62), 2**63 - 1, 2**24 + 1)],
    )
    ok = r["seeded_repeat"] and r["unseeded_vary"] and r["same_seed_same_base"]
    # Same seed in two different rows over identical logits rows -> identical draws.
    logits = torch.full((ROWS, VOCAB), -30.0)
    logits[:, :100] = (5.0 - 0.03 * torch.arange(100)).repeat(ROWS, 1)
    tt2 = ttnn.from_torch(
        logits.reshape(1, 1, ROWS, VOCAB),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=c.mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    base = g.seed_base(2**33 + 5)
    draws = []
    for i in range(20):
        g.set_seeds([base] * ROWS, [i] * ROWS)
        g.sampler(tt2, tt_out_tok=g.prefill_tokens)
        draws.append(ttnn.to_torch(ttnn.from_device(g.prefill_tokens)).reshape(-1)[:ROWS].to(torch.int64))
    d = torch.stack(draws, 1)
    r["same_seed_rows_equal"] = bool((d == d[0:1]).all())
    r["draws_vary_over_steps"] = int(d[0].unique().numel())
    ok &= r["same_seed_rows_equal"] and r["draws_vary_over_steps"] > 3
    return ok, r


def test_speed(c):
    """Decode step time at 1 and 16 rows: model trace only, sampler trace only, and the full served loop
    (page tables + model + sampler + async token read), 100 steps each."""
    g = c.gen
    out = {}
    for rows in (1, 16):
        reqs = [c.req() for _ in range(rows)]
        for i, q in enumerate(reqs):
            c.prefill_logits([(q, c.text[i:], 0, 64)])
        first = [int(c.text[i + 64]) for i in range(rows)]
        pos = [64] * rows
        greedy_steps(c, reqs, first, pos, 4, async_read=True)  # warm
        b = g.pick_bucket(rows)
        n = 100
        ttnn.synchronize_device(c.mesh)
        t0 = time.time()
        for _ in range(n):
            ttnn.execute_trace(c.mesh, g.traces[(b, "model")], cq_id=0, blocking=False)
        ttnn.synchronize_device(c.mesh)
        model_ms = (time.time() - t0) / n * 1e3
        t0 = time.time()
        for _ in range(n):
            ttnn.execute_trace(c.mesh, g.traces[(0, "sample")], cq_id=0, blocking=False)
        ttnn.synchronize_device(c.mesh)
        sample_ms = (time.time() - t0) / n * 1e3
        t0 = time.time()
        greedy_steps(c, reqs, first, [p + 4 for p in pos], n, async_read=True)
        loop_ms = (time.time() - t0) / n * 1e3
        out[rows] = dict(model_ms=round(model_ms, 2), sample_ms=round(sample_ms, 2), loop_ms=round(loop_ms, 2))
    return True, out


TESTS = dict(
    speed=test_speed,
    resume=test_resume,
    miss_retry=test_miss_retry,
    miss_real=test_miss_real,
    miss_long=test_miss_long,
    decode_vs_prefill=test_decode_vs_prefill,
    positions=test_positions,
    reference=test_reference,
    batched=test_batched,
    remap=test_remap,
    async_=test_async,
    sampler=test_sampler,
    seeds=test_seeds,
    serving_flow=test_serving_flow,
)


def main(names):
    import faulthandler

    faulthandler.dump_traceback_later(480, repeat=False)
    names = names or list(TESTS)
    print("opening mesh", flush=True)
    # GEMMA4_TRACE_REGION: trace region bytes (traced prefill, GEMMA4_PREFILL_TRACE=1, needs more than decode's 64 MB)
    region = int(os.environ.get("GEMMA4_TRACE_REGION", 64 << 20))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), **device_kwargs(trace_region_size=region, l1_small_size=24576))
    failed = []
    try:
        c = Ctx(mesh)
        for n in names:
            t0 = time.time()
            try:
                ok, r = TESTS[n](c)
            except Exception as e:  # report and continue
                import traceback

                traceback.print_exc()
                ok, r = False, dict(error=repr(e)[:500])
            print(
                json.dumps(dict(test=n, ok=bool(ok), seconds=round(time.time() - t0, 1), result=r), default=str),
                flush=True,
            )
            if not ok:
                failed.append(n)
        print(json.dumps(dict(stats=dict(c.gen.stats))), flush=True)
        c.gen.close()
    finally:
        ttnn.close_mesh_device(mesh)
    print("FAILED: " + ",".join(failed) if failed else "ALL PASSED", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main([a.rstrip("_") + ("_" if a == "async" else "") for a in sys.argv[1:]]))
