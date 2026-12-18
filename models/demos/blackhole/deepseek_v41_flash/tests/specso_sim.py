# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU closed loop of DSV41_SPECSO (structured rows speculating on the masked verify), shared by tests/test_specso_cpu.py and the host-time benchmark.

Pieces, each the production code where one exists:
* scheduler: vLLM's ``StructuredOutputManager`` / grammars (column 0 of every structured row, ``grammar_bitmask`` with the async placeholders) and the plugin's
  ``spec_grammar_bitmask_for_tt_batch`` layout; every committed token goes through the scheduler grammar's ``accept_tokens`` (a False is a violation);
* plugin: ``vllm_tt_plugin.specso`` (``GrammarMirror``, ``SpecSOMasks``) and the accept walk ``spec_decode.accept_greedy_drafts``;
* model host code: ``tt/specso.py`` and ``tt/grammar_mask.permute_to_runner`` (logical row == runner row here);
* device round (reference): bias the logits of every column with its mask (0 / -1e30, as ``SpecDecoder.mask_bias``), greedy argmax or a draw from the
  softmax at 1/T, exact-match accept capped per row (``ttnn.minimum(mcount, cap)``);
* a fake target over the real 129,280-token vocabulary that mostly follows a reference JSON document and sometimes puts its top logit on a trap token, and an
  unconstrained argmax drafter that copies the target's (unmasked) preference, so drafts are often grammar-invalid exactly where the mask matters.
"""

import zlib
from types import SimpleNamespace as NS

import numpy as np
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import grammar_mask as GM
from models.demos.blackhole.deepseek_v41_flash.tt import specso as SO

V = GM.VOCAB
WORDS = GM.packed_words()
NEG = -1e30


def load_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


def make_manager(tok, num_spec=5, max_num_seqs=16):
    """A vLLM StructuredOutputManager over ``tok`` without a full VllmConfig (only the fields it reads)."""
    import vllm.v1.structured_output as so

    cfg = NS(
        parallel_config=NS(distributed_executor_backend="uni"),
        scheduler_config=NS(max_num_seqs=max_num_seqs),
        model_config=NS(skip_tokenizer_init=False, get_vocab_size=lambda: V, is_diffusion=False),
        structured_outputs_config=NS(
            reasoning_parser_plugin="", reasoning_parser="", enable_in_reasoning=False, disable_any_whitespace=False
        ),
        speculative_config=NS(num_speculative_tokens=num_spec),
        num_speculative_tokens=num_spec,
    )
    old = so.cached_tokenizer_from_config
    so.cached_tokenizer_from_config = lambda model_config: tok
    try:
        return so.StructuredOutputManager(cfg)
    finally:
        so.cached_tokenizer_from_config = old


def sampling_params(schema=None, regex=None, temperature=0.0, max_tokens=96):
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams

    so_ = None
    if schema is not None:
        so_ = StructuredOutputsParams(json=schema)
    elif regex is not None:
        so_ = StructuredOutputsParams(regex=regex)
    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, structured_outputs=so_)
    if so_ is not None:
        sp.structured_outputs._backend = "xgrammar"
    return sp


class EngineReq:
    def __init__(self, rid, sp, prompt):
        from vllm.v1.structured_output.request import StructuredOutputRequest

        self.request_id, self.sampling_params = rid, sp
        self.structured_output_request = StructuredOutputRequest.from_sampling_params(sp)
        self.prompt_token_ids, self.output = list(prompt), []
        self.ended = (
            False  # reasoning over (sim of a reasoning parser: until ``end_id`` is committed column 0 is unrestricted)
        )
        self.violations = 0

    @property
    def use_structured_output(self):
        return self.structured_output_request is not None

    @property
    def all_token_ids(self):
        return self.prompt_token_ids + self.output


class Engine:
    """The scheduler's side: grammars advanced over committed tokens, column 0 of each structured row, stop rules."""

    def __init__(self, mgr, K, eos, end_id=None):
        self.mgr, self.K, self.eos, self.end_id = mgr, K, eos, end_id
        self.reqs = {}

    def add(self, rid, sp, prompt=(0,)):
        r = self.reqs[rid] = EngineReq(rid, sp, prompt)
        if r.use_structured_output:
            self.mgr.grammar_init(r)
            r.structured_output_request._grammar.result(timeout=60)
            r.ended = self.end_id is None
        return r

    def done(self, rid):
        r = self.reqs[rid]
        return (r.output and r.output[-1] == self.eos) or len(r.output) >= r.sampling_params.max_tokens

    def block(self, row_req_ids, width):
        """[W, width, words] in the TT batch layout (plugin helper), column 0 = the grammar at the committed output; reasoning rows all ones."""
        from vllm_tt_plugin.structured_output import spec_grammar_bitmask_for_tt_batch

        ids = [r for r in row_req_ids if r is not None and self.reqs[r].use_structured_output]
        W = len(row_req_ids)
        if not ids:
            return torch.full((W, width, WORDS), -1, dtype=torch.int32)
        bm = self.mgr.grammar_bitmask(self.reqs, ids, {r: [-1] * self.K for r in ids})
        blk = spec_grammar_bitmask_for_tt_batch(
            bitmask=torch.from_numpy(bm).clone(),
            structured_output_request_ids=ids,
            rows_per_request={r: 1 + self.K for r in ids},
            row_req_ids=row_req_ids,
            batch_length=W,
            width=width,
        )
        for i, r in enumerate(row_req_ids):
            if r is not None and r in ids and not self.reqs[r].ended:
                blk[i] = -1
        return blk

    def commit(self, rid, toks):
        """Append (cut at EOS / max_tokens), advance the grammar; returns the tokens kept."""
        r = self.reqs[rid]
        kept = []
        for t in toks:
            if self.done(rid):
                break
            kept.append(int(t))
            r.output.append(int(t))
        if r.use_structured_output and kept:
            g = r.structured_output_request.grammar
            new = kept
            if not r.ended:
                if self.end_id in new:
                    new = new[new.index(self.end_id) + 1 :]
                    r.ended = True
                else:
                    new = []
            if new and not g.accept_tokens(rid, new):
                r.violations += 1
        return kept


class FakeLM:
    """Deterministic logits per (request, output prefix) over the real vocabulary."""

    def __init__(
        self,
        refs,
        eos,
        seed=0,
        sigma=1.0,
        bonus=8.0,
        trap_rate=0.15,
        trap=10.0,
        close_ids=(),
        close_bonus=6.0,
        shared=False,
        oracle_draft=False,
    ):
        self.refs, self.eos, self.seed, self.shared, self.oracle_draft = refs, eos, seed, shared, oracle_draft
        self.sigma, self.bonus, self.trap_rate, self.trap = sigma, bonus, trap_rate, trap
        self.close_ids, self.close_bonus = list(close_ids), close_bonus
        self.cache = {}

    def _seed(self, rid, out, salt):
        a = np.asarray(list(out[-12:]) + [len(out), salt], dtype=np.int64).tobytes()
        r = 0 if self.shared else zlib.crc32(str(rid).encode())
        return (zlib.crc32(a) ^ r ^ (self.seed * 7919)) & 0x7FFFFFFF

    def logits(self, rid, out):
        key = (None if self.shared else rid, tuple(out))
        x = self.cache.get(key)
        if x is not None:
            return x
        g = torch.Generator().manual_seed(self._seed(rid, out, 1))
        x = torch.randn(V, generator=g) * self.sigma
        ref = self.refs.get(None if self.shared else rid)
        L = len(out)
        if ref is not None and list(out) == ref[:L]:
            x[ref[L] if L < len(ref) else self.eos] += self.bonus
        elif self.close_ids:
            x[self.close_ids] += self.close_bonus
        u = torch.rand(2, generator=g)
        if float(u[0]) < self.trap_rate:
            x[int(float(u[1]) * (V - 2)) + 2] += self.trap
        self.cache[key] = x
        return x

    def draft(self, rid, out, k, sd=0.5):
        """Point-mass drafts, unconstrained: argmax of the target's (unmasked) logits plus noise; ``oracle_draft``: the reference continuation while on it."""
        ds, ctx = [], list(out)
        ref = self.refs.get(None if self.shared else rid)
        for _ in range(k):
            if self.oracle_draft and ref is not None and ctx == ref[: len(ctx)] and len(ctx) < len(ref):
                ds.append(int(ref[len(ctx)]))
                ctx.append(ds[-1])
                continue
            g = torch.Generator().manual_seed(self._seed(rid, ctx, 2))
            t = int(torch.argmax(self.logits(rid, ctx) + sd * torch.randn(V, generator=g)))
            ds.append(t)
            ctx.append(t)
        return ds


def masked(logits, packed_row):
    if packed_row is None:
        return logits
    return logits + torch.where(GM.unpack_mask(packed_row), torch.zeros(()), torch.full((), NEG))


def draw(logits, temperature, gen, probs=None):
    if temperature == 0.0:
        return int(torch.argmax(logits))
    p = probs if probs is not None else torch.softmax(logits.double() / temperature, -1)
    return int(torch.multinomial(p, 1, generator=gen))


class ProbCache:
    """Masked target laws keyed by (context, mask bytes): the sampled-law tests revisit a handful of contexts thousands of times."""

    def __init__(self, lm, temperature):
        self.lm, self.t, self.c = lm, temperature, {}

    def __call__(self, rid, ctx, packed_row):
        key = (
            None if self.lm.shared else rid,
            tuple(ctx),
            None if packed_row is None else packed_row.numpy().tobytes(),
        )
        p = self.c.get(key)
        if p is None:
            p = self.c[key] = torch.softmax(masked(self.lm.logits(rid, ctx), packed_row).double() / self.t, -1)
        return p


def run_baseline(lm, eng, rid, temperature=0.0, gen=None):
    """Non-speculative constrained decode of one request: one token per step, column 0 of the scheduler's mask."""
    while not eng.done(rid):
        blk = eng.block([rid], 1)
        lg = masked(lm.logits(rid, eng.reqs[rid].output), blk[0, 0] if eng.reqs[rid].use_structured_output else None)
        eng.commit(rid, [draw(lg, temperature, gen)])
    return list(eng.reqs[rid].output)


class Runner:
    """Plugin + model host code + reference device, one verify per call over the live rows (mode m3, or m1 / the old m2 for comparison)."""

    def __init__(self, lm, eng, mirror, K, mode="m3", temps=None, gens=None, probs=None):
        self.lm, self.eng, self.mirror, self.K, self.mode = lm, eng, mirror, K, mode
        self.temps, self.gens, self.probs = temps or {}, gens or {}, probs
        self.requests = {}
        self.stats = dict(rounds=0, masked=0, tokens=0, row_rounds=0, walk_mismatch=0, build_ms=0.0, free_capped=0)

    def add(self, rid, sp, prompt=(0,)):
        self.eng.add(rid, sp, prompt)
        self.requests[rid] = NS(sampling_params=sp, output_token_ids=[])

    def round(self, row_req_ids, k=None):
        from vllm_tt_plugin.spec_decode import accept_greedy_drafts
        from vllm_tt_plugin.specso import SpecSOMasks

        K = self.K
        k = K if k is None else k
        n = k + 1
        W = len(row_req_ids)
        live = [i for i, r in enumerate(row_req_ids) if r is not None and not self.eng.done(r)]
        X = torch.zeros(W, n, dtype=torch.long)
        nv = torch.zeros(W, dtype=torch.int32)
        for i in live:
            rid = row_req_ids[i]
            out = self.requests[rid].output_token_ids
            X[i, 0] = out[-1] if out else 0
            structured = self.eng.reqs[rid].use_structured_output
            if structured and self.mode == "m1":
                continue
            ds = self.lm.draft(rid, out, k)
            X[i, 1:] = torch.tensor(ds)
            nv[i] = k
        rows = [(i, i, 0, i) for i in live]
        eblock = self.eng.block(row_req_ids, K + 1)
        caps, packed = {}, None
        if self.mode == "m3":
            prov = SpecSOMasks(self.mirror, eblock, row_req_ids, self.requests)
            drafts = SO.drafts_by_row(X, rows, nv.tolist(), n)
            fc = prov.free_caps(drafts)
            self.stats["free_capped"] += sum(1 for i, c in fc.items() if c < len(drafts[i]))
            caps.update(fc)
            if prov.active_rows(live):
                st = {}
                runner = NS(accept_cap=None)
                packed = SO.mask_thunk(prov, drafts, rows, W, n, runner, st)()
                self.stats["build_ms"] += st["so_ms"]
                caps.update(prov.caps)
        elif GM.has_structured_row(eblock, live):
            m2 = self.mode == "m2_placeholder"
            packed = GM.permute_to_runner(eblock, [(i, i) for i in live], W, n, kv=n - 1, column0_only=not m2)
        self.stats["masked"] += packed is not None
        ids = torch.zeros(W, n, dtype=torch.int32)
        mm = torch.zeros(W, dtype=torch.long)
        for i in live:
            rid = row_req_ids[i]
            out = self.requests[rid].output_token_ids
            s = []
            for j in range(n):
                ctx = out + X[i, 1 : 1 + j].tolist()
                pr = None if packed is None else packed[i * n + j]
                t = self.temps.get(rid, 0.0)
                if t > 0 and self.probs is not None:
                    s.append(draw(None, t, self.gens.get(rid), self.probs(rid, ctx, pr)))
                else:
                    s.append(draw(masked(self.lm.logits(rid, ctx), pr), t, self.gens.get(rid)))
            m = 0
            while m < int(nv[i]) and s[m] == int(X[i, m + 1]):
                m += 1
            m = min(m, int(caps.get(i, 99)))
            ids[i] = torch.tensor(s, dtype=torch.int32)
            mm[i] = m
        ids = SO.attach_caps(ids, caps)
        nv_walk = (
            nv if getattr(ids, "accept_caps", None) is None else torch.minimum(nv, ids.accept_caps)
        )  # (as the plugin's walk)
        committed, counts = accept_greedy_drafts(ids, X[:, 1:].to(torch.int32), nv_walk)
        for i in live:
            rid = row_req_ids[i]
            c = int(counts[i])
            if c != int(mm[i]) + 1:
                self.stats["walk_mismatch"] += 1
            kept = self.eng.commit(rid, committed[i, :c].tolist())
            self.requests[rid].output_token_ids.extend(kept)
            self.stats["tokens"] += len(kept)
            self.stats["row_rounds"] += 1
        self.stats["rounds"] += 1
        return mm

    def run(self, row_req_ids, k=None, max_rounds=10000):
        for _ in range(max_rounds):
            if all(r is None or self.eng.done(r) for r in row_req_ids):
                break
            self.round(row_req_ids, k)
        return {r: list(self.requests[r].output_token_ids) for r in row_req_ids if r is not None}
