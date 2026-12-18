# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_SPECSO (structured rows speculate on the masked verify), CPU only.

* SpecRunner._round with a deferred mask: built after trace A is enqueued (late parameters) and before the cap upload; a tensor mask keeps today's calls.
* tt/specso.py helpers: drafts per row, caps on both sides (device cap, walk sentinel).
* closed loop (tests/specso_sim.py; needs vLLM + xgrammar, the plugin branch's ``vllm_tt_plugin.specso`` and a DeepSeek-V4.1 tokenizer at DSV41_SPECSO_TOKENIZER
  or DSV41_CKPT): greedy structured output token for token equal to the non-speculative constrained greedy decode; every finished output valid against its schema;
  plain rows unchanged by structured neighbours and by the mode; the copy's masks equal vLLM's ``grammar_bitmask`` on the same drafts; sampled rows follow the
  masked target law (chi-square, as tests/test_spec2_verify_cpu.py); negative control: masks from the scheduled placeholders (M2 under a lazy drafter) let
  grammar-invalid tokens through.
"""

import json
import os
from types import SimpleNamespace as NS

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import hostopt as HO
from models.demos.blackhole.deepseek_v41_flash.tt import lazy_draft as LZ
from models.demos.blackhole.deepseek_v41_flash.tt import specso as SO

# ---- SpecRunner._round with a deferred mask -------------------------------------------------------------------------------------------------------------


def _blocks(B, n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 129280, (B, n), generator=g), torch.randint(0, 3000, (B,), generator=g)


class _H:
    def __init__(self, t):
        self.t = t

    def to_torch(self):
        return self.t


def _masked_runner(monkeypatch, log, B=8, n=6):
    """A SpecRunner with the device calls of 0.28.1's split sampled round recorded in ``log`` (no device, no trace): the masked trace S, late
    parameters, B1 / B2 and their read-backs. (rel10's copy of this test builds it from tests/test_host1_cpu.py, a rel10 file.)
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import spec_model as SM

    monkeypatch.setitem(HO.ACTIVE, "WARM", False)
    monkeypatch.setitem(HO.ACTIVE, "READBACK", False)
    r = object.__new__(SM.SpecRunner)
    U = B // 4
    r.B, r.n, r.U = B, n, U
    r._tail = None
    r.sample_cfg = dict(temperature=[0.6] * B, top_k=[0] * B, top_p=[0.95] * B, gens=torch.Generator().manual_seed(0))
    r.grammar_packed = None
    r.accept_cap = None
    r.sampled = r.split_tail = True
    r.mask_on = True
    r.sample_stats = {"rows": 0}
    r.md = "md"
    r.tid_a, r.tid_b1, r.tid_b2, r.pack_b1, r.pack_b2 = "A", "B1", "B2", "p1", "p2"
    r.tid_s = NS(replay=lambda: log.append(("S",)))
    r.tid_sm = NS(replay=lambda: log.append(("SM",)))
    r._ensure = lambda base: log.append(("ensure",))
    r._use = lambda base: None
    r._feed = lambda X, base: log.append(("feed",))
    r._set_sample_params = lambda: log.append(("params",))
    r.dec = NS(
        set_force=lambda v: log.append(("force", v)),
        set_cap=lambda v: log.append(("cap", None if v is None else v.tolist())),
        set_mask=lambda v: log.append(("mask", v if isinstance(v, str) else "tensor")),
    )
    T = U * n

    def rb_issue(pack=None):
        log.append(("rb", pack))
        if pack == "p1":
            return [_H(torch.zeros(1, T + U, dtype=torch.long)) for _ in range(4)]
        return [_H(torch.zeros(1, 10 * U, dtype=torch.long)) for _ in range(4)]

    r._rb_issue = rb_issue
    tt = SM.ttnn
    monkeypatch.setattr(
        tt, "execute_trace", lambda md, t, cq_id=0, blocking=False: log.append(("exec", t)), raising=False
    )
    monkeypatch.setattr(tt, "record_event", lambda md, cq: log.append(("event",)) or object(), raising=False)
    monkeypatch.setattr(tt, "event_synchronize", lambda ev: log.append(("wait",)), raising=False)
    return r


@pytest.mark.parametrize("late", ["0", "1"])
def test_round_builds_a_deferred_mask_under_trace_a(monkeypatch, late):
    monkeypatch.setenv("DSV41_SPLIT_LATE_PARAMS", late)
    log = []
    r = _masked_runner(monkeypatch, log)
    X, base = _blocks(8, 6, 7)

    def thunk():
        log.append(("thunk",))
        r.accept_cap = torch.tensor([99.0] * 7 + [2.0])
        return "packed"

    r.grammar_packed = thunk
    r._round(X, base, None, lazy_tail=True)
    names = [e[0] if e[0] not in ("exec",) else f"exec:{e[1]}" for e in log]
    i_thunk, i_cap, i_mask = names.index("thunk"), names.index("cap"), names.index("mask")
    assert names.count("thunk") == 1 and i_thunk < i_cap and i_thunk < i_mask
    assert log[i_mask] == ("mask", "packed") and log[i_cap] == ("cap", [99.0] * 7 + [2.0])
    i_a = names.index("exec:A")
    if late == "1":
        assert (
            i_a < i_thunk < names.index("SM")
        ), names  # host work while trace A runs, before the sampler reads the buffer
    else:
        assert i_thunk < i_a, names
    assert "S" not in names and names.index("SM") < names.index("exec:B1")


@pytest.mark.parametrize("late", ["0", "1"])
def test_round_with_a_tensor_mask_is_unchanged(monkeypatch, late):
    """The same call log whether the mask arrives as a tensor or as a builder that returns it (only the builder's own entry differs)."""
    monkeypatch.setenv("DSV41_SPLIT_LATE_PARAMS", late)
    logs = []
    for deferred in (False, True):
        log = []
        r = _masked_runner(monkeypatch, log)
        X, base = _blocks(8, 6, 9)
        r.accept_cap = torch.tensor([99.0] * 8)
        r.grammar_packed = (lambda: "packed") if deferred else "packed"
        r._round(X, base, None, lazy_tail=True)
        logs.append([_norm(e) for e in log])
    assert logs[0] == logs[1]


def _norm(e):
    if isinstance(e, (tuple, list)):
        return tuple(_norm(x) for x in e)
    if isinstance(e, dict):
        return tuple(sorted((k, _norm(v)) for k, v in e.items()))
    if isinstance(e, torch.Tensor):
        return ("T", tuple(e.shape), str(e.dtype), e.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return e


# ---- helpers --------------------------------------------------------------------------------------------------------------------------------------------


def test_drafts_by_row_reads_the_verified_columns():
    X = torch.tensor([[5, 1, 2, 3, 4], [6, 7, 8, 9, 10], [0, 0, 0, 0, 0]])
    rows = [(0, 3, 10, 0), (1, 4, 11, 1), (2, 5, 12, 2)]
    assert SO.drafts_by_row(X, rows, [4, 2, 0], 5) == {0: [1, 2, 3, 4], 1: [7, 8]}
    assert SO.drafts_by_row(X, rows, [5, 2, 0], 4) == {0: [1, 2, 3], 1: [7, 8]}  # (never past the block)


def test_merge_caps_lowers_only_the_named_rows():
    rows = [(0, 0, 0, 2), (1, 1, 0, 5)]
    assert SO.merge_caps(None, {}, rows, 8) is None
    c = SO.merge_caps(None, {1: 3}, rows, 8)
    assert c.tolist() == [99.0] * 5 + [3.0] + [99.0] * 2
    c2 = SO.merge_caps(c, {0: 0, 1: 4}, rows, 8)
    assert c2[2] == 0 and c2[5] == 3 and c[2] == 99.0


@pytest.mark.parametrize("lazy", [False, True])
def test_capped_rows_walk_to_the_cap(lazy):
    """The plugin branch's walk reads ``accept_caps``: it stops where the device cap stopped (cap 0 = m1, cap 2) and leaves uncapped rows alone."""
    pytest.importorskip("vllm_tt_plugin.specso")
    from vllm_tt_plugin.model_runner import TTModelRunner

    W, n = 3, 5
    X = torch.tensor([[9, 1, 2, 3, 4]] * W)
    rows = [(i, i, 0, i) for i in range(W)]
    ids = torch.tensor([[1, 2, 3, 4, 7]] * W, dtype=torch.int32)  # every draft matches: natural accept 4
    if lazy:
        ids = LZ.attach_verified(ids, LZ.verified_block(X, rows, W, n))
    ids = SO.attach_caps(ids, {0: 0, 1: 2})
    assert ids.accept_caps.tolist() == [0, 2, 5]
    mi = NS(
        spec_mode="argmax_ids",
        row_req_ids=["a", "b", "c"],
        draft_token_ids=X[:, 1:].to(torch.int32),
        num_valid_drafts=torch.tensor([4, 4, 4], dtype=torch.int32),
        max_num_logprobs=[None],
    )
    walk = TTModelRunner.walk_spec_acceptance(NS(), mi, ids)
    assert walk.counts.tolist() == [1, 3, 5]
    assert walk.committed[0, :1].tolist() == [1] and walk.committed[1, :3].tolist() == [1, 2, 3]
    assert SO.attach_caps(torch.zeros(2, 3, dtype=torch.int32), {}).__dict__.get("accept_caps") is None


def test_plan_masks_only_when_a_live_row_is_restricted():
    class Prov:
        specso = True

        def __init__(self, restricted):
            self.restricted, self.caps = restricted, {}

        def free_caps(self, d):
            self.caps.update({1: 0})
            return {1: 0}

        def active_rows(self, live):
            return [i for i in live if i in self.restricted]

        def build(self, d, n):
            return torch.full((4, n, 4040), -1, dtype=torch.int32), {}

    from models.demos.blackhole.deepseek_v41_flash.tt import generator_vllm as G

    me = NS(spec_stats={})
    runner = NS(mask_on=True, accept_cap=None)
    X = torch.zeros(4, 4, dtype=torch.long)
    rows = [(0, 0, 0, 0), (1, 1, 0, 1)]
    gpk, pre = G.DeepseekV41ForCausalLM._specso_plan(me, Prov({0}), runner, rows, X, [3, 3, 0, 0], 4, 4)
    assert callable(gpk) and pre == {1: 0} and me.spec_stats["masked_rounds"] == 1
    gpk, pre = G.DeepseekV41ForCausalLM._specso_plan(me, Prov(set()), runner, rows, X, [3, 3, 0, 0], 4, 4)
    assert gpk is None and me.spec_stats["masked_rounds"] == 1
    try:  # (the lever lists run with --noconftest: no expect_error fixture)
        G.DeepseekV41ForCausalLM._specso_plan(me, Prov({0}), NS(mask_on=False), rows, X, [3, 3, 0, 0], 4, 4)
        refused = False
    except ValueError:
        refused = True
    assert refused


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("DSV41_SPECSO", raising=False)
    assert not SO.specso_on()
    assert not SO.is_provider(torch.zeros(1)) and not SO.is_provider(None)


# ---- closed loop ----------------------------------------------------------------------------------------------------------------------------------------


def _tok_path():
    for p in (os.environ.get("DSV41_SPECSO_TOKENIZER"), os.environ.get("DSV41_CKPT")):
        if p and os.path.exists(os.path.join(p, "tokenizer.json")):
            return p
    return None


@pytest.fixture(scope="module")
def env():
    pytest.importorskip("xgrammar")
    pytest.importorskip("vllm_tt_plugin.specso")
    path = _tok_path()
    if path is None:
        pytest.skip("no DeepSeek-V4.1 tokenizer (DSV41_SPECSO_TOKENIZER / DSV41_CKPT)")
    from models.demos.blackhole.deepseek_v41_flash.tests import specso_sim as S

    tok = S.load_tokenizer(path)
    return NS(S=S, tok=tok, eos=int(tok.eos_token_id))


SCHEMAS = [
    (
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name", "age", "tags"],
        },
        {"name": "Alice Smith", "age": 31, "tags": ["admin", "ops"]},
    ),
    (
        {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "temp_c": {"type": "number"},
                "unit": {"enum": ["celsius", "fahrenheit"]},
                "ok": {"type": "boolean"},
            },
            "required": ["city", "temp_c", "unit", "ok"],
        },
        {"city": "Toronto", "temp_c": -3.5, "unit": "celsius", "ok": True},
    ),
    (
        {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
                        "required": ["sku", "qty"],
                    },
                },
                "total": {"type": "integer"},
            },
            "required": ["items", "total"],
        },
        {"items": [{"sku": "A-17", "qty": 2}, {"sku": "B-9", "qty": 11}], "total": 13},
    ),
    (
        {
            "type": "object",
            "properties": {"function": {"enum": ["get_weather", "search"]}, "arguments": {"type": "object"}},
            "required": ["function", "arguments"],
        },
        {"function": "get_weather", "arguments": {"location": "Paris", "days": 3}},
    ),
]


def _setup(
    env,
    n_struct,
    n_plain,
    K=5,
    seed=0,
    trap_rate=0.15,
    mode="m3",
    temps=None,
    gens=None,
    end_id=None,
    reason_len=0,
    max_tokens=96,
):
    S, tok = env.S, env.tok
    refs, sps = {}, {}
    close = [t for t in (tok.convert_tokens_to_ids(c) for c in ('"', "}", "]", ",")) if isinstance(t, int) and t >= 0]
    for i in range(n_struct):
        schema, doc = SCHEMAS[i % len(SCHEMAS)]
        ids = tok.encode(json.dumps(doc), add_special_tokens=False)
        if end_id is not None:
            ids = (
                tok.encode(" let me think about it carefully" * max(1, reason_len // 6), add_special_tokens=False)[
                    :reason_len
                ]
                + [end_id]
                + ids
            )
        refs[f"s{i}"] = ids
        sps[f"s{i}"] = S.sampling_params(schema=schema, max_tokens=max_tokens)
    for i in range(n_plain):
        refs[f"p{i}"] = tok.encode("plain text answer number %d, with no grammar at all." % i, add_special_tokens=False)
        sps[f"p{i}"] = S.sampling_params(max_tokens=24)
    lm = S.FakeLM(refs, env.eos, seed=seed, trap_rate=trap_rate, close_ids=close)
    eng = S.Engine(S.make_manager(tok, num_spec=K), K, env.eos, end_id=end_id)
    from vllm_tt_plugin.specso import GrammarMirror

    mirror = GrammarMirror(manager=S.make_manager(tok, num_spec=K), max_drafts=K)
    if end_id is not None:
        mirror.end_ids = frozenset([end_id])
    run = S.Runner(lm, eng, mirror, K, mode=mode, temps=temps, gens=gens)
    for rid, sp in sps.items():
        run.add(rid, sp)
    return run, lm, sps


def _baseline(env, lm, sps, K=5, end_id=None):
    S = env.S
    eng = S.Engine(S.make_manager(env.tok, num_spec=K), K, env.eos, end_id=end_id)
    out = {}
    for rid, sp in sps.items():
        eng.add(rid, sp)
        out[rid] = S.run_baseline(lm, eng, rid)
        assert eng.reqs[rid].violations == 0
    return out


@pytest.mark.parametrize("B,n_struct,seed", [(8, 6, 0), (8, 8, 1), (16, 12, 2)])
def test_greedy_structured_identical_to_nonspeculative(env, B, n_struct, seed):
    run, lm, sps = _setup(env, n_struct, B - n_struct, seed=seed)
    rids = list(sps)
    got = run.run(rids)
    ref = _baseline(env, lm, sps)
    for rid in rids:
        assert got[rid] == ref[rid], rid
        assert run.eng.reqs[rid].violations == 0
    assert run.stats["walk_mismatch"] == 0
    st = [r for r in rids if r.startswith("s")]
    toks = sum(len(got[r]) for r in st)
    print(
        f"SPECSO_GREEDY B={B} structured={n_struct} identical {len(rids)}/{len(rids)}; tokens {run.stats['tokens']} in {run.stats['rounds']} rounds, "
        f"{run.stats['tokens'] / run.stats['row_rounds']:.2f} per row-round, masked rounds {run.stats['masked']}, copy fallbacks {run.mirror.stats['fallback']}"
    )
    assert (
        toks / max(1, run.stats["rounds"]) > 1.5 * len(st) / len(rids) * len(rids) / B
    )  # (speculation: well above one token per round per row)
    assert run.mirror.stats["fallback"] <= len(st)  # (only first rounds, before a compile lands)


def test_tokens_per_round_against_m1(env):
    """m1 commits exactly one token per structured row-round; m3 speculates."""
    res = {}
    for mode in ("m1", "m3"):
        run, lm, sps = _setup(env, 8, 0, seed=3, mode=mode)
        got = run.run(list(sps))
        res[mode] = (sum(len(v) for v in got.values()) / run.stats["row_rounds"], got)
    print(
        f"SPECSO_M1_VS_M3 tokens per structured row-round m1 {res['m1'][0]:.3f} m3 {res['m3'][0]:.3f}, outputs identical"
    )
    assert res["m1"][1] == res["m3"][1]
    assert abs(res["m1"][0] - 1.0) < 1e-9 and res["m3"][0] > 2.0, res


def test_schema_validity(env):
    import jsonschema

    """Every committed token passes the scheduler's grammar; every finished output parses and validates against its schema. Unfinished = max_tokens
    (the trap tokens push the fake model off its reference inside strings); the scheduler checked each of their tokens too."""
    finished = total = 0
    for seed, trap in ((4, 0.3), (9, 0.15), (10, 0.0)):
        run, lm, sps = _setup(env, 16, 0, seed=seed, trap_rate=trap, max_tokens=160)
        got = run.run(list(sps))
        for rid, out in got.items():
            total += 1
            assert run.eng.reqs[rid].violations == 0
            if out and out[-1] == env.eos:
                finished += 1
                doc = json.loads(env.tok.decode(out[:-1]))
                jsonschema.validate(doc, sps[rid].structured_outputs.json)
    print(f"SPECSO_VALIDITY finished {finished} of {total}, all finished valid")
    assert finished >= 0.8 * total


def test_plain_rows_unchanged_by_structured_neighbours(env):
    outs = []
    for mode, n_struct in (("m3", 6), ("m1", 6), ("m3", 0)):
        run, lm, sps = _setup(env, n_struct, 2, seed=5, mode=mode)
        got = run.run(list(sps))
        outs.append({r: v for r, v in got.items() if r.startswith("p")})
    assert outs[0] == outs[1] == outs[2]


def test_mirror_masks_equal_vllm_grammar_bitmask(env):
    """The copy's per-position masks for drafts with grammar-invalid tokens in them = vLLM's grammar_bitmask on the same scheduled drafts."""
    S = env.S
    from vllm_tt_plugin.specso import GrammarMirror, SpecSOMasks, wait_compiled

    K = 5
    schema, doc = SCHEMAS[2]
    ids = env.tok.encode(json.dumps(doc), add_special_tokens=False)
    eng = S.Engine(S.make_manager(env.tok, num_spec=K), K, env.eos)
    sp = S.sampling_params(schema=schema)
    eng.add("a", sp)
    mirror = GrammarMirror(manager=S.make_manager(env.tok, num_spec=K), max_drafts=K)
    state = NS(sampling_params=sp, output_token_ids=[])
    g = torch.Generator().manual_seed(0)
    checked = 0
    for pos in range(0, len(ids) - 6, 3):
        new = ids[len(state.output_token_ids) : pos]
        eng.commit("a", new)
        state.output_token_ids.extend(new)
        good = ids[pos : pos + K]
        for cut in range(K + 1):
            drafts = good[:cut] + torch.randint(2, S.V, (K - cut,), generator=g).tolist()
            blk = eng.block(["a"], K + 1)
            prov = SpecSOMasks(mirror, blk, ["a"], {"a": state})
            wait_compiled(mirror)
            mine, caps = prov.build({0: drafts}, K + 1)
            assert caps == {}
            ref = eng.mgr.grammar_bitmask(eng.reqs, ["a"], {"a": list(drafts)})
            assert torch.equal(mine[0], torch.from_numpy(ref[: K + 1]))
            checked += 1
    assert checked >= 10


def test_mirror_divergence_falls_back_to_m1_and_recovers(env):
    run, lm, sps = _setup(env, 4, 0, seed=6)
    rids = list(sps)
    for _ in range(3):
        run.round(rids)
    from vllm_tt_plugin.specso import wait_compiled

    wait_compiled(run.mirror)
    e = run.mirror.entries["s0"]
    # the copy loses its state (a fresh matcher at the document start) while believing it is current
    fresh = run.mirror._new_entry("s0", run.requests["s0"].sampling_params)
    fresh.req.structured_output_request._grammar.result(timeout=60)
    e.req = fresh.req
    before = run.mirror.stats["fallback"]
    got = run.run(rids)
    # one round on the scheduler's mask when the disagreement shows, at most one more while the rebuilt copy's (cached) compile lands
    assert before + 1 <= run.mirror.stats["fallback"] <= before + 2 and run.mirror.stats["rebuilds"] >= 1
    ref = _baseline(env, lm, sps)
    assert got == ref and all(run.eng.reqs[r].violations == 0 for r in rids)


def test_reasoning_rows_never_accept_past_the_end(env):
    end = env.tok.convert_tokens_to_ids("</think>")
    if not isinstance(end, int) or end < 0:
        end = 128799
    run, lm, sps = _setup(env, 6, 2, seed=7, end_id=end, reason_len=23, max_tokens=140, trap_rate=0.0)
    rids = list(sps)
    got = run.run(rids)
    assert run.stats["free_capped"] > 0  # (a draft run crossed the end at least once and was cut)
    ref = _baseline(env, lm, sps, end_id=end)
    assert got == ref
    assert all(run.eng.reqs[r].violations == 0 for r in rids) and run.stats["walk_mismatch"] == 0
    for r in rids:
        if r.startswith("s"):
            assert end in got[r] and got[r][-1] == env.eos


def test_negative_control_placeholder_masks_let_invalid_tokens_through(env):
    """M2 under a lazy drafter: the scheduler's masks of the drafted columns come from placeholders (all ones); grammar-invalid drafts get accepted."""
    run, lm, sps = _setup(env, 8, 0, seed=8, trap_rate=0.3, mode="m2_placeholder")
    run.run(list(sps), max_rounds=200)
    v = sum(run.eng.reqs[r].violations for r in sps)
    print(f"SPECSO_NEGCTL placeholder masks: {v} requests hit a grammar rejection")
    assert v > 0


# ---- sampled rows: the masked target law ----------------------------------------------------------------------------------------------------------------

REGEX = "(yes|no|maybe)(, (yes|no|maybe)){0,3}"


def _law(env, K, n_req, seed, mode="m3", L=3):
    S = env.S
    ref = env.tok.encode("yes, no, maybe", add_special_tokens=False)
    lm = S.FakeLM({None: ref}, env.eos, seed=11, sigma=1.0, bonus=4.5, trap_rate=0.0, shared=True, oracle_draft=True)
    eng = S.Engine(S.make_manager(env.tok, num_spec=K, max_num_seqs=16), K, env.eos)
    from vllm_tt_plugin.specso import GrammarMirror, wait_compiled

    mirror = GrammarMirror(manager=S.make_manager(env.tok, num_spec=K, max_num_seqs=16), max_drafts=K)
    probs = S.ProbCache(lm, 1.0)
    run = S.Runner(lm, eng, mirror, K, mode=mode, probs=probs)
    outs = []
    for b in range(0, n_req, 16):
        rids = [f"r{b + i}" for i in range(min(16, n_req - b))]
        for i, rid in enumerate(rids):
            run.add(rid, S.sampling_params(regex=REGEX, temperature=1.0, max_tokens=L))
            run.temps[rid] = 1.0
            run.gens[rid] = torch.Generator().manual_seed(seed * 100003 + b + i)
            mirror.entry(rid, run.requests[rid].sampling_params)
        wait_compiled(
            mirror
        )  # (served: a request's first round may run on the scheduler's mask while its copy compiles)
        got = run.run(rids)
        outs += [tuple(got[r][:2]) for r in rids]
    viol = sum(r.violations for r in eng.reqs.values())
    return outs, viol, lm, probs, run.stats


def _exact_joint(env, lm, probs, L=2):
    """Masked target law of the first two tokens by enumeration (column 0 masks of a fresh scheduler grammar)."""
    S = env.S
    eng = S.Engine(S.make_manager(env.tok, num_spec=1), 1, env.eos)
    eng.add("x", S.sampling_params(regex=REGEX, temperature=1.0, max_tokens=L))
    g = eng.reqs["x"].structured_output_request.grammar
    p1 = probs("x", [], eng.block(["x"], 1)[0, 0])
    out = {}
    for t1 in torch.nonzero(p1 > 0).flatten().tolist():
        assert g.accept_tokens("x", [t1])
        eng.reqs["x"].output = [t1]
        p2 = probs("x", [t1], eng.block(["x"], 1)[0, 0])
        for t2 in torch.nonzero(p2 > 0).flatten().tolist():
            out[(t1, t2)] = float(p1[t1] * p2[t2])
        g.rollback(1)
        eng.reqs["x"].output = []
    return out


def _chi2(outs, exact):
    from scipy.stats import chisquare

    n = len(outs)
    cells = sorted(exact, key=lambda c: -exact[c])
    big = [c for c in cells if exact[c] * n >= 5]
    obs = [sum(1 for o in outs if o == c) for c in big]
    exp = [exact[c] * n for c in big]
    rest_o, rest_e = n - sum(obs), n - sum(exp)
    if rest_e >= 5:
        obs.append(rest_o)
        exp.append(rest_e)
    else:
        exp[-1] += rest_e
        obs[-1] += rest_o
    return chisquare(obs, exp), len(obs)


@pytest.mark.parametrize("K,seed", [(3, 1), (5, 2)])
def test_sampled_rows_follow_the_masked_law(env, K, seed):
    outs, viol, lm, probs, st = _law(env, K, 3000, seed)
    assert viol == 0
    print(f"SPECSO_LAW K={K} tokens per row-round {st['tokens'] / st['row_rounds']:.3f}")
    assert (
        st["tokens"] / st["row_rounds"] > 1.5
    )  # (drafts are accepted: the law is checked across accept / reject paths)
    exact = _exact_joint(env, lm, probs)
    assert all(o in exact for o in outs)
    (stat, p), cells = _chi2(outs, exact)
    print(f"SPECSO_LAW K={K} chi2 {stat:.1f} over {cells} cells, p {p:.3f}")
    assert cells >= 6 and p > 1e-3, (stat, p, cells)


def test_sampled_negative_control(env):
    """The same law check catches a broken rule: column 1 unmasked (placeholder masks) puts mass outside the grammar."""
    outs, viol, lm, probs, _st = _law(env, 5, 400, 3, mode="m2_placeholder")
    exact = _exact_joint(env, lm, probs)
    bad = sum(1 for o in outs if o not in exact)
    print(
        f"SPECSO_NEGCTL_SAMPLED placeholder masks: {viol} grammar rejections, {bad} of {len(outs)} outputs outside the grammar"
    )
    assert viol > 0 or bad > 0
