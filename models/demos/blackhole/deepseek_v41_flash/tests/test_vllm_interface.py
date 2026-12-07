# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free tests of the vLLM interface (tt/vllm_state.py, tt/generator_vllm.py): batch padding, slot map / plugin ``slot_remap`` handling, prefill / decode input
building and output scatter, sampling fallbacks, block accounting, bundle metadata, chat template. A fake model stands in for ``tt/dsv41_model.Model``.

    pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_vllm_interface.py
"""

import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import vllm_state as VS
from models.demos.blackhole.deepseek_v41_flash.tt.generator_vllm import DeepseekV41ForCausalLM

PKG = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _legacy_whole_batch_path_by_default(monkeypatch):
    """Interleaved prefill is the adapter's DEFAULT (generator_vllm._interleave_on); the tests of the whole-batch path run with DSV41_VLLM_INTERLEAVE=0, the interleave tests set it to 1."""
    monkeypatch.setenv("DSV41_VLLM_INTERLEAVE", "0")


@pytest.fixture
def expect_error():
    """Local stand-in of the repo conftest fixture so that this hardware-free file also runs with ``--noconftest`` (the repo conftest brings up a device mesh)."""
    import contextlib
    import re

    @contextlib.contextmanager
    def expect_error_(error, message):
        try:
            yield
        except error as e:
            assert re.search(message, str(e)), f"{e!r} does not match {message!r}"
        else:
            raise AssertionError(f"{error} not raised")

    return expect_error_


# ---- vllm_state ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,expect", [(1, 4), (4, 4), (5, 8), (16, 16), (60, 60), (61, 64), (64, 64)])
def test_padded_batch(n, expect):
    assert VS.padded_batch(n) == expect


@pytest.mark.parametrize("n", [0, 65, 128, 256])
def test_padded_batch_rejects(n, expect_error):
    with expect_error(ValueError, ".*"):
        VS.padded_batch(n)


def test_s_pad_bucket(expect_error):
    assert VS.s_pad_bucket(100, 128) == 1024
    assert VS.s_pad_bucket(1025, 512) == 2048
    assert VS.s_pad_bucket(33000, 64) == 65536
    assert VS.s_pad_bucket(1000, None) == 1024
    assert VS.s_pad_bucket(1000, 256, "exact") == 1024
    assert VS.s_pad_bucket(1025, 256, "exact") == 1280
    assert VS.s_pad_bucket(10, 128, "4096") == 4096
    with expect_error(ValueError, ".*"):
        VS.s_pad_bucket(5000, 128, "4096")
    with expect_error(ValueError, ".*"):
        VS.s_pad_bucket(10, 128, "nonsense")


def test_slot_table_remap_follows_requests():
    st = VS.SlotTable(8, 8)
    assert st.claim([0, 1, 2]) == [0, 1, 2]
    # plugin moves the request of old slot 2 to row 0, old 0 to row 1, old 1 to row 2 (a permutation of all 8 slots)
    st.apply_remap([2, 0, 1, 3, 4, 5, 6, 7])
    assert st.phys[:3] == [2, 0, 1]
    assert st.live == {0, 1, 2}
    assert st.release(0) == 2  # logical 0 now holds the request that lives on user 2
    assert st.live == {0, 1}
    assert st.release(0) is None
    # a new request into the freed logical slot 0 gets the free user 2 again (permutation: a free logical slot maps to a free user)
    assert st.claim([0]) == [2]


def test_slot_table_rejects_bad_remap_and_slots(expect_error):
    st = VS.SlotTable(4, 8)
    with expect_error(ValueError, ".*"):
        st.apply_remap([0, 0, 1, 2])
    with expect_error(ValueError, ".*"):
        st.claim([4])
    with expect_error(ValueError, ".*"):
        st.claim([1, 1])
    with expect_error(ValueError, ".*"):
        VS.SlotTable(9, 8)


def test_build_prefill_batch_masks_and_pads():
    toks = torch.tensor([[5, 6, 7, 0], [9, 8, 0, 0]], dtype=torch.int32)
    t, lens, act, idx = VS.build_prefill_batch(8, [3, 6], toks, [3, 2])
    assert t.shape == (8, 3) and t.dtype == torch.long
    assert lens.tolist() == [0, 0, 0, 3, 0, 0, 2, 0]
    assert act.tolist() == [False, False, False, True, False, False, True, False]
    assert t[3].tolist() == [5, 6, 7] and t[6].tolist() == [9, 8, 0]
    assert idx == {3: 0, 6: 1}
    assert t[0].eq(0).all()


def test_build_prefill_batch_refill_live_users():
    toks = torch.tensor([[1, 2]], dtype=torch.int32)
    ctx = {4: torch.tensor([10, 11, 12, 13, 14])}
    t, lens, act, _ = VS.build_prefill_batch(8, [0], toks, [2], ctx)
    assert t.shape == (8, 5)
    assert lens.tolist() == [2, 0, 0, 0, 5, 0, 0, 0] and act[4] and act[0] and int(act.sum()) == 2
    assert t[4].tolist() == [10, 11, 12, 13, 14]


def test_build_prefill_batch_rejects_bad_length(expect_error):
    with expect_error(ValueError, ".*"):
        VS.build_prefill_batch(4, [0], torch.zeros(1, 3, dtype=torch.int32), [0])
    with expect_error(ValueError, ".*"):
        VS.build_prefill_batch(4, [0], torch.zeros(1, 3, dtype=torch.int32), [4])


def test_decode_inputs_and_scatter_follow_the_slot_table():
    st = VS.SlotTable(6, 8)
    st.claim([0, 1, 2])
    st.apply_remap([1, 2, 0, 3, 4, 5])  # logical 0 -> user 1, 1 -> user 2, 2 -> user 0
    tokens = torch.tensor([[11], [22], [33], [0], [0], [0]], dtype=torch.int32)
    pos = torch.tensor([5, 6, 7, -1, -1, -1])
    tok_b, pos_b, rows = VS.build_decode_inputs(8, st, tokens, pos)
    assert tok_b.tolist() == [33, 11, 22, 0, 0, 0, 0, 0]
    assert pos_b.tolist() == [7, 5, 6, 0, 0, 0, 0, 0]
    assert rows == [(0, 1, 5), (1, 2, 6), (2, 0, 7)]
    out = torch.arange(100, 108).reshape(8, 1)  # model output per user
    scat = VS.scatter_rows(out, rows, 6)
    assert scat.reshape(-1).tolist() == [101, 102, 100, 0, 0, 0]


def test_sampling_helpers():
    sp = SimpleNamespace(temperature=[0.0, 0.7, 0.0], top_k=[1, 40, -1], enable_log_probs=[False, False, False])
    assert not VS.sampling_wants_greedy(sp)
    assert VS.sampling_wants_greedy(sp, [0, 2])
    assert not VS.sampling_wants_greedy(sp, [1])
    sp2 = SimpleNamespace(temperature=torch.tensor([0.5]), top_k=torch.tensor([1]))
    assert VS.sampling_wants_greedy(sp2)  # top_k 1 is greedy
    assert not VS.wants_logprobs(sp)
    assert VS.wants_logprobs(SimpleNamespace(enable_log_probs=torch.tensor([False, True])))
    assert not VS.wants_logprobs(SimpleNamespace(enable_log_probs=torch.tensor([False, True])), [0])


# ---- the adapter against a fake model ---------------------------------------------------------------------------------------------------------
VOCAB = 11


class FakeModel:
    """Stand-in of dsv41_model.Model: first token = (sum of the prompt) % 7, decode token = (fed token + 1) % 7; records every call."""

    def __init__(self, B, use_indexer=False, max_ctx=4096):
        self.B, self.use_indexer, self.max_ctx, self.num_pages = B, use_indexer, max_ctx, 100
        self.timing = {}
        self.samp = None  # the in-trace sampler (a stand-in object enables sampled requests)
        self.sink = SimpleNamespace(taps=None)  # no prefill taps: a fresh-row step stays a plain step
        self.tap_n = {}
        self.samp_calls = []  # the ``samp`` argument of every decode step
        self.pool = SimpleNamespace(dtype="bf16", released=[], release=lambda p: self.pool.released.append(p))
        self.args = SimpleNamespace(vocab_size=VOCAB)
        self.log = []
        self.last = None

    def release_trace(self):
        self.log.append("release_trace")

    def admit_idle_users(self):
        self.log.append("admit_idle")

    def prefill_forward(
        self,
        tokens,
        prompt_lens,
        chunk=None,
        max_new_tokens=0,
        want_logits=False,
        enable_trace=True,
        s_pad_max=None,
        active=None,
    ):
        self.log.append(("prefill", tokens.clone(), prompt_lens.clone(), chunk, s_pad_max, active.clone()))
        first = torch.full((self.B,), -1, dtype=torch.long)
        logits = torch.zeros(self.B, VOCAB)
        for b in range(self.B):
            if bool(active[b]):
                first[b] = int(tokens[b, : int(prompt_lens[b])].sum()) % 7
                logits[b, int(first[b])] = 1.0
        return first, logits if want_logits else None

    def decode_forward(self, tokens, current_pos, enable_trace=True, reload_inputs=True, samp=None):
        self.log.append(("decode", tokens.clone(), current_pos.clone()))
        self.samp_calls.append(samp)
        out = (tokens + 1) % 7
        self.last = torch.zeros(self.B, VOCAB)
        self.last[torch.arange(self.B), out] = 1.0
        return out

    def read_logits(self):
        return self.last


def make(max_num_seqs=8, **kw):
    B = VS.padded_batch(max_num_seqs)
    m = FakeModel(B, **kw)
    gen = SimpleNamespace(m=m, prefill_chunk=None, auto_chunk=lambda max_len: 256)
    return DeepseekV41ForCausalLM(gen, max_num_seqs, 4096), m


GREEDY = SimpleNamespace(temperature=[0.0] * 8, top_k=[1] * 8, enable_log_probs=[False] * 8)
HOT = SimpleNamespace(temperature=[0.8] * 8, top_k=[-1] * 8, enable_log_probs=[False] * 8)


def test_capabilities_declared():
    c = DeepseekV41ForCausalLM.model_capabilities
    # (a speculative launch declares supports_sampled_verify or max_device_top_k = 1 from its argv: this process is a plain launch)
    assert c["supports_sample_on_device"] and "max_device_top_k" not in c
    assert not c["supports_prefix_caching"] and not c["supports_async_decode"]
    assert not c["supports_device_penalties"]


def test_max_tokens_all_users_and_kv_cache_shape(monkeypatch, expect_error):
    f = DeepseekV41ForCausalLM.get_max_tokens_all_users
    assert f(max_model_len=65536, max_num_seqs=128) == 65536 * 128
    monkeypatch.setenv("DSV41_VLLM_MAX_TOKENS_ALL_USERS", "1000")
    assert f(max_model_len=65536, max_num_seqs=128) == 1000
    monkeypatch.delenv("DSV41_VLLM_MAX_TOKENS_ALL_USERS")
    gen, _ = make()
    cache = gen.allocate_kv_cache((8 * 33, 1, 128, 512), torch.bfloat16, 40)
    assert len(cache) == 40 and cache[0][0].numel() == 0
    with expect_error(ValueError, ".*"):
        gen.allocate_kv_cache((100, 1, 64, 512), torch.bfloat16, 40)  # not 128-token blocks


def test_prefill_decode_roundtrip_with_remap_and_release():
    gen, m = make(8)
    toks = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.int32)
    first = gen.prefill_forward(toks, prompt_lens=[3, 2], empty_slots=[0, 1], sampling_params=GREEDY)
    assert first.dtype == torch.int32 and first.tolist() == [6 % 7, 9 % 7]
    log = m.log[-1]
    assert (
        log[0] == "prefill"
        and log[2].tolist() == [3, 2, 0, 0, 0, 0, 0, 0]
        and log[5].tolist() == [True, True] + [False] * 6
    )
    assert m.log[0] == "release_trace"
    assert log[3] == 256 and log[4] == 1024  # chunk, S_pad bucket
    # decode, plugin padded to 8 rows, request order swapped by the plugin (slot_remap row0 <- old slot 1, row1 <- old slot 0)
    t = torch.tensor([[first[1]], [first[0]], [0], [0], [0], [0], [0], [0]], dtype=torch.int32)
    pos = torch.tensor([2, 3, -1, -1, -1, -1, -1, -1])
    remap = torch.tensor([1, 0, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
    out = gen.decode_forward(t, pos, sampling_params=GREEDY, slot_remap=remap)
    assert out.shape == (8, 1) and out.dtype == torch.int32
    # logical row 0 is the request of user 1 (prompt 4,5) fed its first token at pos 2
    assert out[0, 0] == (int(first[1]) + 1) % 7 and out[1, 0] == (int(first[0]) + 1) % 7 and out[2:].eq(0).all()
    d = m.log[-1]
    assert d[1][1] == first[1] and d[1][0] == first[0] and d[2][:2].tolist() == [3, 2]
    assert gen.book.n[1] == 3 and gen.book.n[0] == 4
    # finish the request now in logical row 0 (user 1)
    gen.release_request(0)
    assert m.pool.released == [1] and 1 not in gen.slots.live and gen.slots.live == {0}
    # next decode: only the request in logical row 1 ... after the plugin's gather (identity here: row 1 stays)
    out = gen.decode_forward(t, torch.tensor([-1, 4, -1, -1, -1, -1, -1, -1]), sampling_params=GREEDY)
    assert out[1, 0] == (int(first[0]) + 1) % 7 and out[0, 0] == 0


def test_second_prefill_keeps_live_users_when_indexer_off():
    gen, m = make(8, use_indexer=False)
    gen.prefill_forward(
        torch.tensor([[1, 2, 3]], dtype=torch.int32), prompt_lens=[3], empty_slots=[0], sampling_params=GREEDY
    )
    gen.prefill_forward(
        torch.tensor([[7, 7]], dtype=torch.int32), prompt_lens=[2], empty_slots=[1], sampling_params=GREEDY
    )
    log = m.log[-1]
    assert log[5].tolist() == [False, True] + [False] * 6  # user 0 (live) is left alone
    assert log[2].tolist()[0] == 0


def test_second_prefill_reprefills_live_users_when_indexer_on():
    gen, m = make(8, use_indexer=True)
    first = gen.prefill_forward(
        torch.tensor([[1, 2, 3]], dtype=torch.int32), prompt_lens=[3], empty_slots=[0], sampling_params=GREEDY
    )
    gen.decode_forward(
        torch.tensor([[int(first[0])]] + [[0]] * 7, dtype=torch.int32),
        torch.tensor([3] + [-1] * 7),
        sampling_params=GREEDY,
    )
    f2 = gen.prefill_forward(
        torch.tensor([[7, 7]], dtype=torch.int32), prompt_lens=[2], empty_slots=[1], sampling_params=GREEDY
    )
    log = m.log[-1]
    assert log[5].tolist()[:2] == [True, True]
    assert log[2].tolist()[:2] == [4, 2]  # user 0 re-prefilled from prompt (3) + the fed token (1)
    assert log[1][0, :4].tolist() == [1, 2, 3, int(first[0])]
    assert f2.tolist() == [14 % 7]


def test_host_sampling_returns_logits_and_hot_requests_fail_on_device(expect_error):
    gen, m = make(8)
    toks = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    logits = gen.prefill_forward(toks, prompt_lens=[3], empty_slots=[0], sampling_params=None)
    assert logits.shape == (1, 1, VOCAB) and int(logits.argmax()) == 6 % 7
    dl = gen.decode_forward(
        torch.tensor([[6]] + [[0]] * 7, dtype=torch.int32), torch.tensor([3] + [-1] * 7), sampling_params=None
    )
    assert dl.shape == (8, 1, VOCAB) and int(dl[0, 0].argmax()) == 0 and dl[1:].abs().sum() == 0
    with expect_error(ValueError, "temperature"):
        gen.prefill_forward(toks, prompt_lens=[3], empty_slots=[1], sampling_params=HOT)
    with expect_error(ValueError, "temperature"):
        gen.decode_forward(
            torch.tensor([[6]] + [[0]] * 7, dtype=torch.int32), torch.tensor([3] + [-1] * 7), sampling_params=HOT
        )
    lp = SimpleNamespace(temperature=[0.0] * 8, top_k=[1] * 8, enable_log_probs=[True] * 8)
    with expect_error(ValueError, "logprobs"):
        gen.prefill_forward(toks, prompt_lens=[3], empty_slots=[1], sampling_params=lp)


def test_decode_without_prefill_and_overlong_prompt_fail_loudly(expect_error):
    gen, _ = make(8)
    with expect_error(RuntimeError, "never prefilled"):
        gen.decode_forward(
            torch.tensor([[1]] + [[0]] * 7, dtype=torch.int32), torch.tensor([3] + [-1] * 7), sampling_params=GREEDY
        )
    with expect_error(ValueError, "max_model_len"):
        gen.prefill_forward(
            torch.zeros(1, 5000, dtype=torch.int32) + 3, prompt_lens=[5000], empty_slots=[0], sampling_params=GREEDY
        )


def test_default_empty_slots_are_the_lowest_free():
    gen, m = make(8)
    gen.prefill_forward(torch.tensor([[1, 2], [3, 4]], dtype=torch.int32), prompt_lens=[2, 2], sampling_params=GREEDY)
    assert gen.slots.live == {0, 1}
    gen.prefill_forward(torch.tensor([[5, 6]], dtype=torch.int32), prompt_lens=[2], sampling_params=GREEDY)
    assert gen.slots.live == {0, 1, 2}


# ---- registration / config shim --------------------------------------------------------------------------------------------------------------
def test_bundle_metadata_resolves_to_the_adapter():
    meta = json.loads((PKG / "vllm_metadata.json").read_text())
    assert meta["arch"] == "DeepseekV41ForCausalLM"  # the plugin registers it as TTDeepseekV41ForCausalLM
    mod, _, cls = meta["main_class"].partition(":")
    assert getattr(importlib.import_module(mod), cls) is DeepseekV41ForCausalLM


def test_vllm_config_shim_matches_checkpoint_dims():
    shim = json.loads((PKG / "vllm_config" / "config.json").read_text())
    ckpt = Path(os.environ.get("DSV41_CKPT", "/mnt/tt-data/ssinghal/deepseek-v41-flash")) / "config.json"
    if not ckpt.exists():
        pytest.skip("checkpoint config not available")
    real = json.loads(ckpt.read_text())["text_config"]
    for k in (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    ):
        assert shim[k] == real[k], k
    assert "quantization_config" not in shim


def test_chat_template_matches_checkpoint_encoder():
    ckpt = Path(os.environ.get("DSV41_CKPT", "/mnt/tt-data/ssinghal/deepseek-v41-flash"))
    if not (ckpt / "encoding" / "encoding.py").exists():
        pytest.skip("checkpoint encoder not available")
    import sys

    from transformers import AutoTokenizer

    sys.path.insert(0, str(ckpt / "encoding"))
    from encoding import encode_messages

    tok = AutoTokenizer.from_pretrained(str(ckpt))
    tpl = (PKG / "vllm_config" / "chat_template.jinja").read_text()
    for msgs in (
        [{"role": "user", "content": "Hi"}],
        [{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}],
        [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
            {"role": "user", "content": "C\nx <y>"},
        ],
    ):
        got = tok.apply_chat_template(msgs, chat_template=tpl, tokenize=False, add_generation_prompt=True)
        assert got == encode_messages(msgs, thinking_mode="chat")


def test_class_satisfies_vllm_text_generation_protocol():
    """ModelConfig resolves --runner generate through vLLM's is_text_generation_model before the TT plugin loads the model (stubs: embed_input_ids / forward / compute_logits)."""
    pytest.importorskip("vllm")
    from vllm.model_executor.models.interfaces_base import is_text_generation_model

    from models.demos.blackhole.deepseek_v41_flash.tt.generator_vllm import DeepseekV41ForCausalLM

    assert is_text_generation_model(DeepseekV41ForCausalLM)


def test_context_bound_by_batch(monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt.generator_vllm import DeepseekV41ForCausalLM as C

    monkeypatch.delenv("DSV41_VLLM_MAX_CTX", raising=False)
    assert C.bounded_max_seq_len(65536, 128) == 33280
    assert C.bounded_max_seq_len(20000, 128) == 20000
    assert C.bounded_max_seq_len(65536, 64) == 65536
    monkeypatch.setenv("DSV41_VLLM_MAX_CTX", "40000")
    assert C.bounded_max_seq_len(65536, 64) == 40000


# ---- speculative decoding (plugin model-owned drafter contract) against a fake SpecRunner ----------------------------------------------------
class FakeSpec:
    """Stand-in of tt/spec_model.SpecRunner: target argmax of a row = (token + 1) % 7; drafts continue the chain from the last committed token."""

    def __init__(self, B, k):
        self.B, self.k, self.n, self.released = B, k, k + 1, 0
        self.d_final = torch.zeros(B, 5, dtype=torch.long)
        self.dev_first = torch.zeros(B, dtype=torch.long)
        self.rounds = []
        self.samp = None  # the in-trace sampler of the verify trace (a stand-in object enables sampled rows)
        self.sample_cfg = None
        self.cfgs = []  # ``sample_cfg`` seen by every round
        # as SpecRunner on the defaults: no per-row accept cap (dec.cap: DSV41_STRUCTURED_SPEC=1 only), no split tail (DSV41_SPLIT_TAIL=1 only)
        self.dec = SimpleNamespace(cap=None)
        self.split_tail = False

    def release(self):
        self.released += 1

    def seed(self, tokens, lens, first):
        self.rounds.append(("seed", lens.clone(), first.clone()))
        self.dev_first = first.clone()
        self.d_final = torch.stack([(first + j + 1) % 7 for j in range(5)], dim=1)

    def _round(self, X, base, force, lazy_tail=False):
        assert not lazy_tail  # (split tail off)
        self.cfgs.append(self.sample_cfg)
        self.rounds.append(("round", X.clone(), base.clone(), force.clone()))
        a = (X + 1) % 7
        m = torch.zeros(self.B, dtype=torch.long)
        for b in range(self.B):
            while m[b] < self.k and int(X[b, m[b] + 1]) == int(a[b, m[b]]):
                m[b] += 1
            if force[b] >= 0:
                m[b] = int(force[b])
        last = a[torch.arange(self.B), m]
        d = torch.stack([(last + j + 1) % 7 for j in range(5)], dim=1)
        return a, m, d


def make_spec(max_num_seqs=8, k=3):
    B = VS.padded_batch(max_num_seqs)
    m = FakeModel(B)
    spec = FakeSpec(B, k)
    gen = SimpleNamespace(m=m, spec=spec, prefill_chunk=None, auto_chunk=lambda max_len: 256)
    return DeepseekV41ForCausalLM(gen, max_num_seqs, 4096), m, spec


def test_spec_plan_by_batch(expect_error):
    f = DeepseekV41ForCausalLM.spec_plan
    cfg = SimpleNamespace(model_config=SimpleNamespace(max_model_len=33280))
    assert f(cfg, 32, 5).effective_k == 3  # U=8: 8 * (1 + 3) = 32 rows
    assert f(cfg, 16, 5).effective_k == 5 and f(cfg, 4, 2).effective_k == 2
    assert f(cfg, 32, 5).supports_narrow_decode  # draftless steps run as the ordinary decode
    with expect_error(ValueError, ".*users per mesh row.*"):
        f(cfg, 128, 3)  # B=128 is not supported any more (largest build: 64)
    assert f(SimpleNamespace(model_config=SimpleNamespace(max_model_len=60000)), 32, 3).supported_k == (
        1,
        2,
        3,
    )  # context too long for the runners


def test_spec_prefill_seeds_and_propose_offers_drafts():
    gen, m, spec = make_spec(8, 3)
    toks = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.int32)
    first = gen.prefill_forward(toks, prompt_lens=[3, 2], empty_slots=[0, 1], sampling_params=GREEDY)
    assert spec.released == 1 and spec.rounds[-1][0] == "seed"
    assert spec.rounds[-1][1].tolist() == [3, 2, 1, 1, 1, 1, 1, 1]  # idle rows replay one dummy token
    committed = torch.zeros(8, 4, dtype=torch.int32)
    committed[0, 0], committed[1, 0] = first[0], first[1]
    cpos = torch.full((8, 4), -1)
    cpos[0, 0], cpos[1, 0] = 3, 2
    out = gen.propose_draft_tokens(3, committed, cpos, torch.ones(8, dtype=torch.int32))
    assert out.num_valid.tolist() == [3, 3, 0, 0, 0, 0, 0, 0]
    assert out.draft_token_ids[0].tolist() == [(int(first[0]) + j + 1) % 7 for j in range(3)]


def test_spec_verify_walks_like_the_plugin_and_forces_zero_without_drafts():
    gen, m, spec = make_spec(8, 3)
    toks = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.int32)
    first = gen.prefill_forward(toks, prompt_lens=[3, 2], empty_slots=[0, 1], sampling_params=GREEDY)
    f0, f1 = int(first[0]), int(first[1])
    X = torch.zeros(8, 4, dtype=torch.int32)
    X[0] = torch.tensor([f0, (f0 + 1) % 7, (f0 + 2) % 7, (f0 + 3) % 7])  # all drafts right
    X[1] = torch.tensor([f1, -1, -1, -1])  # no drafts (placeholders)
    pos = torch.full((8, 4), -1)
    pos[0], pos[1, 0] = torch.arange(3, 7), 2
    nv = torch.tensor([3, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    vo = gen.decode_forward(
        X, pos, num_valid_drafts=nv, accepted_counts=torch.ones(8, dtype=torch.int32), spec_mode="argmax_ids"
    )
    r = spec.rounds[-1]
    assert (
        r[0] == "round" and r[3][0] == -1 and r[3][1] == 0
    )  # row 0 free, row 1 forced to commit nothing beyond its token
    assert vo.argmax_ids.shape == (8, 4) and vo.argmax_ids[0].tolist() == [
        (f0 + 1) % 7,
        (f0 + 2) % 7,
        (f0 + 3) % 7,
        (f0 + 4) % 7,
    ]
    assert vo.argmax_ids[2:].eq(0).all()
    p0, p1 = gen.slots.physical(0), gen.slots.physical(1)
    assert int(gen.book.n[p0]) == 3 + 4 and int(gen.book.n[p1]) == 2 + 1  # fed: token + 3 accepted drafts / the token
    # the next proposal continues from what the plugin commits (its walk: 3 accepted + bonus; row 1: the argmax)
    committed = torch.zeros(8, 4, dtype=torch.int32)
    committed[0] = vo.argmax_ids[0]
    committed[1, 0] = vo.argmax_ids[1, 0]
    cpos = torch.full((8, 4), -1)
    cpos[0], cpos[1, 0] = torch.arange(4, 8), 3
    acc = torch.ones(8, dtype=torch.int32)
    acc[0] = 4
    out = gen.propose_draft_tokens(3, committed, cpos, acc)
    assert out.num_valid[:2].tolist() == [3, 3]
    # a row whose committed token is not the one the drafts continue gets nothing
    committed[1, 0] = (int(committed[1, 0]) + 1) % 7
    n_seed = sum(1 for r_ in spec.rounds if r_[0] == "seed")
    assert gen.propose_draft_tokens(3, committed, cpos, acc).num_valid[:2].tolist() == [
        3,
        3,
    ]  # reseeded (the drafts continue the committed token)
    assert sum(1 for r_ in spec.rounds if r_[0] == "seed") == n_seed + 1
    # a request beyond the speculative ISL range gets no drafts and is never reseeded
    gen.spec_ok[p1] = False
    assert gen.propose_draft_tokens(3, committed, cpos, acc).num_valid[:2].tolist() == [3, 0]


def test_spec_refuses_partial_drafts_and_serves_plain_calls(expect_error):
    gen, m, spec = make_spec(8, 3)
    toks = torch.tensor([[1, 2, 3, 0]], dtype=torch.int32)
    gen.prefill_forward(toks, prompt_lens=[3], empty_slots=[0], sampling_params=GREEDY)
    pos = torch.full((8, 4), -1)
    pos[0] = torch.arange(3, 7)
    with expect_error(ValueError, ".*valid drafts.*"):
        gen.decode_forward(
            torch.zeros(8, 4, dtype=torch.int32),
            pos,
            num_valid_drafts=torch.tensor([2] + [0] * 7, dtype=torch.int32),
            accepted_counts=torch.ones(8, dtype=torch.int32),
            spec_mode="argmax_ids",
        )
    # a draftless ordinary [B, 1] step (the plugin's narrow decode) runs the plain path; the drafter is then stale for that user (reseeded at the next propose)
    p0 = gen.slots.physical(0)
    assert bool(gen.spec_has[p0])
    out = gen.decode_forward(torch.zeros(8, 1, dtype=torch.int32), torch.tensor([3] + [-1] * 7), sampling_params=GREEDY)
    assert out.shape == (8, 1) and not bool(gen.spec_has[p0]) and int(gen.spec_last[p0]) == int(out[0, 0])


# ---- interleaved / chunked prefill (DSV41_VLLM_INTERLEAVE=1; tt/dsv41_model.Model.prefill_interleaved) ------------------------------------------
def test_slot_table_bind_keeps_a_permutation():
    st = VS.SlotTable(6, 8)
    st.claim([0, 1])
    st.bind(4, 1)  # the continuation of the request on user 1 shows up in logical slot 4
    assert st.phys[4] == 1 and st.phys[1] == 4 and sorted(st.phys) == list(range(6))
    st.bind(4, 1)  # no-op
    assert st.phys[4] == 1


def test_prefill_tracker_finds_continuations_by_prefix():
    tr = VS.PrefillTracker()
    t = torch.arange(100, 1100)
    tr.update(3, 512, t)
    assert tr.find(512, t[:512]) == 3
    assert tr.find(512, t[:512] + 1) is None and tr.find(256, t[:256]) is None
    assert tr.parked() == {3: 512}
    tr.drop(3)
    assert tr.parked() == {} and tr.find(512, t[:512]) is None


def test_decode_inputs_park_in_progress_users():
    st = VS.SlotTable(8, 8)
    st.claim([0, 5])
    tokens = torch.tensor([[9]] + [[0]] * 7, dtype=torch.int32)
    pos = torch.tensor([3] + [-1] * 7)
    _, pos_b, rows = VS.build_decode_inputs(8, st, tokens, pos, parked={5: 512, 0: 77})
    assert pos_b.tolist() == [3, 0, 0, 0, 0, 512, 0, 0] and rows == [(0, 0, 3)]  # a real row is never overridden


class FakeInterleaveModel(FakeModel):
    """prefill_interleaved of the fake: first token = (sum of tokens[:end]) % 7; keeps pf_resume like the real model (aligned ends are resumable)."""

    def __init__(self, B, **kw):
        super().__init__(B, **kw)
        self.pf_resume = {}
        self.calls = []

    def prefill_interleaved(self, items, chunk, s_pad_max=None, want_logits=False, vis=None, final=None):
        self.calls.append(([(b, st, e) for b, _, st, e in items], chunk, s_pad_max, want_logits))
        self.finals = getattr(self, "finals", []) + [final]
        out = {}
        for b, t, st, e in items:
            assert st == 0 or self.pf_resume.get(b) == st, "continuation without carried state"
            self.pf_resume.pop(b, None)
            if e % chunk == 0:
                self.pf_resume[b] = e
            tok = int(t[:e].sum()) % 7
            lg = torch.zeros(VOCAB)
            lg[tok] = 1.0
            out[b] = (tok, lg if want_logits else None)
        return out

    def release_user(self, p):
        self.pool.released.append(p)
        self.pf_resume.pop(p, None)


@pytest.fixture
def interleave_gen(monkeypatch):
    monkeypatch.setenv("DSV41_VLLM_INTERLEAVE", "1")
    monkeypatch.setenv("DSV41_VLLM_CHUNK", "512")
    B = VS.padded_batch(8)
    m = FakeInterleaveModel(B, use_indexer=True)
    gen = SimpleNamespace(m=m, prefill_chunk=None, auto_chunk=lambda max_len: 256)
    return DeepseekV41ForCausalLM(gen, 8, 4096), m


def test_chunked_prefill_capability_is_on_by_default(monkeypatch):
    import models.demos.blackhole.deepseek_v41_flash.tt.generator_vllm as GV

    monkeypatch.delenv("DSV41_VLLM_INTERLEAVE")
    monkeypatch.setattr("sys.argv", ["vllm", "serve"])
    assert (
        importlib.reload(GV).DeepseekV41ForCausalLM.model_capabilities["supports_chunked_prefill"] is True
    )  # default ON
    monkeypatch.setattr("sys.argv", ["vllm", "serve", "--speculative-config", "{}"])
    assert (
        importlib.reload(GV).DeepseekV41ForCausalLM.model_capabilities["supports_chunked_prefill"] is True
    )  # spec launch: interleaved too (the drafter is seeded when the plugin asks for the first drafts)
    monkeypatch.setenv("DSV41_VLLM_INTERLEAVE", "0")
    assert importlib.reload(GV).DeepseekV41ForCausalLM.model_capabilities["supports_chunked_prefill"] is False
    importlib.reload(GV)


def test_interleaved_prefill_does_not_reprefill_live_users(interleave_gen):
    gen, m = interleave_gen
    a = torch.arange(1, 301, dtype=torch.int32).reshape(1, -1)
    fa = gen.prefill_forward(a, prompt_lens=[300], empty_slots=[0], sampling_params=GREEDY)
    gen.decode_forward(
        torch.tensor([[int(fa[0])]] + [[0]] * 7, dtype=torch.int32),
        torch.tensor([300] + [-1] * 7),
        sampling_params=GREEDY,
    )
    b = torch.arange(5, 105, dtype=torch.int32).reshape(1, -1)
    fb = gen.prefill_forward(b, prompt_lens=[100], empty_slots=[1], sampling_params=GREEDY)
    items, chunk, s_pad, _ = m.calls[-1]
    assert (
        items == [(1, 0, 100)] and chunk == 512
    )  # ONLY the new user is prefilled (no re-prefill of user 0 although the indexer is on)
    assert (
        fb.tolist() == [int(b.sum()) % 7] and "release_trace" not in m.log[1:]
    )  # the decode trace is not torn down per prefill


def test_chunked_prompt_over_several_steps_with_slot_change_and_parking(interleave_gen):
    gen, m = interleave_gen
    t = torch.arange(10, 1210, dtype=torch.int32).reshape(
        1, -1
    )  # 1200-token prompt, chunk 512: [0,512) [512,1024) [1024,1200)
    other = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    fo = gen.prefill_forward(other, prompt_lens=[3], empty_slots=[0], sampling_params=GREEDY)
    gen.prefill_forward(t[:, :512], prompt_lens=[512], start_pos=[0], empty_slots=[3], sampling_params=None)
    assert m.calls[-1][0] == [(3, 0, 512)] and gen.inprog.parked() == {
        0: 3,
        3: 512,
    }  # (user 0 just finished and has not decoded yet)
    # a decode step of the other request in between: the in-progress user is parked at 512 (token 0), not at position 0
    gen.decode_forward(
        torch.tensor([[int(fo[0])]] + [[0]] * 7, dtype=torch.int32),
        torch.tensor([3] + [-1] * 7),
        sampling_params=GREEDY,
    )
    d = m.log[-1]
    assert d[0] == "decode" and d[2][3] == 512 and d[1][3] == 0 and d[2][0] == 3
    # the plugin re-picks the state slot of the continuation (slot 5 now): it is recognised by its token prefix and mapped back to user 3
    gen.prefill_forward(t[:, :1024], prompt_lens=[1024], start_pos=[512], empty_slots=[5], sampling_params=None)
    assert m.calls[-1][0] == [(3, 512, 1024)] and gen.slots.phys[5] == 3 and gen.slots.phys[3] == 5
    f = gen.prefill_forward(t, prompt_lens=[1200], start_pos=[1024], empty_slots=[5], sampling_params=GREEDY)
    assert m.calls[-1][0] == [(3, 1024, 1200)] and f.tolist() == [int(t.sum()) % 7]
    # now it decodes: it is no longer parked
    gen.decode_forward(
        torch.tensor([[0]] * 5 + [[int(f[0])]] + [[0]] * 2, dtype=torch.int32),
        torch.tensor([-1] * 5 + [1200, -1, -1]),
        sampling_params=GREEDY,
    )
    d = m.log[-1]
    assert d[1][3] == int(f[0]) and d[2][3] == 1200 and gen.inprog.parked() == {}


def test_continuation_without_carried_state_recomputes_from_zero(interleave_gen):
    gen, m = interleave_gen
    t = torch.arange(10, 1210, dtype=torch.int32).reshape(1, -1)
    gen.prefill_forward(t[:, :512], prompt_lens=[512], start_pos=[0], empty_slots=[2], sampling_params=None)
    m.pf_resume.clear()  # e.g. the trace was re-captured: the carried state is gone
    gen.prefill_forward(t[:, :1024], prompt_lens=[1024], start_pos=[512], empty_slots=[2], sampling_params=None)
    assert m.calls[-1][0] == [(2, 0, 1024)]
    # an unknown continuation (prefix does not match anything in progress) is recomputed as well
    gen.prefill_forward(t[:, :700] + 1, prompt_lens=[700], start_pos=[512], empty_slots=[4], sampling_params=None)
    assert m.calls[-1][0] == [(gen.slots.phys[4], 0, 700)]


def test_release_drops_in_progress_user(interleave_gen):
    gen, m = interleave_gen
    t = torch.arange(10, 1210, dtype=torch.int32).reshape(1, -1)
    gen.prefill_forward(t[:, :512], prompt_lens=[512], start_pos=[0], empty_slots=[1], sampling_params=None)
    assert gen.inprog.parked() == {1: 512}
    gen.release_request(1)
    assert gen.inprog.parked() == {} and m.pool.released == [1]


def test_continuations_with_a_shared_prefix_get_distinct_users(interleave_gen):
    """APC plan M1: two prompts that share their first chunk (a few-shot header) are in progress at once; both continue in ONE call and must not be mapped to the same user."""
    gen, m = interleave_gen
    t1 = torch.arange(10, 1210, dtype=torch.int32).reshape(1, -1)
    t2 = t1.clone()
    t2[0, 600:] += 1  # same first 512 tokens, different tails
    gen.prefill_forward(t1[:, :512], prompt_lens=[512], start_pos=[0], empty_slots=[1], sampling_params=None)
    gen.prefill_forward(t2[:, :512], prompt_lens=[512], start_pos=[0], empty_slots=[2], sampling_params=None)
    u1, u2 = (c[0][0][0] for c in m.calls[-2:])
    assert u1 != u2
    toks = torch.cat([t1[:, :1024], t2[:, :1024]])
    gen.prefill_forward(toks, prompt_lens=[1024, 1024], start_pos=[512, 512], empty_slots=[4, 5], sampling_params=None)
    items = m.calls[-1][0]
    assert sorted(b for b, _, _ in items) == sorted([u1, u2]) and all(st == 512 for _, st, _ in items)  # no recompute


def test_chunked_prefill_capabilities_follow_the_chunk_and_the_prefill_slots(monkeypatch, expect_error):
    import models.demos.blackhole.deepseek_v41_flash.tt.generator_vllm as GV

    monkeypatch.setenv("DSV41_VLLM_INTERLEAVE", "1")
    monkeypatch.delenv("DSV41_VLLM_CHUNK", raising=False)
    monkeypatch.delenv("DSV41_PREFILL_UP", raising=False)
    monkeypatch.delenv("DSV41_VLLM_MAX_PARTIAL", raising=False)
    caps = importlib.reload(GV).DeepseekV41ForCausalLM.model_capabilities
    assert (caps["prefill_chunk_alignment"], caps["max_partial_prefills"]) == (512, 3)  # chunk 512, rows x Up - 1
    monkeypatch.setenv("DSV41_VLLM_CHUNK", "1024")
    monkeypatch.setenv("DSV41_PREFILL_UP", "2")
    caps = importlib.reload(GV).DeepseekV41ForCausalLM.model_capabilities
    assert (caps["prefill_chunk_alignment"], caps["max_partial_prefills"]) == (1024, 7)
    monkeypatch.setenv("DSV41_VLLM_MAX_PARTIAL", "0")
    assert importlib.reload(GV).DeepseekV41ForCausalLM.model_capabilities["max_partial_prefills"] == 0
    monkeypatch.setenv("DSV41_VLLM_CHUNK", "100")
    with expect_error(ValueError, "multiple of 128"):
        importlib.reload(GV)
    monkeypatch.setenv("DSV41_VLLM_CHUNK", "512")
    monkeypatch.setenv("DSV41_VLLM_INTERLEAVE", "0")
    caps = importlib.reload(GV).DeepseekV41ForCausalLM.model_capabilities
    assert "prefill_chunk_alignment" not in caps  # whole-batch path: prompts are not split
    monkeypatch.delenv("DSV41_VLLM_INTERLEAVE")
    monkeypatch.delenv("DSV41_VLLM_CHUNK")
    monkeypatch.delenv("DSV41_PREFILL_UP")
    monkeypatch.delenv("DSV41_VLLM_MAX_PARTIAL")
    importlib.reload(GV)


def test_start_position_without_interleave_is_rejected(expect_error):
    gen, _ = make(8)
    with expect_error(ValueError, "INTERLEAVE"):
        gen.prefill_forward(
            torch.tensor([[1, 2, 3, 4]], dtype=torch.int32),
            prompt_lens=[4],
            start_pos=[2],
            empty_slots=[0],
            sampling_params=GREEDY,
        )


def test_claim_balanced_spreads_new_requests_over_mesh_rows():
    st = VS.SlotTable(8, 8)  # 2 users per mesh row would be rows 0..3 of users 0,1 | 2,3 | 4,5 | 6,7
    load = {}
    got = [st.claim_balanced(s, load, 2) for s in (0, 1, 2, 3)]
    assert sorted(g // 2 for g in got) == [0, 1, 2, 3] and sorted(st.phys) == list(
        range(8)
    )  # four requests, four different rows
    assert st.live == set(got)
    st2 = VS.SlotTable(8, 8)
    p = st2.claim_balanced(5, {0: 5, 1: 5, 2: 5, 3: 0}, 2)  # row 3 is the least loaded: the request lands there
    assert p // 2 == 3 and sorted(st2.phys) == list(range(8)) and st2.phys[5] == p


def test_interleaved_prefill_balances_rows_with_few_prefill_slots(interleave_gen):
    gen, m = interleave_gen
    m.U, m.Up = 2, 1
    t1 = torch.arange(10, 2058, dtype=torch.int32).reshape(1, -1)
    t2 = t1 + 7
    gen.prefill_forward(t1[:, :512], prompt_lens=[512], start_pos=[0], empty_slots=[0], sampling_params=None)
    gen.prefill_forward(t2[:, :512], prompt_lens=[512], start_pos=[0], empty_slots=[1], sampling_params=None)
    users = [c[0][0][0] for c in m.calls]
    assert users[0] // 2 != users[1] // 2  # the second concurrent prompt goes to another mesh row


def test_prefill_slot_allocation_and_eviction():
    """Model._slot_alloc (pure host logic): one prefill slot per mesh row (Up = 1), 2 decode users per row."""
    from models.demos.blackhole.deepseek_v41_flash.tt.dsv41_model import Model

    class M:
        pass

    m = M()
    m.Up, m.U, m.rows = 1, 2, 4
    alloc = lambda wave, resume: Model._slot_alloc(m, [(b, None, st, 0) for b, st in wave], resume)
    resume = {}
    assert alloc([(0, 0), (2, 0), (4, 0), (6, 0)], resume) == {
        0: 0,
        2: 1,
        4: 2,
        6: 3,
    }  # one new request on every mesh row
    resume.update({0: 512, 2: 512})  # users 0 and 2 are in progress (aligned chunk end): their slots hold carried state
    assert alloc([(0, 512)], resume) == {0: 0}  # user 0 continues in its slot
    assert alloc([(1, 0)], resume) == {
        1: 0
    }  # another request on mesh row 0 takes the only slot: user 0 is evicted and has to recompute
    assert 0 not in resume and 2 in resume and 0 not in m.pf_slot_of
    assert alloc([(3, 0)], resume) == {3: 1} and 2 not in resume  # same for row 1
    assert alloc([(1, 0)], resume) == {1: 0}  # a restarted prompt of the slot's own owner keeps the slot


def test_configured_spec_k_from_the_server_command_line(monkeypatch):
    f = DeepseekV41ForCausalLM.configured_spec_k
    monkeypatch.delenv("DSV41_VLLM_SPEC_K", raising=False)
    monkeypatch.setattr("sys.argv", ["run", "--model", "x"])
    assert f() == 0
    cfg = '{"method":"custom_class","model":"vllm_tt_plugin.model_owned_drafter","num_speculative_tokens":3}'
    monkeypatch.setattr("sys.argv", ["run", "--speculative_config", cfg, "--no-async-scheduling"])
    assert f() == 3
    monkeypatch.setattr("sys.argv", ["run", "--speculative-config=" + cfg])
    assert f() == 3
    monkeypatch.setattr("sys.argv", ["run", "--speculative-config", '{"method":"ngram","num_speculative_tokens":3}'])
    assert f() == 0


# ---- decode buckets (VLLM_BUCKETS_NOTES.md) ---------------------------------------------------------------------------------------------------
def test_decode_buckets_and_pick():
    assert VS.decode_buckets(32) == [4, 8, 16, 32] and VS.decode_buckets(8) == [4, 8] and VS.decode_buckets(4) == [4]
    assert VS.decode_buckets(32, spec="4,8,16,32,64") == [1, 2, 4, 8, 16, 32]  # batch sizes -> users per row
    assert VS.decode_buckets(2) == [2]
    assert [VS.pick_bucket(n, [4, 8, 16, 32]) for n in (1, 4, 5, 8, 9, 17, 32)] == [4, 4, 8, 8, 16, 32, 32]


def test_claim_packed_takes_the_lowest_in_row_index_and_balances_prefill_rows():
    st = VS.SlotTable(32, 32)  # U = 8
    load = {}
    first = st.claim_packed(5, load, 8)
    assert first % 8 == 0  # lowest in-row index
    assert load == {first // 8: 1}
    second = st.claim_packed(6, load, 8)
    assert second % 8 == 0 and second // 8 != first // 8  # another mesh row (its prefill load is 0)
    for s in (7, 8):
        st.claim_packed(s, load, 8)
    assert {p // 8 for p in st.live} == {0, 1, 2, 3} and all(p % 8 == 0 for p in st.live)
    assert st.users_needed(8) == 1
    fifth = st.claim_packed(
        9, {}, 8
    )  # all rows hold one live user, no prefill load: next u = 1 in the row with the fewest live users
    assert fifth % 8 == 1 and st.users_needed(8) == 2
    assert st.users_needed(8, extra=[7]) == 8  # a parked user at in-row index 7 pins the big bucket


def test_decode_inputs_bucket_maps_rows_and_fills_with_diverse_tokens(expect_error):
    st = VS.SlotTable(32, 32)
    load = {}
    ps = [st.claim_packed(i, load, 8) for i in range(6)]
    tokens = torch.arange(100, 100 + 32).reshape(32, 1)
    pos = torch.tensor([10 + i if i < 6 else -1 for i in range(32)])
    filler = VS.filler_tokens(32)
    tok, p, rows, phys = VS.build_decode_inputs_bucket(8, 4, st, tokens, pos, parked={ps[0]: 1}, filler=filler)
    assert tok.shape == (16,) and phys.tolist() == [(i // 4) * 8 + i % 4 for i in range(16)]
    assert [r for _, r, _ in rows] == [int(torch.nonzero(phys == q)) for q in ps]
    for i, r, ps_ in rows:
        assert int(tok[r]) == 100 + i and int(p[r]) == 10 + i
    idle = [r for r in range(16) if r not in {r for _, r, _ in rows}]
    assert (
        all(int(tok[r]) == int(filler[phys[r]]) and int(p[r]) == 0 for r in idle) and len(set(tok[idle].tolist())) > 4
    )
    st2 = VS.SlotTable(32, 32)
    st2.phys[0] = 5  # in-row index 5 is outside a 4-users bucket
    st2.live.add(5)
    with expect_error(ValueError, "outside the decode bucket"):
        VS.build_decode_inputs_bucket(8, 4, st2, tokens, torch.tensor([3] + [-1] * 31), filler=filler)


class FakeBucketModel(FakeInterleaveModel):
    def __init__(self, B, **kw):
        super().__init__(B, **kw)
        self.U = B // 4
        self.bucket_log = []
        self.warm_args = None
        self._f = VS.filler_tokens(B)

    def warm_serving(self, chunk, s_pad, bucket_users=()):
        self.warm_args = (chunk, s_pad, tuple(bucket_users))

    def decode_filler(self):
        return self._f

    def decode_forward_bucket(self, Ub, tokens, current_pos, phys, enable_trace=True, samp=None):
        self.samp_calls.append(samp)
        self.bucket_log.append((Ub, tokens.clone(), current_pos.clone(), phys.clone()))
        out = (tokens + 1) % 7
        self.last = torch.zeros(len(tokens), VOCAB)
        self.last[torch.arange(len(tokens)), out] = 1.0
        return out

    def read_logits_bucket(self, Ub):
        return self.last


@pytest.fixture
def bucket_gen(monkeypatch):
    monkeypatch.setenv("DSV41_VLLM_INTERLEAVE", "1")
    monkeypatch.setenv("DSV41_VLLM_CHUNK", "512")
    B = VS.padded_batch(32)
    m = FakeBucketModel(B)
    gen = SimpleNamespace(m=m, prefill_chunk=None, auto_chunk=lambda max_len: 256)
    return DeepseekV41ForCausalLM(gen, 32, 4096), m


def test_a_lone_request_decodes_in_the_smallest_bucket(bucket_gen):
    gen, m = bucket_gen
    assert gen.bucketing and gen.bucket_users == [4, 8]
    first = gen.prefill_forward(
        torch.tensor([[1, 2, 3]], dtype=torch.int32), prompt_lens=[3], empty_slots=[5], sampling_params=GREEDY
    )
    W = 32
    tok = torch.zeros(W, 1, dtype=torch.int32)
    pos = torch.full((W,), -1)
    tok[5, 0], pos[5] = int(first[0]), 3
    out = gen.decode_forward(tok, pos, sampling_params=GREEDY)
    Ub, t, p, phys = m.bucket_log[-1]
    assert Ub == 4 and t.shape == (16,) and int(p.max()) == 3 and int((p > 0).sum()) == 1
    assert out.shape == (W, 1) and int(out[5, 0]) == (int(first[0]) + 1) % 7 and int(out.abs().sum()) == int(out[5, 0])
    assert gen.book.n[int(gen.slots.physical(5))] == 4  # note_fed went to the model user, not the bucket row


def test_bucket_grows_with_the_live_set_and_a_pinned_high_user(bucket_gen):
    gen, m = bucket_gen
    W = 32
    firsts = {}
    for s in range(17):  # 17 requests: 16 fit the 4-per-row bucket, the 17th needs in-row index 4
        firsts[s] = int(
            gen.prefill_forward(
                torch.tensor([[s + 1, 2]], dtype=torch.int32), prompt_lens=[2], empty_slots=[s], sampling_params=GREEDY
            )[0]
        )
        gen.inprog.users.clear()  # (decoding already)
    tok = torch.zeros(W, 1, dtype=torch.int32)
    pos = torch.full((W,), -1)
    for s in range(17):
        tok[s, 0], pos[s] = firsts[s], 2
    out = gen.decode_forward(tok, pos, sampling_params=GREEDY)
    assert not m.bucket_log and m.log[-1][0] == "decode"  # needs in-row index 4: bucket 8 = the full model (U = 8)
    assert all(int(out[s, 0]) == (firsts[s] + 1) % 7 for s in range(17))
    for s in range(1, 17):
        gen.release_request(s)
    pos2 = torch.full((W,), -1)
    pos2[0] = 3
    gen.decode_forward(tok, pos2, sampling_params=GREEDY)
    assert m.bucket_log[-1][0] == 4  # the live set shrank back


def test_bucketing_off_when_disabled_or_spec(monkeypatch, bucket_gen):
    monkeypatch.setenv("DSV41_VLLM_BUCKETING", "0")
    gen, m = bucket_gen
    B = VS.padded_batch(32)
    g2 = DeepseekV41ForCausalLM(SimpleNamespace(m=FakeBucketModel(B), prefill_chunk=None, auto_chunk=None), 32, 4096)
    assert not g2.bucketing and g2.bucket_users == [8]


def test_compaction_moves_a_straggler_into_the_small_bucket(monkeypatch, bucket_gen):
    monkeypatch.setenv("DSV41_VLLM_COMPACT", "1")
    monkeypatch.setenv("DSV41_VLLM_COMPACT_STEPS", "3")
    gen0, m = bucket_gen
    gen = DeepseekV41ForCausalLM(SimpleNamespace(m=m, prefill_chunk=None, auto_chunk=None), 32, 4096)
    assert gen.compact
    W = 32
    firsts = {}
    for s in range(17):
        firsts[s] = int(
            gen.prefill_forward(
                torch.tensor([[s + 1, 2]], dtype=torch.int32), prompt_lens=[2], empty_slots=[s], sampling_params=GREEDY
            )[0]
        )
        gen.inprog.users.clear()
    for s in range(1, 16):
        gen.release_request(s)
    assert gen.slots.users_needed(8) == 5  # slot 16 sits at in-row index 4
    tok = torch.zeros(W, 1, dtype=torch.int32)
    pos = torch.full((W,), -1)
    last = {0: firsts[0], 16: firsts[16]}
    p_pos = {0: 2, 16: 2}
    outs = []
    for step in range(5):
        for s in (0, 16):
            tok[s, 0], pos[s] = last[s], p_pos[s]
        out = gen.decode_forward(tok, pos, sampling_params=GREEDY)
        for s in (0, 16):
            last[s] = int(out[s, 0])
            p_pos[s] += 1
            outs.append((s, last[s]))
    assert gen.compact_moves == 1 and m.bucket_log[-1][0] == 4  # moved after 3 steps, then decoded in the small bucket
    items = m.calls[-1][0]
    assert items[0][1:] == (0, 4)  # the re-prefill covered the prompt (2) + the 2 tokens fed before the third call
    # the moved request keeps its logical slot and its token stream: expected greedy chain (t + 1) % 7 every step
    assert last[16] == (firsts[16] + 5) % 7 and last[0] == (firsts[0] + 5) % 7


# ---- sampling over candidates ---------------------------------------------------------------------------------------------------------------
def test_row_sampling_and_greedy_rows():
    sp = SimpleNamespace(temperature=[0.0, 1.0, 0.7], top_k=[-1, 1, 50], top_p=[1.0, 1.0, 0.9], seed=[None, None, 5])
    t, k, p, sd = VS.row_sampling(sp, 3)
    assert [VS.row_is_greedy(t[i], k[i]) for i in range(3)] == [True, True, False] and sd[2] == 5


def test_sample_from_candidates_follows_the_truncated_distribution():
    torch.manual_seed(0)
    vals = torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0, -5.0])
    ids = torch.tensor([10, 11, 12, 13, 14, 15])
    g = torch.Generator().manual_seed(1)
    draws = torch.tensor([VS.sample_from_candidates(vals, ids, 1.0, -1, 1.0, g) for _ in range(20000)])
    pr = torch.softmax(vals, 0)
    emp = torch.stack([(draws == i).float().mean() for i in ids])
    assert float((emp - pr).abs().sum()) / 2 < 0.02  # total variation
    nuc = torch.tensor([VS.sample_from_candidates(vals, ids, 1.0, -1, 0.5, g) for _ in range(2000)])
    assert set(nuc.tolist()) <= {
        10,
        11,
    }  # the smallest prefix reaching 0.5 mass: tokens 10 (0.64 alone reaches it) -> only token 10 stays
    top1 = {VS.sample_from_candidates(vals, ids, 0.01, 1, 1.0, g) for _ in range(20)}
    assert top1 == {10}


@pytest.mark.parametrize("cfg", [(1.0, 0.95), (1.0, 1.0), (0.7, 0.9)])
def test_sampled_speculative_rounds_have_the_non_speculative_law(cfg):
    """Lossless speculative sampling for point-mass drafts (SpecRunner trace A | S | B): every block row draws its own token with the in-trace sampler (emulated here: ``emulate_keep_weights`` /
    ``emulate_draw`` with an independent uniform per row), a draft is accepted iff it EQUALS the draw of the row before it, the committed tokens are the draws up to and including the first mismatch.
    The first two generated tokens of a chain whose next-token law depends on the previous token, produced by verify rounds with arbitrary (here partly wrong) drafts, are distributed like the
    sequential samples. Compared with the sampling noise floor of two sequential runs.
    """
    from models.demos.blackhole.deepseek_v41_flash.tt.device_sampler import emulate_draw, emulate_keep_weights

    T, top_p = cfg
    torch.manual_seed(11)
    table = torch.randn(6, 8 * 200) * 4.0
    n, N = 3, 4000
    t0 = 3
    gen = torch.Generator().manual_seed(5)
    gen2 = torch.Generator().manual_seed(6)
    wcache = {}

    def draw(prev, g):  # one draw of the in-trace sampler for the row that follows token ``prev``
        k_ = int(prev) % table.shape[0]
        if k_ not in wcache:
            wcache[k_] = emulate_keep_weights(table[k_], T, 0, top_p, 16, 3, 4)
        return int(emulate_draw(wcache[k_], float(torch.rand(1, generator=g, dtype=torch.float64))))

    def draw_seq(g):  # sequential reference
        out, prev = [], t0
        for _ in range(2):
            prev = draw(prev, g)
            out.append(prev)
        return tuple(out)

    def draw_spec(g):
        got, prev = [], t0
        while len(got) < 2:
            drafts, d = [], prev
            for _ in range(n - 1):  # drafts follow the argmax chain, one in three is wrong
                d = (
                    int(torch.argmax(table[int(d) % table.shape[0]]))
                    if torch.rand(1, generator=g) > 0.33
                    else int(torch.randint(0, 1600, (1,), generator=g))
                )
                drafts.append(d)
            X = [prev] + drafts
            a = [draw(X[j], g) for j in range(n)]  # every block row draws (rows after the first mismatch are discarded)
            m = 0
            while m < n - 1 and a[m] == X[m + 1]:
                m += 1
            got += a[: m + 1]
            prev = got[-1]
        return tuple(got[:2])

    def law(fn, g):
        c = {}
        for _ in range(N):
            k_ = fn(g)
            c[k_] = c.get(k_, 0) + 1
        return {k_: v / N for k_, v in c.items()}

    ref1, ref2, spec = law(draw_seq, gen), law(draw_seq, gen2), law(draw_spec, torch.Generator().manual_seed(7))
    tv = lambda p, q: 0.5 * sum(abs(p.get(k_, 0) - q.get(k_, 0)) for k_ in set(p) | set(q))
    floor = tv(ref1, ref2)
    assert tv(spec, ref1) < max(0.06, 2.0 * floor), (tv(spec, ref1), floor)


# ---- in-trace sampling: the adapter hands the per-request parameters and uniforms to the sampler of the trace --------------------------------------
def _sp(temps, ks=None, ps=None, seeds=None):
    n = 8
    pad = lambda x, v: (list(x) + [v] * n)[:n]
    return SimpleNamespace(
        temperature=pad(temps, 0.0),
        top_k=pad(ks or [], -1),
        top_p=pad(ps or [], 1.0),
        seed=pad(seeds or [], None),
        enable_log_probs=[False] * n,
    )


def _plain_step(gen, firsts, sp, slots=(0, 1)):
    tok = torch.zeros(8, 1, dtype=torch.int32)
    pos = torch.full((8,), -1)
    for s in slots:
        tok[s, 0], pos[s] = int(firsts[s]), 3
    return gen.decode_forward(tok, pos, sampling_params=sp)


def test_plain_decode_passes_per_row_sampling_params_only_for_sampled_steps(interleave_gen):
    gen, m = interleave_gen
    m.samp = object()  # the in-trace sampler exists
    toks = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    first = gen.prefill_forward(toks, prompt_lens=[3, 3], empty_slots=[0, 1], sampling_params=GREEDY)
    firsts = {0: int(first[0]), 1: int(first[1])}
    # an all-greedy step: no sampling parameters (the step replays the step trace only, no sampler)
    _plain_step(gen, firsts, GREEDY)
    assert m.samp_calls[-1] is None
    # slot 0 sampled (T 0.8, top_k 20, top_p 0.9), slot 1 greedy (T 0)
    _plain_step(gen, firsts, _sp([0.8, 0.0], [20, -1], [0.9, 1.0], [123, None]))
    invT, k, p, u, greedy = m.samp_calls[-1]
    r0, r1 = gen.slots.physical(0), gen.slots.physical(1)
    assert (
        len(invT) == gen.B
        and abs(float(invT[r0]) - 1 / 0.8) < 1e-6
        and float(k[r0]) == 20
        and abs(float(p[r0]) - 0.9) < 1e-6
    )
    assert float(greedy[r0]) == 0.0 and float(greedy[r1]) == 1.0
    assert 0.0 <= float(u[r0]) < 1.0
    assert int((greedy == 1.0).sum()) == gen.B - 1  # padding rows are greedy
    _plain_step(gen, firsts, GREEDY)
    assert m.samp_calls[-1] is None


def test_a_seeded_request_draws_the_same_uniforms_whatever_its_slot():
    def run(slot):
        os.environ["DSV41_VLLM_INTERLEAVE"] = "1"
        os.environ["DSV41_VLLM_CHUNK"] = "512"
        try:
            B = VS.padded_batch(8)
            m = FakeInterleaveModel(B, use_indexer=True)
            m.samp = object()
            gen = DeepseekV41ForCausalLM(
                SimpleNamespace(m=m, prefill_chunk=None, auto_chunk=lambda max_len: 256), 8, 4096
            )
        finally:
            os.environ.pop("DSV41_VLLM_INTERLEAVE")
            os.environ.pop("DSV41_VLLM_CHUNK")
        sp = _sp([0.7] * 8, [-1] * 8, [0.95] * 8, [77] * 8)
        first = gen.prefill_forward(
            torch.tensor([[1, 2, 3]], dtype=torch.int32), prompt_lens=[3], empty_slots=[slot], sampling_params=sp
        )
        us = []
        for _ in range(3):
            _plain_step(gen, {slot: int(first[0])}, sp, slots=(slot,))
            us.append(float(m.samp_calls[-1][3][gen.slots.physical(slot)]))
        return us

    a, b = run(0), run(5)
    assert a == b and len(set(a)) == 3 and all(0.0 <= x < 1.0 for x in a)


def test_sampled_decode_without_the_in_trace_sampler_fails_loudly(interleave_gen, expect_error):
    gen, m = interleave_gen  # m.samp is None
    first = gen.prefill_forward(
        torch.tensor([[1, 2, 3]], dtype=torch.int32), prompt_lens=[3], empty_slots=[0], sampling_params=GREEDY
    )
    with expect_error(ValueError, "in-trace sampler"):
        _plain_step(gen, {0: int(first[0])}, _sp([0.8]), slots=(0,))


def test_spec_verify_passes_sampled_rows_to_the_runner_and_leaves_greedy_rows_alone():
    gen, m, spec = make_spec(8, 3)
    spec.samp = object()
    toks = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.int32)
    first = gen.prefill_forward(toks, prompt_lens=[3, 2], empty_slots=[0, 1], sampling_params=GREEDY)
    f0, f1 = int(first[0]), int(first[1])
    X = torch.zeros(8, 4, dtype=torch.int32)
    X[0] = torch.tensor([f0, (f0 + 1) % 7, (f0 + 2) % 7, (f0 + 3) % 7])
    X[1] = torch.tensor([f1, -1, -1, -1])
    pos = torch.full((8, 4), -1)
    pos[0], pos[1, 0] = torch.arange(3, 7), 2
    nv = torch.tensor([3, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    kw = dict(num_valid_drafts=nv, accepted_counts=torch.ones(8, dtype=torch.int32), spec_mode="argmax_ids")
    gen.decode_forward(X, pos, sampling_params=GREEDY, **kw)
    assert spec.cfgs[-1] is None  # greedy round: no sampling configuration
    r0, r1 = gen.slots.physical(0), gen.slots.physical(1)
    own = gen.gens[r0] = torch.Generator().manual_seed(5)
    gen.decode_forward(X, pos, sampling_params=_sp([0.7, 0.0], [-1, -1], [0.9, 1.0], [5, None]), **kw)
    c = spec.cfgs[-1]
    assert len(c["temperature"]) == gen.B and c["temperature"][r0] == 0.7 and c["top_p"][r0] == 0.9
    assert c["temperature"][r1] == 0.0 and sum(1 for t in c["temperature"] if t > 0) == 1
    assert (
        c["gens"][r0] is own and c["gens"][r1] is gen.rng and spec.sample_cfg is None
    )  # (the seeded request's own generator)
    assert gen.spec_stats["sampled_rows"] == 1


def test_sampled_spec_verify_without_the_in_trace_sampler_fails_loudly(expect_error):
    gen, m, spec = make_spec(8, 3)
    first = gen.prefill_forward(
        torch.tensor([[1, 2, 3, 0]], dtype=torch.int32), prompt_lens=[3], empty_slots=[0], sampling_params=GREEDY
    )
    X = torch.zeros(8, 4, dtype=torch.int32)
    X[0] = torch.tensor([int(first[0]), -1, -1, -1])
    pos = torch.full((8, 4), -1)
    pos[0, 0] = 3
    with expect_error(ValueError, "in-trace sampler"):
        gen.decode_forward(
            X,
            pos,
            sampling_params=_sp([0.7]),
            num_valid_drafts=torch.zeros(8, dtype=torch.int32),
            accepted_counts=torch.ones(8, dtype=torch.int32),
            spec_mode="argmax_ids",
        )


def test_prefix_caching_capability_is_behind_dsv41_apc(monkeypatch):
    """APC plan M3: supports_prefix_caching follows DSV41_APC=1 (code default off; the shipped specs set it) and needs the interleaved prefill."""
    import models.demos.blackhole.deepseek_v41_flash.tt.generator_vllm as GV

    monkeypatch.setenv("DSV41_VLLM_INTERLEAVE", "1")
    monkeypatch.delenv("DSV41_APC", raising=False)
    assert importlib.reload(GV).DeepseekV41ForCausalLM.model_capabilities["supports_prefix_caching"] is False
    monkeypatch.setenv("DSV41_APC", "1")
    assert importlib.reload(GV).DeepseekV41ForCausalLM.model_capabilities["supports_prefix_caching"] is True
    monkeypatch.setenv("DSV41_VLLM_INTERLEAVE", "0")
    assert importlib.reload(GV).DeepseekV41ForCausalLM.model_capabilities["supports_prefix_caching"] is False
    monkeypatch.delenv("DSV41_APC")
    monkeypatch.delenv("DSV41_VLLM_INTERLEAVE")
    importlib.reload(GV)


def test_no_enable_prefix_caching_flag_turns_apc_off(monkeypatch):
    """the shipped specs carry DSV41_APC=1 + enable-prefix-caching: ``--no-enable-prefix-caching`` must switch the model's APC off cleanly (capability False, no snapshot store)."""
    import models.demos.blackhole.deepseek_v41_flash.tt.generator_vllm as GV

    monkeypatch.setenv("DSV41_VLLM_INTERLEAVE", "1")
    monkeypatch.setenv("DSV41_APC", "1")
    for argv, off in (
        (["x", "--enable-prefix-caching"], False),
        (["x", "--no-enable-prefix-caching"], True),
        (["x", "--enable-prefix-caching=false"], True),
        (["x", "--no-enable-prefix-caching", "--enable-prefix-caching"], False),
        (["x"], False),
    ):
        monkeypatch.setattr(sys, "argv", argv)
        assert GV._cli_prefix_caching_off() is off
        assert importlib.reload(GV).DeepseekV41ForCausalLM.model_capabilities["supports_prefix_caching"] is (not off)
    monkeypatch.undo()
    importlib.reload(GV)


def test_plugin_prefill_final_flags_reach_the_model_by_physical_user(interleave_gen):
    """capability ``prefill_lookahead``: the plugin says which rows END their sequence in the step (``prefill_final``); the model gets {user: final} (None when the plugin does not say)"""
    gen, m = interleave_gen
    a = torch.arange(1, 601, dtype=torch.int32).reshape(1, -1)
    gen.prefill_forward(a[:, :512], prompt_lens=[512], start_pos=[0], empty_slots=[0], sampling_params=GREEDY)
    assert m.finals[-1] is None  # old plugin: unknown
    gen.prefill_forward(
        a[:, :512], prompt_lens=[512], start_pos=[0], empty_slots=[1], sampling_params=GREEDY, prefill_final=[False]
    )
    assert list(m.finals[-1].values()) == [False] and len(m.finals[-1]) == 1
    b = torch.arange(7, 307, dtype=torch.int32).reshape(1, -1)
    gen.prefill_forward(
        b, prompt_lens=[300], start_pos=[0], empty_slots=[2], sampling_params=GREEDY, prefill_final=[True]
    )
    assert list(m.finals[-1].values()) == [True]
