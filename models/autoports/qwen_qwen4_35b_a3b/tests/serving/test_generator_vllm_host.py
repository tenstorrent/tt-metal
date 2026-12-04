# SPDX-License-Identifier: Apache-2.0
"""Host-only check of tt/generator_vllm.py over the stub model (never imports the real ttnn, never opens a device).

Drives the adapter the way the plugin does: prefill (full, chunked, resume from a kept state block), steady async
decode with STALE host inputs, host and device sampling, seeded draws.
Run: PYTHONPATH=<tt-metal> <vllm_env>/bin/python -m pytest -q models/autoports/qwen_qwen4_35b_a3b/tests/serving
"""
import sys
import types
from dataclasses import dataclass

sys.modules.setdefault("ttnn", types.ModuleType("ttnn"))  # keep the real ttnn (and the boards) out of this test

import torch  # noqa: E402

from models.autoports.qwen_qwen4_35b_a3b.tt.generator_vllm import Qwen4TTForCausalLM  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.stub_model import Qwen4StubModel, StubCache  # noqa: E402

BLOCK, NB, V = 8, 64, 512


@dataclass
class G:
    start_blocks: torch.Tensor
    windows: torch.Tensor


@dataclass
class MS:
    groups: list


@dataclass
class SP:
    temperature: list
    top_k: list
    top_p: list
    seed: list


def make():
    m = Qwen4StubModel(4, vocab_size=V)
    a = Qwen4TTForCausalLM(m, 4, 1024)
    a.cache = StubCache(NB, BLOCK, 2)
    return a


def table(blocks, width=16):
    t = torch.zeros(4, width, dtype=torch.int32)
    for i, b in enumerate(blocks):
        t[i, : len(b)] = torch.tensor(b)
    return t


def ms(start, win):
    s = torch.tensor(start + [0] * (4 - len(start)), dtype=torch.int32)
    w = torch.zeros(4, 1, dtype=torch.int32)
    w[: len(win), 0] = torch.tensor(win, dtype=torch.int32)
    return MS([G(s, w), G(s, w)])


def greedy(n):
    return SP([0.0] * n, [1] * n, [1.0] * n, [None] * n)


def pf(a, toks, start, end, pt, start_blk, win, sp=None):
    out = a.prefill_forward(
        toks,
        torch.tensor([start]),
        torch.tensor([end]),
        pt,
        a.cache,
        sampling_params=sp,
        mamba_state=ms([start_blk], [win]),
    )
    return out[0] if isinstance(out, tuple) else out


def dec(a, tok, pos, pt, start_blk, win, reload, sp):
    return a.decode_forward(
        torch.tensor([[tok]]),
        torch.tensor([pos]),
        pt,
        a.cache,
        read_from_device=True,
        sampling_params=sp,
        reload_inputs=reload,
        reload_sampling_params=reload,
        reset_sampling_state=reload,
        mamba_state=ms([start_blk], [win]),
    )


def test_chunked_equals_full():
    toks = torch.randint(1000, 5000, (1, 20))
    a, b = make(), make()
    pt = table([[1, 2, 3]])
    la = pf(a, toks, 0, 20, pt, 0, 5)
    pf(b, toks, 0, 8, pt, 0, 6)
    lb = pf(b, toks, 8, 20, pt, 6, 7)  # resumes from the state block the first chunk wrote
    assert torch.equal(la, lb)


def test_wrong_state_block_raises():
    toks = torch.randint(1000, 5000, (1, 20))
    a = make()
    pt = table([[1, 2, 3]])
    pf(a, toks, 0, 8, pt, 0, 6)
    try:
        pf(a, toks, 8, 20, pt, 9, 7)
    except RuntimeError as e:
        assert "start block 9" in str(e)
    else:
        raise AssertionError("resume from an unwritten state block must raise")


def test_steady_async_decode_uses_resident_inputs():
    toks = torch.randint(1000, 5000, (1, 10))
    pt = table([[1, 2]])
    sp = greedy(1)
    a = make()
    seq = [int(pf(a, toks, 0, 10, pt, 0, 5, sp).reshape(-1)[0])]
    blk = 5
    for step in range(4):
        nxt = 20 + step
        # steady steps carry STALE host tokens/positions (garbage); only step 0 reloads
        t = dec(a, seq[0] if step == 0 else 7, 10 if step == 0 else 12345, pt, blk, nxt, step == 0, sp)
        seq.append(int(t.reshape(-1)[0]))
        blk = nxt
    b = make()
    seq2 = [int(pf(b, toks, 0, 10, pt, 0, 5, sp).reshape(-1)[0])]
    blk = 5
    for step in range(4):
        nxt = 20 + step
        t = dec(b, seq2[-1], 10 + step, pt, blk, nxt, True, sp)
        seq2.append(int(t.reshape(-1)[0]))
        blk = nxt
    assert seq == seq2


def test_seeded_sampling_is_position_keyed():
    a = make()
    z = torch.randn(1, V)
    sp = SP([0.9], [20], [1.0], [2**40 + 5])
    a.model.set_sampling([0], sp.temperature, sp.top_k, sp.top_p, sp.seed)
    assert len({int(a.model.sample(z, [0], [7])) for _ in range(3)}) == 1
