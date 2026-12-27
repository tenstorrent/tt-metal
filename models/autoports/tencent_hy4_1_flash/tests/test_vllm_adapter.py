# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Adapter and stand-in backend, host only: a small driver calls the adapter as the plugin does, then breaks one rule
at a time to show that the stand-in notices.

    PYTHONPATH=$TT_METAL_HOME python -m pytest --noconftest models/autoports/tencent_hy4_1_flash/tests/test_vllm_adapter.py
"""

import glob
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

# Importing the real ttnn opens the boards; this file never needs them.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve" / "host_ttnn"))
os.environ.update(HY41_FAKE_CHUNK_MS="0", HY41_FAKE_CHUNK_MS_PER_1K="0", HY41_FAKE_DECODE_MS="1:0,16:0")
os.environ.update(HY41_FAKE_SWITCH_MS="0", HY41_FAKE_SNAPSHOT_MS="0")

from models.autoports.tencent_hy4_1_flash.serve.fake_backend import FakeBackend, InvariantError
from models.autoports.tencent_hy4_1_flash.tt.generator_vllm import Hy41FlashForCausalLM
from models.autoports.tencent_hy4_1_flash.tt.hf_config import load_text_config

HF = os.environ.get("HF_HOME", "/home/ttuser/bringup-hy41-opus56/hf")
SNAP = glob.glob(f"{HF}/hub/models--tencent--Hy4.1-flash/snapshots/*")[0]
MAX, BLOCK, CHUNK = 16384, 256, 2048


class Driver:
    """Minimal scheduler: contiguous fresh blocks, no reuse unless told."""

    def __init__(self, snapshots="64"):
        os.environ.update(HY41_FAKE_SNAPSHOTS=snapshots, HY41_FAKE_POOL_TOKENS=str(1 << 18))
        text = load_text_config(SNAP)
        plan = FakeBackend.plan(text, 4, MAX, 16)
        self.fake = FakeBackend(None, SNAP, text, plan)
        self.m = Hy41FlashForCausalLM.on_backend(self.fake, plan)
        self.m.allocate_kv_cache((plan.pool_tokens // BLOCK + 17, 1, BLOCK, 512), torch.bfloat16, 42)
        self.m.warmup_model_prefill(None, enable_trace=False)
        self.next_block, self.reqs = 1, {}

    def blocks(self, n):
        self.next_block += n
        return list(range(self.next_block - n, self.next_block))

    def table(self, slots):
        t = torch.zeros(len(slots), MAX // BLOCK, dtype=torch.int32)
        for i, s in enumerate(slots):
            if s in self.reqs:
                b = self.reqs[s].blocks
                t[i, : len(b)] = torch.tensor(b)
        return t

    @staticmethod
    def params(reqs):
        return SimpleNamespace(
            temperature=[r.t if r else 0.0 for r in reqs],
            top_k=[120832] * len(reqs),
            top_p=[1.0] * len(reqs),
            seed=[r.seed if r else None for r in reqs],
        )

    def chunk(self, slot, start, end, final, device=True):
        r = self.reqs[slot]
        out = self.m.prefill_forward(
            tokens=torch.tensor([r.ids[:end]], dtype=torch.int32),
            page_table=self.table([slot]),
            kv_cache=None,
            prompt_lens=np.array([end]),
            start_pos=np.array([start], np.int32),
            empty_slots=[slot],
            prefill_sampling_mask=[final],
            original_prompt_lens=[r.prompt],
            sampling_params=self.params([r]) if device else None,
        )
        return out

    def add(self, slot, ids, start=0, blocks=(), t=0.9, seed=7, device=True, chunk=CHUNK):
        r = SimpleNamespace(ids=list(ids), prompt=len(ids), t=t, seed=seed)
        r.blocks = list(blocks) + self.blocks(-(-(len(ids) + 1024) // BLOCK) - len(blocks))
        self.reqs[slot] = r
        while True:
            end = min(len(ids), (start // chunk + 1) * chunk)
            out = self.chunk(slot, start, end, end == len(ids), device)
            start = end
            if end == len(ids):
                break
        r.ids.append(int(out[0]) if device else int(out[0, 0].argmax()))

    def decode(self, steps, bucket=16, device=True, remap=None, overlap=True):
        slots = sorted(self.reqs)
        assert slots == list(range(len(slots)))
        rows = [self.reqs.get(i) for i in range(bucket)]
        pending = []

        def finish():
            host = pending.pop(0)
            res = self.m.process_decode_output_host(host, is_tokens=device)
            for r, v in zip(rows, res):
                if r:
                    r.ids.append(int(v) if device else int(v[0].argmax()))

        for i in range(steps):
            reload = i == 0 or not device
            stale = i > 0 and device
            tok = torch.tensor([[0 if (r is None or stale) else r.ids[-1]] for r in rows], dtype=torch.int32)
            pos = torch.tensor([-1 if r is None else 0 if stale else len(r.ids) - 1 for r in rows])
            out = self.m.decode_forward(
                tokens=tok,
                start_pos=pos,
                page_table=self.table(range(bucket)),
                kv_cache=None,
                reload_inputs=reload,
                reload_page_table=False,
                reload_sampling_params=reload and device,
                reset_sampling_state=reload and device,
                slot_remap=remap if i == 0 else None,
                sampling_params=self.params(rows) if device else None,
            )
            pending.append(self.m.read_decode_output(out)[0])
            if not overlap or not device or len(pending) == 2:
                finish()
        while pending:
            finish()

    def release(self, slot):
        self.m.release_request(slot)
        return self.reqs.pop(slot)


def prompt(n, seed=0):
    return np.random.default_rng(seed).integers(0, 119000, n).tolist()


@pytest.fixture
def d():
    return Driver()


def solo(ids, steps, **kw):
    d = Driver()
    d.add(0, ids, **kw)
    d.decode(steps)
    return d.reqs[0].ids


def test_async_equals_sync_host_reloads_and_any_batch(d):
    p = prompt(3000)
    ref = solo(p, 40)
    d.add(0, prompt(700, 1), seed=1)
    d.add(1, p)
    d.decode(13)
    d.add(2, prompt(5000, 2), seed=2)
    d.decode(7, overlap=False)
    d.decode(20)
    assert d.reqs[1].ids == ref
    one = Driver()
    one.add(0, p)
    one.decode(40, bucket=1)
    assert one.reqs[0].ids == ref


def test_greedy_is_the_same_on_the_host_path():
    p = prompt(900)
    a = solo(p, 20, t=0.0)
    d = Driver()
    d.add(0, p, t=0.0, device=False)
    d.decode(5, device=False)
    d.decode(10)
    d.decode(5, device=False)
    assert d.reqs[0].ids == a


def test_slot_renumbering_moves_no_state(d):
    refs = [solo(prompt(600 + i, i), 30, seed=i) for i in range(3)]
    for i in range(3):
        d.add(i, prompt(600 + i, i), seed=i)
    d.decode(10)
    d.release(0)
    d.reqs = {0: d.reqs[2], 1: d.reqs[1]}  # the last request moves to the free row
    remap = torch.tensor([2, 1, 0] + list(range(3, 16)), dtype=torch.int32)
    d.decode(20, remap=remap)
    assert d.reqs[0].ids == refs[2] and d.reqs[1].ids == refs[1]
    assert d.release(0).ids == refs[2]


@pytest.mark.parametrize("turn", ["prompt_end", "request_end"])
def test_prefix_hit_equals_cold(d, turn):
    p = prompt(4500)
    d.add(0, p)
    d.decode(300)
    old = d.release(0)
    follow = (p if turn == "prompt_end" else old.ids[:-1]) + prompt(1000, 9)
    n = (len(follow) - 1) // BLOCK * BLOCK
    cached = (len(p) if turn == "prompt_end" else len(old.ids) - 1) // BLOCK * BLOCK
    m = d.m.prefix.clip(follow, min(n, cached))
    assert m == cached
    d.add(0, follow, start=m, blocks=old.blocks[: m // BLOCK])
    d.decode(20)
    assert d.reqs[0].ids == solo(follow, 20)
    assert d.fake.counts["snapshot_loads"] == 1


def test_hit_is_clipped_to_a_snapshot(d):
    p = prompt(9000)
    d.add(0, p)
    assert d.m.prefix.clip(p, 8960) == 8960
    assert d.m.prefix.clip(p, 8704) == 0  # blocks exist, no window there
    other = p[:8000] + prompt(500, 3)
    assert d.m.prefix.clip(other, 7936) == 0


def test_promised_snapshot_survives_pressure():
    d = Driver(snapshots="2")
    p = prompt(1000)
    d.add(0, p)
    old = d.release(0)
    m = d.m.prefix.clip(p + [1, 2, 3], 768)
    assert m == 768
    for i in range(4):
        d.add(0, prompt(1000, 10 + i))
        d.release(0)
    d.add(0, p + [1, 2, 3], start=m, blocks=old.blocks[:3])


def test_seeds_use_all_64_bits_and_only_the_position():
    p = prompt(300)
    a, b, c = (solo(p, 20, seed=s) for s in (5, 5 + (1 << 40), -5))
    assert a != b and a != c and a == solo(p, 20, seed=5, chunk=256)


def test_nothing_continues_a_chunk_that_failed(d):
    """a call that raises in the middle has overwritten part of the window: the same call again must not run on it"""
    p = prompt(1500)
    d.m.prefix.known = lambda digest: False  # no snapshot to restart from either
    seen, real = [], d.fake.prefill

    def fails_once(slot, tokens, start, end, want, sampling):
        seen.append((start, end))
        if len(seen) == 2:
            raise OSError("boards")
        return real(slot, tokens, start, end, want, sampling)

    d.fake.prefill = fails_once
    with pytest.raises(OSError):
        d.add(0, p, chunk=512)
    st = d.m.slots[0]
    assert len(seen) == 2 and st.written == seen[1][0] > 0
    with pytest.raises(RuntimeError, match="seated again"):
        d.chunk(0, *seen[1], final=False)
    assert len(seen) == 2


# ---- the stand-in notices broken rules ----


def broken(d, match):
    return pytest.raises((InvariantError, RuntimeError), match=match)


def test_detects_steady_step_after_prefill(d):
    d.add(0, prompt(300))
    d.decode(3)
    batch = d.m.batch
    d.add(1, prompt(300, 1))
    d.m.batch = batch
    with broken(d, "steady step without resident state"):
        d.fake.decode(SimpleNamespace(bucket=16, want="token", reload=None))


@pytest.mark.parametrize(
    "name", ["foreign_block", "null_block", "shared_write", "ngram", "token", "ring", "snapshot", "position", "order"]
)
def test_detects(d, name):
    f = d.fake
    d.add(0, prompt(1500))
    d.add(1, prompt(1500, 1), seed=1)
    d.decode(4)
    if name == "foreign_block":
        f.table[0, 2] = f.table[1, 2]
        expect = "history changes"
    elif name == "null_block":
        f.table[0, 5] = 0
        expect = "null block"
    elif name == "shared_write":
        f.table[1, 9] = f.table[0, 5]
        expect = "also mapped"
    elif name == "ngram":
        d.m.slots[0].ids[d.m.slots[0].known - 2] += 1
        expect = "n-gram history"
    elif name == "token":
        d.reqs[0].ids[-1] += 1
        d.m.slots[0].ids[d.m.slots[0].known - 1] += 1
        expect = "sampled"
    elif name == "ring":
        f.ring[0, 1200 % 1024]["pos"] += 1
        expect = "ring does not hold"
    elif name == "snapshot":
        f.snaps[0][1]["chain"][-1] += np.uint64(1)
        d.release(0), d.release(1)
        with broken(d, "ring and paged latents disagree"):
            d.add(0, prompt(1500), start=1280, blocks=range(1, 6))
        return
    elif name == "position":
        f.next[0] -= 1
        expect = "slot holds"
    elif name == "order":
        a = f.decode(_step(d))
        b = f.decode(SimpleNamespace(bucket=16, want="token", reload=None))
        f.read_begin(b)
        with broken(d, "out of order"):
            f.read_end(b)
        return
    with broken(d, expect):
        d.decode(2)


def _step(d):
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import DecodeStep

    tok = torch.tensor([[r.ids[-1]] for r in d.reqs.values()] + [[0]] * 14)
    pos = torch.tensor([len(r.ids) - 1 for r in d.reqs.values()] + [-1] * 14)
    reload, _ = d.m._reload(tok, pos, 16, d.params([d.reqs.get(i) for i in range(16)]))
    return DecodeStep(16, "token", reload)


def test_adapter_refuses_undeclared_arguments(d):
    with pytest.raises(TypeError, match="reset_batch"):
        d.m.decode_forward(None, None, None, None, True, False, True, True, reset_batch=True)
