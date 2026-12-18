# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU harness of the served verify chain (no device): the real ``DeepseekV41ForCausalLM._resolve_tail`` / ``_spec_verify`` over fake spec
runners shaped like the served B=16 / B=8 launch (adaptive k 3 / 5, lazy drafts, split tail, sampled rows, accept cap, spec2 rows). Each fake
round records exactly what the device would get (the block, positions, force, sampler config, accept cap, spec2 counts) and returns
deterministic answers, so two code paths can be compared call by call and timed. Used by test_hostloop_chain_cpu.py and the CPU benches.
"""

import time
from types import SimpleNamespace

import torch

from models.demos.blackhole.deepseek_v41_flash.tt import spec_model as SM
from models.demos.blackhole.deepseek_v41_flash.tt import vllm_state as VS
from models.demos.blackhole.deepseek_v41_flash.tt.generator_vllm import DeepseekV41ForCausalLM

BLOCK = 5
VOCAB = 129280


class _Pool:
    dtype = "bf16"

    def __init__(self):
        self.ensured = []

    def release(self, p):
        pass

    def ensure(self, positions, lookahead=128):
        self.ensured.append((positions.clone(), lookahead))
        return False


class FakeModel:
    def __init__(self, B):
        self.B, self.U, self.max_ctx, self.num_pages = B, B // VS.MESH_ROWS, 1 << 20, 100
        self.timing, self.samp, self.tap_n = {}, None, {}
        self.sink = SimpleNamespace(taps=None)
        self.pool = _Pool()
        self.args = SimpleNamespace(vocab_size=VOCAB)


class _H:
    """read-back handle of one mesh row: ``to_torch`` -> [1, 2 * BLOCK * U] int32 (drafts | 16-bit confidences)."""

    def __init__(self, t):
        self.t = t

    def to_torch(self):
        return self.t


class FakeRunner:
    """SpecRunner of one k: ``_round`` records its inputs and answers (a, mm, None) (split tail); ``finish_tail`` parses the recorded pack."""

    def __init__(self, B, k, rows=VS.MESH_ROWS):
        self.B, self.k, self.n, self.rows, self.U = B, k, k + 1, rows, B // rows
        self.dec = SimpleNamespace(cap=object(), keff=None, ctrl=object())
        self.dev_ctrl = None  # (what the device ctrl holds after a prefeed: [B * n, 2] token, position)
        self.pf_params = object()
        self.pf = []  # prefeed events
        self.samp, self.s2, self.split_tail, self.phys, self.conf = object(), object(), True, None, None
        self.sample_cfg = self.grammar_packed = self.spec2_nv = self.accept_cap = None
        self.calls = []
        self._tail = None

    def bucket_for(self, pos):
        return 0

    finish_tail = SM.SpecRunner.finish_tail  # (the real parse; callers stub ttnn.event_synchronize)

    # ---- the prefeed side of a SpecRunner (DSV41_HOSTLOOP_PREFEED): the device ctrl is simulated with hostloop.prefeed_ref ----
    def pf_ready(self):
        return True

    def pf_upload(self, X, base, params, src_pack, U_src, src_runner=None):
        from models.demos.blackhole.deepseek_v41_flash.tt import hostloop as HLP

        n, U = self.n, self.U
        pos = (base.reshape(self.B, 1) + torch.arange(n).reshape(1, n)).reshape(-1)
        rows = []
        for r in range(self.rows):
            c = torch.zeros(U * n, 32, dtype=torch.int32)
            c[:, 0] = X[r * U : (r + 1) * U].reshape(-1).to(torch.int32)
            c[:, 1] = pos[r * U * n : (r + 1) * U * n].to(torch.int32)
            rows.append(HLP.prefeed_ref(c, src_pack[r], params[r * U : (r + 1) * U], n, U_src)[:, :2])
        self.dev_ctrl = torch.cat(rows)
        self.pf.append(("upload", int(n)))

    def pf_start(self, base, sampled, allow_tail=False):
        self.pf.append(("start", bool(sampled), bool(allow_tail)))
        self._started = True
        self._part0_done = True
        return True

    def _round(self, X, base, force=None, lazy_tail=False):
        prefed = self.__dict__.pop("_prefed", False)
        started = self.__dict__.pop("_started", False)
        p0 = self.__dict__.pop("_part0_done", False)
        dev_match = None
        if prefed:
            pos = (base.reshape(self.B, 1) + torch.arange(self.n).reshape(1, self.n)).reshape(-1).to(torch.int32)
            dev_match = (
                self.dev_ctrl is not None
                and torch.equal(self.dev_ctrl[:, 0], X.reshape(-1).to(torch.int32))
                and torch.equal(self.dev_ctrl[:, 1], pos)
            )
        self.dev_ctrl = None
        c = self.sample_cfg
        cfg = None
        if c is not None:
            g = c["gens"]
            cfg = (
                list(c["temperature"]),
                list(c["top_k"]),
                list(c["top_p"]),
                [id(x) for x in g] if isinstance(g, list) else id(g),
            )
        self.calls.append(
            dict(
                t=time.perf_counter(),
                X=X.clone(),
                base=base.clone(),
                force=None if force is None else force.clone(),
                cfg=cfg,
                cap=None if self.accept_cap is None else self.accept_cap.clone(),
                nv=None if self.spec2_nv is None else self.spec2_nv.clone(),
                gp=self.grammar_packed,
                prefed=prefed,
                started=started,
                p0=p0,
                dev_match=dev_match,
            )
        )
        g = torch.Generator().manual_seed(int(X.sum()) % 100003)
        a = torch.randint(0, VOCAB, (self.B, self.n), generator=g)
        mm = torch.randint(0, self.n, (self.B,), generator=g)
        d = torch.randint(0, VOCAB, (self.B, BLOCK), generator=g)
        q = torch.randint(0, 65536, (self.B, BLOCK), generator=g)
        # the device pack of B2 per mesh row: drafts [BLOCK, U] block-index-major, then the confidences the same way
        dd = d.reshape(self.rows, self.U, BLOCK).permute(0, 2, 1).reshape(self.rows, -1)
        qq = q.reshape(self.rows, self.U, BLOCK).permute(0, 2, 1).reshape(self.rows, -1)
        pk = torch.cat([dd, qq], dim=1).to(torch.int32)
        self._tail_pack = [pk[r : r + 1].clone() for r in range(self.rows)]
        self._tail = ([_H(x) for x in self._tail_pack], object())
        return a, mm, None


class FakeAdapt:
    """AdaptiveVerify stand-in: runners of k = 3 and 5; ``choose`` from the confidences (deterministic), ``note_round`` records."""

    def __init__(self, B):
        self.runners = {3: FakeRunner(B, 3), 5: FakeRunner(B, 5)}
        self.ks = [3, 5]
        self.k, self.n = 5, 6
        self.k_hist = {}
        self.noted = []
        self.ad = SimpleNamespace(times={3: 30.0, 5: 36.0})

    def all_runners(self):
        return [self.runners[k] for k in self.ks]

    def runner_for(self, nv_max):
        k = next((q for q in self.ks if q >= nv_max), self.ks[-1]) if nv_max > 0 else self.ks[0]
        return k, self.runners[k]

    def choose(self, conf, active, max_pos=None, bucket=None):
        S = torch.cumprod(conf.clamp(1e-4, 1 - 1e-4), dim=1).mean(0)
        e3, e5 = 1.0 + float(S[:3].sum()), 1.0 + float(S[:5].sum())
        return 5 if e5 / 36.0 > e3 / 30.0 else 3

    def note_round(self, k, ms, bucket=None):
        self.noted.append(k)


def make_gen(B=16, W=None):
    """The adapter over the fakes, every logical slot live (W plugin rows = B), drafter state current, lazy drafts on."""
    m = FakeModel(B)
    ad = FakeAdapt(B)
    W = W or B
    gen = DeepseekV41ForCausalLM(
        SimpleNamespace(m=m, spec=ad, prefill_chunk=None, auto_chunk=lambda n: 256), W, 1 << 20
    )
    gen.lazy_draft = True
    for i in range(W):
        gen.slots.live.add(gen.slots.phys[i])
    gen.spec_has[:] = True
    gen.spec_ok[:] = True
    return gen, ad


def sampling(W, seed=0, greedy_rows=()):
    g = torch.Generator().manual_seed(seed)
    t = [0.0 if i in greedy_rows else float(0.3 + 0.7 * torch.rand(1, generator=g)) for i in range(W)]
    return SimpleNamespace(temperature=t, top_k=[20] * W, top_p=[0.95] * W, seed=[None] * W)


def one_round(gen, ad, pos, rng, kk=None, sp=None, cut=()):
    """One plugin step against the adapter: the lazy offer of the last round's drafts, then the verify (placeholder drafts, K = 5 columns).
    ``pos``: [W] committed positions (advanced in place by the accepted count); ``cut``: rows whose offer the scheduler cut to 2 drafts.
    """
    W = pos.shape[0]
    K = ad.k
    gen._lazy_users = {gen.slots.phys[i] for i in range(W)}
    gen._lazy_offer = sorted(gen._lazy_users)
    if kk is not None:
        gen._lazy_offer = None
        gen._lazy_kk = kk
    tokens = torch.zeros(W, K + 1, dtype=torch.int32)
    tokens[:, 0] = torch.randint(0, VOCAB, (W,), generator=rng, dtype=torch.int32)
    start = (pos.reshape(W, 1) + torch.arange(K + 1).reshape(1, K + 1)).to(torch.long)
    nv = torch.full((W,), K, dtype=torch.int32)
    for i in cut:
        nv[i] = 2
    return gen.decode_forward(
        tokens,
        start,
        num_valid_drafts=nv,
        accepted_counts=torch.ones(W, dtype=torch.int32),
        spec_mode="argmax_ids",
        sampling_params=sp,
    )
