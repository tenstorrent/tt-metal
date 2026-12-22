# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One DeepSeek-V4.1-Flash decoder layer (decode), mirroring ``Block.forward`` of the checkpoint's model.py.

    residual = x
    attn_pre, attn_post, attn_comb = mixes(x)           # attention-side mHC coefficients, from the stream x
    h = collapse(x, pre_in)                              # pre_in = the PREVIOUS layer's ffn `pre`
    x = expand(attn(attn_norm(h)), residual, attn_post, attn_comb)
    residual = x
    ffn_pre, ffn_post, ffn_comb = mixes(x)
    h = collapse(x, attn_pre)                            # note: attn_pre, produced above
    x = expand(ffn(ffn_norm(h)), residual, ffn_post, ffn_comb)
    return x, ffn_pre

Streams are fp32 [1, 1, T, 4*5120] (tokens sharded over mesh rows, replicated over columns); sub-blocks run in
bf16 and return replicated [1, 1, T, 5120].
"""

import os
import time

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as _CD
from models.demos.blackhole.deepseek_v41_flash.tt import dram_levers as _DL
from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as _FT
from models.demos.blackhole.deepseek_v41_flash.tt import mhc_collapse as _MC
from models.demos.blackhole.deepseek_v41_flash.tt import mhc_stream_pool
from models.demos.blackhole.deepseek_v41_flash.tt import ovl_pf as _OVL
from models.demos.blackhole.deepseek_v41_flash.tt.mhc import DSV41MHC, _flag, _odd_t, _pad_rows, _slice_rows
from models.demos.blackhole.deepseek_v41_flash.tt.moe_block import DSV41MoEBlock
from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_v2 import (
    DSV41SharedExpertV2 as DSV41SharedExpert,  # 155 -> 112 us/layer (tuned 1D mcast configs)
)

if os.environ.get("DSV41_KF_TAIL_L1PROBE"):  # diagnostics: per-program L1 budget (tt/kft_l1probe.py)
    from models.demos.blackhole.deepseek_v41_flash.tt import kft_l1probe  # noqa: F401

_STREAM_BF16 = os.environ.get("DSV41_STREAM_BF16") == "1"
_TLOG = os.environ.get("DSV41_MHC_TLOG") == "1"
_TLOG_SEEN = set()
_X2LITE = (
    os.environ.get("DSV41_MHC_X2LITE", "0") == "1"
)  # default OFF: the attention-side expand writes only rows 0..3 of x2 (see mhc_expand2 lite)


def _kft_front_job(mhc, x):
    """DSV41_KF_TAIL_FPF: the prefetch job of the mHC front that follows this call_post, or None"""
    from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf

    return kft_fpf.front_job(mhc, int(x.shape[0])) if kft_fpf.enabled() else None


def _kft_release(md, kind):
    from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf

    kft_fpf.release(md, kind)


def _rnd_bf16(t):
    return ttnn.typecast(ttnn.typecast(t, ttnn.bfloat16), ttnn.float32)


class DSV41Layer:
    mhc_pool_tag = "main"  # mHC stream pool chain (mhc_stream_pool): the drafter's layers set "mtp" so a drafter stage never shares a buffer with the main chain

    def __init__(
        self,
        mesh_device,
        mesh_config,
        ccl,
        attention,
        norms,
        mhc_params,
        moe_weights,
        gate_bias_shift,
        users_per_row=4,
        eps=1e-20,
        moe_buffers=None,
        expert_state=None,
    ):
        self.mesh_device, self.mesh_config, self.ccl = mesh_device, mesh_config, ccl
        self.T = users_per_row
        _d = lambda tag: self._l1_diag(tag)
        _d("layer init start")
        self._bt("layer init start")
        self.eps = eps
        self.debug = None  # set to a dict to capture sub-block outputs (error-budget tests)
        self.attention = attention
        _d("before mhc")
        self._bt("(attention built before this)")
        self.mhc_attn = DSV41MHC(mesh_device, *mhc_params["attn"])
        self.mhc_ffn = DSV41MHC(mesh_device, *mhc_params["ffn"])
        _d("after mhc x2")
        self._bt("mhc x2")
        from models.demos.blackhole.deepseek_v41_flash.tt.moe_block import set_rs_ccl

        set_rs_ccl(ccl)  # DSV41_MOE_RS_MIN=1: the MoE reduce_scatter uses the lean semaphores of this CCLManager
        self.moe = DSV41MoEBlock(
            mesh_device,
            moe_weights,
            topology=ttnn.Topology.Linear,
            batch_per_device=users_per_row,
            gate_bias_shift=gate_bias_shift,
            buffers=moe_buffers,
            expert_state=expert_state,
        )
        if (
            expert_state is None
            and os.environ.get("DSV41_MOE_RC", "0") not in ("", "0")
            and moe_weights.get("cache_dir")
        ):
            from models.demos.blackhole.deepseek_v41_flash.tt import moe_rc

            moe_rc.install(self.moe, moe_weights["cache_dir"])  # 12 + R expert slots, before the warmup compiles
        # norm weights as fp32 tile rows [1, 1, 1, D]: the norm is composed from small ops (see _norm)
        _d("after moe block (gate+experts+buffers)")
        self._bt("moe block (gate+experts)")
        self.moe.warmup()  # before anything else touches L1: see DSV41MoEBlock.warmup
        _d("after moe warmup")
        self._bt("moe warmup (compile pass)")
        sid = next(iter(moe_weights["shared_w0"]))
        if (
            os.environ.get("DSV41_SHARED", "v2") == "v1"
        ):  # accuracy study: the simple v1 shared expert, optionally bf16 weights
            from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert import DSV41SharedExpert as _V1

            self.shared = _V1(
                mesh_device,
                moe_weights["shared_w0"][sid],
                moe_weights["shared_w1"][sid],
                moe_weights["shared_w2"][sid],
                dtype=ttnn.bfloat16 if os.environ.get("DSV41_SHARED_DT", "bfp8") == "bf16" else ttnn.bfloat8_b,
            )
        else:
            self.shared = DSV41SharedExpert(
                mesh_device, moe_weights["shared_w0"][sid], moe_weights["shared_w1"][sid], moe_weights["shared_w2"][sid]
            )
        # DSV41_SHARED_EXPERT_TP=1 (default off): decode / spec-verify run the shared expert split over the 8 mesh columns (tt/shared_expert_tp.py), its
        # partial folded into the routed partial before the MoE reduce_scatter. Built from the same host tensors as the replicated one (no weight cache involved);
        # the replicated copy stays (prefill and the T >= 32 chunked path use it).
        self.shared_tp = None
        if os.environ.get("DSV41_SHARED_EXPERT_TP", "0") == "1" and os.environ.get("DSV41_SHARED", "v2") != "v1":
            from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_tp import DSV41SharedExpertColTP

            self.shared_tp = DSV41SharedExpertColTP(
                mesh_device, moe_weights["shared_w0"][sid], moe_weights["shared_w1"][sid], moe_weights["shared_w2"][sid]
            )
        # DSV41_SKINNY_ARM=1 / DSV41_SKINNY_SHARED=1 (init): build the bank-sharded shared-expert chain weights (tt/skinny_shared.py); DSV41_SKINNY_SHARED=1 at call time uses it (replaces linear, slice, slice, multiply, linear)
        self.skin_sh = None
        if (
            self.shared_tp is not None
            and (os.environ.get("DSV41_SKINNY_ARM") == "1" or os.environ.get("DSV41_SKINNY_SHARED") == "1")
            and _DL.want_skinny_shared_copy(users_per_row)
        ):  # DSV41_COPY_GUARD=1 (tt/dram_levers.py)
            from models.demos.blackhole.deepseek_v41_flash.tt.skinny_shared import SkinnyShared

            self.skin_sh = SkinnyShared(
                mesh_device, moe_weights["shared_w0"][sid], moe_weights["shared_w1"][sid], moe_weights["shared_w2"][sid]
            )
        up = lambda t: ttnn.from_torch(
            t.reshape(1, 1, 1, -1).float(),
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self.attn_norm_w, self.ffn_norm_w = up(norms["attn_norm"]), up(norms["ffn_norm"])
        self._bt("shared expert + norms")

    def _bt(
        self, tag
    ):  # DSV41_BUILD_PROFILE=1: wall time since the previous mark (device synchronised) while building a layer
        import os as _os

        if _os.environ.get("DSV41_BUILD_PROFILE") == "1":
            ttnn.synchronize_device(self.mesh_device)
            now = time.perf_counter()
            print(f"BUILDT {tag:34s} {now - getattr(self, '_bt_last', now):6.2f} s", flush=True)
            self._bt_last = time.perf_counter()

    def _l1_diag(self, tag):
        import os

        if os.environ.get("DSV41_L1_DIAG") == "1":
            ttnn.synchronize_device(self.mesh_device)
            mv = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.L1)
            print(f"L1BUILD {tag:42s} allocated/bank {mv.total_bytes_allocated_per_bank:8d}", flush=True)

    def _kft_router_job(self, T, forced_routing):
        """DSV41_KF_TAIL_RPF: the prefetch job of this layer's router (router + shared expert as one program, see the MoE part of
        ``forward``), or None when that program will not run"""
        from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf

        if forced_routing is not None:
            return None
        tp = getattr(self, "shared_tp", None)
        if (
            kft_fpf.rpfs_enabled()
            and tp is not None
            and getattr(self.moe, "can_fold", lambda: False)()
            and not self._rs_merged(T)
            and 8 < T <= 16
        ):  # DSV41_FZTAIL_RPFS: the router runs alone (tensor-parallel shared expert first), inside the MoE block
            return kft_fpf.router_job(getattr(self.moe, "gate", None), T, standalone=True)
        if (
            16 < T <= 24
            and tp is not None
            and getattr(self.moe, "can_fold", lambda: False)()
            and hasattr(getattr(self.moe, "gate", None), "rpf24_job")
        ):  # DSV41_RFL_RPF24: the T 17..24 router (alone, after the tensor-parallel shared expert) takes the prefetch too
            return self.moe.gate.rpf24_job(T)
        if not kft_fpf.rpf_enabled():
            return None
        if tp is None or getattr(self, "skin_sh", None) is None or not getattr(self.moe, "can_fold", lambda: False)():
            return None
        if os.environ.get("DSV41_SKINNY_SHARED") != "1" or os.environ.get("DSV41_SKINNY_HC") == "1":
            return None
        if T > (16 if os.environ.get("DSV41_SKINNY_SHARED_T16", "0") == "1" else 8):
            return None
        return kft_fpf.router_job(getattr(self.moe, "gate", None), T)

    def _rs_merged(self, T):
        """the router and the shared expert run as one program (tt/router_shared.py) at T rows"""
        return (
            getattr(self, "skin_sh", None) is not None
            and os.environ.get("DSV41_SKINNY_SHARED") == "1"
            and T <= (16 if os.environ.get("DSV41_SKINNY_SHARED_T16", "0") == "1" else 8)
        )

    def _norm(self, h32, w):
        """RMSNorm over the last dim, composed from small ops. The fused ``ttnn.rms_norm`` kernel statically
        reserves ~1 MB of L1 per core for a 5120-wide row; a persistent L1 buffer left in the middle of L1 by the
        MoE decode ops (owned by cached programs) then makes it fail on the second forward call.
        Like the reference: round the input to bf16, normalise in fp32, return bf16."""
        if os.environ.get("DSV41_FUSED_NORM", "1") == "1":
            return ttnn.rms_norm(ttnn.typecast(h32, ttnn.bfloat16), epsilon=self.eps, weight=w)
        x = ttnn.typecast(ttnn.typecast(h32, ttnn.bfloat16), ttnn.float32)
        ms = ttnn.mean(ttnn.multiply(x, x), dim=-1, keepdim=True)
        y = ttnn.multiply(ttnn.multiply(x, ttnn.rsqrt(ttnn.add(ms, self.eps))), w)
        return ttnn.typecast(y, ttnn.bfloat16)

    def _to_tok(self, t):  # [1,1,T,D] <-> [T,1,1,D]
        return ttnn.reshape(t, [self.T, 1, 1, t.shape[-1]])

    def _to_row(self, t):
        return ttnn.reshape(t, [1, 1, self.T, t.shape[-1]])

    def forward_chunks(self, xs, pres, st):
        """Row-chunked layer for T > 32 token rows (spec verify at U*(1+k) > 32 rows per mesh row, DSV41_SPEC_ROWS=1): the mHC kernels / shared expert take <= 32 rows,
        so the residual streams are kept as a LIST of <= 32-row chunks (xs[c] [Tc,1,4,D] fp32, pres[c] [Tc,1,1,4]); attention and the MoE see the concatenated
        [1,1,T,D] rows (state is per user, rows are independent), the shared expert and every mHC op run per chunk. -> (xs, ffn_pres).
        """
        n = len(xs)
        rows = [int(x.shape[0]) for x in xs]
        offs = [sum(rows[:i]) for i in range(n)]
        sl = lambda t, c: ttnn.slice(t, [0, 0, offs[c], 0], [1, 1, offs[c] + rows[c], t.shape[3]])
        mix = [self.mhc_attn.mixes(x) for x in xs]
        hs = [self.mhc_attn.collapse_norm(xs[c], pres[c], self.attn_norm_w, self.eps) for c in range(n)]
        h = ttnn.concat(hs, dim=2)
        a = self.attention.forward(h, st)  # [1,1,T,D] bf16
        x2s, fmix = [], []
        for c in range(n):
            x2, fm = self.mhc_attn.expand_mixes(sl(a, c), xs[c], mix[c][1], mix[c][2], None, self.mhc_ffn)
            x2s.append(x2)
            fmix.append(fm)
        hh = [
            self.mhc_ffn.collapse_norm_rm(x2s[c], mix[c][0], self.ffn_norm_w, self.eps) for c in range(n)
        ]  # (h [1,1,Tc,D], h_tok [Tc,1,1,D])
        h = ttnn.concat([t[0] for t in hh], dim=2)
        h_tok = ttnn.concat([t[1] for t in hh], dim=0)
        m = self.moe.forward(h, h_tok, None)
        m = self.mesh_config.allgather(
            m, self.ccl, axis=1, dim=3, **({"lean_ag": True} if getattr(self.mesh_config, "_dsv41_lean", False) else {})
        )
        outs = []
        for c in range(n):
            sh = self.shared.forward(hh[c][0])
            x3 = self.mhc_ffn.expand(sl(m, c), x2s[c], fmix[c][1], fmix[c][2], sh)
            outs.append(ttnn.to_memory_config(x3, ttnn.DRAM_MEMORY_CONFIG))
        return outs, [ttnn.to_memory_config(f[0], ttnn.DRAM_MEMORY_CONFIG) for f in fmix]

    def forward(self, x, pre_in, st, profile=None, forced_routing=None):
        """x [T,1,4,D] fp32, pre_in [T,1,1,4] fp32, st: attention step inputs -> (x_new, ffn_pre).

        ``profile``: optional dict; when given, every section is bracketed by a device sync and its wall time (s)
        accumulated under its name (this serialises the host, so the sum is an upper bound of the eager latency).
        """
        T = self.T
        t0 = [time.perf_counter()]
        _ffn_outs = (
            None  # DSV41_KF_TAIL_FPF / _RPF: the FFN front's outputs, allocated before the call_post's prefetch buffers
        )

        def mark(name):
            if profile is not None:
                ttnn.synchronize_device(self.mesh_device)
                t1 = time.perf_counter()
                profile[name] = profile.get(name, 0.0) + (t1 - t0[0])
                if profile.get("_l1_trace") is not None:  # debug: L1 allocator state after each section
                    mv = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.L1)
                    profile["_l1_trace"].append(
                        (name, mv.total_bytes_allocated_per_bank, mv.largest_contiguous_bytes_free_per_bank)
                        + (
                            (
                                ttnn.get_memory_view(
                                    self.mesh_device, ttnn.BufferType.DRAM
                                ).total_bytes_allocated_per_bank,
                            )
                            if profile.get("_dram")
                            else ()
                        )
                    )
                t0[0] = time.perf_counter()

        # T = 5..7 (the B=4 spec drafter's 5 rows per user) runs the T=8 mHC kernels. Pad the stream ONCE here
        # instead of letting every mhc entry point pad its own operands again: six [T,1,4,D] fp32 pads (plus their
        # FillPads) per layer become one, and the mixes coefficients stay 8-row so expand needs no pad either.
        # Branch taken only on this decode path: _odd_t(T) is None for T in (4, 8, 16, 32) and for DSV41_MHC_PAD8=0,
        # where P*/S* are the identity and every call below is exactly the previous code.
        # The drafter keeps its stream ALREADY padded (x / pre_in [Tp,1,..] on entry, same on exit): no pad on entry, no slice on exit, between its 3 stages.
        sbf = _STREAM_BF16 or getattr(
            self, "stream_bf16", False
        )  # per-layer switch (the drafter stages: DSV41_DRAFT_STREAM_BF16=1)
        kept = (not sbf) and _odd_t(T) is not None and int(x.shape[0]) == _odd_t(T)
        Tp = None if (sbf or (int(x.shape[0]) != T and not kept)) else _odd_t(T)
        if Tp:
            P0 = lambda t: _pad_rows(t, T, Tp, 0)  # noqa: E731
            P2 = lambda t: _pad_rows(t, T, Tp, 2)  # noqa: E731
            S0 = lambda t: _slice_rows(t, T, 0)  # noqa: E731
            S2 = lambda t: _slice_rows(t, T, 2)  # noqa: E731
        else:
            P0 = P2 = S0 = S2 = lambda t: t  # noqa: E731
        xp, prep = (x, pre_in) if kept else (P0(x), P0(pre_in))
        S0o = (lambda t: t) if kept else S0  # stream outputs

        fuse_pre = (not sbf) and self.mhc_attn.pre_fused_ok(
            int(xp.shape[0])
        )  # L02: mixes + collapse + norm of a sub-block in ONE program
        if (
            _TLOG
        ):  # diagnostic (default off): one line per distinct (layer class, T, stream rows, fused?) seen while tracing
            _k = (type(self).__name__, T, int(x.shape[0]), int(xp.shape[0]), bool(fuse_pre))
            if _k not in _TLOG_SEEN:
                _TLOG_SEEN.add(_k)
                print(
                    f"MHC_TLOG layer={type(self).__name__} T={_k[1]} x_rows={_k[2]} mhc_rows={_k[3]} fused_front={_k[4]}",
                    flush=True,
                )
        if fuse_pre:
            (attn_pre, attn_post, attn_comb), h = self.mhc_attn.mixes_collapse(
                xp, prep, self.attn_norm_w, self.eps, defer=_CD.enabled(int(xp.shape[0]))
            )
            mark("mhc_attn_mixes+collapse+norm")
            _kft_release(self.mesh_device, "front")
        else:
            attn_pre, attn_post, attn_comb = self.mhc_attn.mixes(xp)
            mark("mhc_attn_mixes")
            h = S2(
                self.mhc_attn.collapse_norm(xp, prep, self.attn_norm_w, self.eps)
            )  # fused collapse + RMSNorm -> bf16 [1,1,T,D]
            mark("mhc_attn_collapse+norm")
        _ft_on = (
            (not sbf)
            and (self.mhc_pool_tag == "main" or os.environ.get("DSV41_FUSE_TAIL_DRAFT", "0") == "1")
            and _FT.applies(self.mesh_device, T)
            and int(xp.shape[0]) in _FT.supported_T()
            and (_flag("DSV41_MHC_EXPAND_VALID") or _flag("DSV41_MHC_LANEPAR"))
            and _flag("DSV41_MHC_EXPAND_V2", "1")
        )
        if _ft_on:
            self.attention._ft_defer = True
        _ovl = None
        if _ft_on and fuse_pre and _OVL.enabled() and _OVL.warm((id(self), T)):
            # DSV41_OVL_PFHOST: the attention-side call_post's prefetch jobs go to the attention front's idle cores (tt/ovl_pf.py);
            # the FFN front's L1 outputs first, above the buffers the front allocates (as for the call_post below)
            _ovl = [_kft_front_job(self.mhc_ffn, xp), self._kft_router_job(T, forced_routing)]
            if any(j is not None for j in _ovl):
                from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import front_l1_outputs

                _ffn_outs = front_l1_outputs(self.mesh_device, int(xp.shape[0]), int(xp.shape[3]), True)
                if (
                    os.environ.get("DSV41_RFL_OVLRPFS", "0") == "1"
                    and _ovl[1] is not None
                    and _ovl[1].get("standalone")
                ):
                    # DSV41_RFL_OVLRPFS (default off): the standalone router (DSV41_FZTAIL_RPFS, T 9..16) takes its prefetched
                    # weights only with outputs allocated ahead (as the non-OVL branch below does); without them the hosted
                    # router job was released unread and the router read DRAM (t5_b16k3: _dspo 26.4 -> 34.2 us)
                    from models.demos.blackhole.deepseek_v41_flash.tt import router_mm as _RM

                    _g = self.moe.gate
                    _g._fzt_outs = _RM.router_outputs(self.mesh_device, T, _g.k)
                _OVL.post(self.mesh_device, _ovl)
            else:
                _ovl = None
        a = self.attention.forward(h, st)  # [1,1,T,D] bf16, replicated (a FusedPartial with DSV41_FUSE_TAIL)
        _CD.flush(self.mesh_device)  # attn_comb complete (a no-op when attn_front took the deferred Sinkhorn)
        mark("attention")
        if _ovl is not None and not isinstance(a, _FT.FusedPartial):
            # no call_post follows: a partly read buffer is freed, a fully read one stays armed
            _OVL.drop(self.mesh_device)
            _ovl = None
        _MC.WANT = (
            getattr(self, "skin_sh", None) is not None
            and os.environ.get("DSV41_SKINNY_SHARED") == "1"
            and os.environ.get("DSV41_SKINNY_HC") == "1"
        )
        # a: bf16 [1,1,T,D], consumed as is; expand + the FFN-side mixes are one program with DSV41_MHC_EP=1
        if isinstance(
            a, _FT.FusedPartial
        ):  # DSV41_FUSE_TAIL: all-reduce + attention-side mHC post in ONE program (tt/fuse_tail_ar.py)
            self.attention._ft_defer = False
            _buf = mhc_stream_pool.get(self.mesh_device, T, int(xp.shape[3]), self.mhc_pool_tag, "attn")
            _pf = (
                _OVL.collect(self.mesh_device, _ovl)
                if _ovl is not None
                else [_kft_front_job(self.mhc_ffn if fuse_pre else None, xp), self._kft_router_job(T, forced_routing)]
            )
            if fuse_pre and _ovl is None and any(j is not None for j in _pf):
                # DSV41_KF_TAIL_FPF / _RPF: the FFN front's L1 outputs first, above the transient prefetch buffers the call_post allocates;
                # allocated under them they would push the moe_compute output shard down by the buffers' size (mhc_pre.front_l1_outputs)
                from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import front_l1_outputs

                _ffn_outs = front_l1_outputs(self.mesh_device, int(xp.shape[0]), int(xp.shape[3]), True)
                if _pf[1] is not None and _pf[1].get("standalone"):
                    # DSV41_FZTAIL_RPFS: the router's L1 outputs too, under h / rm as without the prefetch (tt/router.py takes them)
                    from models.demos.blackhole.deepseek_v41_flash.tt import router_mm as _RM

                    _g = self.moe.gate
                    _g._fzt_outs = _RM.router_outputs(self.mesh_device, T, _g.k)
            x2 = _FT.shared(self.mesh_device).call_post(a.part, xp, attn_comb, attn_post, _buf, pf=_pf)
            if _ovl is not None:
                _OVL.settle(self.mesh_device, _pf)
            ttnn.deallocate(a.part)
            fused = None
            if not fuse_pre:
                ffn_pre, ffn_post, ffn_comb = self.mhc_ffn.mixes(x2)
        elif sbf:  # accuracy study: round the stream to bf16 at every hc_post like the bf16 reference / GPU model
            x2 = _rnd_bf16(self.mhc_attn.expand(a, xp, attn_post, attn_comb, None))
            ffn_pre, ffn_post, ffn_comb = self.mhc_ffn.mixes(x2)
        elif fuse_pre:
            # DSV41_MHC_LANEPAR=1: the attention-side expand and the FFN-side mixes + collapse + norm are ONE program (mhc_lane); None = not applicable
            fused = self.mhc_ffn.expand_front(
                P2(a), xp, attn_post, attn_comb, attn_pre, self.ffn_norm_w, self.eps, pool=(self.mhc_pool_tag, "attn")
            )
            if fused is not None:
                x2 = fused[0]
            else:
                # DSV41_MHC_X2LITE=1: x2 only feeds the FFN-side mHC kernels (rows 0..3 read with 256 B reads): write just those rows
                # (superseded by the valid-row write when DSV41_MHC_EXPAND_VALID=1 and the pooled buffer applies)
                x2 = self.mhc_attn.expand(
                    P2(a),
                    xp,
                    attn_post,
                    attn_comb,
                    None,
                    lite=_X2LITE or getattr(self, "x2lite", False),
                    pool=(self.mhc_pool_tag, "attn"),
                )
        else:
            x2, (ffn_pre, ffn_post, ffn_comb) = self.mhc_attn.expand_mixes(
                P2(a), xp, attn_post, attn_comb, None, self.mhc_ffn, pool=(self.mhc_pool_tag, "attn")
            )
        mark("mhc_attn_expand+ffn_mixes")
        if fuse_pre and fused is not None:
            (ffn_pre, ffn_post, ffn_comb), h, h_tok = fused[1], fused[2], fused[3]
        elif fuse_pre:
            (ffn_pre, ffn_post, ffn_comb), h, h_tok = self.mhc_ffn.mixes_collapse(
                x2,
                attn_pre,
                self.ffn_norm_w,
                self.eps,
                emit_rm=True,
                defer=_CD.enabled(int(x2.shape[0])),
                outs=_ffn_outs,
            )
            _ffn_outs = None
        else:
            h, h_tok = self.mhc_ffn.collapse_norm_rm(
                x2, attn_pre, self.ffn_norm_w, self.eps
            )  # h [1,1,Tp,D] bf16, h_tok [Tp,1,1,D] bf16 row-major
            h, h_tok = S2(h), S0(h_tok)
        mark("mhc_ffn_collapse+norm")
        _kft_release(self.mesh_device, "front")
        _MC.WANT = False
        tp = getattr(self, "shared_tp", None)
        _gate = getattr(self.moe, "gate", None)
        if (
            _gate is not None
            and os.environ.get("DSV41_RFL_IDLEMASK", "0") == "1"
            and isinstance(st, dict)
            and st.get("pos") is not None
        ):
            # DSV41_RFL_IDLEMASK: the router remaps the rows of idle users (router.DSV41Gate.idle_arg)
            _gate._idle = (st["pos"], int(getattr(self.attention, "nq", 0) or getattr(self.attention, "n", 0) or 1))
        use_tp = tp is not None and getattr(self.moe, "can_fold", lambda: False)() and h.shape[2] < 32
        if use_tp:
            if (
                getattr(self, "skin_sh", None) is not None
                and os.environ.get("DSV41_SKINNY_SHARED") == "1"
                and int(h.shape[2]) <= (16 if os.environ.get("DSV41_SKINNY_SHARED_T16", "0") == "1" else 8)
            ):  # DSV41_SKINNY_SHARED_T16=1 (call time): 9..16 rows take the bank kernel too (two row tiles), else the TP path
                hcm = (
                    _MC.LAST_COMPACT
                )  # compact copy of h written by the collapse+norm program (DSV41_SKINNY_HC=1), freed right after this consumer
                rs = None
                shmoe = False
                if hcm is None and forced_routing is None and os.environ.get("DSV41_ROUTER_SHARED", "0") == "1":
                    from models.demos.blackhole.deepseek_v41_flash.tt import ovl_shmoe as _SHM
                    from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as _RS

                    shmoe = _SHM.enabled(
                        int(h.shape[2])
                    )  # DSV41_OVL_SHMOE: the router alone; the shared expert inside moe_compute
                    rs = _RS.run(
                        getattr(self.moe, "gate", None),
                        self.skin_sh,
                        h,
                        int(h.shape[2]),
                        shared=not shmoe,
                        # DSV41_FZTAIL_DSPO: the MoE dispatch joins the router + shared-expert program (not with SHMOE: there the shared expert is not in this program)
                        dspo=(self.moe.decode, h_tok)
                        if (not shmoe) and _RS.dspo_enabled() and hasattr(self.moe, "decode")
                        else None,
                    )
                if rs is not None and shmoe:
                    forced_routing = rs[1]
                    part = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([1, 1, 32, 5120]),
                        ttnn.bfloat16,
                        ttnn.TILE_LAYOUT,
                        self.mesh_device,
                        ttnn.DRAM_MEMORY_CONFIG,
                    )
                    _SHM.post(self.mesh_device, self.skin_sh, h, int(h.shape[2]), part)
                elif rs is not None:
                    part, forced_routing = rs
                else:
                    part = self.skin_sh(hcm if hcm is not None else h, int(h.shape[2]))
                if hcm is not None:
                    ttnn.deallocate(hcm)
                    _MC.LAST_COMPACT = None
            else:
                ffn = getattr(self, "fzd_ffn_front", None)  # (DraftLayer, DSV41_FZD_FFN)
                part = ffn(h) if ffn is not None and forced_routing is None else None
                if part is None:
                    part = tp.forward(h)
                if (
                    8 < int(h.shape[2]) <= (24 if os.environ.get("DSV41_RFL_DSPO24", "0") == "1" else 16)
                    and forced_routing is None
                    and hasattr(self.moe, "decode")
                    and getattr(self.moe, "gate", None) is not None
                ):
                    from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as _RS

                    if _RS.dspo_enabled():
                        # DSV41_FZTAIL_DSPO at T 9..16: the router (run next, alone) takes the MoE dispatch into its program
                        self.moe.gate._fzt_dspo = (self.moe.decode, h_tok)
            # this column's slice of the shared expert; summed with the routed partial by the MoE reduce_scatter
            mark("shared_expert_tp")
            _ft_moe = (
                (not sbf)
                and (self.mhc_pool_tag == "main" or os.environ.get("DSV41_FUSE_TAIL_DRAFT", "0") == "1")
                and self.debug is None
                and getattr(self.moe, "supports_ft_defer", False)
                and os.environ.get("DSV41_FUSE_TAIL_MOE", "1") == "1"
                and _FT.applies(self.mesh_device, T)
                and int(x2.shape[0]) == T
                and (_flag("DSV41_MHC_EXPAND_VALID") or _flag("DSV41_MHC_LANEPAR"))
                and _flag("DSV41_MHC_EXPAND_V2", "1")
            )
            if getattr(getattr(self.moe, "gate", None), "_fzt_outs", None) is None:
                # (not taken: freed before moe_compute allocates its output shard; DSV41_FZTAIL_RPFS: the router inside forward takes it)
                _kft_release(self.mesh_device, "router")
            m = self.moe.forward(h, h_tok, forced_routing, fold=part, **({"ft_defer": True} if _ft_moe else {}))
            if getattr(m, "tail", None) is None:
                ttnn.deallocate(
                    part
                )  # (DSV41_KF_TAIL_TAILAR: the fold is read by the call_post program, freed after it)
        else:
            m = self.moe.forward(h, h_tok, forced_routing)  # [1,1,T,D/cols] per device
        # ffn_comb complete (a no-op when SkinnyShared / the router took the deferred Sinkhorn)
        _CD.flush(self.mesh_device)
        _kft_release(self.mesh_device, "router")
        mark("moe")
        if _gate is not None:
            _gate._idle = None
        if isinstance(m, _FT.FusedPartial):
            pass
        else:
            m = self.mesh_config.allgather(
                m,
                self.ccl,
                axis=1,
                dim=3,
                **({"lean_ag": True} if getattr(self.mesh_config, "_dsv41_lean", False) else {}),
            )  # -> [1,1,T,D] replicated
        mark("moe_allgather")
        sh = (
            None if use_tp else self.shared.forward(h)
        )  # shared expert, replicated bfp8 (see shared_expert.py); None: folded into m
        mark("shared_expert")
        if self.debug is not None:
            self.debug.update(
                attn_out=a,
                ffn_in=h,
                ffn_out=m if sh is None else ttnn.add(ttnn.typecast(m, ttnn.float32), sh),
                routed=m,
                shared=sh,
            )
        if isinstance(
            m, _FT.FusedPartial
        ):  # DSV41_FUSE_TAIL: reduce_scatter + all_gather + FFN-side mHC post in ONE program
            _buf = mhc_stream_pool.get(self.mesh_device, T, int(x2.shape[3]), self.mhc_pool_tag, "ffn")
            x3 = _FT.shared(self.mesh_device).call_post(
                m.part,
                x2,
                ffn_comb,
                ffn_post,
                _buf,
                tail=m.tail,
                pf=[_kft_front_job(getattr(self, "_kft_next_mhc", None) if fuse_pre else None, x2)],
            )
            if m.part is not None:  # (DSV41_FZTAIL_TAR2: no partial tensor)
                ttnn.deallocate(m.part)
            if m.tail is not None:
                ttnn.deallocate(m.tail["fold"])
        else:
            x3 = S0o(
                self.mhc_ffn.expand(
                    P2(m), x2, ffn_post, ffn_comb, None if sh is None else P2(sh), pool=(self.mhc_pool_tag, "ffn")
                )
            )  # post * (routed + shared) + comb^T x, summed inside the kernel
        if sbf:
            x3 = _rnd_bf16(x3)
        mark("mhc_ffn_expand")
        # hand DRAM-resident tensors to the caller (the next layer): an L1-sharded `ffn_pre` kept alive across
        # calls overlaps the static buffers of the next norm kernel.
        if (
            os.environ.get("DSV41_MHC_POOL_L1") == "1"
        ):  # the stream buffers are pooled (persistent) L1 tensors: hand them on as they are (no copy, no L1 -> DRAM op); ffn_pre is a small DRAM / L1 tensor
            return x3, ttnn.to_memory_config(S0o(ffn_pre), ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.to_memory_config(x3, ttnn.DRAM_MEMORY_CONFIG), ttnn.to_memory_config(
            S0o(ffn_pre), ttnn.DRAM_MEMORY_CONFIG
        )
