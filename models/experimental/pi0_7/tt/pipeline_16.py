# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pi0.7 on 16 Blackhole Galaxy chips: the pi0.5 16-chip layout (pi0_5/tt/tt_bh_glx/pipeline_16_decode.py).

    row 0 (1x8 mesh)   vision, one camera per chip -> Gemma3-4B prefix, tensor parallel over 8 chips
    row 1 (8 x 1x1)    the 34 expert layers split over 8 chips, run as a pipeline for each Euler step

Data moves over device-direct fabric sockets, never through the host:
    K/V        prefix chip (0,c) -> denoise chip (1,c): the K and V of that stage's layers, one socket each
    hidden     denoise stage c -> stage c+1, once per expert pass
    velocity   last stage -> stage 0, which applies the Euler update to x_t (kept in fp32 on stage 0)

One trace on the prefix mesh (vision + prefix + K/V send) and one trace per denoise chip (K/V receive + 5 steps).
Sockets need one eager round before they can be captured, so build() runs everything eagerly once first.

MEM history frames (history > 1, PI07_MEM_R1=1): each camera's K = 6 frames go over 4 chips, two per row (see
_init_mem_r1); the denoise chips then run 3 traces each: their MEM frames, the K/V receive, the denoise steps (which
copy the expert's up|gate shards and the prefix K/V into L1 for the pass, so the MEM frames have the L1 before).
"""

import os
import time

import torch
import ttnn

from models.experimental.pi0_7.tt.ttnn_pi07 import SUFFIX_ROWS, TtPi07

SPLITS = tuple(
    int(v) for v in os.environ.get("PI07_SPLITS", "2,3,5,5,5,5,5,4").split(",")
)  # expert layers per denoise chip (34); the end stages also run the action heads
KV_CONNS = int(os.environ.get("PI07_KV_CONNS", "2"))
# PI07_MEM_R1=1: MEM frames on the denoise chips too (4 chips per camera instead of a row-0 chip pair)
MEM_R1 = os.environ.get("PI07_MEM_R1", "1") == "1"
# PI07_KV_FILL=1: the L1 K/V the expert reads are [prefix | suffix] buffers; each step fills its suffix rows in place
# (ttnn.fill_cache) instead of concatenating the whole prefix K/V per layer per step
KV_FILL = os.environ.get("PI07_KV_FILL", "1") == "1"
# chips 1-7: layer 0's qkv weights read into L1 while waiting for the hop, so layer 0 runs fused_mm64 too
QKV0_PF = os.environ.get("PI07_QKV0_PF", "1") == "1"
# PI07_KV_BF8=1: the denoise chips keep the prefix K/V (and each step's suffix K/V) in bf8: half the L1 and half the
# attention kernel's K/V reads (actions PCC unchanged); the received bf16 K/V are typecast once per inference
KV_BF8 = os.environ.get("PI07_KV_BF8", "1") == "1"
# socket FIFO: direct-write sockets use it only for the handshake, and a packet is min(fabric max payload 4352, FIFO);
# a FIFO takes its size of L1 on every core of the receiving chip (16 KB left the MEM_R1 denoise chips short of L1)
_FIFO = 4352


def _pair(src_mesh, src_coord, dst_mesh, cores):
    """Socket pair from src_mesh[src_coord] to the 1x1 dst_mesh, one connection per (sender, receiver) core."""
    conns = [
        ttnn.SocketConnection(
            ttnn.MeshCoreCoord(src_coord, ttnn.CoreCoord(*s)),
            ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), ttnn.CoreCoord(*r)),
        )
        for s, r in cores
    ]
    mem = ttnn.SocketMemoryConfig(ttnn.BufferType.L1, _FIFO)
    return ttnn.create_socket_pair(src_mesh, dst_mesh, ttnn.SocketConfig(conns, mem))


class Pi07Pipeline16:
    def __init__(
        self,
        handles,
        cfg,
        weights,
        num_cams=4,
        splits=SPLITS,
        l1_mlp=True,
        l1_kv=True,
        num_subgoals=0,
        history=1,
        num_states=1,
        text_len=63,
        cfg_rows=0,
        rtc=False,
    ):
        """num_states / text_len / cfg_rows / rtc: see TtPi07. With cfg_rows each Euler step runs the expert twice
        (cond, then uncond), back to back on every stage, so the uncond pass trails the cond pass by one stage through
        the 8-chip pipeline; stage 0 combines v = v_c + beta (v_c - v_u) (set_cfg). With rtc the first d action rows are
        the committed actions and stay fixed (set_rtc)."""
        assert sum(splits) == cfg.depth and len(splits) == len(handles.denoise_per_chip)
        self.cfg, self.num_cams = cfg, num_cams
        self.pmesh, self.dmeshes = handles.prefill_submesh, handles.denoise_per_chip
        sg = dict(
            num_cams=num_cams, num_subgoals=num_subgoals, num_states=num_states, text_len=text_len, cfg_rows=cfg_rows
        )  # images: cameras, then subgoal views
        # history > 1: MEM frames, each camera's split over a chip pair of row 0 (subgoals then encoded apart, cached)
        self.mem_r1 = history > 1 and MEM_R1 and l1_kv and KV_FILL
        self.prefix = TtPi07(self.pmesh, cfg, weights, **sg, expert_layers=[], history=history, mem_quad=self.mem_r1)
        self.bounds, lo = [], 0
        for n in splits:
            self.bounds.append((lo, lo + n))
            lo += n
        self.stages = [
            TtPi07(
                m,
                cfg,
                weights,
                **sg,
                prefix=False,
                expert_layers=range(a, b),
                expert_l1_mlp=l1_mlp,
                rtc=rtc,
                l1_per_pass=self.mem_r1,
            )
            for m, (a, b) in zip(self.dmeshes, self.bounds)
        ]
        self.dt = -1.0 / cfg.num_steps
        self.cfg_on, self.rtc = cfg_rows > 0, rtc
        self.beta, self.delay, self.prefix_actions = 0.0, 0, None
        self.passes = ("", "_u") if self.cfg_on else ("",)  # expert passes per step: cond (, uncond)
        self.l1_kv = l1_kv
        # bf8 needs the fused q/k kernel, which writes the suffix K/V rows in the buffer's dtype
        self.kv_dtype = ttnn.bfloat8_b if (KV_BF8 and l1_kv and KV_FILL and self.stages[0].fused_qk) else ttnn.bfloat16
        self._built = False
        self._px_staging = None
        self._sg_last = None  # MEM layout: the subgoal views last encoded (re-encode only when they change)
        if self.mem_r1:
            self._init_mem_r1()

    def _init_mem_r1(self):
        """Camera c's K = 6 window positions (0 oldest) over A = row 0 chip 2c (position 0), C = row 1 chip 2c (1, 2),
        D = row 1 chip 2c + 1 (3, 4) and B = row 0 chip 2c + 1 (5, the newest, whose features feed the prefix): at most
        2 frames per chip instead of 3 on a row-0 pair. Each temporal layer, every chip needs the K/V of the earlier
        positions: A -> C, D, B; C -> D, B; D -> B. Queue order per chip (a send blocks until its receiver's recv runs,
        so this order has no cycle): A: send B, send C, send D; C: send D, recv A, send B; D: recv C, send B, recv A;
        B: recv A, recv D, recv C. Row 0 runs one program on A and B (B's slots for A..D are zero and masked on A); C
        and D stop at the drop layer."""
        from models.experimental.pi0_7.tt.mem_vision import MemLayout, TtMemVision
        from models.experimental.pi0_7.tt.ttnn_pi07 import siglip_tower

        p, K, n, pm, dm = self.prefix, self.prefix.history, self.num_cams, self.pmesh, self.dmeshes
        assert K == 6 and len(dm) == 2 * n and p.tp == 2 * n, (K, len(dm), p.tp)
        fifo = ttnn.SocketMemoryConfig(ttnn.BufferType.L1, int(os.environ.get("PI07_MEM_FIFO", "4352")))
        o = ttnn.MeshCoordinate(0, 0)

        def sock(sm, sc, rm, rc, xs):  # 2 connections (2 fabric links), cores (x, 9) on both chips
            conns = [
                ttnn.SocketConnection(
                    ttnn.MeshCoreCoord(sc, ttnn.CoreCoord(x, 9)), ttnn.MeshCoreCoord(rc, ttnn.CoreCoord(x, 9))
                )
                for x in xs
            ]
            return ttnn.create_socket_pair(sm, rm, ttnn.SocketConfig(conns, fifo))

        # the encoders first, their transfer plans after the sockets exist (building them after the sockets hung in
        # the encoders' setup reads)
        row0 = MemLayout(
            1,
            [0 if d % 2 == 0 else K - 1 for d in range(2 * n)],
            recv=[1, 2, 2],
            kv_pos=[[None] * (K - 1) + [0] if d % 2 == 0 else list(range(K)) for d in range(2 * n)],
        )
        p.set_mem_layout(row0, [c * K + j for c in range(n) for j in (0, K - 1)])
        self.r1_mem, self.r1_sel, lays = [], [], []
        for c in range(n):
            lay_c = MemLayout(2, [1], recv=[1], kv_pos=[[0, 1, 2]], stop_at_drop=True)
            lay_d = MemLayout(2, [3], recv=[1, 2], kv_pos=[[0, 1, 2, 3, 4]], stop_at_drop=True)
            lays.append((lay_c, lay_d))
            for m, lay, f0 in ((dm[2 * c], lay_c, 1), (dm[2 * c + 1], lay_d, 3)):
                self.r1_mem.append(TtMemVision(siglip_tower(self.cfg, p.ref.w, m), p.mem_cfg, K, m, layout=lay))
                self.r1_sel.append([c * K + f0, c * K + f0 + 1])
        for m in [pm, *dm]:
            ttnn.synchronize_device(m)
        S = []
        for c in range(n):
            a, b = ttnn.MeshCoordinate(0, 2 * c), ttnn.MeshCoordinate(0, 2 * c + 1)
            C, D = dm[2 * c], dm[2 * c + 1]
            S.append(
                {
                    "AC": sock(pm, a, C, o, (4, 5)),
                    "AD": sock(pm, a, D, o, (6, 7)),
                    "AB": sock(pm, a, pm, b, (0, 1)),
                    "CD": sock(C, o, D, o, (8, 9)),
                    "CB": sock(C, o, pm, b, (10, 11)),
                    "DB": sock(D, o, pm, b, (2, 3)),
                }
            )
        # A and B (1 frame) reach each temporal layer early; C and D (2 frames) carry the critical path. A chip's own
        # sends need none of its receives, so C and D start with the C -> D transfer and each send to B goes when B is
        # free: C: CD, AC, CB; D: CD, DB, AD; B: AB (early), DB, CB; A: AB, AC, AD (per layer, C ~0.66 ms and D ~0.58
        # ms of transfers instead of C -> D waiting on A -> D and D -> B waiting on C -> B)
        # The sends carry h (send_h / recv_h, 2.7x fewer bytes than K / V) and the receivers compute K | V from it;
        # PI07_MEM_H_ALL=0: only the sends to B do (C and D then exchange K / V)
        h_all = os.environ.get("PI07_MEM_H_ALL", "1") == "1"
        snd, rcv = ("send_h", "recv_h") if h_all else ("send", "recv")
        row0.plan[:] = [(snd, S[c][k][0]) for k in ("AB", "AC", "AD") for c in range(n)]
        row0.plan += [("recv_h", S[c][k][1], [j]) for k, j in (("AB", 0), ("DB", 2), ("CB", 1)) for c in range(n)]
        for c, (lay_c, lay_d) in enumerate(lays):
            lay_c.plan[:] = [(snd, S[c]["CD"][0]), (rcv, S[c]["AC"][1], [0]), ("send_h", S[c]["CB"][0])]
            lay_d.plan[:] = [(rcv, S[c]["CD"][1], [1]), ("send_h", S[c]["DB"][0]), (rcv, S[c]["AD"][1], [0])]
            # the drop layer: only B attends there; C and D send it their K/V and stop
            lay_c.plan_last, lay_d.plan_last = [("send_h", S[c]["CB"][0])], [("send_h", S[c]["DB"][0])]
        row0.plan_last = [("send_h", S[c]["AB"][0]) for c in range(n)]
        row0.plan_last += [("recv_h", S[c][k][1], [j]) for k, j in (("AB", 0), ("DB", 2), ("CB", 1)) for c in range(n)]
        self._mem_socks = S
        self.r1_px, self.r1_staging = None, None

    def _r1_inputs(self, images):
        self._r1_write(self._r1_host(images))

    def _r1_host(self, images):
        """the denoise chips' MEM frames: host-unfolded patches (row-major; tilized on the device by _r1_write)"""
        cams = images[0][: self.num_cams * self.prefix.history].float()
        out = []
        for d, mem in enumerate(self.r1_mem):
            pe = mem.tower.patch_embed
            px = pe.host_patches(cams[self.r1_sel[d]], self.cfg.patch_size, pe.in_features_padded).bfloat16()
            out.append((px, ttnn.from_torch(px, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)))
        return out

    def _r1_write(self, hs):
        if self.r1_px is None:
            self.r1_px = [
                ttnn.from_torch(px, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m)
                for (px, _), m in zip(hs, self.dmeshes)
            ]
            self.r1_staging = [ttnn.allocate_tensor_on_device(h.spec, m) for (_, h), m in zip(hs, self.dmeshes)]
            return
        for d, (_, h) in enumerate(hs):
            ttnn.copy_host_to_device_tensor(h, self.r1_staging[d])
            t = ttnn.tilize(self.r1_staging[d], memory_config=self.r1_px[d].memory_config())
            ttnn.copy(t, self.r1_px[d])
            ttnn.deallocate(t)

    def _mem_r1_forward(self):
        for mem, px in zip(self.r1_mem, self.r1_px):
            mem.forward(px)

    # ------------------------------------------------------------ inputs
    def set_inputs(self, images, tokens, token_mask, state, noise):
        """First call uploads every input; later calls overwrite the same device buffers (the traces read them)."""
        h = self.prefix.host_inputs(images, tokens, token_mask, state, noise)
        x0 = h["noise"].float()
        if not self._built:
            self.inp = self.prefix.prepare_inputs(images, tokens, token_mask, state, noise)
            self.sinp = [
                {
                    k: TtPi07.upload(h[k], m, st.input_dtype(k))
                    for k in ("suffix_mask", "suffix_rope", "suffix_rope_fused")
                    for k in [k + p for p in self.passes]
                }
                for m, st in zip(self.dmeshes, self.stages)
            ]
            x0 = self._x0(x0)
            self.x_t = ttnn.from_torch(
                x0, ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dmeshes[0], memory_config=ttnn.L1_MEMORY_CONFIG
            )
            # Euler weights per action row (stage 0, fp32): x += v_c * dts[0] (+ v_u * dts[1] with CFG). DRAM: 16 KB more
            # L1 on stage 0 pushes a static-CB kernel into the L1 buffers
            self.dts = [
                ttnn.from_torch(w, ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dmeshes[0])
                for w in self._dt_host()
            ]
            if "sg_pixels" in self.inp:
                self.prefix.encode_subgoals(self.inp["sg_pixels"])
                self._sg_last = self._sg_views(images)
            if self.mem_r1:
                self._r1_inputs(images)
            return
        # masks and RoPE tables are baked per prompt padding: a different token mask needs a new pipeline
        new = self.prefix.prepare_inputs(images, tokens, token_mask, state, noise)
        for k in ("pixels", "tokens", "state"):
            ttnn.copy(new[k], self.inp[k])
        if self.mem_r1:
            self._r1_inputs(images)
        if "sg_pixels" in new and not torch.equal(self._sg_views(images), self._sg_last):
            # MEM layout: the subgoal tokens are cached; re-encode when the views change (eager, outside the traces)
            self.prefix.encode_subgoals(new["sg_pixels"])
            self._sg_last = self._sg_views(images)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._x0(x0), ttnn.float32, layout=ttnn.TILE_LAYOUT), self.x_t)

    # ------------------------------------------------------------ RTC / CFG
    def _x0(self, x0):
        """RTC: the first d rows of x start as (and stay) the committed actions."""
        if self.delay:
            x0 = x0.clone()
            x0[0, 0, : self.delay] = self.prefix_actions[: self.delay].float()
        return x0

    def _dt_host(self):
        """[1, 1, 64, action_dim] Euler weights for v_c (and v_u): dt, times (1 + beta) and -beta with CFG; 0 on the
        RTC rows."""
        w = torch.full((1, 1, SUFFIX_ROWS, self.cfg.action_dim), self.dt)
        w[:, :, : self.delay] = 0.0
        return [w * (1 + self.beta), w * -self.beta] if self.cfg_on else [w]

    def set_rtc(self, delay, prefix_actions=None):
        """RTC: actions [0, delay) are committed (prefix_actions [>= delay, action_dim], the previous chunk's actions at
        those times). Takes effect at the next set_inputs / _noise; rewrites the per-row modulations when delay
        changes (in place: the traces stay valid)."""
        assert self.rtc and 0 <= delay <= 12
        assert delay == 0 or prefix_actions is not None
        self.prefix_actions = None if prefix_actions is None else torch.as_tensor(prefix_actions)
        if delay != self.delay:
            for st in self.stages:
                st.set_rtc_delay(delay)
            self.delay = delay
            self._write_dts()

    def set_cfg(self, beta):
        """CFG weight (paper VII: v = v_c + beta (v_c - v_u), beta in {1.3, 1.7, 2.2}; 0 = unguided)."""
        assert self.cfg_on
        self.beta = float(beta)
        self._write_dts()

    def _write_dts(self):
        if hasattr(self, "dts"):
            for t, w in zip(self.dts, self._dt_host()):
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(w, ttnn.float32, layout=ttnn.TILE_LAYOUT), t)

    def _sg_views(self, images):
        return images[0][self.prefix.num_cams * self.prefix.history :].clone()

    def _prefix_inputs(self, images, tokens, state):
        self._prefix_write(self._prefix_host(images, tokens, state))

    def _prefix_host(self, images, tokens, state):
        """Row 0's per-inference inputs as host tensors (masks / RoPE stay: same prompt padding as at build); the CPU
        work, apart from the device writes (_prefix_write) so stream() can overlap it with the devices"""
        p = self.prefix
        rep = ttnn.ReplicateTensorToMesh(self.pmesh)
        cams = p.mem_frames(images[0][: p.num_cams * p.history]) if p.history > 1 else images[0]  # MEM: subgoals cached
        return dict(
            px=p._pixels(cams.float(), host=True),
            tok=ttnn.from_torch(tokens.to(torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep),
            st=ttnn.from_torch(p.state_host(state), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
            r1=self._r1_host(images) if self.mem_r1 else None,
        )

    def _prefix_write(self, h):
        """Written straight into the buffers the trace reads; the pixels go up row-major and are tilized on the device
        (host tilizing 8 cameras' patches costs ~18 ms of CPU; through from_torch(device=...) this was ~1.3 ms slower
        per inference in throughput mode)."""
        if self._px_staging is None:
            self._px_staging = ttnn.allocate_tensor_on_device(h["px"].spec, self.pmesh)
        ttnn.copy_host_to_device_tensor(h["px"], self._px_staging)
        t = ttnn.tilize(self._px_staging, memory_config=self.inp["pixels"].memory_config())
        ttnn.copy(t, self.inp["pixels"])
        ttnn.deallocate(t)
        ttnn.copy_host_to_device_tensor(h["tok"], self.inp["tokens"])
        ttnn.copy_host_to_device_tensor(h["st"], self.inp["state"])
        if h["r1"] is not None:
            self._r1_write(h["r1"])

    def _noise(self, noise):
        x0 = torch.zeros(1, 1, SUFFIX_ROWS, self.cfg.action_dim)
        x0[:, 0, : self.cfg.action_horizon] = noise
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._x0(x0), ttnn.float32, layout=ttnn.TILE_LAYOUT), self.x_t)

    # ------------------------------------------------------------ prefix row
    def _prefix_and_send(self):
        p = self.prefix
        kvs, _ = p.prefix_forward(p.embed_prefix(self.inp), self.inp, need_x=False)  # only the K/V are sent
        # one send per layer straight from the prefix's per-layer K/V (DRAM interleaved): concatenating every stage's
        # layers first cost 0.9 ms on all 8 chips (each chip copied all 34 layers' K/V) for nothing
        for c, (a, b) in enumerate(self.bounds):
            for i in range(a, b):
                for w in (0, 1):
                    ttnn.experimental.send_direct_async(kvs[i][w], self.kv_socks[c][w][0])
        self._keep += [t for kv in kvs for t in kv]  # read by the sends

    def _recv_kv(self):
        for c, st in enumerate(self.stages):
            for j in range(len(st.ex)):
                for w in (0, 1):
                    ttnn.experimental.recv_direct_async(self.kv_recv[c][j][w], self.kv_socks[c][w][1])
                    if self.mem_r1:  # into the DRAM buffers only; _fill_kv copies them into L1 for the pass
                        continue
                    if self.l1_kv and KV_FILL:
                        src = self.kv_recv[c][j][w]
                        if self.kv_dtype != src.dtype:  # fill_cache needs matching dtypes
                            src = ttnn.typecast(src, self.kv_dtype, memory_config=ttnn.L1_MEMORY_CONFIG)
                        ttnn.fill_cache(self.kvs[c][j][w], src, 0, update_idx=0)
                    elif self.l1_kv:
                        ttnn.copy(self.kv_recv[c][j][w], self.kvs[c][j][w])

    def _fill_kv(self):
        """mem_r1, at the start of a denoise pass: the expert's up|gate shards and the prefix K/V into L1"""
        for c, (m, st) in enumerate(zip(self.dmeshes, self.stages)):
            st.load_l1_weights()
            # every buffer before any typecast temporary: a temporary between them would leave holes they don't fit
            kvs = [tuple(ttnn.allocate_tensor_on_device(self.kv_l1_spec, m) for _ in (0, 1)) for _ in st.ex]
            for j, kv in enumerate(kvs):
                for w in (0, 1):
                    src = self.kv_recv[c][j][w]
                    if self.kv_dtype != src.dtype:  # fill_cache needs matching dtypes
                        src = ttnn.typecast(src, self.kv_dtype, memory_config=ttnn.L1_MEMORY_CONFIG)
                    ttnn.fill_cache(kv[w], src, 0, update_idx=0)
                    if src is not self.kv_recv[c][j][w]:
                        ttnn.deallocate(src)
            self.kvs[c] = kvs

    def _free_pass(self):
        """mem_r1, at the end of a denoise pass: give the L1 back (the next MEM frames use it)"""
        for c, st in enumerate(self.stages):
            for kv in self.kvs[c]:
                for t in kv:
                    ttnn.deallocate(t)
            self.kvs[c] = None
            st.free_l1_weights()

    def _denoise(self):
        if self.mem_r1:
            self._fill_kv()
        for s in range(self.cfg.num_steps):
            self._step(s)
        if self.mem_r1:
            self._free_pass()

    # ------------------------------------------------------------ denoise row
    def _step(self, s):
        """One Euler step. With CFG every stage runs the cond pass, sends it on, then runs the uncond pass: the two
        passes pipeline through the stages (same modulations; their own masks, RoPE tables and suffix K/V rows)."""
        keys = ("suffix_mask", "suffix_rope", "suffix_rope_fused")
        x0 = ttnn.typecast(self.x_t, ttnn.bfloat16)
        n = len(self.stages)
        for c, st in enumerate(self.stages):
            for p in self.passes:
                inp = {k: self.sinp[c][k + p] for k in keys}
                if c == 0:
                    x = st.velocity(x0, s, self.kvs[0], inp)
                else:
                    if st.fused_qkv and QKV0_PF:  # while waiting for the hop: layer 0's qkv weights into L1
                        st.prefetch_qkv0()
                        st.qkv0_pf = True
                    ttnn.experimental.recv_direct_async(self.hop_buf[c], self.hops[c][1])
                    x = st.velocity(self.hop_buf[c], s, self.kvs[c], inp)
                ttnn.experimental.send_direct_async(x, self.hops[c + 1][0] if c + 1 < n else self.wrap[0])
                # free it now (the queue is in order, so the send has read it before anything reuses the space): with
                # CFG it would otherwise stay in L1 through this chip's uncond pass, and the busiest denoise chips have
                # no L1 to spare (a static-CB kernel then clashes with the L1 buffers)
                ttnn.deallocate(x)
        for w in self.dts:  # v_c, then v_u (CFG)
            ttnn.experimental.recv_direct_async(self.wrap_buf, self.wrap[1])
            v = ttnn.typecast(self.wrap_buf, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.add(self.x_t, ttnn.multiply(v, w, memory_config=ttnn.L1_MEMORY_CONFIG), output_tensor=self.x_t)

    def _make_sockets(self):
        cfg, S = self.cfg, self.prefix.prefix_len
        kv_shape = lambda n: (n, cfg.num_kv_heads, S, cfg.head_dim)  # noqa: E731
        self.kv_socks, self.kv_recv, self.kvs = [], [], []
        for c, (m, st) in enumerate(zip(self.dmeshes, self.stages)):
            n = len(st.ex)
            # sender/receiver cores on row 9, away from the compute grid's busy corner (pi0.5 does the same)
            # PI07_KV_CONNS sender/receiver core pairs per K/V socket: the send splits its pages over them, one
            # fabric link each (1 connection: ~7 GB/s per socket, the K/V sends cost 2.5 ms at the end of row 0)
            nc = KV_CONNS
            self.kv_socks.append(
                [
                    _pair(
                        self.pmesh,
                        ttnn.MeshCoordinate(0, c),
                        m,
                        [((w * nc + k, 9), (w * nc + k, 9)) for k in range(nc)],
                    )
                    for w in (0, 1)
                ]
            )
            pdt = self.prefix.prefix_kv_dtype  # the sockets carry the prefix's K/V as they are
            spec = lambda shape, bt=ttnn.BufferType.DRAM, dt=pdt: ttnn.TensorSpec(  # noqa: E731
                shape, dt, ttnn.TILE_LAYOUT, ttnn.TensorMemoryLayout.INTERLEAVED, None, bt
            )
            # the socket writes the receive buffer with the sender's (DRAM) layout; the per-layer copies the
            # denoise steps read can live in L1
            recv = [tuple(ttnn.allocate_tensor_on_device(spec(kv_shape(1)), m) for _ in (0, 1)) for _ in range(n)]
            self.kv_recv.append(recv)
            kv_l1 = (1, cfg.num_kv_heads, S + SUFFIX_ROWS if KV_FILL else S, cfg.head_dim)
            if self.mem_r1:  # allocated for each denoise pass (_fill_kv), see _init_mem_r1
                self.kv_l1_spec = spec(kv_l1, ttnn.BufferType.L1, self.kv_dtype)
                self.kvs.append(None)
            elif self.l1_kv:
                self.kvs.append(
                    [
                        tuple(
                            ttnn.allocate_tensor_on_device(spec(kv_l1, ttnn.BufferType.L1, self.kv_dtype), m)
                            for _ in (0, 1)
                        )
                        for _ in range(n)
                    ]
                )
            else:  # the expert reads the receive buffers directly
                self.kvs.append(recv)
        hid = ttnn.TensorSpec(
            (1, 1, 64, self.stages[0].ex_w),  # expert hidden state (zero-padded width, see TtPi07)
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            ttnn.TensorMemoryLayout.INTERLEAVED,
            None,
            ttnn.BufferType.L1,
        )
        cores = [((0, 0), (0, 1)), ((1, 0), (1, 1))]
        self.hops, self.hop_buf = [None], [None]
        for c in range(1, len(self.stages)):
            self.hops.append(_pair(self.dmeshes[c - 1], ttnn.MeshCoordinate(0, 0), self.dmeshes[c], cores))
            self.hop_buf.append(ttnn.allocate_tensor_on_device(hid, self.dmeshes[c]))
        vel = ttnn.TensorSpec(
            (1, 1, 64, cfg.action_dim),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            ttnn.TensorMemoryLayout.INTERLEAVED,
            None,
            ttnn.BufferType.L1,
        )
        self.wrap = _pair(self.dmeshes[-1], ttnn.MeshCoordinate(0, 0), self.dmeshes[0], cores)
        self.wrap_buf = ttnn.allocate_tensor_on_device(vel, self.dmeshes[0])

    def _sync(self):
        ttnn.synchronize_device(self.pmesh)
        for m in self.dmeshes:
            ttnn.synchronize_device(m)

    # ------------------------------------------------------------ build / run
    def run_eager(self):
        self._keep = []
        if self.mem_r1:  # row 1's MEM ops first: row 0 blocks at its MEM sends until they run, and the host would
            self._mem_r1_forward()  # block enqueuing row 0's prefix behind them
        self._prefix_and_send()
        self._recv_kv()
        self._denoise()
        self._sync()
        self._keep = []
        return self.actions()

    def build(self):
        """Sockets, one eager pass (compiles every kernel, warms the sockets), then capture the traces."""
        self._make_sockets()
        eager = self.run_eager()
        self._keep = []
        self.ptrace = ttnn.begin_trace_capture(self.pmesh, cq_id=0)
        self._prefix_and_send()
        ttnn.end_trace_capture(self.pmesh, self.ptrace, cq_id=0)
        cap = lambda fn: (  # noqa: E731  one trace per denoise chip of what fn enqueues there
            lambda ts: (fn(), [ttnn.end_trace_capture(m, t, cq_id=0) for m, t in zip(self.dmeshes, ts)], ts)[-1]
        )([ttnn.begin_trace_capture(m, cq_id=0) for m in self.dmeshes])
        if self.mem_r1:  # their MEM frames, the K/V receive, the denoise pass: 3 traces (see stream)
            self.mtraces = cap(self._mem_r1_forward)
            self.rtraces = cap(self._recv_kv)
            self.dtraces = cap(self._denoise)
        else:
            self.dtraces = cap(lambda: (self._recv_kv(), self._denoise()))
        self._built = True
        return eager

    def _run_rows1(self, *traces):
        for tr in traces:
            for m, t in zip(self.dmeshes, tr):
                ttnn.execute_trace(m, t, cq_id=0, blocking=False)

    def _launch(self):
        ttnn.execute_trace(self.pmesh, self.ptrace, cq_id=0, blocking=False)
        self._run_rows1(*((self.mtraces, self.rtraces, self.dtraces) if self.mem_r1 else (self.dtraces,)))

    def replay(self):
        """One inference from the current inputs. x_t is updated in place, so set_inputs() must reseed it first."""
        self._launch()
        ttnn.synchronize_device(self.dmeshes[0])  # the velocity wrap lands on stage 0, so this gates the whole chain

    def replay_timed(self):
        """replay(), returning (row 0 done, all done) in ms from launch. Row 0 = vision + prefix + K/V sends."""
        t = time.perf_counter()
        self._launch()
        ttnn.synchronize_device(self.pmesh)
        t_row0 = time.perf_counter()
        ttnn.synchronize_device(self.dmeshes[0])
        t_end = time.perf_counter()
        return (t_row0 - t) * 1000, (t_end - t) * 1000

    def stream(self, inputs):
        """Throughput mode: row 0 runs inference i+1 while row 1 denoises inference i.

        inputs: list of (images, tokens, state, noise), with the prompt padding the pipeline was built with. Row 0's
        K/V sends for i+1 wait until row 1 receives them at the start of i+1, and each mesh runs its queue in order,
        so no buffer is overwritten while it is still read. Returns (actions per input, ms per inference after the
        first result)."""
        if self.mem_r1:
            return self._stream_mem_r1(inputs)
        launch_rows1 = lambda: [
            ttnn.execute_trace(m, t, cq_id=0, blocking=False) for m, t in zip(self.dmeshes, self.dtraces)
        ]  # noqa: E731
        images, tokens, state, noise = inputs[0]
        self._prefix_inputs(images, tokens, state)
        self._noise(noise)
        ttnn.execute_trace(self.pmesh, self.ptrace, cq_id=0, blocking=False)
        launch_rows1()
        outs, t0 = [], None
        for i in range(1, len(inputs) + 1):
            if i < len(inputs):
                images, tokens, state, noise = inputs[i]
                self._prefix_inputs(images, tokens, state)
                ttnn.execute_trace(self.pmesh, self.ptrace, cq_id=0, blocking=False)
            outs.append(self.actions())  # waits for inference i-1
            if t0 is None:
                t0 = time.perf_counter()
            if i < len(inputs):
                self._noise(noise)
                launch_rows1()
        ms = (time.perf_counter() - t0) * 1000 / max(1, len(inputs) - 1)
        return outs, ms

    def _stream_mem_r1(self, inputs):
        """stream() with MEM frames on row 1. Each row runs its queue in order and the two rows meet at the MEM
        exchange (M) and at the K/V send (S); both queues must meet them in the same order, or they deadlock:
            row 0: [M(i) prefix(i) S(i)] [M(i+1) prefix(i+1) S(i+1)] ...
            row 1: M(i) S(i) | M(i+1) denoise(i) S(i+1) | M(i+2) denoise(i+1) ...
        so row 1 denoises inference i while row 0 runs the prefix of i+1 (the K/V of i wait in DRAM)."""
        host = lambda i: self._prefix_host(*inputs[i][:3]) if i < len(inputs) else None  # noqa: E731
        self._prefix_write(host(0))
        self._noise(inputs[0][3])
        ttnn.execute_trace(self.pmesh, self.ptrace, cq_id=0, blocking=False)
        self._run_rows1(self.mtraces, self.rtraces)
        nxt = host(1)
        outs, t0 = [], None
        for i in range(1, len(inputs) + 1):
            if i < len(inputs):
                self._prefix_write(nxt)
                ttnn.execute_trace(self.pmesh, self.ptrace, cq_id=0, blocking=False)
                self._run_rows1(self.mtraces)
            self._run_rows1(self.dtraces)  # inference i-1
            nxt = host(i + 1)  # the CPU work for the next inference while the devices run (~16 ms with 8 cameras)
            outs.append(self.actions())
            if t0 is None:
                t0 = time.perf_counter()
            if i < len(inputs):
                self._noise(inputs[i][3])
                self._run_rows1(self.rtraces)
        ms = (time.perf_counter() - t0) * 1000 / max(1, len(inputs) - 1)
        return outs, ms

    def actions(self):
        return ttnn.to_torch(self.x_t)[0, 0, : self.cfg.action_horizon].float()

    def close(self):
        if self._built:
            ttnn.release_trace(self.pmesh, self.ptrace)
            for tr in (self.mtraces, self.rtraces, self.dtraces) if self.mem_r1 else (self.dtraces,):
                for m, t in zip(self.dmeshes, tr):
                    ttnn.release_trace(m, t)
            self._built = False
