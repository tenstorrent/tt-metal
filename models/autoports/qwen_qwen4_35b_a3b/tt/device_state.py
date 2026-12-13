# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Device-resident decode state of the 40-layer qmk stack for B user slots, and the loader that writes a prefilled
state (reference/golden.py `cache_after_prefill`) into chosen slots so a decode run starts at step 0 of the goldens.

    st = DeviceState(mesh, B=32, max_ctx=4096)                  # allocates (zeros) on every chip
    st.gdn[L] = (rec_t, s_t)          GdnMk(..., rec_t=, s_t=)    # GDN layers: conv records [B*8, 1152] fp32 RM,
                                                                  # state [B, 8, 128, 128] fp32 TILE (per chip)
    st.qsa[L] = tensors dict          QsaMk(..., tensors=)        # QSA layers: QsaStage.alloc dict; "bt" / "pos" are ONE
                                                                  # shared tensor pair (all QSA layers, as vLLM does)
    st.decode                          head_stage.DecodeState     # token / pos / n-gram ctx / sampling rows [32, 16]
    st.load_prefilled(golden_dir, user_slots)                    # cache_after_prefill -> the slots
    st.apply_ple(pl)                                              # PLE conv ring (lives in the add_ple handle)

Layouts are the stages' own (GdnStage.make_state, QsaStage.alloc / paged_caches / write, PS.ring_rows / set_ring,
DecodeState.rows); this file only maps golden names to them. KV block table: slot-static (slot u owns blocks
u * bpu .. (u + 1) * bpu - 1, bpu = ceil(max_ctx / 128)); `set_block_table` replaces it (vLLM paging).
Golden -> device: gdn.conv_state [8192, 4] -> chip channels (q 512 c | k 512 c | v 1024 c), last 3 columns (oldest
first); gdn.rec_state [32, 128, 128] -> heads 8c..8c+7; qsa.k / qsa.v [2, P, 256] (KV head c // 2) -> kv rows
(k | v bf16), qsa.idx_ckeys -> kc, qsa.idx_tail_raw -> tail slots; ple.conv_state [8192, 9] -> ring rows(P).
"""

from __future__ import annotations

import json
import math
import os
import time
import types

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import gdn_ref as GR
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ple_stage as PS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import conv_to_records
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_stage import GdnStage
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.head_stage import DecodeState
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import BLOCK_TOK, PAGES_PER_BLOCK, QsaStage, paged_caches

# image input (workstream V): the QSA decode stage reads a per-slot RoPE offset (QSA_ROFF); off = the release kernels
_VISION = os.environ.get("QWEN4_VISION", "0") == "1"
_BT_MEMO = os.environ.get("QWEN4_BT_MEMO", "1") == "1"  # tt/device_state.set_block_table

NLAYERS = 40
QSA_LAYERS = tuple(range(3, 40, 4))
# + the MTP drafter's decoder layer 40 (QSA + indexer, its own KV: speculative decoding, tt/spec_mtp.py). A state or
# stack built with layer 40 holds its caches next to the target's; the served target lists stay QSA_LAYERS
MTP_LAYER = 40
ATTN_LAYERS = QSA_LAYERS + (MTP_LAYER,)
NCHIP = 4


def chip_channels(c: int) -> torch.Tensor:
    """the conv channels (q | k | v) chip c owns, in the order of its in_proj columns"""
    return torch.cat([torch.arange(512 * c, 512 * c + 512), torch.arange(2048 + 512 * c, 2048 + 512 * c + 512),
                      torch.arange(4096 + 1024 * c, 4096 + 1024 * c + 1024)])  # fmt: skip


class DeviceState:
    def __init__(self, mesh, *, B: int = 32, max_ctx: int = 4096, layers=range(NLAYERS), num_blocks: int | None = None,
                 qsa_weights=None, cache_dir: str | None = None, spare_blocks: int = 16,
                 gdn_rows: int | None = None):  # fmt: skip
        """qsa_weights: {layer: qsa_ref.Weights} (the norm vectors the QSA constants tiles come from); default: from
        the weight cache's small.pt (cache_dir), else the layers' values do not matter for state (random)"""
        assert 1 <= B <= 32
        self.mesh, self.B, self.max_ctx = mesh, B, max_ctx
        # GDN state slots (>= B): speculative decoding's draft rows write extra slots (GdnMk slot selector);
        # env QWEN4_GDN_ROWS overrides (default B)
        self.gdn_rows = max(B, int(gdn_rows or os.environ.get("QWEN4_GDN_ROWS", B)))
        assert self.gdn_rows <= 32, self.gdn_rows
        self.layers = list(layers)
        self.ndev = int(mesh.get_num_devices())
        self.bpu = math.ceil((max_ctx + 8) / BLOCK_TOK)
        self.max_blocks = (self.bpu + 15) // 16 * 16
        self.num_blocks = num_blocks or B * self.bpu + spare_blocks
        self.max_pos = max_ctx + 64
        t0 = time.time()
        # ---- GDN: conv records + state, via the stage's own allocator
        stub = types.SimpleNamespace(device=mesh, n_dev=self.ndev)
        stub._upload = lambda t, dtype, layout, mem: GdnStage._upload(stub, t, dtype, layout, mem)
        self._gdn_stub = stub
        self.gdn = {}
        conv0 = torch.zeros(self.ndev, self.gdn_rows, GR.CONV_CH, 3)
        s0 = torch.zeros(self.ndev, self.gdn_rows, GR.NV, 128, 128)
        for L in self.layers:
            if L not in ATTN_LAYERS:
                self.gdn[L] = GdnStage.make_state(stub, conv0, s0)
        # ---- QSA: caches / page table / positions / rope / constants via QsaStage.alloc
        self.qsa_stage = QsaStage(mesh, num_blocks=self.num_blocks, max_blocks=self.max_blocks, max_pos=self.max_pos,
                                  grid=(8, 8), B=32)  # fmt: skip
        self.bt = torch.zeros(32, self.max_blocks, dtype=torch.int32)
        for u in range(32):
            if u * self.bpu + self.bpu <= self.num_blocks:
                self.bt[u, : self.bpu] = torch.arange(u * self.bpu, (u + 1) * self.bpu, dtype=torch.int32)
        self.pos = torch.full((1, 32), -1, dtype=torch.int32)
        self.qsa = {}
        shared = None
        self.shared_rope = None
        for L in self.layers:
            if L not in ATTN_LAYERS:
                continue
            w = self._qsa_weights(qsa_weights, cache_dir, L)
            ts = bool(os.environ.get("QMK_QSA_TS")) and L == max(
                x for x in self.layers if x in ATTN_LAYERS
            )  # last QSA layer
            # one rope table for every QSA layer (2.4 GB per chip saved at 1M context)
            t = self.qsa_stage.alloc(w, bt=[self.bt] * self.ndev, pos=[self.pos] * self.ndev, debug_sel=False,
                                     debug_ts=ts, rope_t=self.shared_rope, roff=_VISION)  # fmt: skip
            self.shared_rope = t["rope"]
            keys = ("bt", "pos", "roff") if _VISION else ("bt", "pos")
            if shared is None:
                shared = tuple(t[k] for k in keys)
            else:
                for k, v in zip(keys, shared):
                    ttnn.deallocate(t[k])
                    t[k] = v
            self.qsa[L] = t
        self.shared_bt, self.shared_pos = shared[:2] if shared else (None, None)
        self.roff = torch.zeros((1, 32), dtype=torch.int32)  # image input: per-slot M-RoPE decode offset (host copy)
        self.decode = DecodeState(mesh)
        self.ple_rings = None
        ttnn.synchronize_device(mesh)
        self.alloc_s = time.time() - t0

    @staticmethod
    def _qsa_weights(qsa_weights, cache_dir, L):
        if qsa_weights is not None:
            return qsa_weights[L] if isinstance(qsa_weights, dict) else qsa_weights
        if cache_dir:
            p = os.path.join(cache_dir, f"layer_{L:02d}", "small.pt")
            if os.path.exists(p):
                n = torch.load(p)["qsa"]  # weight_cache small.pt: q_norm / k_norm / iq_norm / ik_norm
                return R.Weights(n["q_norm"], n["k_norm"], n["iq_norm"], n["ik_norm"])
        return R.Weights.random(seed=L)

    # ------------------------------------------------------------------------------------------ block table / positions
    def set_block_table(self, bt: torch.Tensor):
        """bt [32, max_blocks] int32 (vLLM block ids) for every QSA layer and chip"""
        assert tuple(bt.shape) == (32, self.max_blocks)
        self.bt = bt.to(torch.int32)
        if self.qsa:
            t = next(iter(self.qsa.values()))
            # QWEN4_BT_MEMO (default 1): skip the upload when the table and the device tensor are the ones last written
            # (this is the only writer of t["bt"]; no kernel writes it). ~1.7 ms per spec verify call (4-chip upload)
            up = getattr(self, "_bt_up", None)
            if _BT_MEMO and up is not None and up[0] is t["bt"] and torch.equal(up[1], self.bt):
                return
            self.qsa_stage.write(t, "bt", [self.bt] * self.ndev)
            self._bt_up = (t["bt"], self.bt.clone())

    def set_positions(self, pos: list):
        """pos: per slot the current position (tokens already in the cache), -1 = inactive; len <= 32"""
        p = torch.full((1, 32), -1, dtype=torch.int32)
        p[0, : len(pos)] = torch.tensor([int(v) for v in pos], dtype=torch.int32)
        self.pos = p
        if self.qsa:
            self.qsa_stage.write(next(iter(self.qsa.values())), "pos", [p] * self.ndev)

    def set_rope_offsets(self, roff):
        """image input (QWEN4_VISION): per slot the RoPE position offset of decode (the M-RoPE delta: RoPE position =
        cache index + offset); 0 for text. Written only when it changes (admit of an image request / slot moves)."""
        p = torch.zeros((1, 32), dtype=torch.int32)
        p[0, : len(roff)] = torch.tensor([int(v) for v in roff], dtype=torch.int32)
        if not _VISION:
            if bool(p.any()):
                raise RuntimeError("non-zero RoPE offsets need QWEN4_VISION=1 (the QSA decode stage reads them)")
            return
        if torch.equal(p, self.roff):
            return
        self.roff = p
        if self.qsa:
            self.qsa_stage.write(next(iter(self.qsa.values())), "roff", [p] * self.ndev)

    # ------------------------------------------------------------------------------------------ prefilled state
    def load_prefilled(
        self, golden_dir, user_slots, *, sampling: dict | None = None, positions=True, fill_to: int | None = None
    ) -> dict:
        """Write cache_after_prefill of `golden_dir` (a path, or {slot: path}) into `user_slots`; slots not listed are
        zeroed / inactive (GDN state, KV, kc, tail). The decode row of every slot gets the golden's step-0 input
        (token ids[P], position P, ctx (ids[P-2], ids[P-1])) and `sampling` (dict temp / top_k / top_p / seed; default
        greedy). Returns {slot: dict(P, token, ids)}. Records `ple_rings` for apply_ple.
        fill_to (timing at long context only): the QSA caches are extended to fill_to tokens with random k / v and
        compressed keys at the prefill's per-dim mean / std (seeded; no exact duplicates, unlike tiling)."""
        t0 = time.time()
        slots = list(user_slots)
        gd = golden_dir if isinstance(golden_dir, dict) else {u: golden_dir for u in slots}
        info, caches = {}, {}
        for u in slots:
            d = gd[u]
            if d not in caches:
                idx = json.load(open(os.path.join(d, "index.json")))
                caches[d] = dict(P=int(idx["P"]), ids=idx["token_ids"], dir=d)
            c = caches[d]
            info[u] = dict(P=c["P"], token=int(c["ids"][c["P"]]), ids=c["ids"], dir=d)
        B, nd = self.B, self.ndev
        self.ple_rings = None
        dirs = sorted({v["dir"] for v in info.values()})
        # ---- GDN layers (+ the PLE ring of layer 1)
        for L in self.layers:
            if L in ATTN_LAYERS:
                continue
            conv = torch.zeros(nd, self.gdn_rows, GR.CONV_CH, 3)
            S = torch.zeros(nd, self.gdn_rows, GR.NV, 128, 128)
            ring = {}
            for d in dirs:
                cache = torch.load(os.path.join(d, "cache_after_prefill", f"layer_{L:02d}.pt"))
                us = [u for u in slots if info[u]["dir"] == d]
                for c in range(nd):
                    cv = cache["gdn.conv_state"][chip_channels(c), 1:4]
                    rs = cache["gdn.rec_state"][8 * c : 8 * c + 8]
                    for u in us:
                        conv[c, u], S[c, u] = cv, rs
                if "ple.conv_state" in cache:
                    for u in us:
                        ring[u] = PS.ring_rows(cache["ple.conv_state"], info[u]["P"])
            self._write_gdn(L, conv, S)
            if ring:
                self.ple_rings = [ring.get(u, torch.zeros(9, 8192)) for u in range(max(ring) + 1)]
        # ---- QSA layers
        users = [None] * 32
        P_of = {u: (fill_to or info[u]["P"]) for u in slots}
        for L in self.layers:
            if L not in ATTN_LAYERS:
                continue
            caches_l = {d: torch.load(os.path.join(d, "cache_after_prefill", f"layer_{L:02d}.pt")) for d in dirs}
            per_chip = []
            for c in range(nd):
                ucs = [None] * 32
                for d, cache in caches_l.items():
                    kvh = c // 2
                    kv = torch.cat([cache["qsa.k"][kvh], cache["qsa.v"][kvh]], -1).to(torch.bfloat16).float()
                    kc = cache["qsa.idx_ckeys"].to(torch.bfloat16).float()
                    tail = torch.zeros(R.GROUP, R.IXD)
                    tr = cache["qsa.idx_tail_raw"]
                    tail[: tr.shape[0]] = tr
                    n = kv.shape[0]
                    if fill_to is not None and fill_to > n:
                        g = torch.Generator().manual_seed(1000 * L + c)
                        # the indexer is replicated (every chip the same compressed keys / tail, as in the model;
                        # the QSA split's merged selection relies on it): one generator per layer for those
                        gi = torch.Generator().manual_seed(1000 * L + 999)

                        def ext(x, rows, gen):
                            r = torch.randn(rows - x.shape[0], x.shape[1], generator=gen) * x.std(0) + x.mean(0)
                            return torch.cat([x, r]).to(torch.bfloat16).float()

                        n = fill_to
                        kv, kc = ext(kv, n, g), ext(kc, n // R.GROUP, gi)
                        tail = torch.zeros(R.GROUP, R.IXD)
                        tail[: n % R.GROUP] = torch.randn(n % R.GROUP, R.IXD, generator=gi) * tr.float().std()
                    for u in slots:
                        if info[u]["dir"] == d:
                            ucs[u] = R.UserCache(kv, kc, tail, n)
                per_chip.append(paged_caches(ucs, self.bt, self.num_blocks))
            t = self.qsa[L]
            self.qsa_stage.write(t, "kv", [p[0] for p in per_chip])
            self.qsa_stage.write(t, "kc", [p[1] for p in per_chip])
            self.qsa_stage.write(t, "tail", [p[2] for p in per_chip])
            del per_chip
        if positions:
            self.set_positions([P_of.get(u, -1) for u in range(32)])
        # ---- decode rows
        smp = dict(temp=0.0, top_k=32, top_p=1.0, seed=0)
        smp.update(sampling or {})
        tok, pos, ctx, seed = [0] * 32, [0] * 32, [(0, 0)] * 32, [0] * 32
        for u in slots:
            ids, P = info[u]["ids"], info[u]["P"]
            tok[u], pos[u], ctx[u], seed[u] = int(ids[P]), P, (int(ids[P - 2]), int(ids[P - 1])), smp["seed"] + u
        rows = DecodeState.rows(tok, pos, ctx, seed, [smp["temp"]] * 32, [smp["top_k"]] * 32, [smp["top_p"]] * 32)
        self.decode.set(rows)
        ttnn.synchronize_device(self.mesh)
        self.last_load_s = time.time() - t0
        return info

    def _write_gdn(self, L, conv, S):
        rec_t, s_t = self.gdn[L]
        nd, B = self.ndev, self.gdn_rows
        rec = torch.stack([conv_to_records(conv[c]) for c in range(nd)])  # [nd, B * 8, 1152]
        mapper = ttnn.ShardTensorToMesh(self.mesh, dim=0)
        h = ttnn.from_torch(rec.reshape(nd * B * GR.NV, -1).contiguous(), dtype=ttnn.float32,
                            layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, rec_t)
        h = ttnn.from_torch(S.reshape(nd * B, GR.NV, 128, 128).contiguous(), dtype=ttnn.float32,
                            layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, s_t)

    def apply_ple(self, pl):
        """write the prefilled PLE conv ring into the add_ple handle's DRAM ring (layer 1 builds it inside add_ple)"""
        if self.ple_rings is None:
            raise RuntimeError("load_prefilled first (no layer-1 cache_after_prefill loaded)")
        PS.set_ring(pl, self.ple_rings)

    # ------------------------------------------------------------------------------------------ readback (tests)
    def read_gdn(self, L, chip: int = 0):
        """(conv [B, 2048, 3], S [B, 8, 128, 128]) of chip"""
        stub = self._gdn_stub
        return GdnStage.read_state(stub, *self.gdn[L], self.gdn_rows, chip)

    def read_qsa(self, L, key: str):
        return self.qsa_stage.read(self.qsa[L], key)

    def device_bytes_per_chip(self) -> dict:
        gdn = sum(8 * 128 * 128 * 4 * self.gdn_rows + self.gdn_rows * 8 * 1152 * 4 for _ in self.gdn)
        qsa = len(self.qsa) * (self.num_blocks * PAGES_PER_BLOCK * 4 * GC.KV_BYTES_PER_TOKEN_LAYER + 32 * 512 * 4)
        return dict(gdn=gdn, qsa=qsa)


def golden_inputs(golden_dir: str, layer: int = 0) -> dict:
    """what a decode run needs besides the state: P, token ids, the golden step inputs r = stream_in [T, 8192] of
    `layer` (layer 0: the embedding repeated over the 4 branches), final logits / next tokens"""
    idx = json.load(open(os.path.join(golden_dir, "index.json")))
    g = torch.load(os.path.join(golden_dir, f"layer_{layer:02d}.pt"))
    fin = torch.load(os.path.join(golden_dir, "final.pt"))
    return dict(P=int(idx["P"]), T=int(idx["T"]), token_ids=idx["token_ids"], stream_in=g["stream_in"],
                next_token=fin.get("next_token"), logits=fin.get("logits"))  # fmt: skip
