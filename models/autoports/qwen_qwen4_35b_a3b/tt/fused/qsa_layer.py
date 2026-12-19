# SPDX-License-Identifier: Apache-2.0
"""Fused QSA decode layer, attention half (kernels/qsa_layer.cpp): roles, bank-packed weights, program builder.

QsaAttnLayer(shared, L, li, B, hin, hout, state) builds the two parity programs of QSA layer li; run(par) launches
one. Design, data flow and the per-step device tensors: docs/QSA_LAYER.md.
"""
import os

import torch
from tt.fused.common import LayoutAlloc, core, crs, f32_bits
from tt.fused.gdn_layer import RES, RES_OFF, RES_TILES, res_args, res_new_tag
from tt.fused.pack import balanced_banks, pack_blobs, tiles_of
from ttnn._ttnn.program_spec import KernelBuildOptLevel as OptLevel

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/qsa_layer.cpp"
EPS = 1e-6
HC = list(range(64))
LEAD = list(range(0, 64, 8))
HUB = 109
NPROJ = 56
PROJ = list(range(NPROJ))
ATT0, NATT = 66, 43
# QSA_STREAM (kernel define and the DM scratch layout): fixed-size key window instead of page-table-sized key arrays.
# "1" / "0" force it; "auto" (default): only when the page-table width exceeds STREAM_AUTO_TOKENS, where the per-core key
# arrays stop fitting L1 at B=32 (r77: +2 ms per step at B=32 32K when forced on, so servers up to 122880 tokens and a
# little page-table slack keep it off).
STREAM_MODE = os.environ.get("QSA_STREAM", "auto")
STREAM_AUTO_TOKENS = 131072


def use_stream(MB):
    """QSA_STREAM for a page table of MB blocks per user."""
    if STREAM_MODE in ("0", "1"):
        return STREAM_MODE == "1"
    return MB * 64 > STREAM_AUTO_TOKENS


ATT = list(range(ATT0, ATT0 + NATT))
HCR = list(range(66))  # rectangle (0,0)-(10,5)
XFR = list(range(66))  # rectangle (0,0)-(10,5)
ATR = list(range(66, 110))  # rectangle (0,6)-(10,9), includes the hub
RED = list(range(99, 108))  # HC-mix down reducers (attention cores in row 9, idle during the mix; docs/HC_MIX.md)
BLOCK = 64
TOPK = 512
ROPE_THETA = 1e7
DUMP_N = 208  # tiles per attention core in the debug dump (kernel att_dump)


def dev(t, md, fmt=ttnn.bfloat16, shard=False, layout=ttnn.TILE_LAYOUT):
    mapper = ttnn.ShardTensorToMesh(md, dim=0) if shard else ttnn.ReplicateTensorToMesh(md)
    x = ttnn.from_torch(t, dtype=fmt, layout=layout, mesh_mapper=mapper)
    return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def qsa_consts():
    """[32, 160] bf16 constant tiles: E0 (ones col 0), fold F, all ones, SUM4 (row 0 cols 0..3), MEAN4."""
    t = torch.zeros(5, 32, 32)
    t[0, :, 0] = 1
    for i in range(8):
        for k in range(4):
            t[1, i, 8 * k + i] = 1
    t[2] = 1
    t[3, 0, :4] = 1
    t[4, 0, :4] = 0.25
    return torch.cat(list(t), 1)


def rope_table(maxpos):
    """[maxpos, 64] fp32: cos (32) | sin (32) of the 64 rotated dims (NeoX halves), theta 1e7, from float64."""
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
    f = torch.arange(maxpos, dtype=torch.float64)[:, None] * inv[None]
    return torch.cat([f.cos(), f.sin()], 1).float()


def norm_weights(L, li):
    """[32, 768] bf16 row 0: 1 + w of q_norm (256) | k_norm (256) | indexer q_layernorm (128) | k_layernorm (128)."""
    pf = f"layers.{li}.self_attn."
    r = lambda n: L.raw(pf + n).float()  # noqa: E731
    w = torch.zeros(32, 768)
    w[0] = torch.cat(
        [
            1 + r("q_norm.weight"),
            1 + r("k_norm.weight"),
            1 + r("indexer.q_layernorm.weight"),
            1 + r("indexer.k_layernorm.weight"),
        ]
    )
    return w


def _packed_host(L, li, md):
    """HC blob (wd | wu per HC core, replicated), projection blob (core p: N tiles p, p + 56, p + 112), out-proj
    blob (column tile j of o_proj^T per HC core), per chip. Returns host tensors and first pages per core."""
    pa = f"layers.{li}.attn_hyper_connection."
    wdT = torch.zeros(8192, 288)
    wdT[:, :256] = L.raw(pa + "input_mix_weight_down.weight").float().T
    wdT[:, 256:260] = L.raw(pa + "block_inject_weight.weight").float().T
    td = tiles_of(wdT)
    tu = tiles_of(L.raw(pa + "input_mix_weight_up.weight").float().T.contiguous())
    hb = []
    for j in HC:
        a = [td[s * 64 + j, n] for s in range(4) for n in range(9)]
        b = [tu[k, s * 64 + j] for s in range(4) for k in range(8)]
        hb.append(torch.stack(a + b))
    hw, p_hw = pack_blobs(hb, balanced_banks([x.shape[0] for x in hb]))
    pf = f"layers.{li}.self_attn."
    wq, wk, wv = (L.raw(pf + n + "_proj.weight").float() for n in ("q", "k", "v"))
    wi = L.raw(pf + "indexer.index_qk_proj.weight").float()
    wout = L.raw(pf + "o_proj.weight").float()
    wps, wos = [], []
    for ch in range(2):
        wch = torch.cat(
            [wq[4096 * ch : 4096 * ch + 4096], wk[256 * ch : 256 * ch + 256], wv[256 * ch : 256 * ch + 256], wi], 0
        )
        tp = tiles_of(wch.T.contiguous())  # [64, 164]
        pb = [torch.cat([tp[:, n] for n in range(p, 164, NPROJ)]) for p in PROJ]
        if ch == 0:
            bk_p = balanced_banks([x.shape[0] for x in pb])
        wp, p_wp = pack_blobs(pb, bk_p)
        to = tiles_of(wout[:, 2048 * ch : 2048 * ch + 2048].T.contiguous())  # [64, 64]
        ob = [to[:, j] for j in HC]
        if ch == 0:
            bk_o = balanced_banks([x.shape[0] for x in ob])
        wo, p_wo = pack_blobs(ob, bk_o)
        wps.append(wp)
        wos.append(wo)
    f8, TL = ttnn.bfloat8_b, ttnn.TILE_LAYOUT
    t = dict(
        hw=ttnn.from_torch(hw, dtype=f8, layout=TL, mesh_mapper=ttnn.ReplicateTensorToMesh(md)),
        wp=ttnn.from_torch(torch.cat(wps), dtype=f8, layout=TL, mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0)),
        wo=ttnn.from_torch(torch.cat(wos), dtype=f8, layout=TL, mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0)),
    )
    return t, dict(hw=p_hw, wp=p_wp, wo=p_wo)


_PACKED_MEMO = {}


def packed_weights(L, li, md):
    """Device tensors {hw, wp, wo} and first pages per core (disk cache under PACK_CACHE)."""
    from tt.fused.pack_key import pack_dir

    PACK_CACHE = pack_dir(_packed_host)  # cache dir keyed by the packing code (tt/fused/pack_key.py)
    k = (id(md), li)
    if k in _PACKED_MEMO:
        return _PACKED_MEMO[k]
    keys = {n: os.path.join(PACK_CACHE, f"L{li}.qsa_attn1.{n}.tensorbin") for n in ("hw", "wp", "wo")}
    pm = os.path.join(PACK_CACHE, f"L{li}.qsa_attn1.meta.pt")
    if all(os.path.exists(p) for p in keys.values()) and os.path.exists(pm):
        hosts, meta = {n: ttnn.load_tensor(p) for n, p in keys.items()}, torch.load(pm)
    else:
        hosts, meta = _packed_host(L, li, md)
        os.makedirs(PACK_CACHE, exist_ok=True)
        for n, p in keys.items():
            ttnn.dump_tensor(p + ".tmp.tensorbin", hosts[n])
            os.replace(p + ".tmp.tensorbin", p)
        torch.save(meta, pm)
    out = {n: ttnn.to_device(h, md, memory_config=ttnn.DRAM_MEMORY_CONFIG) for n, h in hosts.items()}
    _PACKED_MEMO[k] = (out, meta)
    return out, meta


def res_place_shared_id(la, cores, share):
    """gdn_layer.res_place without a CB id of its own: this program uses all 64. The pad CB takes the buffer index of
    CB `share`, which lives only on cores disjoint from `cores` (one index, two CBs on disjoint cores). The pad is not
    registered in la (no name, not in la.check), and the kernels never touch it."""
    assert not set(la.where[share]) & set(cores), f"{share} shares cores with the resident blob"
    top = (max(la.top[c] for c in cores) + la.ALIGN - 1) // la.ALIGN * la.ALIGN
    assert top + 64 <= RES_OFF, f"HC-core CBs end at {top:#x}, past the resident blob at {RES_OFF:#x} - 64"
    f = ttnn.CBFormatDescriptor(buffer_index=la.ids[share], data_format=ttnn.bfloat16, page_size=64)
    la.descs.append(
        ttnn.CBDescriptor(total_size=RES_OFF - top, core_ranges=crs([core(c) for c in cores]), format_descriptors=[f])
    )
    for c in cores:
        la.top[c] = RES_OFF
    la.add("wd", "bfp8", RES_TILES[0], cores)
    la.add("wu", "bfp8", RES_TILES[1], cores)
    assert la.offs["wd"] == RES_OFF


def att_off(B, G):
    """First attention core of user 0's group, relative to ATT0. The fold buffer (xo) sits on top of the reducer
    stack on any leader that is also an HC-mix reducer (RED), and being one CB it raises every leader to that height:
    B=2 at 262144 (STREAM) peaked at 1314 KB on core 86 (CB end 0x175fc0, val13). With the spare cores first, the
    leaders move off RED where that clears all of them (B=2, 3, 4). QSA_AOFF=auto enables it, n forces n."""
    mode = os.environ.get("QSA_AOFF", "0")  # default off (not verified on the served path); "auto" or n
    if mode != "auto":
        return int(mode)
    spare = NATT - B * G
    ld = [ATT0 + u * G + G - 1 for u in range(B)]
    if spare and any(c in RED for c in ld) and not any(c + spare in RED for c in ld):
        return spare
    return 0


def build(md, t, B, G, p0, ptw, keys_tiles, par=0, adv=0, res=(0, 0, 0)):
    """One parity program (par selects the all-reduce slot/semaphore). Returns (MeshProgramDescriptor, LayoutAlloc,
    leader cores)."""
    la = LayoutAlloc()
    STREAM = use_stream(ptw // 4)
    hcp = HC + [HUB]
    aoff = att_off(B, G)
    leaders = [ATT0 + aoff + u * G + G - 1 for u in range(B)]
    NT = (G + 3) // 4
    # DM scratch of attention cores (bytes, 64-aligned sub-buffers)
    doff, o = {}, 0
    for name, n in [
        ("pos", 512),  # NCRISC pos | BRISC pos | NCRISC mask | BRISC mask (128 B each, at 0/128/256/384)
        ("rope", 512),
        ("res", 64),
        ("flag", 64),
        ("vk", 1536),
        ("rawrow", 1024),
        ("hist", 8192),
        # QSA_STREAM: candidate window (SCAP = 8192 keys + uint16 indices) and the window-select candidates /
        # radix candidates / selected list (8192 words), independent of the page-table width; else whole key
        # arrays (keys_tiles x 4 KB each)
        ("keys", 8192 * 6 if STREAM else keys_tiles * 4096),  # QSA_STREAM: 8192 keys + 8192 uint16 indices
        ("cand", 8192 * 4 if STREAM else keys_tiles * 4096),  # radix candidates (keys matching the current prefix)
        ("smb", 8 * 1088),  # radix sub-leader mailboxes (RS = 8 members)
        ("pt", ptw),
        ("rmw", 8 * 2048),
    ]:
        doff[name] = o
        o += (n + 63) // 64 * 64
    dm_tiles = (o + 2047) // 2048
    xoff, o = {}, NT * 9 * 2048
    for name, n in [("mb", G * 1088), ("mg", G * 512)]:
        xoff[name] = o
        o += (n + 63) // 64 * 64
    xo_tiles = (o + 2047) // 2048
    for name, fmt, n, cores in [
        ("xf", "bf16", 64, XFR + [HUB]),
        ("of", "bf16", 64, HCR + [HUB]),
        ("r", "bf16", 4, HCR + [HUB]),
        ("h", "bf16", 8, HCR + [HUB]),
        ("inj", "bf16", 4, HCR + [HUB]),
        ("hcst", "bf16", 12, hcp),
        ("x", "fp32", 4, HC),
        ("xe", "fp32", 4, HC),
        ("nw", "bf16", 4, HC),
        ("wd", "bfp8", 36, HC),
        ("wu", "bfp8", 32, HC),
        ("sq", "fp32", 4, HC),
        ("ss", "fp32", 1, HC),
        ("xn", "bf16", 4, HC),
        ("dp", "fp32", 9, HC),
        ("g", "bf16", 4, HC),
        ("bin", "bf16", 1, HC),
        ("tmp", "bf16", 4, HC),
        ("wo", "bfp8", 64, HC),
        ("yp", "bf16", 1, HC),
        ("rr", "bf16", 1, HC),
        ("ys", "fp32", 1, HC),
        ("hn", "fp32", 4, HC),
        ("ssr", "fp32", 8, LEAD + [HUB]),
        ("ssl", "fp32", 1, LEAD),
        ("hs", "fp32", 16, [HUB]),
        ("gg", "bf16", 64, [HUB]),
        ("wp", "bfp8", 192, PROJ),
        ("po", "fp32", 3, PROJ),
        # attention
        ("dm", "bf16", dm_tiles, ATT),
        ("qc", "bf16", 5, ATT),
        ("anw", "bf16", 24, ATT),
        ("cs", "fp32", 8, ATT),
        ("ctl", "bf16", 2, ATT),
        ("gq", "fp32", 28, ATT),
        ("raw4", "bf16", 4, ATT),
        ("kn", "bf16", 8, ATT),
        ("ct", "fp32", 4, ATT),
        ("cn", "bf16", 4, ATT),
        ("asq", "fp32", 12, ATT),
        ("w2", "fp32", 1, ATT),
        ("atmp", "fp32", 16, ATT),
        ("q", "fp32", 8, ATT),
        ("iq", "fp32", 4, ATT),
        ("c", "bf16", 32, ATT),
        ("w1", "fp32", 4, ATT),  # 4: the leader fold's batch of 4 tiles (QSA_FOLD_BATCH)
        ("sc", "fp32", 4, ATT),
        ("k", "bf16", 24, ATT),
        ("b", "bf16", 3, ATT),
        ("v", "bf16", 24, ATT),
        ("p", "fp32", 1, ATT),
        ("al", "fp32", 1, ATT),
        ("m", "fp32", 2, ATT),
        ("l", "fp32", 2, ATT),
        ("o", "fp32", 16, ATT),
        ("mloc", "fp32", 1, ATT),
        ("M", "fp32", 1, ATT),
        ("ob", "bf16", 9, ATT),
        ("out", "bf16", 8, ATT),
        # down reducers, then the leaders' fold buffer: on top of the attention stack, so that neither raises the
        # other attention cores
        ("rdp", "fp32", 64, RED),
        ("rh", "bf16", 4, RED),
        ("rcs", "bf16", 12, [RED[-1]]),
        ("xo", "bf16", xo_tiles, leaders),
    ]:
        if RES and name in ("wd", "wu"):
            continue
        la.add(name, fmt, n, cores)
    if RES:
        res_place_shared_id(la, HC, "o")  # wd/wu at gdn_layer.RES_OFF on the HC cores, after all their other CBs
    print(
        f"CB ids {len(la.ids)}, peak L1 for CBs {la.peak_kb():.1f} KB (att core {la.top[ATT0]/1024:.1f} KB, "
        f"HC+PROJ core 0 {la.top[0]/1024:.1f} KB, HC core 60 {la.top[60]/1024:.1f} KB, "
        f"core 64 {la.top[64]/1024:.1f} KB, max core {max(range(len(la.top)), key=lambda i: la.top[i])} "
        f"{max(la.top)/1024:.1f} KB; B {B} G {G})"
    )
    la.check_l1(md, [t["rb"].buffer_address()] + list(t["gsem_addr"]), "qsa_layer")
    sems = dict(
        sem_ss=0,
        sem_dp=1,
        sem_r=2,
        sem_h=3,
        sem_xf=4,
        sem_of=5,
        sem_g=6,
        sem_xg=7,
        sem_wr=8,
        sem_go=9,
        sem_pj=10,
        sem_of2=11,
        sem_pr=12,
        sem_ld=13,
        sem_cr=14,
        sem_fpt=0,  # attention cores only (ids reused on disjoint cores)
        sem_ftail=1,
        sem_fsel=2,
        sem_sub=3,
    )
    sems["sem_dp"] = 15  # reducers (64 HC partials) + hub (9 reducer results): an id free on attention cores
    named = (
        la.named_args()
        + list(sems.items())
        + [(f"doff_{k}", v) for k, v in doff.items()]
        + [(f"xoff_{k}", v) for k, v in xoff.items()]
        + [
            ("dp_noc", int(os.environ.get("QSA_DP_NOC", "0"))),  # 0: dp on BRISC's NOC (as gdn_layer measured best)
            ("rd_cap", int(os.environ.get("QSA_RD_CAP", "8"))),  # weight read chunks in flight per NOC
            ("rd_on", int(os.environ.get("QSA_RD_SPLIT", "1/2").split("/")[0])),  # rd_on of rd_den chunks on the
            ("rd_den", int(os.environ.get("QSA_RD_SPLIT", "1/2").split("/")[1])),  # other NOC
            ("res", int(RES)),
            # resident blob refill point: 0 after the projection weights are in, 1 after the attention output is in
            ("res_at", int(os.environ.get("QSA_RES_AT", "0"))),
        ]
    )
    allc = list(range(110))
    cores = crs([core(i) for i in allc])

    def noc(i):
        return md.worker_core_from_logical_core(core(i))

    r0, r1 = noc(0), noc(65)
    x0, x1 = noc(0), noc(65)
    a0, a1 = noc(66), noc(109)
    g0, g1 = noc(0), noc(109)
    hub = noc(HUB)
    common = [t[k].buffer_address() for k in ("hin", "cst", "hnw", "hwd", "wp", "wo", "hout", "dbgx", "dbgo", "ts")]
    common += [B, t["rb"].buffer_address() + 2048 * par, t["gsem_addr"][par]]
    common += [t[k].buffer_address() for k in ("pos", "pt", "kc", "vc", "cc", "raw", "rope", "qc", "nw")]
    dbga = lambda k: t[k].buffer_address() if t.get(k) is not None else 0  # noqa: E731
    common += [G, ptw, dbga("dbgs"), dbga("dbgt"), t.get("dbgsw", 0)]
    assert len(common) == 27
    common += [r0.x, r0.y, r1.x, r1.y, len(HCR), x0.x, x0.y, x1.x, x1.y, len(XFR), hub.x, hub.y]
    common += [a0.x, a0.y, a1.x, a1.y, len(ATR), g0.x, g0.y, g1.x, g1.y, 110]
    assert len(common) == 49
    for i in range(109):
        c = noc(i)
        common.append(c.x | (c.y << 16))
    assert len(common) == 158
    common.append(t["dbga"].buffer_address() if t.get("dbga") is not None else 0)
    common.append(adv)
    common.append(t["act"].buffer_address() if t.get("act") is not None else 0)
    assert len(common) == 161
    common += list(res)  # A_RES: own tag, successor tag, successor blob address (gdn_layer.res_args)
    common.append(dbga("dbgm"))  # A_DBGM (QSA_STREAM debug selection mask)
    rt = []
    for i in allc:
        lead = noc((i // 8) * 8) if i < 64 else noc(0)
        rt.append(
            (
                core(i),
                [
                    i,
                    lead.x,
                    lead.y,
                    p0["hw"][i] if i in HC else 0,
                    p0["wp"][i] if i in PROJ else 0,
                    p0["wo"][i] if i in HC else 0,
                ],
            )
        )
    trt = [(core(i), [i]) for i in allc]
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[la.ids["xe"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    roles = [
        UnifiedCompileTimeCoreDescriptor("is_hc", crs([core(i) for i in HC]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_leader", crs([core(i) for i in LEAD]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_hub", crs([core(HUB)]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_proj", crs([core(i) for i in PROJ]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_att", crs([core(i) for i in ATT]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_red", crs([core(i) for i in RED]), 1, 0),
    ]
    mpd = ttnn.MeshProgramDescriptor()
    for col in range(2):
        coord, other = ttnn.MeshCoordinate(0, col), ttnn.MeshCoordinate(0, 1 - col)
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=cores,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=common,
            brisc_common_runtime_args=common,
            trisc_common_runtime_args=[f32_bits(EPS), B],
            trisc_compute_config=cfg,
            unified_compile_time_core_descriptors=roles,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rt, brisc_args=rt, trisc_args=trt
            ),
            noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC,
        )
        kr = ukd.get_kernel_descriptors()
        nohub = [i for i in allc if i != HUB]
        sem_cores = dict(
            sem_ss=LEAD + [HUB],
            sem_dp=RED + [HUB],
            sem_r=HCR,
            sem_h=HCR,
            sem_xf=XFR,
            sem_of=HCR,
            sem_g=[HUB],
            sem_xg=[HUB],
            sem_wr=[HUB],
            sem_go=nohub,
            sem_pj=[HUB],
            sem_of2=[HUB],
            sem_pr=ATT,
            sem_ld=ATT,
            sem_cr=ATT,
            sem_fpt=ATT,
            sem_ftail=ATT,
            sem_fsel=ATT,
            sem_sub=ATT,
        )
        sem_d = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=crs([core(c) for c in sem_cores[k]]), initial_value=0)
            for k, i in sems.items()
        ]
        # attention cores' code (5 RISCs) exceeds the 70 KB kernel config buffer at the defaults (DM O2, compute O3):
        # DM kernels at Os, compute at O2 (LLK does not build at Os: immediates must be compile-time constants)
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=k.kernel_source,
                source_type=k.source_type,
                core_ranges=k.core_ranges,
                compile_time_args=k.compile_time_args,
                named_compile_time_args=k.named_compile_time_args,
                defines=list(k.defines)
                + [
                    ("QSA_OPT", "2"),
                    ("QSA_TAILZERO", os.environ.get("QSA_TAILZERO", "1")),
                    (
                        "QSA_GQZERO",
                        os.environ.get("QSA_GQZERO", "2"),
                    ),  # 2: zero all gather tiles (verified), 1: q only, 0: pre-fix
                    ("QSA_ATTN_FID", os.environ.get("QSA_ATTN_FID", "4")),  # q.K and P.V matmul fidelity (exp.)
                    ("QSA_FOLD_FID", os.environ.get("QSA_FOLD_FID", "4")),  # fold matmul fidelity (exp.)
                    ("QSA_KV_SPLIT", os.environ.get("QSA_KV_SPLIT", "0")),  # K/V row reads on both NOCs (exp.)
                    ("QSA_GRP_MCAST", os.environ.get("QSA_GRP_MCAST", "1")),  # leader -> group: rows by multicast
                    ("QSA_GSEL", os.environ.get("QSA_GSEL", "1")),  # gather keys + quickselect (nb <= 1024, G > 8)
                    ("QSA_COAL", os.environ.get("QSA_COAL", "1")),  # K/V block runs (r48: B=32 4K -106 us)
                    ("QSA_LSEL", os.environ.get("QSA_LSEL", "1")),  # G == 1, > 2048 keys: sample + quickselect
                    ("QSA_TIECAP", os.environ.get("QSA_TIECAP", "1")),  # exactly TOPK blocks
                    ("QSA_LDM", os.environ.get("QSA_LDM", "1")),  # selection arrays in BRISC local memory
                    ("QSA_GSEL_HIST", os.environ.get("QSA_GSEL_HIST", "0")),  # ranged histogram (r57: 11 us slower)
                    ("QSA_FOLD_BATCH", os.environ.get("QSA_FOLD_BATCH", "1")),  # leader fold: 4 tiles per DEST batch
                    ("QSA_FOLD_BLK", os.environ.get("QSA_FOLD_BLK", "0")),  # fold batches as 1x4 block matmuls
                    ("QSA_TAILLATE", os.environ.get("QSA_TAILLATE", "1")),  # tail core: scan before its cache rmw
                    ("QSA_LDMSEL", os.environ.get("QSA_LDMSEL", "0")),  # off: BRISC stack (r65)
                    (
                        "QSA_SGSEL",
                        os.environ.get("QSA_SGSEL", "1"),
                    ),  # sampled gather select (G > 8, nb > 1024)  # MSD radix select in local memory
                    ("QSA_XNOREAD", os.environ.get("QSA_XNOREAD", "0")),  # bound experiments only (wrong results)
                    ("QSA_XNOCOMP", os.environ.get("QSA_XNOCOMP", "0")),
                    ("QSA_XREAD640", os.environ.get("QSA_XREAD640", "0")),
                    ("QSA_PLIST", os.environ.get("QSA_PLIST", "1")),  # chunk plans walk the selected list
                    ("QSA_STREAM", "1" if STREAM else "0"),  # fixed-size candidate buffer (L1 independent of MB)
                    ("QSA_XREAD2K", os.environ.get("QSA_XREAD2K", "0")),  # bound experiment only
                    ("QSA_KVPROF", os.environ.get("QSA_KVPROF", "0")),  # profiling: K/V chunk loop split
                    # stateful K/V block-run reads: r80 bit-identical, B=32 32K 1110 -> 1024 us, 4K 767 -> 684; B=1 +1.5 us
                    (
                        "QSA_KVSTATE",
                        os.environ.get("QSA_KVSTATE", "1" if G <= 21 else "0"),
                    ),  # B >= 2 (r81: B2 -3, B8 -15, B16 -64, B24 -153 us; B1 +1.5)
                    ("QSA_HUBZLATE", os.environ.get("QSA_HUBZLATE", "1")),  # hub zero fill after GO
                    ("QSA_WOLATE", os.environ.get("QSA_WOLATE", "1")),  # wo read after wp is in
                    ("QSA_FRSEL", os.environ.get("QSA_FRSEL", "1")),  # sample-bracket exact select (sgsel leader)
                    ("QSA_FRSEL_G", os.environ.get("QSA_FRSEL_G", "0")),  # same on the gsel leader (r88: slower)
                    ("QSA_AOFF", str(aoff)),  # first group core (att_off)
                ],  # opt_level is not in the JIT hash
                runtime_args=k.runtime_args,
                common_runtime_args=k.common_runtime_args,
                opt_level=OptLevel.O2 if isinstance(k.config, ttnn.ComputeConfigDescriptor) else OptLevel.Os,
                config=k.config,
            )
            for k in kr.kernels
        ]
        prog = ttnn.ProgramDescriptor(kernels=kernels, cbs=la.descs, semaphores=sem_d)
        g = kr.get_group_by_arg("is_hub", 1)
        src, dst = md.get_fabric_node_id(coord), md.get_fabric_node_id(other)
        hc_ = core(HUB)
        for kidx, link in ((g.ncrisc_kernel_index, 0), (g.brisc_kernel_index, 1)):
            args = prog.kernels[kidx].runtime_args[hc_.x][hc_.y]
            args.extend([int(dst.mesh_id), int(dst.chip_id)])
            args.extend(ttnn.setup_fabric_connection(md, src, dst, link, prog, hc_))
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
    return mpd, la, leaders


def qsa_step_tensors(state, md, B):
    """Per-step device tensors shared by all QSA layers (created once, attached to the Qwen4State):
    state.qsa_pos      [1, 32] int32 ROW_MAJOR: position of the token each user decodes this step (advanced on device
                       by the last QSA layer of the step when advance=True)
    state.qsa_pt       [32, MB] int32 ROW_MAJOR: device copy of state.page_table (MB = max_blocks rounded up to 16)
    state.qsa_rope     [MB * 64, 64] fp32 ROW_MAJOR rope table
    state.qsa_qc       [32, 160] bf16 TILE constant tiles
    state.idx_rawbuf[li] [32, 512] bf16 ROW_MAJOR: raw indexer keys of the incomplete 4-token group (slot pos % 4)"""
    if getattr(state, "qsa_pos", None) is not None:
        return
    import numpy as np

    pt = np.asarray(state.page_table, dtype=np.int32)
    MB = (pt.shape[1] + 15) // 16 * 16
    ptp = torch.zeros(32, MB, dtype=torch.int32)
    ptp[:, : pt.shape[1]] = torch.from_numpy(pt)
    RM = ttnn.ROW_MAJOR_LAYOUT
    state.qsa_MB = MB
    state.qsa_pos = dev(torch.zeros(1, 32, dtype=torch.int32), md, ttnn.int32, layout=RM)
    state.qsa_pt = dev(ptp, md, ttnn.int32, layout=RM)
    state.qsa_rope = dev(rope_table(MB * BLOCK), md, ttnn.float32, layout=RM)
    state.qsa_qc = dev(qsa_consts(), md)
    if not hasattr(state, "idx_rawbuf"):
        state.idx_rawbuf = {}


class QsaAttnLayer:
    """Attention half of QSA layer li. hin/hout: [32, 8192] fp32 per chip (sharded [64, 8192]). Caches from the
    Qwen4State: k[li], v[li] [num_blocks, 1, 64, 256] bf16 (per chip: local kv head), idx_comp[li]
    [num_blocks, 1, 16, 128] bf16 (replicated); idx_rawbuf[li] [32, 512] bf16 ROW_MAJOR (created here if absent).
    advance=True on the last QSA layer of a step: the program increments qsa_pos[u] (u < B, active) after use.
    The page table (state.qsa_pt) and positions (state.qsa_pos) are read on device every step (only their addresses
    and the page-table width are baked into the program), so host rewrites in place take effect without a rebuild."""

    def __init__(self, shared, L, li, B, hin, hout, state, advance=False, debug=None, active=None):
        md = shared.md
        self.md, self.B, self.li = md, B, li
        from tt.weights import load_hc

        qsa_step_tensors(state, md, B)
        if li not in state.idx_rawbuf:
            state.idx_rawbuf[li] = dev(torch.zeros(32, 512), md, layout=ttnn.ROW_MAJOR_LAYOUT)
        hcw = load_hc(L, f"layers.{li}.attn_hyper_connection.", f"L{li}.attn_hc")
        pw, p0 = packed_weights(L, li, md)
        G = NATT // B
        MB = state.qsa_MB
        max_own = (MB + G - 1) // G
        assert (
            not use_stream(MB) or max_own * 16 <= 65536
        ), f"QSA_STREAM: uint16 key indices, {max_own * 16} keys per core"
        keys_tiles = max(1, (max_own * 64 + 4095) // 4096)
        t = dict(
            hin=hin,
            cst=shared.cst,
            hnw=hcw.nw,
            hwd=pw["hw"],
            wp=pw["wp"],
            wo=pw["wo"],
            hout=hout,
            dbgx=shared.dbgx,
            dbgo=shared.dbgo,
            ts=shared.ts,
            rb=shared.rb,
            gsem_addr=shared.gsem_addr,
            pos=state.qsa_pos,
            pt=state.qsa_pt,
            kc=state.k[li],
            vc=state.v[li],
            cc=state.idx_comp[li],
            raw=state.idx_rawbuf[li],
            rope=state.qsa_rope,
            qc=state.qsa_qc,
            nw=dev(norm_weights(L, li), md),
            # active-slot mask (tt.fused.common.active_tensor): slots u < B with 0 do no cache writes, no attention
            # and no qsa_pos advance; their hout rows are don't-care. None: all slots active.
            act=active,
        )
        if debug:
            t.update(debug)
        self.t = t
        self.res_tag, self.res_blob, self.res_p0 = res_new_tag(), pw["hw"], [p0["hw"][j] for j in HC]
        self._bargs = (md, t, B, G, p0, MB * 4, keys_tiles)
        self._adv = int(advance)
        self.rebuild()
        self.io = io_tensors(t)

    def rebuild(self):
        self.progs = [build(*self._bargs, par, self._adv, res=res_args(self)) for par in range(2)]
        self.la = self.progs[0][1]

    def run(self, par=0):
        ttnn.generic_op(self.io, self.progs[par][0])


IO_KEYS = (
    "hin",
    "cst",
    "hnw",
    "hwd",
    "wp",
    "wo",
    "hout",
    "dbgx",
    "dbgo",
    "ts",
    "rb",
    "pos",
    "pt",
    "kc",
    "vc",
    "cc",
    "raw",
    "rope",
    "qc",
    "nw",
    "dbgs",
    "dbgt",
    "dbgm",
    "dbga",
    "act",
)


def io_tensors(t):
    return [t[k] for k in IO_KEYS if t.get(k) is not None]
