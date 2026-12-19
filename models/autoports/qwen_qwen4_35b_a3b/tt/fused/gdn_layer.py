# SPDX-License-Identifier: Apache-2.0
"""Fused GDN decode layer, attention half (kernels/gdn_layer.cpp): roles, bank-packed weights, program builder.

GdnShared holds what all layer programs share (const tiles, timestamp tensor, all-reduce receive slots and global
semaphores, debug outputs). GdnAttnLayer(shared, L, li, B, S, cs, hin, hout) builds the two parity programs of one
layer; run(par) launches one. Parity 0 is the attention all-reduce of a layer, parity 1 the MoE all-reduce.
"""
import os

import torch
from tt.fused.common import LayoutAlloc, const_tiles, core, crs, f32_bits, ts_tensor
from tt.fused.pack import balanced_banks, pack_blobs, tiles_of
from tt.fused.pack_key import pack_dir

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/gdn_layer.cpp"
EPS = 1e-6
HC = list(range(64))
LEAD = list(range(0, 64, 8))
HUB = 109
PROJ = list(range(93))
GDN = list(range(93, 109))
RED = list(range(99, 108))  # HC-mix down reducers (GDN cores in row 9, idle during the mix; docs/HC_MIX.md)
HCR = list(range(66))  # rectangle (0,0)-(10,5)
XFR = list(range(99))  # rectangle (0,0)-(10,8)
HXF = "fp32" if os.environ.get("QWEN4_HX_FP32", "1") == "1" else "bf16"  # hyper state format (bisect switch)
BA_BF16 = os.environ.get("QWEN4_BA_BF16", "1") == "1"  # b|a projection tile with bf16 weights on core 92
NBF8 = 192 if BA_BF16 else 193
PACK_CACHE = os.environ.get("QWEN4_PACK_CACHE", "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_tt/packed_v1")

# ---- resident HC blob (docs/HC_MIX.md, "Resident HC blob"). Every HC-mix program (GDN, MoE, QSA) keeps its wd/wu
# CBs (36 + 32 bfp8 tiles) on the HC cores at the same CB-region offset RES_OFF, with a 64 B tag below it (last bytes
# of a pad CB). A program linked to its successor (link_resident) reads the successor's blob from DRAM into that
# region after its own HC mix has consumed it, waits for the reads, then writes the successor's tag. The successor
# reads its blob from DRAM only if the tag is not its own, and clears the tag either way, so a blob is used at most
# once and only right after the program that wrote it. Link only programs that run back to back in every execution
# (same trace, nothing between them on the HC cores): a foreign program between them could reuse the region.
RES = os.environ.get("QWEN4_HC_RES", "1") == "1"
RES_TILES = (36, 32)  # wd, wu (bfp8)
RES_OFF = 0x12F6C0  # CB-region offset of wd (CB base + RES_OFF); wd + wu end 72.3 KB higher, 32 KB under the lowest
# L1 buffer of the decode mesh (check_l1 asserts it per program)
_res_tags = [int.from_bytes(os.urandom(2), "little") << 16]  # salted counter: a stale tag of another process never
# matches


def res_new_tag():
    _res_tags[0] += 1
    return _res_tags[0]


def res_place(la, cores, fmt="bfp8"):
    """Place a pad CB, then wd and wu (RES_TILES) so that wd starts at RES_OFF on every core of `cores`.
    Call after all other CBs of those cores are placed. The tag is the last 64 B of the pad."""
    top = (max(la.top[c] for c in cores) + la.ALIGN - 1) // la.ALIGN * la.ALIGN
    assert top + 64 <= RES_OFF, f"HC-core CBs end at {top:#x}, past the resident blob at {RES_OFF:#x} - 64"
    idx = len(la.ids)
    assert idx < 64, "out of CB ids"
    la.ids["rpad"], la.offs["rpad"], la.where["rpad"] = idx, top, sorted(cores)
    f = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=64)
    la.descs.append(
        ttnn.CBDescriptor(total_size=RES_OFF - top, core_ranges=crs([core(c) for c in cores]), format_descriptors=[f])
    )
    for c in cores:
        la.top[c] = RES_OFF
    la.add("wd", fmt, RES_TILES[0], cores)
    la.add("wu", fmt, RES_TILES[1], cores)
    assert la.offs["wd"] == RES_OFF


def res_args(layer):
    """Common DM args of the resident blob: own tag, successor's tag (0: none), successor's blob DRAM address."""
    nxt = getattr(layer, "res_next", None)
    if nxt is None:
        return [layer.res_tag, 0, 0]
    return [layer.res_tag, nxt.res_tag, nxt.res_blob.buffer_address()]


def link_resident(progs):
    """progs: the HC-mix layer objects of one trace in execution order, None for any other program in between (the
    link is cut there). Each object has res_tag, res_blob, res_p0 (first page per HC core) and rebuild()."""
    if not RES:
        return 0
    n = 0
    for a, b in zip(progs, progs[1:]):
        if a is None or b is None or not hasattr(a, "res_tag") or not hasattr(b, "res_tag"):
            continue
        assert list(a.res_p0) == list(b.res_p0), "resident blob: successor packs its HC blob on other pages"
        a.res_next = b
        n += 1
    for a in progs:
        if a is not None and getattr(a, "res_next", None) is not None:
            a.rebuild()
    return n


def link_decoder(dec):
    """Link the resident HC blob along each trace of a tt.fused.decoder.Qwen4Decoder (call before capture). The
    program list entries are (name, callable); a layer program's callable is `lambda p=p: p.run(..)` or a bound
    p.run. Programs without resident-blob support (PLE, LM head, ...) cut the chain. Returns links per trace."""

    def obj(f):
        o = getattr(f, "__self__", None)
        if o is None and getattr(f, "__defaults__", None):
            o = f.__defaults__[0]
        return o if hasattr(o, "res_tag") else None

    return [link_resident([obj(f) for _, f in seq]) for seq in (dec.prog_a, dec.prog_b, dec.prog_bl) if seq]


def dev(t, md, fmt=ttnn.bfloat16, shard=False, layout=ttnn.TILE_LAYOUT):
    mapper = ttnn.ShardTensorToMesh(md, dim=0) if shard else ttnn.ReplicateTensorToMesh(md)
    x = ttnn.from_torch(t, dtype=fmt, layout=layout, mesh_mapper=mapper)
    return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def cached(key, md, build):
    """build() -> (host tensor, meta); host tensors cached as tensorbin + meta as .pt."""
    os.makedirs(PACK_CACHE, exist_ok=True)
    pt, pm = os.path.join(PACK_CACHE, key + ".tensorbin"), os.path.join(PACK_CACHE, key + ".meta.pt")
    if os.path.exists(pt) and os.path.exists(pm):
        host, meta = ttnn.load_tensor(pt), torch.load(pm)
    else:
        host, meta = build()
        ttnn.dump_tensor(pt + ".tmp.tensorbin", host)
        os.replace(pt + ".tmp.tensorbin", pt)
        torch.save(meta, pm)
    return ttnn.to_device(host, md, memory_config=ttnn.DRAM_MEMORY_CONFIG), meta


def _packed_host(L, li, md):
    """Bank-packed blobs: HC (wd | wu per HC core, replicated), projection (per proj core, per chip),
    out-proj (column j per HC core, per chip). Returns device tensors and first pages per core."""
    pa = f"layers.{li}.attn_hyper_connection."
    wdT = torch.zeros(8192, 288)
    wdT[:, :256] = L.raw(pa + "input_mix_weight_down.weight").float().T
    wdT[:, 256:260] = L.raw(pa + "block_inject_weight.weight").float().T
    td = tiles_of(wdT)  # [256, 9]
    tu = tiles_of(L.raw(pa + "input_mix_weight_up.weight").float().T.contiguous())  # [8, 256]
    hb = []
    for j in HC:
        a = [td[s * 64 + j, n] for s in range(4) for n in range(9)]
        b = [tu[k, s * 64 + j] for s in range(4) for k in range(8)]
        hb.append(torch.stack(a + b))
    hw, p_hw = pack_blobs(hb, balanced_banks([x.shape[0] for x in hb]))
    pf = f"layers.{li}.linear_attn."
    wqkv = L.raw(pf + "in_proj_qkv.weight").float()
    wz = L.raw(pf + "in_proj_z.weight").float()
    wb = L.raw(pf + "in_proj_b.weight").float()
    wa = L.raw(pf + "in_proj_a.weight").float()
    wout = L.raw(pf + "out_proj.weight").float()
    wps, wos, wbas = [], [], []
    for ch in range(2):
        qi = torch.arange(1024 * ch, 1024 * ch + 1024)
        idx = torch.cat([qi, 2048 + qi, 4096 + torch.arange(2048 * ch, 2048 * ch + 2048)])
        wch = torch.cat(
            [wqkv[idx], wz[2048 * ch : 2048 * ch + 2048], wb[16 * ch : 16 * ch + 16], wa[16 * ch : 16 * ch + 16]], 0
        )
        tp = tiles_of(wch.T.contiguous())  # [64, 193]
        pb = []
        for p in PROJ:
            ns = [p + 93 * i for i in range(3) if p + 93 * i < NBF8]  # tile 192 (b|a): bf16, separate (wba)
            pb.append(torch.cat([tp[:, n] for n in ns]))
        if ch == 0:
            bk_p = balanced_banks([x.shape[0] for x in pb])
        wp, p_wp = pack_blobs(pb, bk_p)
        to = tiles_of(wout[:, 2048 * ch : 2048 * ch + 2048].T.contiguous())  # [64, 64]
        ob = [to[:, j] for j in HC]
        if ch == 0:
            bk_o = balanced_banks([x.shape[0] for x in ob])
        wo, p_wo = pack_blobs(ob, bk_o)
        wps.append(wp)
        wbas.append(wch[-32:].T.contiguous())  # [2048, 32]: b (16) | a (16)
        wos.append(wo)
    t = dict(
        hw=ttnn.from_torch(
            hw, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
        ),
        wba=ttnn.from_torch(
            torch.cat(wbas), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0)
        ),
        wp=ttnn.from_torch(
            torch.cat(wps), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0)
        ),
        wo=ttnn.from_torch(
            torch.cat(wos), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0)
        ),
    )
    return t, dict(hw=p_hw, wp=p_wp, wo=p_wo)


def read_chains(md, p0, k=None):
    """DRAM read chains: per bank, the readers of one blob class (wp: proj cores, wo: HC cores) in k parallel chains;
    a reader waits for the token of the reader k places before it in its bank's list and passes its own on when its
    read is in. Keeps ~3 streams per bank instead of ~12-20 (hardware.md: 24-33 readers near the banks reach
    ~475 GB/s, 110+ ~300-380). Per core: [wait, succ x, succ y] for wp, then for wo (succ x 0xFFFF: none).
    GDN_CHAINS=0 disables (no waits)."""
    k = int(os.environ.get("GDN_CHAINS", "0")) if k is None else k
    out = {i: [0, 0xFFFF, 0] + [0, 0xFFFF, 0] for i in range(110)}
    if k <= 0:
        return out
    for slot, key, cores in ((0, "wp", PROJ), (3, "wo", HC)):
        per_bank = {}
        for i in cores:
            per_bank.setdefault(p0[key][i] % 8, []).append(i)
        for lst in per_bank.values():
            for pos, i in enumerate(lst):
                out[i][slot] = 1 if pos >= k else 0
                if pos + k < len(lst):
                    c = md.worker_core_from_logical_core(core(lst[pos + k]))
                    out[i][slot + 1], out[i][slot + 2] = c.x, c.y
    return out


def build(md, L, li, t, B, p0, par=0, res=(0, 0, 0)):
    """Program for both chips. t: dict of device tensors. res: res_args() (own tag, successor tag, successor blob)."""
    la = LayoutAlloc()
    hcp = HC + [HUB]
    if RES:  # act first (it spans the HC cores and would otherwise sit at the GDN-core peak, over the blob region)
        la.add("act", "bf16", 1, PROJ + GDN)
    for name, fmt, n, cores in [
        ("xf", "bf16", 64, XFR + [HUB]),
        ("of", "bf16", 64, HCR + [HUB]),
        ("r", "bf16", 4, HCR + [HUB]),
        ("h", "bf16", 8, HCR + [HUB]),
        ("inj", "bf16", 4, HCR + [HUB]),
        ("hcst", "bf16", 12, hcp),
        ("x", HXF, 4, HC),
        ("xe", HXF, 4, HC),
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
        ("hn", HXF, 4, HC),
        ("ssr", "fp32", 8, LEAD + [HUB]),
        ("ssl", "fp32", 1, LEAD),
        ("hs", "fp32", 16, [HUB]),
        ("wba", "bf16", 64, [92]),  # core 92 is proj-only: low in its own L1, below the HC-core stack
        ("gg", "bf16", 64, [HUB]),
        ("wp", "bfp8", 192, PROJ),
        ("po", "bf16", 3, PROJ),
        ("pcs", "bf16", 9, PROJ),
        ("pcw", "bf16", 12, PROJ),
        ("py", "fp32", 3, PROJ),
        ("pf", "fp32", 3, PROJ),
        ("gx", "bf16", 17, GDN),
        ("cst", "bf16", 108, GDN),
        ("adt", "fp32", 2, GDN),
        ("gnw", "bf16", 4, GDN),
        ("gy", "fp32", 13, GDN),
        ("gsq", "fp32", 4, GDN),
        ("rn", "fp32", 2, GDN),
        ("qk", "fp32", 8, GDN),
        ("t", "fp32", 3, GDN),
        ("gb", "fp32", 2, GDN),
        ("qkv0", "fp32", 8, GDN),
        ("t1", "fp32", 2, GDN),
        ("sc", "fp32", 2, GDN),
        ("S", "fp32", 32, GDN),
        ("sv", "fp32", 16, GDN),
        ("vr", "fp32", 4, GDN),
        ("u", "fp32", 4, GDN),
        ("kc", "fp32", 4, GDN),
        ("sn", "fp32", 32, GDN),
        ("gr", "fp32", 2, GDN),
        ("O", "fp32", 8, GDN),
        ("gtmp", "fp32", 4, GDN),
        ("out", "bf16", 4, GDN),
        # down reducers last: on top of the GDN stack (GDN cores have ~230 KB below the HC-core peak)
        ("rdp", "fp32", 64, RED),
        ("rh", "bf16", 4, RED),
        ("rt1", "fp32", 1, RED),
        ("rcs", "bf16", 12, [RED[-1]]),
        ("act", "bf16", 1, PROJ + GDN),  # active-slot mask page (128 B used)
    ]:
        if RES and name in ("wd", "wu", "act"):
            continue
        la.add(name, fmt, n, cores)
    if RES:
        res_place(la, HC)
    print(f"CB ids {len(la.ids)}, peak L1 for CBs {la.peak_kb():.1f} KB")
    la.check_l1(md, [t["rb"].buffer_address()] + list(t["gsem_addr"]), "gdn_layer")
    sems = dict(
        sem_ss=0,
        sem_dp=1,
        sem_r=2,
        sem_h=3,
        sem_xf=4,
        sem_gx=5,
        sem_cs=6,
        sem_of=7,
        sem_g=8,
        sem_xg=9,
        sem_wr=10,
        sem_go=11,
        sem_og=12,
        sem_twp=13,  # DRAM read chains (proj weights, out-proj weights)
        sem_gz=13,  # GDN cores (gz_split: z tiles); same id as sem_twp, which lives on the projection cores only
        sem_two=14,
        sem_xw=15,  # HC cores: weight-read release from the hub (x_first; the hub counts x-ins on sem_wr)
    )
    named = la.named_args() + list(sems.items()) + [("emb", 1 if t.get("emb_table") is not None else 0)]
    named += [("ba_core", 92 if BA_BF16 else 255)]
    named += [("x_first", int(os.environ.get("GDN_X_FIRST", "0")))]
    named += [("res", int(RES))]
    # HC cores: wo after wp (wp pushed first). Default on for B <= 8: whole model bit-identical (job30/job33),
    # B=1 4K -0.27 ms/step; B=32 +0.16 ms (job30, ROUTES=text), so off there.
    named += [("wo_late", int(os.environ.get("GDN_WO_LATE", "1" if B <= 8 else "0")))]
    named += [("conv_early", int(os.environ.get("GDN_CONV_EARLY", "1")))]  # HC cores: conv inputs read at GO
    named += [("wo_after_xf", int(os.environ.get("GDN_WO_AFTER_XF", "1")))]  # wo_late: wo reads after xf lands
    named += [("proj_send_first", int(os.environ.get("GDN_PROJ_SEND_FIRST", "0")))]  # proj: sends before cs writes
    named += [("gz_split", int(os.environ.get("GDN_GZ_SPLIT", "0")))]  # GDN core starts without the z tiles
    named += [("ba_first", int(os.environ.get("GDN_BA_FIRST", "0")))]  # b|a core: b|a tile first
    named += [("xf_split", int(os.environ.get("GDN_XF_SPLIT", "0")))]  # hub xf multicast in 2 halves, both NOCs
    # xf_direct / h_direct: HC cores multicast mixed x, reducers multicast h, without the hub hop (moe_layer pattern)
    named += [
        ("xf_direct", int(os.environ.get("GDN_XF_DIRECT", "0"))),
        ("h_direct", int(os.environ.get("GDN_H_DIRECT", "0"))),
    ]
    # norm_batch: qk_norm / out_norm with several tiles per DST batch (fewer inits and handshakes), same ops
    named += [("norm_batch", int(os.environ.get("GDN_NORM_BATCH", "0")))]
    # NOC of the HC dp partial sends: 1 = the other NOC (NCRISC's: DRAM weight reads run there), 0 = BRISC's own
    named += [
        ("dp_noc", int(os.environ.get("GDN_DP_NOC", "0")))
    ]  # 0 own NOC (measured best at B=1 and 32), 1 other, 2 by B
    named += [
        ("rd_cap", int(os.environ.get("GDN_RD_CAP", "8"))),
        # rd_on of every rd_den weight chunks over the other NOC (SPLIT=on/den; 1/2 best measured vs 1/3, 1/4, 0)
        (
            "mm_hifi4",
            int(os.environ.get("GDN_MM_HIFI4", "1")),
        ),  # proj / out-proj fidelity: HiFi2 measured no faster (unpack-bound)
        ("rd_on", int(os.environ.get("GDN_RD_SPLIT", "1/2").split("/")[0])),
        ("rd_den", int(os.environ.get("GDN_RD_SPLIT", "1/2").split("/")[1])),
    ]  # HC weight-read chunks in flight (8 best: xf 52 us vs 59-69)
    allc = list(range(110))
    cores = crs([core(i) for i in allc])

    def noc(i):
        return md.worker_core_from_logical_core(core(i))

    hc0, hc1 = noc(0), noc(65)
    xf0, xf1 = noc(0), noc(98)
    hub = noc(HUB)
    common = [
        t["hin"],
        t["cst"],
        t["hnw"],
        t["hwd"],
        t["hwu"],
        t["wp"],
        t["wo"],
        t["cs"],
        t["cw"],
        t["adt"],
        t["gnw"],
        t["S"],
        t["hout"],
        t["dbgx"],
        t["dbgo"],
        t["ts"],
    ]
    common = [x.buffer_address() for x in common] + [B, t["rb"].buffer_address() + 2048 * par, t["gsem_addr"][par]]
    common += [hc0.x, hc0.y, hc1.x, hc1.y, len(HCR), xf0.x, xf0.y, xf1.x, xf1.y, len(XFR), hub.x, hub.y]
    assert len(common) == 31
    for h in range(16):
        c = noc(GDN[h])
        common += [c.x, c.y]
    for j in range(64):
        c = noc(j)
        common += [c.x, c.y]
    assert len(common) == 63 + 128
    a0, a1 = noc(0), noc(109)
    common += [a0.x, a0.y, a1.x, a1.y, 110]
    emb = t.get("emb_table") is not None
    common += [t["tokens"].buffer_address(), t["emb_table"].buffer_address()] if emb else [0, 0]
    common += [t["wba"].buffer_address()]
    assert len(common) == 199
    for i in RED:
        c = noc(i)
        common += [c.x, c.y]
    assert len(common) == 217
    common += [t["active"].buffer_address() if t.get("active") is not None else 0]  # A_ACT
    assert len(common) == 218
    common += list(res)  # A_RES: own tag, successor tag, successor blob address
    chains = read_chains(md, p0)
    rt = []
    for i in allc:
        lead = noc((i // 8) * 8) if i < 64 else noc(0)
        sib = noc(GDN[(i - 93) & ~1]) if i in GDN else noc(0)
        rt.append(
            (
                core(i),
                [
                    i,
                    lead.x,
                    lead.y,
                    sib.x,
                    sib.y,
                    p0["hw"][i] if i in HC else 0,
                    p0["wp"][i] if i in PROJ else 0,
                    p0["wo"][i] if i in HC else 0,
                ]
                + chains[i],
            )
        )
    trt = [(core(i), [i]) for i in allc]
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[la.ids["S"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    modes[la.ids["sc"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if os.environ.get("QWEN4_XE_U2D", "1") == "1":  # bisect switch
        modes[la.ids["xe"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    roles = [
        UnifiedCompileTimeCoreDescriptor("is_hc", crs([core(i) for i in HC]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_leader", crs([core(i) for i in LEAD]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_hub", crs([core(HUB)]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_proj", crs([core(i) for i in PROJ]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_gdn", crs([core(i) for i in GDN]), 1, 0),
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
            sem_dp=RED + [HUB],  # reducers: 64 HC partials; hub: 9 reducer results
            sem_r=HCR,
            sem_h=HCR,
            sem_xf=XFR,
            sem_gx=GDN,
            sem_cs=GDN,
            sem_of=HCR,
            sem_g=[HUB],
            sem_xg=[HUB],
            sem_wr=[HUB],
            sem_go=nohub,
            sem_og=[HUB],
            sem_twp=PROJ + GDN,  # id 13: sem_twp on PROJ, sem_gz on GDN
            sem_two=HC,
            sem_xw=HCR,
        )
        sem_d = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=crs([core(c) for c in sem_cores[k]]), initial_value=0)
            for k, i in sems.items()
            if k != "sem_gz"  # shares id 13 with sem_twp (core set PROJ + GDN)
        ]
        prog = ttnn.ProgramDescriptor(kernels=kr.kernels, cbs=la.descs, semaphores=sem_d)
        g = kr.get_group_by_arg("is_hub", 1)
        src, dst = md.get_fabric_node_id(coord), md.get_fabric_node_id(other)
        hc_ = core(HUB)
        for kidx, link in ((g.ncrisc_kernel_index, 0), (g.brisc_kernel_index, 1)):
            args = prog.kernels[kidx].runtime_args[hc_.x][hc_.y]
            args.extend([int(dst.mesh_id), int(dst.chip_id)])
            args.extend(ttnn.setup_fabric_connection(md, src, dst, link, prog, hc_))
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
    return mpd, la


_PACKED_MEMO = {}


def packed_weights(L, li, md):
    """Device tensors {hw, wp, wo, wba} and first pages per core (disk cache; one device copy per mesh and layer)."""
    k = (id(md), li)
    if k not in _PACKED_MEMO:
        _PACKED_MEMO[k] = _packed_weights(L, li, md)
    return _PACKED_MEMO[k]


def _packed_weights(L, li, md):
    PACK_CACHE = pack_dir(_packed_host)  # cache dir keyed by the packing code (tt/fused/pack_key.py)
    out, meta = {}, None
    hosts = {}

    def b():
        nonlocal hosts
        hosts, m = _packed_host(L, li, md)
        return None, m

    keys = {k: f"L{li}.gdn_attn{2 if BA_BF16 else 3}.{k}" for k in ("hw", "wp", "wo", "wba")}
    if all(os.path.exists(os.path.join(PACK_CACHE, keys[k] + ".tensorbin")) for k in keys) and os.path.exists(
        os.path.join(PACK_CACHE, f"L{li}.gdn_attn{2 if BA_BF16 else 3}.meta.pt")
    ):
        meta = torch.load(os.path.join(PACK_CACHE, f"L{li}.gdn_attn{2 if BA_BF16 else 3}.meta.pt"))
        for k in keys:
            out[k] = ttnn.to_device(
                ttnn.load_tensor(os.path.join(PACK_CACHE, keys[k] + ".tensorbin")),
                md,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return out, meta
    os.makedirs(PACK_CACHE, exist_ok=True)
    hosts, meta = _packed_host(L, li, md)
    for k in keys:
        p = os.path.join(PACK_CACHE, keys[k] + ".tensorbin")
        ttnn.dump_tensor(p + ".tmp.tensorbin", hosts[k])
        os.replace(p + ".tmp.tensorbin", p)
        out[k] = ttnn.to_device(hosts[k], md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    torch.save(meta, os.path.join(PACK_CACHE, f"L{li}.gdn_attn{2 if BA_BF16 else 3}.meta.pt"))
    return out, meta


class GdnShared:
    """Tensors shared by all fused layer programs on the mesh."""

    def __init__(self, md):
        self.md = md
        self.cst = dev(const_tiles(), md)
        self.ts = ts_tensor(md)
        self.dbgx = dev(torch.zeros(64, 2048), md, shard=True)
        self.dbgo = dev(torch.zeros(64, 2048), md, shard=True)
        rb_cfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs([core(j) for j in HC]), [64, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.rb = ttnn.from_torch(
            torch.zeros(64 * 64, 32, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            memory_config=rb_cfg,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        self.gsems = [ttnn.create_global_semaphore(md, crs([core(j) for j in HC]), 0) for _ in range(2)]
        self.gsem_addr = [ttnn.get_global_semaphore_address(g) for g in self.gsems]


class GdnAttnLayer:
    """Attention half of GDN layer li. S: [2*32*16*128, 128] fp32 sharded; cs: [2*96, 4096] bf16 sharded;
    hin/hout: [32, 8192] fp32 per chip (sharded [64, 8192])."""

    def __init__(self, shared, L, li, B, S, cs, hin, hout, tokens=None, emb_table=None, active=None):
        """tokens/emb_table (layer 0): build the hyper state from token ids in L1 instead of reading hin.
        active: optional tt.fused.common.active_tensor(md). Slots with 0 keep S and their conv-state rows
        bit-identical; their hout rows are don't-care. None: every slot is active."""
        md = shared.md
        self.md = md
        hcw_nw = None
        from tt.weights import load_gdn, load_hc

        hcw = load_hc(L, f"layers.{li}.attn_hyper_connection.", f"L{li}.attn_hc")
        gw = load_gdn(L, li)
        gnw = torch.zeros(32, 128)
        gnw[0] = L.raw(f"layers.{li}.linear_attn.norm.weight").float()
        pw, p0 = packed_weights(L, li, md)
        t = dict(
            hin=hin,
            cst=shared.cst,
            hnw=hcw.nw,
            hwd=pw["hw"],
            hwu=pw["hw"],
            wp=pw["wp"],
            wo=pw["wo"],
            wba=pw["wba"],
            cs=cs,
            cw=gw["dec_cw"],
            adt=gw["dec_adt"],
            gnw=dev(gnw, md),
            S=S,
            hout=hout,
            dbgx=shared.dbgx,
            dbgo=shared.dbgo,
            ts=shared.ts,
            rb=shared.rb,
            gsem_addr=shared.gsem_addr,
            tokens=tokens,
            emb_table=emb_table,
            active=active,
        )
        self.t = t
        self.res_tag, self.res_blob, self.res_p0 = res_new_tag(), pw["hw"], [p0["hw"][j] for j in HC]
        self._bargs = (md, L, li, t, B, p0)
        self.rebuild()
        self.io = [
            t[k]
            for k in (
                "hin",
                "cst",
                "hnw",
                "hwd",
                "hwu",
                "wp",
                "wo",
                "cs",
                "cw",
                "adt",
                "gnw",
                "S",
                "hout",
                "dbgx",
                "dbgo",
                "ts",
                "rb",
            )
        ]
        if active is not None:
            self.io.append(active)

    def rebuild(self):
        self.progs = [build(*self._bargs, par, res=res_args(self)) for par in range(2)]
        self.la = self.progs[0][1]

    def run(self, par=0):
        ttnn.generic_op(self.io, self.progs[par][0])
