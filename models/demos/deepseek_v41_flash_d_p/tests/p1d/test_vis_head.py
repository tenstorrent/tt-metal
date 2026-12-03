# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""vis (pone G1 / V-1; G0m with VIS_MODE=mock): image tokens through P's served MoE head (MOE_IMPL=block, fused head,
ttnn.bringup.moe_block.moe_head) with bias_vl, and the embedding override, on 4x8 FABRIC_1D_RING. Real gate weights
of layer VIS_LAYER (checkpoint order: the head's expert ids are checkpoint ids), random x, one chunk. tt/vision_p.py.

Device checks (bit-exact, the head's routing rows - expert ids + bf16 weights of every owned token):
  a  the extended bias with an all-text selector == the stock bias                       (P_VIS on, text: unchanged)
  b  an all-image selector == the stock kernel holding bias_vl in every lane              (the bias_vl pages)
  c  a mixed mask (spans across row tiles, SP rows, single lanes): every token's row == a's where it is text, b's where
     it is an image token                                                                (the row-tile / lane mapping)
  d  a text chunk after the image chunk == a                                              (the selector reset)
  e  the override: device emb * keep + table[index] == the host rule, bit for bit         (P's rows, the buckets)
Host reference (the checkpoint's Gate in fp32: rank = sqrt(softplus(x W^T)) + where(image, bias_vl, bias), top 6):
expert-set agreement of the image chunk's tokens with bias_vl vs the text chunk's with bias (the device logits are
HiFi3 bf16 x bf16, so near ties differ the same way for both), and vs the WRONG bias (must be clearly lower).
Env: VIS_MESH "4x8"; VIS_FAB "1d_ring"; VIS_LAYER 3; VIS_CHUNK 5120; VIS_MODE "mock" | "device"; VIS_OUT <dir>.
"""

import os
import time
import types

import pytest
import torch
from loguru import logger

import ttnn

R, C = (int(v) for v in os.environ.get("VIS_MESH", "4x8").split("x"))
FAB = os.environ.get("VIS_FAB", "1d_ring")
LAYER = int(os.environ.get("VIS_LAYER", "3"))
CHUNK = int(os.environ.get("VIS_CHUNK", "5120"))
MODE = os.environ.get("VIS_MODE", os.environ.get("PFAB_MODE", "mock"))
OUT = os.environ.get("VIS_OUT", os.environ.get("PFAB_OUT", "/tmp"))
ID = f"vis-head-L{LAYER}-{R}x{C}-{FAB}-{CHUNK}-{MODE}"


def _params():
    from models.demos.common.bringup.testing.harness import spec
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(spec()))
    p["num_command_queues"] = int(
        os.environ.get("VIS_CQS", "2")
    )  # (pone's D+P mesh: 2 CQs; the override upload uses CQ 1)
    p["fabric_config"] = {
        "torus_xy": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "1d": ttnn.FabricConfig.FABRIC_1D,
        "1d_ring": ttnn.FabricConfig.FABRIC_1D_RING,
    }[FAB]
    return p


def _chips(t):
    """every chip's shard, flattened, in mesh order (row-major)"""
    return [ttnn.to_torch(s).reshape(-1) for s in ttnn.get_device_tensors(t)]


def _mask(n, w):
    """image spans that exercise every case: a whole row tile, spans across row tiles / SP rows, single lanes"""
    m = torch.zeros(n, dtype=torch.bool)
    for o, k in [(64, 32), (100, 74), (w - 20, 61), (2 * w + 5, 1), (2 * w + 40, 2), (3 * w - 300, 700), (n - 33, 33)]:
        m[o : min(n, o + k)] = True
    return m


@pytest.mark.parametrize(
    "mesh_device, device_params", [pytest.param((R, C), _params(), id=ID)], indirect=["mesh_device", "device_params"]
)
@pytest.mark.timeout(3600)
def test_vis_head(mesh_device, device_params):
    from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import Config
    from models.demos.deepseek_v41_flash_d_p.reference.weights import Checkpoint
    from models.demos.deepseek_v41_flash_d_p.tt import vision_p as VP
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_v2_adapter import (
        TtMoEBlockV2Layer,
        _apply_core_cap,
        _mb,
        block_dims,
        block_dtypes,
    )
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import model_path

    mesh = mesh_device
    mb = _mb()
    logger.info(f"VIS {ID}: mesh {tuple(mesh.shape)} fabric {ttnn.get_fabric_config()}")
    path = model_path()
    ck, cfg = Checkpoint(path), Config.from_dir(path)
    E, H, K = int(cfg.n_experts), int(cfg.dim), int(cfg.topk_experts)
    W = CHUNK // R
    toks = W // C  # (the owned tokens of a chip: mesh column c routes rows [c W / C, (c + 1) W / C) of its SP row)
    # a head-only layer shell (no routed experts): the adapter's block for (mesh, chunk), checkpoint expert order
    L = TtMoEBlockV2Layer.__new__(TtMoEBlockV2Layer)
    L.mesh, L.ck, L.cfg, L.layer, L.chunk, L.own_rows = mesh, ck, cfg, LAYER, CHUNK, True
    L.dims, L.act = block_dims(cfg)
    L.dtypes = block_dtypes()
    L.perm = torch.arange(E)
    L.head_w = None
    _apply_core_cap(mesh)
    t0 = time.time()
    blk = L.block()
    logger.info(
        f"VIS {ID}: block in {time.time() - t0:.1f} s: splits {blk.splits} row blocks {blk.row_blocks} pad {blk.pad_rows}"
    )
    p = f"layers.{LAYER}.ffn."
    w = ck.get(p + "gate.weight")
    b = ck.weight(p + "gate.bias", torch.float32)
    bv = ck.weight(p + "gate.bias_vl", torch.float32)
    s = {k: ck.weight(f"{p}shared_experts.{k}.weight", torch.float32) for k in ("w1", "w3", "w2")}
    host = lambda t: ttnn.from_torch(t.float().contiguous(), dtype=ttnn.float32)  # noqa: E731
    head_w = mb.prepare_moe_head_weights(
        host(s["w1"]),
        host(s["w3"]),
        host(s["w2"]),
        None,
        host(w),
        host(b),
        resources=blk.resources,
        dtypes=blk.dtypes,
        accumulators=blk.accumulators,
    )
    L.head_w = head_w
    stock = head_w.router_bias
    vl_stock = ttnn.from_torch(
        bv.reshape(E, 1).expand(E, 32).contiguous(),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    x = torch.randn(CHUNK, H, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    x_tt = ttnn.from_torch(
        x.reshape(1, 1, CHUNK, H),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(2, 3)),
    )
    # P_VIS on a runtime shim (the override's buffers, the selector)
    shim = types.SimpleNamespace(model=types.SimpleNamespace(mesh=mesh, cfg=cfg, chunk=CHUNK, engram={}))
    V = VP.VisionP(shim, [CHUNK], log=logger.info)

    def call():
        arena = ttnn.allocate_tensor_on_device(blk.arena_spec, mesh)
        head = mb.moe_head(
            x_tt, head_w, resources=blk.resources, dtypes=blk.dtypes, accumulators=blk.accumulators, arena=arena
        )
        ttnn.deallocate(arena)
        if MODE == "mock":
            return None
        ttnn.synchronize_device(mesh)
        return torch.stack([t[: toks * 2 * K].to(torch.int32) & 0xFFFF for t in _chips(head.routing_rows)])

    def vc_of(m):
        k = int(m.sum())
        rows = torch.randn(k, H, generator=torch.Generator().manual_seed(k)).to(torch.bfloat16)
        return VP.VisChunk(0, CHUNK, m, rows)

    m = _mask(CHUNK, W)
    rows_text = call()  # stock bias
    head_w.router_bias = vl_stock
    rows_vl = call()  # stock kernel, bias_vl in every lane
    head_w.router_bias = stock
    V.attach(L, blk)  # the extended bias (layer's control tile + text + bias_vl pages)
    V.begin(None, 0)
    rows_a = call()
    V.begin(vc_of(torch.ones(CHUNK, dtype=torch.bool)), 0)
    rows_b = call()
    V.begin(vc_of(m), 0)
    rows_c = call()
    # e: the override on P's rows (the mixed chunk's buffers are current)
    emb = torch.randn(CHUNK, H, generator=torch.Generator().manual_seed(11)).to(torch.bfloat16)
    e_tt = ttnn.from_torch(
        emb.reshape(1, 1, CHUNK, H),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(2, 3)),
    )
    o_tt = V.override(e_tt)
    V.end()
    V.begin(None, 0)
    rows_d = call()
    V.warm()  # (every bucket's override programs)
    if (
        MODE == "mock"
    ):  # (the device path's ops built + enqueued too: the mock validates them - G1 04:27Z found concat's
        # output_tensor unsupported only on the device because the mock returned before this path)
        V.delim4 = V._dev(torch.zeros(4, H, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (None, 1))
        V.alloc_slots(1, 1024)
        tower = ttnn.from_torch(
            torch.zeros(R, 1, 768, H, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(0, None)),
        )
        V.wave_sink(tower, [(0, "mock_img", 40)], 768)
        mm = torch.zeros(CHUNK, dtype=torch.bool)
        mm[100:142] = True
        vcm = VP.VisChunk(
            0,
            CHUNK,
            mm,
            torch.zeros(42, H, dtype=torch.bfloat16),
            ["mock_img"] * 42,
            torch.tensor([VP.DELIM_START] + list(range(40)) + [VP.DELIM_END]),
        )
        V.begin(vcm, 0)
        assert V.path == "device"
        ttnn.deallocate(
            V.override(
                e_tt
                if e_tt.is_allocated()
                else ttnn.from_torch(
                    emb.reshape(1, 1, CHUNK, H),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(2, 3)),
                )
            )
        )
        V.end()
        ttnn.synchronize_device(mesh)
        logger.info(
            f"PFAB_RESULT {ID}: BUILD_OK (mock: head calls stock / bias_vl / extended text-image-mixed-reset + override + device path (slot, wave_sink, pad, copy) built and enqueued)"
        )
        return
    # ---- device checks
    tok_pos = torch.tensor(
        [r * W + c * toks + j for r in range(R) for c in range(C) for j in range(toks)]
    )  # (chip order)
    flat = lambda t: t.reshape(R * C * toks, 2 * K)  # noqa: E731
    a_ok = torch.equal(rows_a, rows_text)
    b_ok = torch.equal(rows_b, rows_vl)
    img = m[tok_pos]
    want_c = torch.where(img.unsqueeze(1), flat(rows_vl), flat(rows_text))
    c_ok = torch.equal(flat(rows_c), want_c)
    c_bad = int((flat(rows_c) != want_c).any(1).sum())
    d_ok = torch.equal(rows_d, rows_text)
    idx, idx2, table, kb = VP.pack_override(vc_of(m), R)
    o_host = ttnn.to_torch(o_tt, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(R, C), dims=(2, 3))).reshape(
        CHUNK, H
    )
    e_ok = torch.equal(o_host.to(torch.bfloat16), VP.emulate_override(emb, idx, idx2, table))
    # ---- host reference (checkpoint Gate, fp32)
    logits = x.float() @ w.float().t()
    scores = torch.sqrt(torch.nn.functional.softplus(logits))
    sets = lambda rank: torch.sort(rank.topk(K, dim=-1).indices, dim=-1).values  # noqa: E731
    ref_text = sets(scores + b)[tok_pos]
    ref_img = sets(scores + torch.where(m.unsqueeze(1), bv, b))[tok_pos]
    dev = lambda rows: torch.sort(flat(rows)[:, :K].long(), dim=-1).values  # noqa: E731
    agree = lambda d, r, sel: float((d[sel] == r[sel]).all(1).float().mean())  # noqa: E731
    allm = torch.ones_like(img)
    text_agree = agree(dev(rows_text), ref_text, allm)
    img_agree = agree(dev(rows_c), ref_img, img)
    wrong_agree = agree(dev(rows_c), ref_text, img)
    changed = float((ref_img[img] != ref_text[img]).any(1).float().mean())
    res = dict(
        a=a_ok,
        b=b_ok,
        c=c_ok,
        c_bad_tokens=c_bad,
        d=d_ok,
        e=e_ok,
        override_bucket=kb,
        image_tokens=int(img.sum()),
        text_agree=round(text_agree, 5),
        image_agree=round(img_agree, 5),
        image_vs_wrong_bias=round(wrong_agree, 5),
        ref_sets_changed_by_bias_vl=round(changed, 4),
    )
    # ---- latency (TRACKS rule: every PCC / bit-eq test records latency): median of REPS synced reps, wall ms (host + device)
    REPS = int(os.environ.get("VIS_REPS", "5"))

    def med(fn):
        ttnn.synchronize_device(mesh)
        ts = []
        for _ in range(REPS):
            t = time.perf_counter()
            fn()
            ttnn.synchronize_device(mesh)
            ts.append((time.perf_counter() - t) * 1e3)
        return round(sorted(ts)[len(ts) // 2], 3)

    def head_only():
        arena = ttnn.allocate_tensor_on_device(blk.arena_spec, mesh)
        mb.moe_head(
            x_tt, head_w, resources=blk.resources, dtypes=blk.dtypes, accumulators=blk.accumulators, arena=arena
        )
        ttnn.deallocate(arena)

    lat = {}
    head_w.router_bias = stock
    lat["head_stock_ms"] = med(head_only)
    V.attach(L, blk)
    V.begin(None, 0)
    lat["head_ext_text_ms"] = med(head_only)
    vc_mix, vc_all = vc_of(m), vc_of(torch.ones(CHUNK, dtype=torch.bool))
    V.begin(vc_mix, 0)
    lat["head_ext_mixed_ms"] = med(head_only)
    V.begin(vc_all, 0)
    lat["head_ext_image_ms"] = med(head_only)
    # the image chunk's start vs a text chunk's start (begin + override + one head call), synced, median of REPS:
    #   cold: the device idle before it (nothing to overlap: the worst case, e.g. right after the tower's sync);
    #   pipelined: behind PREV head calls of the previous chunk still on CQ 0 (P returned early), the upload prefetched
    #   right after them - the served order. visible = image - text.
    PREV = int(os.environ.get("VIS_PREV_CALLS", "40"))

    def e_dev():
        return ttnn.from_torch(
            emb.reshape(1, 1, CHUNK, H),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(2, 3)),
        )

    def start(vc, prev):
        e = e_dev()
        ttnn.synchronize_device(mesh)
        t = time.perf_counter()
        for _ in range(prev):
            head_only()
        if vc is not None:
            V.prefetch(vc)
        V.begin(vc, 0)
        ttnn.deallocate(V.override(e))
        head_only()
        ttnn.synchronize_device(mesh)
        dt = (time.perf_counter() - t) * 1e3
        V.end()
        return dt, V.t_upload * 1e3, V.t_job * 1e3

    def med_start(vc, prev):
        r = [start(vc, prev) for _ in range(REPS)]
        return [round(sorted(x)[len(x) // 2], 3) for x in zip(*r)]

    for name, vc_ in (("mixed", vc_mix), ("image", vc_all)):
        for mode, prev in (("cold", 0), ("pipelined", PREV)):
            text_ms = med_start(None, prev)[0]
            img_ms, main_ms, job_ms = med_start(vc_, prev)
            lat[f"{name}_{mode}_visible_ms"] = round(img_ms - text_ms, 3)
            lat[f"{name}_{mode}_main_thread_ms"] = main_ms
            lat[f"{name}_upload_job_ms"] = job_ms
    lat["pipelined_prev_head_calls"] = PREV
    V.begin(vc_mix, 0)

    def ov_only():
        e = e_dev()
        ttnn.synchronize_device(mesh)
        t = time.perf_counter()
        ttnn.deallocate(V.override(e))
        ttnn.synchronize_device(mesh)
        return (time.perf_counter() - t) * 1e3

    ov = sorted(ov_only() for _ in range(1))
    lat["override_ops_ms"] = round(ov[len(ov) // 2], 3)
    V.end()
    V.begin(None, 0)
    lat["upload_cq"] = V.cq_up

    # ---- the device path (override rows from the tower's output on the mesh, VisionP.wave_sink): the mixed mask's spans as
    # images (start, aligner rows, end), in tower waves of R images (image i of a wave on mesh row i, every column the
    # whole dim, as DSV41Vision's aligner output); override from the waves == the host rule == the host path, bit for bit
    gd = torch.Generator().manual_seed(21)
    delim = {k: torch.randn(H, generator=gd).to(torch.bfloat16) for k in ("image_start", "image_end", "image_newline")}
    V.delim4 = V._dev(
        torch.stack(
            [torch.zeros(H, dtype=torch.bfloat16), delim["image_start"], delim["image_end"], delim["image_newline"]]
        ),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        (None, 1),
    )
    spans_ = []
    pos = m.nonzero().reshape(-1).tolist()
    for p_ in pos:
        if spans_ and spans_[-1][1] == p_:
            spans_[-1][1] += 1
        else:
            spans_.append([p_, p_ + 1])
    host_rows = torch.zeros(int(m.sum()), H, dtype=torch.bfloat16)
    dkeys, drel, images = [], [], []
    for j, (sa, sb) in enumerate(spans_):
        k = sb - sa
        kinds = (
            [VP.DELIM_START] + list(range(k - 2)) + [VP.DELIM_END]
            if k >= 3
            else ([VP.DELIM_START, VP.DELIM_END] if k == 2 else [0])
        )
        nal = sum(1 for t in kinds if t >= 0)
        al = torch.randn(max(nal, 1), H, generator=gd).to(torch.bfloat16)
        images.append((f"img{j}", al, nal))
        for t in kinds:
            dkeys.append(f"img{j}")
            drel.append(t)
    al_of = {k_: a_ for k_, a_, _ in images}
    for i_, (key, rel) in enumerate(zip(dkeys, drel)):
        al = al_of[key]
        host_rows[i_] = (
            al[rel]
            if rel >= 0
            else delim[
                {VP.DELIM_START: "image_start", VP.DELIM_END: "image_end", VP.DELIM_NEWLINE: "image_newline"}[rel]
            ]
        )
    vc_dev = VP.VisChunk(0, CHUNK, m, host_rows, dkeys, torch.tensor(drel))
    nt_pad = 768  # (the AL bucket of the largest span's aligner rows)
    V.alloc_slots(int(os.environ.get("VIS_WAVE_SLOTS", "2")), 1024)  # (the pool; tower rows padded 768 -> 1024)
    for w0 in range(0, len(images), R):
        wave = images[w0 : w0 + R]
        out = torch.zeros(R, 1, nt_pad, H, dtype=torch.bfloat16)
        for i_, (key, al, nal) in enumerate(wave):
            out[i_, 0, :nal] = al[:nal]
        out_tt = ttnn.from_torch(
            out,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(0, None)),
        )
        t0 = time.perf_counter()
        V.wave_sink(out_tt, [(i_, key, nal) for i_, (key, al, nal) in enumerate(wave)], nt_pad)
        ttnn.synchronize_device(mesh)
        lat["wave_sink_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
        ttnn.deallocate(out_tt)
    assert V._dev_index(vc_dev) is not None

    def ov_of(vc_):
        e = e_dev()
        V.begin(vc_, 0)
        path = V.path
        o = V.override(e)
        V.end()
        got = ttnn.to_torch(o, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(R, C), dims=(2, 3))).reshape(
            CHUNK, H
        )
        ttnn.deallocate(o)
        return got.to(torch.bfloat16), path

    dev_out, dev_path = ov_of(vc_dev)
    want = emb * (~m).reshape(CHUNK, 1).to(torch.bfloat16)
    want[m] += host_rows
    f_ok = dev_path == "device" and torch.equal(dev_out, want)
    for mode, prev in (("cold", 0), ("pipelined", PREV)):
        text_ms = med_start(None, prev)[0]
        img_ms, main_ms, _ = med_start(vc_dev, prev)
        lat[f"device_path_{mode}_visible_ms"] = round(img_ms - text_ms, 3)
        lat[f"device_path_{mode}_main_thread_ms"] = main_ms
    V.free_slots()
    host_out, host_path = ov_of(VP.VisChunk(0, CHUNK, m, host_rows))
    f_ok = f_ok and host_path == "host" and torch.equal(host_out, dev_out)
    res["f_device_path"] = f_ok
    res["wave_stats"] = dict(V.stats)
    V.begin(None, 0)
    lat["reps"] = REPS
    res.update(lat)
    os.makedirs(OUT, exist_ok=True)
    torch.save(
        dict(rows_text=rows_text, rows_vl=rows_vl, rows_c=rows_c, mask=m, res=res), os.path.join(OUT, f"{ID}.pt")
    )
    logger.info(f"PFAB_RESULT {ID}: {res}")
    assert a_ok and b_ok and c_ok and d_ok and e_ok and res.get("f_device_path"), res
    assert img_agree >= text_agree - 0.01 and wrong_agree < img_agree - 0.05, res
