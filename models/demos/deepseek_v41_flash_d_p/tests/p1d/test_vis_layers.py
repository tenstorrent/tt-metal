# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""vis (pone G2 start; G0m with VIS_MODE=mock): P_VIS through P's model (TtDS41Model, P's default settings, real
checkpoint weights) on 4x8 FABRIC_1D_RING: layers VIS_LAYERS (default 0,2: a window layer and the first KV source, no
Engram layer - the resident Engram tables need ~100 GB a layer; the Engram sentinel is checked on the C++ job in G0).
One chunk from position 0, as tests/p1d/test_pfab_layer.py runs it, through the hooks the served path uses:
VisionP.install on a runtime shim AFTER the heads were built (the late attach), model.embed's override, the heads'
extended bias + selector. Device checks:
  t  a text chunk with P_VIS installed == the same chunk before install, bit for bit (default path unchanged)
  c  an image chunk (first image row at P0): every row before P0 == the text chunk's (causal: the image changes
     nothing before it), the image rows differ
  d  the image chunk again == itself (deterministic), and a text chunk after it == t (no stale override / selector)
Env: VIS_MESH 4x8; VIS_FAB 1d_ring; VIS_LAYERS 0,2; VIS_CHUNK 5120; VIS_MODE mock | device; VIS_OUT <dir>.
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
LAYERS = [int(v) for v in os.environ.get("VIS_LAYERS", "0,2").split(",")]
CHUNK = int(os.environ.get("VIS_CHUNK", "5120"))
MODE = os.environ.get("VIS_MODE", os.environ.get("PFAB_MODE", "mock"))
OUT = os.environ.get("VIS_OUT", os.environ.get("PFAB_OUT", "/tmp"))
ID = f"vis-layers-L{'-'.join(map(str, LAYERS))}-{R}x{C}-{FAB}-{CHUNK}-{MODE}"
P0 = 1000  # (the first image row: inside SP row 0, a mixed row tile)


def _params():
    from models.demos.common.bringup.testing.harness import spec
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(spec()))
    p["fabric_config"] = {
        "torus_xy": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "1d": ttnn.FabricConfig.FABRIC_1D,
        "1d_ring": ttnn.FabricConfig.FABRIC_1D_RING,
    }[FAB]
    return p


@pytest.mark.parametrize(
    "mesh_device, device_params", [pytest.param((R, C), _params(), id=ID)], indirect=["mesh_device", "device_params"]
)
@pytest.mark.timeout(7200)
def test_vis_layers(mesh_device, device_params):
    from models.demos.common.bringup.testing.harness import begin_chunk
    from models.demos.common.bringup.testing.positions import _free
    from models.demos.deepseek_v41_flash_d_p.tt import vision_p as VP
    from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import model_path

    assert not any(i in (1, 14) for i in LAYERS), "an Engram layer needs the resident tables: not in this test"
    t0 = time.time()
    model = TtDS41Model(mesh_device, model_path(), LAYERS, max_seq=CHUNK, chunk=CHUNK)
    logger.info(f"VIS {ID}: model loaded in {time.time() - t0:.1f} s (sp {model.sp} tp {model.tp})")
    g = torch.Generator().manual_seed(1234)
    tokens = torch.randint(100, 120000, (CHUNK,), generator=g, dtype=torch.int64)
    m = torch.zeros(CHUNK, dtype=torch.bool)
    for o, k in [(P0, 74), (P0 + 300, 1100), (3 * CHUNK // 4 + 7, 40)]:  # (across row tiles and the SP row 0 / 1 edge)
        m[o : o + k] = True
    rows = (torch.randn(int(m.sum()), int(model.cfg.dim), generator=g) * 0.02).to(torch.bfloat16)
    vc = VP.VisChunk(0, CHUNK, m, rows)

    def one(V=None, vis=None):
        state = model.new_state(CHUNK)
        try:
            if V is not None:
                V.begin(vis, 0)
            begin_chunk(model, tokens if V is None else V.engram_ids(tokens), 0)
            h = model.embed(tokens)
            for i in LAYERS:
                h2 = model.layer(i, h, 0, state)
                model.free(h)
                h = h2
            if V is not None:
                V.end()
            model.sync()
            if MODE == "mock":
                model.free(h)
                return None
            out = model.to_host(h).detach().float().cpu().clone()
            model.free(h)
            return out
        finally:
            _free(state)

    text0 = one()  # (the heads are built here: VisionP attaches to them late)
    shim = types.SimpleNamespace(model=model)
    V = VP.VisionP.install(shim, [CHUNK], log=logger.info)
    V.warm()
    text1 = one(V, None)
    img1 = one(V, vc)
    img2 = one(V, vc)
    text2 = one(V, None)
    if MODE == "mock":
        logger.info(f"PFAB_RESULT {ID}: BUILD_OK (mock: text / P_VIS text / image x2 / text chunks built and enqueued)")
        return
    flat = lambda t: t.reshape(CHUNK, -1)  # noqa: E731
    t_ok = torch.equal(text1, text0)
    pre_ok = torch.equal(flat(img1)[:P0], flat(text0)[:P0])
    img_rows_differ = float((flat(img1)[m] != flat(text0)[m]).any(1).float().mean())
    d_ok = torch.equal(img1, img2) and torch.equal(text2, text0)
    res = dict(
        t=t_ok,
        before_first_image=pre_ok,
        image_rows_changed=round(img_rows_differ, 4),
        d=d_ok,
        finite=bool(torch.isfinite(img1).all()),
        upload_s=round(V.t_upload, 4),
    )
    os.makedirs(OUT, exist_ok=True)
    torch.save(dict(text0=text0, img1=img1, mask=m, res=res), os.path.join(OUT, f"{ID}.pt"))
    logger.info(f"PFAB_RESULT {ID}: {res}")
    assert t_ok and pre_ok and d_ok and res["finite"] and img_rows_differ > 0.99, res
