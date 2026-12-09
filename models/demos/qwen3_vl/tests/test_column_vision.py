# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL vision tower on a (1, 4) column: per-block / merger / deepstack PCC vs HF fp32, per precision variant.

Env: COL_REF_DIR, COL_CASES (cases with pixel_values), COL_OUT, VIS_VARIANTS (comma list of '+'-joined knobs:
base, w16 (bf16 weights), tf (feed every block HF's fp32 input: isolated per-block error, plus a per-op breakdown of
the VIS_OPS_BLOCKS blocks vs HF fp32 and vs the same HF block run in bf16)).
"""
import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.qwen3_vl.tt.common import get_hf_visual
from models.demos.qwen3_vl.tt.model import DropInVisionTransformer
from models.demos.qwen3_vl.tt.model_config import VisionModelArgs
from models.ttt_compat.tt.model_config import DecodersPrecision


def _pcc(a, b):
    return comp_pcc(a.float(), b.float())[1]


def _host(t, mesh_device, width):
    full = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=-1)).float()
    return full[..., :width] if full.shape[-1] == width * mesh_device.get_num_devices() else full


@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": getattr(ttnn.FabricConfig, os.environ.get("COL_FABRIC", "FABRIC_1D_RING"))}],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
def test_column_vision(mesh_device, reset_seeds):
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration

    ckpt = os.environ["HF_MODEL"]
    out_dir = os.environ.get("COL_OUT", ".")
    hf = Qwen3VLForConditionalGeneration.from_pretrained(ckpt, dtype=torch.float32)
    hf_visual = get_hf_visual(hf).eval()
    del hf
    cfg = AutoConfig.from_pretrained(ckpt)
    width = cfg.vision_config.hidden_size

    cases = [
        (c, torch.load(os.path.join(os.environ["COL_REF_DIR"], c + ".ref.pt")))
        for c in os.environ["COL_CASES"].split(",")
    ]
    # HF per-block outputs, per image (HF runs all images of a request together with cu_seqlens; rows are per image in order)
    hf_blocks = {}
    OPS = [int(i) for i in os.environ.get("VIS_OPS_BLOCKS", "1,13,26").split(",")]
    hf_ops = {}  # (case, block) -> {op: [N, width] fp32}
    for c, ref in cases:
        store = []
        hooks = [
            b.register_forward_hook(
                lambda m, i, o: store.append((o[0] if isinstance(o, tuple) else o).detach().float())
            )
            for b in hf_visual.blocks
        ]
        for bi in OPS:
            d = hf_ops.setdefault((c, bi), {})
            blk = hf_visual.blocks[bi]
            for nm in ("norm1", "attn", "norm2", "mlp"):
                hooks.append(
                    getattr(blk, nm).register_forward_hook(
                        lambda m, i, o, d=d, nm=nm: d.__setitem__(
                            nm, (o[0] if isinstance(o, tuple) else o).detach().float()
                        )
                    )
                )
            hooks.append(
                blk.attn.proj.register_forward_hook(
                    lambda m, i, o, d=d: d.__setitem__("attn_pre_proj", i[0].detach().float())
                )
            )
            hooks.append(
                blk.attn.qkv.register_forward_hook(lambda m, i, o, d=d: d.__setitem__("qkv", o.detach().float()))
            )
            hooks.append(
                blk.mlp.linear_fc1.register_forward_hook(lambda m, i, o, d=d: d.__setitem__("fc1", o.detach().float()))
            )

        def _pe_hook(m, args, kwargs):
            hf_visual._col_pe = (kwargs["cu_seqlens"], kwargs["position_embeddings"])

        hooks.append(hf_visual.blocks[0].register_forward_pre_hook(_pe_hook, with_kwargs=True))
        with torch.no_grad():
            hf_visual(ref["pixel_values"].float(), grid_thw=ref["image_grid_thw"])
        for h in hooks:
            h.remove()
        hf_blocks[c] = torch.stack(store)  # [depth, N_patches_total, width]
        # bf16 ceiling per op: same HF block in bf16 on the bf16-rounded fp32 input of that block
        import copy

        for bi in OPS:
            d = hf_ops[(c, bi)]
            blk16 = copy.deepcopy(hf_visual.blocks[bi]).to(torch.bfloat16)
            x16 = hf_blocks[c][bi - 1].to(torch.bfloat16)
            pe = getattr(hf_visual, "_col_pe", None)
            if pe is not None:
                dd = {}
                hk = [
                    getattr(blk16, nm).register_forward_hook(
                        lambda m, i, o, nm=nm: dd.__setitem__(nm, (o[0] if isinstance(o, tuple) else o).float())
                    )
                    for nm in ("norm1", "attn", "norm2", "mlp")
                ]
                with torch.no_grad():
                    o16 = blk16(
                        x16,
                        cu_seqlens=pe[0],
                        position_embeddings=(pe[1][0].to(torch.bfloat16), pe[1][1].to(torch.bfloat16)),
                    )
                for h_ in hk:
                    h_.remove()
                d["bf16"] = {k: round(_pcc(v, d[k]), 6) for k, v in dd.items()}
                d["bf16"]["out"] = round(_pcc(o16.float(), hf_blocks[c][bi]), 6)
            logger.info(f"bf16 ceiling {c} block {bi}: {d.get('bf16')}")

    hifi4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    for variant in os.environ.get("VIS_VARIANTS", "base").split(","):
        knobs = set(variant.split("+"))
        teacher = "tf" in knobs
        vargs = VisionModelArgs(
            mesh_device,
            max_batch_size=1,
            max_seq_len=32768,
            optimizations=DecodersPrecision.accuracy(cfg.vision_config.depth, ckpt),
        )
        vargs.ccl_topology = (
            (lambda: ttnn.Topology.Ring) if os.environ.get("COL_RING", "1") == "1" else (lambda: ttnn.Topology.Linear)
        )
        dtype = ttnn.bfloat16 if "w16" in knobs else ttnn.bfloat8_b
        vis = DropInVisionTransformer(hf_visual, vargs, dtype=dtype)
        blocks = vis.tt_model.blocks
        for c, ref in cases:
            store = {}

            class Cap:
                def __init__(s, b, i):
                    s.b, s.i = b, i

                def __call__(s, x, **kw):
                    if teacher and s.i > 0:
                        # isolated per-block error: replace the input with HF's fp32 input to this block
                        k = len(store.get(s.i, []))
                        lo = sum(n_per[:k])
                        h = torch.zeros(1, 1, x.shape[-2], width)
                        h[0, 0, : n_per[k]] = hf_blocks[c][s.i - 1][lo : lo + n_per[k]]
                        x = ttnn.from_torch(
                            h.to(torch.bfloat16),
                            device=mesh_device,
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                        )
                    if teacher and s.i in OPS:
                        from models.tt_transformers.tt.common import Mode

                        b = s.b
                        k = len(store.get(s.i, []))
                        lo, n = sum(n_per[:k]), n_per[k]
                        a = b.attention_norm(x)
                        a_h = _host(a, mesh_device, width)[0, 0, :n]
                        A = b.attention.forward(a, rot_mats=kw["rot_mats"])
                        A_h = _host(A, mesh_device, width)[0, 0, :n]
                        hh = ttnn.add(x, A, dtype=ttnn.bfloat16)
                        f = b.ff_norm(hh)
                        f_h = _host(f, mesh_device, width)[0, 0, :n]
                        m = b.feed_forward.forward(f, mode=Mode.PREFILL)
                        m_h = _host(m, mesh_device, width)[0, 0, :n]
                        for t_ in (A, hh, f, m):
                            ttnn.deallocate(t_)
                        d = hf_ops[(c, s.i)]
                        rec = {
                            "case": c,
                            "variant": variant,
                            "block": s.i,
                            "image": k,
                            "norm1": _pcc(a_h, d["norm1"][lo : lo + n]),
                            "attn": _pcc(A_h, d["attn"][lo : lo + n]),
                            "norm2": _pcc(f_h, d["norm2"][lo : lo + n]),
                            "mlp": _pcc(m_h, d["mlp"][lo : lo + n]),
                            "attn_relerr": float((A_h - d["attn"][lo : lo + n]).norm() / d["attn"][lo : lo + n].norm()),
                            "mlp_relerr": float((m_h - d["mlp"][lo : lo + n]).norm() / d["mlp"][lo : lo + n].norm()),
                            "bf16": d.get("bf16"),
                        }
                        rec = {k_: (round(v, 6) if isinstance(v, float) else v) for k_, v in rec.items()}
                        logger.info("OPS " + json.dumps(rec))
                        with open(os.path.join(out_dir, "vision_ops.jsonl"), "a") as fo:
                            fo.write(json.dumps(rec) + "\n")
                    y = s.b(x, **kw)
                    store.setdefault(s.i, []).append(_host(y, mesh_device, width)[0, 0])
                    return y

            n_per = [int(g.prod()) for g in ref["image_grid_thw"]]
            vis.tt_model.blocks = [Cap(b, i) for i, b in enumerate(blocks)]
            t0 = time.time()
            img, ds = vis.forward(ref["pixel_values"].float(), ref["image_grid_thw"])
            dt = time.time() - t0
            vis.tt_model.blocks = blocks
            comp = ttnn.ConcatMeshToTensor(mesh_device, dim=-1)
            img = ttnn.to_torch(img, mesh_composer=comp).float()
            ds = [ttnn.to_torch(d, mesh_composer=comp).float() for d in ds]
            n_per = [int(g.prod()) for g in ref["image_grid_thw"]]
            block_pcc = []
            for i in range(len(blocks)):
                tt_rows = torch.cat([o[:n] for o, n in zip(store[i], n_per)])
                block_pcc.append(round(_pcc(tt_rows, hf_blocks[c][i]), 5))
            rec = {
                "case": c,
                "variant": variant,
                "vision_s": round(dt, 3),
                "merger_pcc": round(_pcc(img, ref["image_embeds"]), 5),
                "deepstack_pcc": [round(_pcc(d, r), 5) for d, r in zip(ds, ref["deepstack"])],
                "block_pcc": block_pcc,
            }
            logger.info(json.dumps(rec))
            with open(os.path.join(out_dir, "vision.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        del vis
