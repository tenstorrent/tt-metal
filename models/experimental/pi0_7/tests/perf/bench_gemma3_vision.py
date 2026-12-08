# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gemma3 SigLIP vision encoder + projector on one chip: stock 896 px vs π0.7's 448 px.

At 448 px the position embedding is interpolated from Gemma3's 64x64 grid to 32x32 the way HF's
SiglipVisionEmbeddings.interpolate_pos_encoding does, and the projector pools 2x2 (32/16) instead of 4x4,
so the output is still 256 tokens per image. PCC is checked against HF with interpolate_pos_encoding=True.

    HF_MODEL=/path/to/gemma-3-4b-it TT_VISIBLE_DEVICES=0 MESH_DEVICE=P150 \
    python models/experimental/pi0_7/tests/perf/bench_gemma3_vision.py --size 896 448 --batch 1
"""
import argparse
import statistics
import time

import torch
import ttnn

from models.common.utility_functions import comp_pcc
from models.demos.multimodal.gemma3.tt.gemma_vision_model import TtGemmaTransformerVision
from models.demos.multimodal.gemma3.tt.model_config import ModelArgs
from models.tt_transformers.tt.ccl import TT_CCL

PREFIX = "model.vision_tower.vision_model."


def interp_pos(pos, size, patch=14):
    """[N_old, D] on a square grid -> [(size/patch)^2, D], bicubic, as HF SigLIP does."""
    n_old, d = pos.shape
    g_old, g_new = int(n_old**0.5), size // patch
    if g_new == g_old:
        return pos
    grid = pos.reshape(1, g_old, g_old, d).permute(0, 3, 1, 2).float()
    grid = torch.nn.functional.interpolate(grid, size=(g_new, g_new), mode="bicubic", align_corners=False)
    return grid.permute(0, 2, 3, 1).reshape(g_new * g_new, d).to(pos.dtype)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, nargs="+", default=[896, 448])
    p.add_argument("--batch", type=int, nargs="+", default=[1])
    p.add_argument("--iters", type=int, default=10)
    a = p.parse_args()

    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=24576, num_command_queues=1)
    try:
        args = ModelArgs(device)
        base_sd = args.load_state_dict()
        pos_key = next(k for k in base_sd if k.startswith(PREFIX) and "position_embedding" in k)
        print("position embedding key:", pos_key, tuple(base_sd[pos_key].shape))
        ref = args.reference_vision_model()
        rows = []
        for size in a.size:
            sd = dict(base_sd)
            sd[pos_key] = interp_pos(base_sd[pos_key], size)
            args.vision_chunk_size = size
            model = TtGemmaTransformerVision(
                device,
                state_dict=sd,
                tt_ccl=TT_CCL(device),
                state_dict_prefix=PREFIX,
                dtype=ttnn.bfloat16,
                configuration=args,
            )
            for B in a.batch:
                img = torch.rand(B, 3, size, size)
                try:
                    out = model(img)
                except Exception as e:
                    print(f"{size}px B={B}: FAILED {type(e).__name__}: {str(e)[:300]}")
                    rows.append((size, B, None, None, None))
                    continue
                ttnn.synchronize_device(device)
                ts = []
                for _ in range(a.iters):
                    t = time.perf_counter()
                    o = model(img)
                    ttnn.synchronize_device(device)
                    ts.append((time.perf_counter() - t) * 1000)
                    ttnn.deallocate(o)
                med = statistics.median(ts)
                shape = tuple(out.shape)
                # encoder-only PCC vs HF (first image)
                with torch.no_grad():
                    want = ref(img[:1], interpolate_pos_encoding=(size != 896)).last_hidden_state
                got = ttnn.to_torch(model.vision_encoder(img[:1]))[0, 0] if B == 1 else None
                pcc = comp_pcc(want[0], got[: want.shape[1]], 0.0)[1] if got is not None else "n/a"
                rows.append((size, B, med, shape, pcc))
                print(f"{size}px B={B}: median {med:.2f} ms ({med / B:.2f} ms/image) out {shape} encoder PCC {pcc}")
        print("\nsize | batch | ms (host incl.) | ms/image | out shape | encoder PCC")
        for size, B, med, shape, pcc in rows:
            print(f"{size} | {B} | " + (f"{med:.2f} | {med / B:.2f} | {shape} | {pcc}" if med else "FAILED"))
    finally:
        ttnn.close_mesh_device(device)


if __name__ == "__main__":
    main()
