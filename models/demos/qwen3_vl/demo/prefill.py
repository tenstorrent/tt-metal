# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Qwen3-VL prefill on a 1xN mesh (tt/prefill.py): one request, or a file-queue prefill server.

A request is a torch.save'd dict: ``prompt_ids`` (the full prompt, images expanded to image-pad tokens) and, for image
prompts, ``inputs`` with the HF processor's ``pixel_values`` and ``image_grid_thw`` (or those two keys at top level).
Positions [0, len(prompt_ids) - 1) are prefilled; the decoder computes the last prompt token.

One request:
    python -m models.demos.qwen3_vl.demo.prefill --input REQ.pt --out KV.pt
  KV.pt: {"k", "v": bf16 [layers, n, kv_heads, head_dim] (HF order, K after k_norm + RoPE), "n", "rope_deltas" [1, 1],
          "logits_last", "meta"}.
Server:
    python -m models.demos.qwen3_vl.demo.prefill --serve DIR [--kv-dir KVDIR]
  Writes DIR/ready, then serves DIR/req_<i>.pt in order (write them elsewhere and rename in): KV as raw bf16 K then V
  ([layers, n, kv_heads, head_dim] each) to KVDIR/kv_<i>.bin and DIR/done_<i>.json = {"kv", "kv_format": "raw-bf16",
  "kv_shape", "n", "rope_delta", "seconds", "vision_s"} or {"error"}. Stops when DIR/stop exists.

The checkpoint is --hf-model (or $HF_MODEL). The weight cache (--weight-cache, or $TT_CACHE_PATH) is keyed by tensor
name only: give each checkpoint its own directory.
"""

import argparse
import json
import os
import sys
import time

import torch

import ttnn
from models.demos.qwen3_vl.tt.model_config import VISION_PRECISIONS

FABRICS = {
    "none": None,
    "1d": "FABRIC_1D",
    "1d_ring": "FABRIC_1D_RING",
    "2d": "FABRIC_2D",
    "2d_torus_xy": "FABRIC_2D_TORUS_XY",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    io = p.add_mutually_exclusive_group(required=True)
    io.add_argument("--input", help="one request (.pt)")
    io.add_argument("--serve", metavar="DIR", help="serve requests from DIR")
    p.add_argument("--out", help="with --input: output .pt")
    p.add_argument("--kv-dir", help="with --serve: where kv_<i>.bin go (default DIR)")
    p.add_argument("--hf-model", default=os.environ.get("HF_MODEL"), help="HF checkpoint dir (default $HF_MODEL)")
    p.add_argument("--weight-cache", default=os.environ.get("TT_CACHE_PATH"), help="TTNN weight cache dir")
    p.add_argument("--mesh", default="1x4", help="ROWSxCOLS of the mesh to open (default 1x4)")
    p.add_argument("--mesh-offset", default=None, help="R,C offset of the mesh in the system mesh")
    p.add_argument("--fabric", default="1d", choices=sorted(FABRICS), help="fabric config (default 1d)")
    p.add_argument("--precision", default="accuracy", choices=["accuracy", "performance"])
    p.add_argument("--weights-dtype", default="bfp8", choices=["bfp8", "bf16"])
    p.add_argument("--vision-precision", default="full", choices=VISION_PRECISIONS)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--max-prefill-chunk-k", type=int, default=4, help="MAX_PREFILL_CHUNK_SIZE (in 1024 tokens)")
    p.add_argument("--torch-threads", type=int, default=16, help="host torch threads (default 16)")
    args = p.parse_args(argv)
    if args.input and not args.out:
        p.error("--input needs --out")
    if not args.hf_model:
        p.error("--hf-model or $HF_MODEL is required")
    return args


def open_mesh(args):
    rows, cols = (int(v) for v in args.mesh.lower().split("x"))
    fabric = FABRICS[args.fabric]
    if fabric is not None:
        fabric = getattr(ttnn.FabricConfig, fabric)
        ttnn.set_fabric_config(fabric)
    kw = dict(mesh_shape=ttnn.MeshShape(rows, cols), num_command_queues=1)
    if args.mesh_offset:
        r, c = (int(v) for v in args.mesh_offset.split(","))
        kw["offset"] = ttnn.MeshCoordinate(r, c)
    return ttnn.open_mesh_device(**kw), fabric


def image_inputs(req):
    """(pixel_values, image_grid_thw) of a request, or (None, None)."""
    inp = req.get("inputs") or req
    if inp.get("pixel_values") is None:
        return None, None
    return inp["pixel_values"], inp["image_grid_thw"].reshape(-1, 3).long()


def run_one(engine, req):
    """-> (PrefillResult, k, v)."""
    pixel_values, grid = image_inputs(req)
    res = engine.prefill(req["prompt_ids"], pixel_values=pixel_values, image_grid_thw=grid)
    t0 = time.time()
    k, v = engine.read_kv(res.n)
    res.timings["read_kv_s"] = time.time() - t0
    return res, k, v


def serve(engine, args):
    d = args.serve
    kv_dir = args.kv_dir or d
    os.makedirs(d, mode=0o700, exist_ok=True)
    os.makedirs(kv_dir, mode=0o700, exist_ok=True)
    with open(os.path.join(d, "ready"), "w") as fh:
        fh.write(str(os.getpid()))
    print(f"[serve] ready, watching {d}", flush=True)
    i = 0
    while not os.path.exists(os.path.join(d, f"req_{i}.pt")) and os.path.exists(os.path.join(d, f"done_{i}.json")):
        i += 1  # resume after the last request a previous server finished
    while True:
        req_path = os.path.join(d, f"req_{i}.pt")
        while not os.path.exists(req_path):
            if os.path.exists(os.path.join(d, "stop")):
                print("[serve] stop", flush=True)
                return
            time.sleep(0.002)
        t0 = time.time()
        try:
            res, k, v = run_one(engine, torch.load(req_path, weights_only=False))
            kv_path = os.path.join(kv_dir, f"kv_{i}.bin")
            with open(kv_path, "wb") as fh:
                for t in (k, v):
                    t.contiguous().view(torch.int16).numpy().tofile(fh)
            info = {
                "kv": kv_path,
                "kv_format": "raw-bf16",
                "kv_shape": list(k.shape),
                "n": res.n,
                "rope_delta": res.rope_delta,
                "seconds": time.time() - t0,
                "vision_s": res.timings.get("vision_s"),
                "timings": res.timings,
            }
        except Exception as e:  # report and keep serving
            import traceback

            traceback.print_exc()
            info = {"error": f"{type(e).__name__}: {e}"}
        tmp = os.path.join(d, f".done_{i}.json")
        with open(tmp, "w") as fh:
            json.dump(info, fh)
        os.replace(tmp, os.path.join(d, f"done_{i}.json"))
        try:
            os.remove(req_path)
        except OSError:
            pass
        print(f"[serve] request {i} done in {time.time() - t0:.2f}s: {info}", flush=True)
        i += 1


def main(argv=None):
    args = parse_args(argv)
    os.environ["HF_MODEL"] = os.path.abspath(args.hf_model)
    os.environ["MAX_PREFILL_CHUNK_SIZE"] = str(args.max_prefill_chunk_k)
    if args.weight_cache:
        os.environ["TT_CACHE_PATH"] = args.weight_cache  # ModelArgs appends /<device_name>
    if torch.get_num_threads() != args.torch_threads:
        torch.set_num_threads(args.torch_threads)

    from models.demos.qwen3_vl.tt.prefill import Qwen3VLPrefill

    mesh, fabric = open_mesh(args)
    try:
        engine = Qwen3VLPrefill(
            mesh,
            max_seq_len=args.max_seq_len,
            block_size=args.block_size,
            precision=args.precision,
            weights_dtype=ttnn.bfloat8_b if args.weights_dtype == "bfp8" else ttnn.bfloat16,
            vision_precision=args.vision_precision,
            log=lambda m: print(m, flush=True),
        )
        if args.serve:
            serve(engine, args)
        else:
            req = torch.load(args.input, weights_only=False)
            res, k, v = run_one(engine, req)
            torch.save(
                {
                    "k": k,
                    "v": v,
                    "n": res.n,
                    "rope_deltas": torch.tensor([[res.rope_delta]]),
                    "logits_last": res.logits_last,
                    "source": "device",
                    "meta": {
                        "n_image_tokens": res.n_image_tokens,
                        "vision_info": res.vision_info,
                        "timings": res.timings,
                        "precision": args.precision,
                        "vision_precision": args.vision_precision,
                        "argmax_last": int(res.logits_last.argmax()),
                    },
                },
                args.out,
            )
            print(f"saved {args.out}: n={res.n} rope_delta={res.rope_delta} timings={res.timings}", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
        if fabric is not None:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    return 0


if __name__ == "__main__":
    sys.exit(main())
