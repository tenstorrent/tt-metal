# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The Ming-Image MLLM's own bf16-vs-fp32 difference over its 20 layers (CPU), as the floor for device tests.

Loads only the MLLM (mllm/) with the reference code, reruns the bf16 prefill from the saved inputs of
ming_cpu_reference.py (a check that it reproduces them), then the same prefill in fp32, and writes:

  <out>/p{i}_fp32_mllm.pt   {"hs05_text", "hs12_text", "hs20_text", "hs20", "query_final", "directvlm_out",
                             "topk_idx"} from the fp32 run (directvlm in fp32 from the fp32 checkpoint weights)
  <out>/floor.json          PCC and RMSE/std of the bf16 reference vs fp32 for each output, and how many tokens
                            get a different expert set in each MoE layer (bf16 vs fp32 routing)

Run with the reference venv (torch 2.4 cpu, transformers 4.57.1):
  python ming_mllm_fp32_floor.py --code <Ming-Image> --weights <Ming-Image-0.2-Design> \
      --ref <reference/cpu> --out <reference/cpu-mllm>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


def log(msg: str) -> None:
    print(f"[floor {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def metrics(expected: torch.Tensor, found: torch.Tensor) -> dict:
    a = expected.detach().flatten().double()
    b = found.detach().flatten().double()
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    rmse = (a - b).pow(2).mean().sqrt().item() / a.std().item()
    return {"pcc": pcc, "rmse_rel": rmse, "max_abs": (a - b).abs().max().item()}


def set_mismatch(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.sort(-1).values != b.sort(-1).values).any(-1).sum())


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """diffusers RMSNorm (affine, no bias) at x's dtype."""
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight.dtype in (torch.float16, torch.bfloat16):
        return xf.to(weight.dtype) * weight
    return (xf * weight).to(dtype)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--code", default=os.environ.get("MING_CODE"))
    p.add_argument("--weights", default=os.environ.get("MING_WEIGHTS"))
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompts", default="0,1")
    p.add_argument("--bf16-threads", default="32,16", help="torch threads of the bf16 reruns (reference used 32)")
    args = p.parse_args()

    sys.path.insert(0, str(Path(args.code).resolve()))
    from modeling_bailingmm2 import BailingMM2NativeForConditionalGeneration  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    ref = Path(args.ref)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    weights = Path(args.weights)
    mlp_cfg = json.loads((weights / "mlp" / "config.json").read_text())
    layers_sel = mlp_cfg["selected_hidden_states_layers"]
    prompts = [int(i) for i in args.prompts.split(",")]

    t = time.time()
    model = BailingMM2NativeForConditionalGeneration.from_pretrained(
        str(weights / "mllm"), torch_dtype=torch.bfloat16, attn_implementation="eager"
    )
    model.eval()
    core = model.model.model
    log(f"loaded mllm in {time.time() - t:.1f}s, attn {type(core.layers[0].attention).__name__}")
    mlp_state = load_file(str(weights / "mlp" / "model.safetensors"))
    dv = {k: mlp_state[f"proj_directvlm.{k}"] for k in ("0.weight", "1.weight", "1.bias")}

    def run(i: int, dtype: torch.dtype) -> dict:
        P = ref / f"p{i}_"
        ids = torch.load(f"{P}mllm_input_ids.pt")
        am = torch.load(f"{P}mllm_attention_mask_2d.pt")
        emb = torch.load(f"{P}mllm_inputs_embeds.pt").to(dtype)
        mask = torch.load(f"{P}mllm_image_mask.pt")
        thw = torch.load(f"{P}mllm_image_grid_thw.pt")
        L = int(torch.load(f"{P}text_input_ids.pt").shape[1])
        t0 = time.time()
        with torch.no_grad():
            o = core(
                input_ids=ids,
                attention_mask=am,
                inputs_embeds=emb,
                image_grid_thw=thw,
                image_mask=mask,
                use_cache=False,
                output_hidden_states=True,
                output_router_logits=True,
            )
            hs = o.hidden_states
            topk = torch.stack([r[1][0] for r in o.router_logits])
            cat = torch.cat([hs[j][:, :L] for j in layers_sel], dim=-1)
            if dtype == torch.bfloat16:
                w = {k: v.bfloat16() for k, v in dv.items()}
            else:
                w = {k: v.float() for k, v in dv.items()}
            d = torch.nn.functional.linear(rms_norm(cat, w["0.weight"], 1e-5), w["1.weight"], w["1.bias"])
        log(f"p{i} {dtype} prefill {time.time() - t0:.1f}s")
        return {
            "hs05_text": hs[5][0, :L],
            "hs12_text": hs[12][0, :L],
            "hs20_text": hs[20][0, :L],
            "hs20": hs[20][0],
            "hs_all": torch.cat(hs, dim=0),
            "query_final": hs[20][0, L + 1 : L + 257],
            "directvlm_out": d[0],
            "topk_idx": topk,
            "L": L,
        }

    def rerun_report(i: int, r: dict) -> dict:
        P = ref / f"p{i}_"
        hs_ref = torch.load(f"{P}mllm_hidden_states_all.pt")
        saved = {
            "hs05_text": torch.load(f"{P}mllm_hs05_text.pt")[0],
            "hs12_text": torch.load(f"{P}mllm_hs12_text.pt")[0],
            "hs20_text": torch.load(f"{P}mllm_hs20_text.pt")[0],
            "query_final": torch.load(f"{P}mllm_query_final.pt")[0],
            "directvlm_out": torch.load(f"{P}directvlm_out.pt")[0],
            "hs20": hs_ref[20],
        }
        saved_topk = torch.load(f"{P}moe_topk_idx.pt")
        rep = {
            "torch_threads": torch.get_num_threads(),
            "rerun_bf16_vs_saved": {k: metrics(v.float(), r[k].float()) for k, v in saved.items()},
            "rerun_bf16_vs_saved_per_hidden_state": [
                metrics(hs_ref[j].float(), r["hs_all"][j].float())["rmse_rel"] for j in range(hs_ref.shape[0])
            ],
            "rerun_bf16_topk_mismatch_per_layer": [
                set_mismatch(r["topk_idx"][j], saved_topk[j]) for j in range(saved_topk.shape[0])
            ],
            "rerun_bf16_hs_all_max_abs": (r["hs_all"].float() - hs_ref.float()).abs().max().item(),
            "rerun_bf16_directvlm_max_abs": (r["directvlm_out"].float() - torch.load(f"{P}directvlm_out.pt")[0].float()).abs().max().item(),
            "rerun_bf16_topk_mismatch_tokens": set_mismatch(r["topk_idx"], torch.load(f"{P}moe_topk_idx.pt")),
        }
        log(f"p{i} bf16 rerun ({rep['torch_threads']} threads) vs saved reference: {json.dumps(rep)}")
        return rep

    # bf16 reruns: the first thread count (the reference's 32) is kept for the fp32 comparison
    report: dict = {"selected_layers": layers_sel, "prompts": {str(i): {} for i in prompts}}
    thread_counts = [int(t) for t in args.bf16_threads.split(",")]
    bf16 = None
    for threads in thread_counts:
        torch.set_num_threads(threads)
        runs = {i: run(i, torch.bfloat16) for i in prompts}
        for i in prompts:
            report["prompts"][str(i)][f"bf16_rerun_threads{threads}"] = rerun_report(i, runs[i])
        bf16 = bf16 or runs
    torch.set_num_threads(thread_counts[0])

    core.float()
    fp32 = {i: run(i, torch.float32) for i in prompts}
    for i in prompts:
        P = ref / f"p{i}_"
        a, b = bf16[i], fp32[i]
        rep = report["prompts"][str(i)]
        refs = {
            "hs05_text": torch.load(f"{P}mllm_hs05_text.pt")[0],
            "hs12_text": torch.load(f"{P}mllm_hs12_text.pt")[0],
            "hs20_text": torch.load(f"{P}mllm_hs20_text.pt")[0],
            "query_final": torch.load(f"{P}mllm_query_final.pt")[0],
            "directvlm_out": torch.load(f"{P}directvlm_out.pt")[0],
            "hs20": a["hs20"],
        }
        rep["bf16_ref_vs_fp32"] = {k: metrics(b[k].float(), v.float()) for k, v in refs.items()}
        # per-layer: the bf16 reference's hidden states vs fp32's, every layer (growth of the difference)
        rep["bf16_vs_fp32_per_hidden_state"] = [
            metrics(b["hs_all"][j].float(), a["hs_all"][j].float())["rmse_rel"] for j in range(a["hs_all"].shape[0])
        ]
        rep["topk_mismatch_tokens_bf16_vs_fp32_per_layer"] = [
            set_mismatch(a["topk_idx"][j], b["topk_idx"][j]) for j in range(a["topk_idx"].shape[0])
        ]
        torch.save({k: v for k, v in b.items() if k != "hs_all"}, out / f"p{i}_fp32_mllm.pt")
        log(f"p{i} bf16 reference vs fp32: {json.dumps(rep['bf16_ref_vs_fp32'])}")
        log(f"p{i} per hidden state rmse: {[round(x, 5) for x in rep['bf16_vs_fp32_per_hidden_state']]}")
        log(f"p{i} routing mismatch per layer: {rep['topk_mismatch_tokens_bf16_vs_fp32_per_layer']}")
    (out / "floor.json").write_text(json.dumps(report, indent=1))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
