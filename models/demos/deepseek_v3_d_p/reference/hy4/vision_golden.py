# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Image goldens for Hy4 (``vision.py``), each checked against transformers 5.24.0 ``hy_v4_vl`` as it is written.

Per synthetic image (``vision.synthetic_image``) and one user turn ``[image, text]`` through the checkpoint's chat
template (``reasoning_effort`` no_think):

* official: ``HYV4VLProcessor`` with ``HYV4VLImageProcessorPil`` (the PIL backend; torchvision is not installed
  here) -> input_ids, mm_token_type_ids, pixel_values, image_grid_thw; ``HYV4VLVisionModel`` in fp32 with the
  checkpoint's ``vit.*`` (transformers' own renames, strict load) -> ViT output and image embeddings;
  ``HYV4VLModel.get_rope_index`` -> position_ids and rope_deltas; the forward's ``masked_scatter`` -> the backbone's
  input; ``HYV4VLRotaryEmbedding`` + ``HYV4VLDecoderLayer`` (layer 0, fp32) -> the streams after layer 0;
* ours: ``vision.preprocess / vit_forward / perceive / mrope_positions / mrope_cos_sin / scatter_image_rows`` and
  ``Hy4PrefillReference.run(num_layers=1, inputs_embeds=, rope=)``.

The golden holds OUR values (fp32) and the official comparison in ``metadata.json``. Layout per image under
``--out``: ``vision.safetensors``, ``prompt.safetensors``, ``layer0.safetensors``, ``metadata.json``; every
safetensors header carries ``hy4_golden_stamp``. ``--prefill-layers 78`` also writes the image prompt's full prefill
trace (``hy4_golden_v1``, as the text goldens) under ``<image>/prefill`` with the final logits.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from models.demos.deepseek_v3_d_p.reference.hy4 import vision as V
from models.demos.deepseek_v3_d_p.reference.hy4.dfly import _code_commit
from models.demos.deepseek_v3_d_p.reference.hy4.model import Hy4PrefillReference

F32 = torch.float32
PROMPT = "Describe this picture in one short sentence: which shapes and colors do you see?"
VIT_KEEP = (0, 19, 39)

# transformers 5.24.0 conversion_mapping.py "hy_v4_vl" (vision part), applied to names without the "vit." prefix
_VIT_RENAMES = (
    (r"mlp\.dense_h_to_4h", "mlp.fc1"),
    (r"mlp\.dense_4h_to_h", "mlp.fc2"),
    (r"^layers\.(\d+)\.input_layernorm\.", r"layers.\1.layer_norm1."),
    (r"^layers\.(\d+)\.post_attention_layernorm\.", r"layers.\1.layer_norm2."),
    (r"perceive\.norm\.", "perceive.before_rms."),
    (r"perceive\.proj\.0\.", "perceive.proj_conv."),
    (r"perceive\.proj\.2\.", "perceive.proj_out."),
    (r"^perceive\.", "patch_merger."),
)


def tf_vit_name(name: str) -> str:
    for a, b in _VIT_RENAMES:
        name = re.sub(a, b, name)
    return name


class _Sink:
    def __init__(self):
        self.layers = {}
        self.final = {}

    def on_layer(self, layer, *, kvpe, index_k=None, topk=None, streams=None):
        self.layers[layer] = {
            "kvpe": kvpe.clone(),
            "index_k": None if index_k is None else index_k.clone(),
            "topk": None if topk is None else topk.clone(),
            "streams": streams.clone(),
        }

    def on_final(self, *, logits, position):
        self.final[position] = logits.clone()


def official_processor(model_dir: Path):
    from transformers import AutoTokenizer
    from transformers.models.hy_v4_vl.image_processing_pil_hy_v4_vl import HYV4VLImageProcessorPil
    from transformers.models.hy_v4_vl.processing_hy_v4_vl import HYV4VLProcessor

    cfg = json.loads((model_dir / "processor_config.json").read_text())["image_processor"]
    keep = {
        k: cfg[k]
        for k in (
            "do_convert_rgb",
            "do_normalize",
            "do_rescale",
            "do_resize",
            "image_mean",
            "image_std",
            "merge_size",
            "patch_size",
            "rescale_factor",
            "size",
            "temporal_patch_size",
        )
    }
    ip = HYV4VLImageProcessorPil(**keep)
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    # ProcessorMixin checks every attribute's class, which looks up the video-processor registry; that needs
    # torchvision (not installed here). The image path does not use it, so the check is skipped for this object.
    check = HYV4VLProcessor.check_argument_for_proper_class
    HYV4VLProcessor.check_argument_for_proper_class = lambda self, name, arg: None
    try:
        return HYV4VLProcessor(image_processor=ip, tokenizer=tok, chat_template=tok.chat_template)
    finally:
        HYV4VLProcessor.check_argument_for_proper_class = check


def official_vit(model_dir: Path, vit_w: dict):
    from transformers.models.hy_v4_vl.configuration_hy_v4_vl import HYV4VLConfig
    from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLVisionModel

    vcfg = HYV4VLConfig.from_pretrained(str(model_dir)).vision_config
    vcfg._attn_implementation = "eager"
    with torch.device("meta"):
        m = HYV4VLVisionModel(vcfg)
    state = {tf_vit_name(k): v for k, v in vit_w.items()}
    missing, unexpected = set(dict(m.named_parameters())) - set(state), set(state) - set(dict(m.named_parameters()))
    assert not missing and not unexpected, (sorted(missing)[:5], sorted(unexpected)[:5])
    m.load_state_dict(state, strict=True, assign=True)
    return m.eval()


def official_layer0(model_dir: Path, ckpt):
    from transformers.models.hy_v4_vl.configuration_hy_v4_vl import HYV4VLConfig
    from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLDecoderLayer, HYV4VLRotaryEmbedding

    from models.experimental.hy4_preview.reference.hf_harness import hy4_module_name

    cfg = HYV4VLConfig.from_pretrained(str(model_dir)).text_config
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        layer = HYV4VLDecoderLayer(cfg, 0)
    names = [n for n in ckpt.weight_map if n.startswith("model.layers.0.")]
    state = {hy4_module_name(n).removeprefix("layers.0."): ckpt.get(n, F32) for n in names}
    layer.load_state_dict(state, strict=True, assign=True)
    return layer.eval(), HYV4VLRotaryEmbedding(cfg), cfg


def diff(a, b) -> dict:
    a, b = a.to(F32), b.to(F32)
    return {
        "max_abs": float((a - b).abs().max()),
        "max_abs_ref": float(b.abs().max()),
        "rel_fro": float((a - b).norm() / b.norm().clamp(min=1e-30)),
    }


def run_image(
    kind: str,
    ckpt,
    model_dir: Path,
    out_root: Path,
    stamp: dict,
    vit_w: dict,
    tf_vit,
    layer0,
    rotary,
    tcfg,
    prefill_layers: int,
):
    from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLModel

    t0 = time.perf_counter()
    img = V.synthetic_image(kind)
    from PIL import Image

    pil = Image.fromarray(img.numpy(), "RGB")
    proc = official_processor(model_dir)
    messages = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": PROMPT}]}]
    enc = proc.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        reasoning_effort="no_think",
    )
    ids = enc["input_ids"][0]
    types = enc["mm_token_type_ids"][0]
    grid = tuple(int(x) for x in enc["image_grid_thw"][0])
    checks = {}

    # preprocessing
    pv, our_grid = V.preprocess(img)
    assert our_grid == grid, (our_grid, grid)
    checks["pixel_values"] = diff(pv, enc["pixel_values"])
    n_img = int((ids == 120120).sum())
    checks["image_tokens"] = {"count": n_img, "expected": V.num_image_tokens(grid[1], grid[2])}
    assert n_img == V.num_image_tokens(grid[1], grid[2])

    # ViT + adapter
    vit_out, kept = V.vit_forward(vit_w, pv, grid, keep_layers=VIT_KEEP)
    image_rows = V.perceive(vit_w, vit_out, grid)
    with torch.no_grad():
        o = tf_vit(enc["pixel_values"].to(F32), grid_thw=enc["image_grid_thw"])
    checks["vit_out"] = diff(vit_out, o.last_hidden_state[0])
    checks["image_embeds"] = diff(image_rows, o.pooler_output[0])

    # positions
    pos, delta = V.mrope_positions(types, [grid])
    fake = type(
        "M", (), {"config": type("C", (), {"vision_config": type("VC", (), {"spatial_merge_size": V.MERGE})})()}
    )()
    fake.get_vision_position_ids = lambda *a, **k: HYV4VLModel.get_vision_position_ids(fake, *a, **k)
    off_pos, off_delta = HYV4VLModel.get_rope_index(fake, ids[None], types[None], image_grid_thw=enc["image_grid_thw"])
    checks["position_ids_equal"] = bool(torch.equal(pos, off_pos[:, 0]))
    checks["rope_delta"] = {"ours": delta, "official": int(off_delta.flatten()[0])}
    assert checks["position_ids_equal"] and delta == int(off_delta.flatten()[0])

    # the backbone's input (official forward: embedding, then masked_scatter of the pooled rows)
    embed = ckpt.get("model.embed_tokens.weight", F32)
    tok_emb = embed[ids]
    x0 = V.scatter_image_rows(tok_emb, ids, image_rows)
    mask = (ids == 120120)[None, :, None].expand(1, -1, tok_emb.shape[-1])
    x0_off = tok_emb[None].masked_scatter(mask, o.pooler_output[0])[0]
    checks["inputs_embeds"] = diff(x0, x0_off)
    cos, sin = V.mrope_cos_sin(pos, tcfg.qk_rope_head_dim, tcfg.rope_parameters["rope_theta"])

    # layer 0: ours vs official on the official input
    S = ids.numel()
    sink = _Sink()
    Hy4PrefillReference(ckpt, prefetch=False).run(ids, sink, num_layers=1, inputs_embeds=x0, rope=(cos, sin))
    with torch.no_grad():
        pe = rotary(x0_off[None], off_pos)
        checks["rope_cos"] = diff(cos, pe[0][0, :, : cos.shape[-1]])  # transformers keeps [cos | cos]
        streams = x0_off[None, :, None, :].expand(1, S, tcfg.hc_mult, -1).contiguous()
        am = torch.full((S, S), torch.finfo(F32).min).triu(1)[None, None]
        out, _ = layer0(streams, attention_mask=am, position_embeddings=pe, position_ids=off_pos)
    checks["layer0_streams"] = diff(sink.layers[0]["streams"], out[0])

    # write
    d = out_root / kind
    d.mkdir(parents=True, exist_ok=True)
    meta_hdr = {"hy4_golden_stamp": json.dumps(stamp)}
    vision_t = {
        "image_u8": img.contiguous(),
        "pixel_values": pv,
        "grid_thw": torch.tensor(grid),
        "vit_out": vit_out,
        "image_embeds": image_rows.contiguous(),
    }
    vision_t.update({f"vit_layer_{i}": t for i, t in kept.items()})
    save_file(vision_t, str(d / "vision.safetensors"), metadata=meta_hdr)
    save_file(
        {
            "input_ids": ids.clone(),
            "mm_token_type_ids": types.to(torch.int32).clone(),
            "position_ids": pos.contiguous(),
            "rope_delta": torch.tensor([delta]),
            "inputs_embeds": x0.contiguous(),
            "rope_cos": cos.contiguous(),
            "rope_sin": sin.contiguous(),
        },
        str(d / "prompt.safetensors"),
        metadata=meta_hdr,
    )
    l0 = sink.layers[0]
    save_file(
        {k: v.contiguous() for k, v in l0.items() if v is not None}, str(d / "layer0.safetensors"), metadata=meta_hdr
    )
    meta = {
        "format": "hy4_image_golden_v1",
        "image": {
            "kind": kind,
            "height": int(img.shape[0]),
            "width": int(img.shape[1]),
            "grid_thw": list(grid),
            "merged": [grid[1] // 2, grid[2] // 2],
            "image_tokens": n_img,
        },
        "prompt": {
            "text": PROMPT,
            "chat_template_kwargs": {"reasoning_effort": "no_think", "add_generation_prompt": True},
            "tokens": S,
            "decoded": proc.tokenizer.decode(ids),
        },
        "image_token_span": [int((ids == 120120).nonzero()[0]), int((ids == 120120).nonzero()[-1]) + 1],
        "rope_delta": delta,
        "files": {
            "vision.safetensors": "image_u8 [H, W, 3]; pixel_values [N, 768] (patches raster, [3, 16, 16] each); grid_thw; vit_layer_{0,19,39} and vit_out [N, 1536] (block outputs); image_embeds [M, 6144] (adapter rows, newline after each merged row)",
            "prompt.safetensors": "input_ids, mm_token_type_ids [S]; position_ids [3, S] (T, H, W); rope_delta; inputs_embeds [S, 6144] (the backbone's layer-0 input before the iHC expand to 4 streams); rope_cos/rope_sin [S, 32] (M-RoPE angles per frequency)",
            "layer0.safetensors": "after layer 0 (dense, full indexer): streams [S, 4, 6144], kvpe [S, 576] ([kv_a_layernorm 512 | roped k_pe 64]), index_k [S, 128] (checkpoint frame [nope 64 | rope 64]), topk [S, min(S, 2048)]",
        },
        "official_check": checks,
        "stamp": stamp,
        "seconds": time.perf_counter() - t0,
    }
    (d / "metadata.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"image": kind, "tokens": S, "grid": grid, "checks": checks}, indent=None))

    if prefill_layers:
        from models.demos.deepseek_v3_d_p.reference.hy4.golden import GoldenTraceWriter

        t1 = time.perf_counter()
        pstamp = json.loads(json.dumps(stamp))
        pstamp["reference"][
            "positions"
        ] = "M-RoPE (3 axes) from vision.mrope_positions; image rows from vision.perceive"
        w = GoldenTraceWriter(
            d / "prefill",
            ckpt.config,
            ids.tolist(),
            extra_metadata={"image_golden": str(d), "prompt_tokens": S, "rope_delta": delta},
            stamp=pstamp,
        )

        class Both:
            def on_layer(self, layer, **kw):
                w.on_layer(layer, **kw)

            def on_final(self, *, logits, position):
                w.on_final(logits=logits, position=position)
                sink.final[position] = logits.clone()

        Hy4PrefillReference(ckpt).run(ids, Both(), num_layers=prefill_layers, inputs_embeds=x0, rope=(cos, sin))
        w.finalize()
        lg = sink.final.get(S - 1)
        if lg is not None:
            top = lg.topk(5)
            info = {
                "next_token": int(top.indices[0]),
                "top5": top.indices.tolist(),
                "top5_text": [proc.tokenizer.decode([t]) for t in top.indices.tolist()],
                "seconds": time.perf_counter() - t1,
            }
            (d / "prefill_result.json").write_text(json.dumps(info, indent=1))
            print(json.dumps(info))


def record_image_decode(model_dir: Path, image_dir: Path, steps: int, stamp: dict) -> dict:
    """The first ``steps`` greedy tokens of an image golden's prompt from the official transformers 5.24.0
    ``HYV4VLTextModel`` (78 layers, bf16, eager; hf_harness.load_official_hy4_text_model), fed the golden's
    ``inputs_embeds`` and 3-axis ``position_ids``; every decode step's positions come from the official
    ``HYV4VLModel.compute_3d_position_ids`` (cache length + rope delta on all three axes). Saved as
    ``<image_dir>/hf_decode.pt``."""
    from safetensors.torch import load_file
    from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLModel

    from models.experimental.hy4_preview.reference.hf_harness import checkpoint_tensors, load_official_hy4_text_model

    t0 = time.perf_counter()
    pr = load_file(str(image_dir / "prompt.safetensors"))
    model = load_official_hy4_text_model(model_dir, 78, torch.bfloat16)
    (head,) = checkpoint_tensors(["lm_head.weight"], model_dir, F32)
    embed = model.embed_tokens.weight
    fake = type("M", (), {})()
    fake.rope_deltas = torch.tensor([[int(pr["rope_delta"])]])
    tokens, logits, positions = [], [], []
    with torch.no_grad():
        x = pr["inputs_embeds"].to(torch.bfloat16)[None]
        pos = pr["position_ids"][:, None, :]
        out = model(inputs_embeds=x, position_ids=pos, use_cache=True)
        cache = out.cache if hasattr(out, "cache") else out.past_key_values
        for step in range(steps):
            lg = out.last_hidden_state[0, -1].float() @ head.T
            tokens.append(int(lg.argmax()))
            logits.append(lg)
            if step == steps - 1:
                break
            e = embed[torch.tensor([[tokens[-1]]])]
            pos = HYV4VLModel.compute_3d_position_ids(fake, input_ids=None, inputs_embeds=e, cache=cache)
            positions.append(pos[:, 0, 0].tolist())
            out = model(inputs_embeds=e, position_ids=pos, use_cache=True, cache=cache)
    rec = {
        "meta": {
            "image_golden": str(image_dir),
            "steps": steps,
            "reference": "transformers 5.24.0 HYV4VLTextModel, the checkpoint's bf16 (fp32 modules in fp32), eager; lm_head fp32",
            "stamp": stamp,
            "seconds": time.perf_counter() - t0,
        },
        "tokens": torch.tensor(tokens),
        "logits": torch.stack(logits),
        "decode_position_ids": torch.tensor(
            positions
        ),  # [steps - 1, 3]: the T/H/W position of each decode step's token
    }
    torch.save(rec, image_dir / "hf_decode.pt")
    return rec


def main(argv=None) -> int:
    from models.demos.deepseek_v3_d_p.reference.hy4.checkpoint import Hy4Checkpoint

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", default="shapes,gradient")
    ap.add_argument(
        "--prefill-layers", type=int, default=0, help="also the full prefill trace (78) for the FIRST image"
    )
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument(
        "--hf-decode-steps",
        type=int,
        default=0,
        help="only: official bf16 greedy tokens of an existing image golden (--images)",
    )
    ap.add_argument("--hf-repo-id", default=None)
    ap.add_argument("--hf-revision", default=None)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    model_dir = Path(args.model_dir)
    ckpt = Hy4Checkpoint(model_dir)
    import transformers
    from transformers import AutoTokenizer

    stamp = {
        "checkpoint": ckpt.stamp(args.hf_repo_id, args.hf_revision),
        "reference": {
            "name": "vision.py (preprocess, vit_forward, perceive, mrope_positions) + Hy4PrefillReference layer 0",
            "dtype": "float32 math on the checkpoint's bf16 weights",
            "rope_pairing": "interleaved",
            "rope_angles": "fp64, rounded once to fp32; M-RoPE interleaved sections [12, 10, 10]",
            "rms_norm_eps": ckpt.config.rms_norm_eps,
            "low_rank_norm_eps": ckpt.config.low_rank_norm_eps,
            "official": f"transformers {transformers.__version__} hy_v4_vl (PIL image processor)",
            "code_commit": _code_commit(),
        },
    }
    if args.hf_decode_steps:
        from models.experimental.hy4_preview.reference.hf_harness import decode_stamp

        for kind in args.images.split(","):
            rec = record_image_decode(
                model_dir,
                Path(args.out) / kind,
                args.hf_decode_steps,
                decode_stamp(model_dir, args.hf_repo_id, args.hf_revision),
            )
            text = AutoTokenizer.from_pretrained(str(model_dir)).decode(rec["tokens"].tolist())
            print(
                json.dumps(
                    {"image": kind, "tokens": rec["tokens"].tolist(), "text": text, "seconds": rec["meta"]["seconds"]}
                )
            )
        return 0
    vit_w = V.vit_weights(ckpt)
    tf_vit = official_vit(model_dir, vit_w)
    layer0, rotary, tcfg = official_layer0(model_dir, ckpt)
    for n, kind in enumerate(args.images.split(",")):
        run_image(
            kind,
            ckpt,
            model_dir,
            Path(args.out),
            stamp,
            vit_w,
            tf_vit,
            layer0,
            rotary,
            tcfg,
            args.prefill_layers if n == 0 else 0,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
