"""F0: validate the image oracle (vision_ref.py) against the unmodified HF Qwen4MoeForConditionalGeneration reduced to
the first N text layers (GDN, GDN+PLE, GDN, QSA), fp32, eager.

Sequence: ~600 tokens of text, image A (table, 1550 tokens), a short text, image B (shapes, 196 tokens), question and a
hand-written answer; > 2048 tokens so the QSA indexer's top-k selection is active over keys at 3D positions.
Checks: (1) our P3 / delta == HF compute_3d_position_ids; (2) image embeddings (our tower load) == HF get_image_features;
(3) logits, one long forward: reference vs HF; (4) reference prefill + 8 single-token steps (decode positions = index +
delta) vs the same HF long forward.

  python -m models.autoports.qwen_qwen4_35b_a3b.reference.validate_vision [--layers 4]
"""

import argparse
import json
import os
import time

from .common import CKPT, setup_torch

torch = setup_torch()
import torch.nn as nn  # noqa: E402

from . import model as M  # noqa: E402
from . import vision_ref as V  # noqa: E402
from .validate_hf import ref_rows  # noqa: E402
from .weights import Checkpoint  # noqa: E402

IMG_DIR = os.environ.get("QWEN4_VIS_IMAGES", os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/ref/images")

PROSE = (
    "The quarterly operations review covers four regions. Each region reports revenue in thousands of dollars, and the "
    "finance team checks that the numbers in the summary table agree with the regional ledgers. Where a region's "
    "quarter-over-quarter change exceeds fifteen percent, the regional lead adds a short explanation. "
) * 9


def hf_reduced_mm(n_layers, ckpt, table, rows_needed, sparse_path):
    from transformers import Qwen4MoeConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeForConditionalGeneration,
        Qwen4MoeTextRotaryEmbedding,
        Qwen4MoeVisionRotaryEmbedding,
    )

    cd = json.load(open(f"{CKPT}/config.json"))
    tc = cd["text_config"]
    tc["num_hidden_layers"] = n_layers
    tc["layer_types"] = tc["layer_types"][:n_layers]
    tc["mtp_num_hidden_layers"] = 0
    cd.pop("architectures", None)
    config = Qwen4MoeConfig(**{k: v for k, v in cd.items() if k not in ("model_type", "transformers_version")})
    for c in (config, config.text_config, config.vision_config):
        c._attn_implementation = "eager"
        c._experts_implementation = "eager"
    config.dtype = torch.float32
    with torch.device("meta"):
        model = Qwen4MoeForConditionalGeneration(config)
    emb = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    nrows, dim = emb.weight.shape
    emb._parameters["weight"] = None
    model.to_empty(device="cpu")
    sd = {}
    pre = "model.language_model.layers."
    for k in ckpt.weight_map:
        if k.startswith("mtp.") or "ngram_embedding.shard_" in k:
            continue
        if k.startswith(pre) and int(k[len(pre) :].split(".")[0]) >= n_layers:
            continue
        sd[k] = ckpt.get(k)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected, unexpected[:10]
    missing = [m for m in missing if "ngram_embedding" not in m and "rotary" not in m]
    assert not missing, missing
    model.model.language_model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config.text_config)
    model.model.visual.rotary_emb = Qwen4MoeVisionRotaryEmbedding(config.vision_config)
    with open(sparse_path, "wb") as f:
        f.truncate(nrows * dim * 4)
    big = torch.from_file(sparse_path, shared=True, size=nrows * dim, dtype=torch.float32).view(nrows, dim)
    rows = torch.unique(rows_needed)
    big[rows] = table.lookup(rows)
    emb.weight = nn.Parameter(big, requires_grad=False)
    model.eval()
    return model


def build_inputs(processor):
    from PIL import Image

    imA = Image.open(f"{IMG_DIR}/img3_table.png").convert("RGB")
    imB = Image.open(f"{IMG_DIR}/img2_shapes.png").convert("RGB")
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": PROSE + "\nHere is the summary table:"},
        {"type": "image"},
        {"type": "text", "text": "And the floor plan icon sheet:"},
        {"type": "image"},
        {"type": "text", "text": "Which region had the highest Q4 value, and how many red circles are in the second image?"},
    ]}]  # fmt: skip
    text = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    answer = ("\nThe table lists North, South, East and West. East has the largest Q4 entry, 230. The second image "
              "shows three red circles above two green squares and a blue triangle.\n</think>\n\nEast had the highest "
              "Q4 value (230), and there are 3 red circles.<|im_end|>")  # fmt: skip
    out = processor(text=[text + answer], images=[imA, imB], return_tensors="pt")
    n_prompt = processor(text=[text], images=[imA, imB], return_tensors="pt")["input_ids"].shape[1]
    return out, n_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--out", default=os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/results/f0_validate_vision.json")
    ap.add_argument("--sparse", default="/tmp/claude-1001/s/309502590534/scratchpad/ngram_sparse_f0.bin")
    a = ap.parse_args()
    from transformers import AutoProcessor

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(CKPT, trust_remote_code=True)
    inp, n_prompt = build_inputs(processor)
    ids = inp["input_ids"][0]
    L = ids.numel()
    print(f"sequence {L} tokens (prompt {n_prompt}), images {inp['image_grid_thw'].tolist()}", flush=True)

    ckpt = Checkpoint()
    cfg = M.Cfg(num_layers=a.layers)
    table = ckpt.ngram_table()
    rows = ref_rows(cfg, ckpt, ids)
    model = hf_reduced_mm(a.layers, ckpt, table, rows, a.sparse)
    print(f"HF reduced model built {time.time() - t0:.0f}s", flush=True)
    res = {"L": L, "n_prompt": n_prompt, "grid": inp["image_grid_thw"].tolist(), "layers": a.layers}

    # (1) positions
    P3, delta = V.rope_index(ids, inp["mm_token_type_ids"][0], inp["image_grid_thw"])
    model.model.rope_deltas = None
    hf_pos = model.model.compute_3d_position_ids(
        input_ids=inp["input_ids"], inputs_embeds=torch.zeros(1, L, 1), image_grid_thw=inp["image_grid_thw"],
        attention_mask=inp["attention_mask"], mm_token_type_ids=inp["mm_token_type_ids"])  # fmt: skip
    res["pos_equal"] = bool(torch.equal(hf_pos[:, 0], P3))
    res["delta"] = delta
    res["hf_delta"] = int(model.model.rope_deltas.reshape(-1)[0])
    print("positions equal:", res["pos_equal"], "delta", delta, res["hf_delta"], flush=True)

    # (2) image embeddings: our loader vs HF's tower inside the model
    vis = V.load_visual(ckpt)
    ours = V.image_embeds(vis, inp["pixel_values"], inp["image_grid_thw"])
    with torch.no_grad():
        hf_img = torch.cat(model.model.get_image_features(inp["pixel_values"], inp["image_grid_thw"],
                                                          return_dict=True).pooler_output)  # fmt: skip
    res["img_emb_maxdiff"] = float((ours - hf_img).abs().max())
    res["img_emb_shape"] = list(ours.shape)
    print("image embeddings max|d|", res["img_emb_maxdiff"], ours.shape, flush=True)
    del vis

    # (3) one long forward
    model.model.rope_deltas = None
    with torch.no_grad():
        hf_logits = model(**inp).logits[0].float()
    print(f"HF forward done {time.time() - t0:.0f}s", flush=True)
    head = M.Head(cfg, ckpt)
    ref_logits = V.ref_forward_mm(cfg, ckpt, table, head, ids, hf_img, P3)
    kl, t1 = V.kl_top1(hf_logits, ref_logits)
    res["long"] = dict(maxabs=float((hf_logits - ref_logits).abs().max()), maxkl=float(kl.max()),
                       top1=float(t1.float().mean()))  # fmt: skip
    print("long forward:", res["long"], flush=True)

    # (4) prefill L-T + T single-token steps (decode RoPE from index + delta) vs HF long forward
    T = a.T
    segs = [L - T] + [1] * T
    # the decode positions must come from index + delta: rebuild P3 for the decode tail from the prefix
    P3d = V.extend_positions(P3[:, : L - T], delta, T)
    res["decode_pos_equal_hf"] = bool(torch.equal(P3d, P3))
    ref2 = V.ref_forward_mm(cfg, ckpt, table, head, ids, hf_img, P3d, segments=segs)
    kl2, t12 = V.kl_top1(hf_logits, ref2)
    res["decode"] = dict(maxabs=float((hf_logits - ref2).abs().max()), maxkl=float(kl2.max()),
                         top1=float(t12.float().mean()), tail_maxabs=float((hf_logits[-T:] - ref2[-T:]).abs().max()))  # fmt: skip
    print("prefill+decode:", res["decode"], flush=True)
    res["secs"] = time.time() - t0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    os.remove(a.sparse)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
