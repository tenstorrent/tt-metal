"""Task 1307: the authors' text decoder (transformers Qwen3VLTextDecoderLayer, 50 of 64 layers) run on the host, one layer
at a time, in fp32 and in bf16, on saved inputs of task 1305. No device. Base: tt-project/t1305/bf1305.py.

Arms (RULE-DECODER.txt; an arm is dtype, decoder input, attention path):
  C0   fp32  the authors' fp32 tower output (cpu-tower-*.npy)        sdpa   control: must give back cpu-prompt.npy
  HB   bf16  the device's saved decoder inputs (st-merge-*)          eager  the verdict arm (softmax in fp32, as the rule says)
  HBs  bf16  the device's saved decoder inputs                       sdpa   beside: torch's own bf16 softmax on the host
  M1   fp32  the device's saved decoder inputs                       sdpa
  M2   bf16  the authors' fp32 tower output, rounded to bf16         eager
  HB2  bf16  the authors' tower run in bf16 on the host (tower step) eager
The state after every layer of every arm is kept as <out>/<arm>/L<nn>.npy (fp32 copy, exact for bf16 values); a rerun
resumes each arm after its last kept layer. Position ids, the causal mask, the rotary tables, the layer and the
deepstack add are the authors' own functions. Two threads, no time figure written.
Usage: dec1307.py <out folder> <arm,arm,...> [last layer, default 50]
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)
M = Path("/home/smarton/models/minimax-h3")
T5 = Path("/home/smarton/fasth3/data/t1305")
PIN = str(T5 / "out/pin/pin-twin-s44.st-%s.npy")
OUT = Path(sys.argv[1])
ARMS = sys.argv[2].split(",")
LAST = int(sys.argv[3]) if len(sys.argv) > 3 else 50
N, LAYERS = 2288, 50
SPEC = {"C0": ("f", "cpu", "sdpa"), "HB": ("b", "dev", "eager"), "HBs": ("b", "dev", "sdpa"), "M1": ("f", "dev", "sdpa"),
        "M2": ("b", "cpu", "eager"), "HB2": ("b", "hb2", "eager")}
DT = {"f": torch.float32, "b": torch.bfloat16}
assert all(a in SPEC for a in ARMS), ARMS

from safetensors import safe_open
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_vl import modeling_qwen3_vl as mq
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLVisionConfig


def st(key):
    return np.load(PIN % key, allow_pickle=False)


def save(path, arr):
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr, allow_pickle=False)
    tmp.replace(path)


def note(d):
    with open(OUT / "progress.jsonl", "a") as fh:
        fh.write(json.dumps(d) + "\n")
    print(json.dumps(d), flush=True)


cfg_json = json.load(open(M / "text_encoder" / "config.json"))
wmap = json.load(open(M / "text_encoder" / "model.safetensors.index.json"))["weight_map"]
cfg = Qwen3VLConfig(**cfg_json)
tcfg = {}
for impl in ("sdpa", "eager"):
    tcfg[impl] = copy.deepcopy(cfg.text_config)
    tcfg[impl]._attn_implementation = impl  # a loaded model's default is sdpa; eager is the authors' fp32-softmax path
assert LAYERS <= tcfg["sdpa"].num_hidden_layers


def weights(prefix):
    sd, by = {}, {}
    for k, shard in wmap.items():
        if k.startswith(prefix):
            by.setdefault(shard, []).append(k)
    for shard, keys in by.items():
        with safe_open(str(M / "text_encoder" / shard), "pt") as fh:
            for k in keys:
                sd[k[len(prefix):]] = fh.get_tensor(k)
    return sd


# the presentation: token ids, picture rows, the authors' position ids (checked against the device's)
ids = torch.from_numpy(st("pres-input-ids").reshape(1, -1)).long()
assert ids.shape[1] == N
vmask = ids == cfg.image_token_id
typ = torch.from_numpy(st("pres-type-ids").reshape(1, -1)[:, :N]).long()
grid = torch.from_numpy(st("grid-thw").reshape(-1, 3)).long()
stub = mq.Qwen3VLModel.__new__(mq.Qwen3VLModel)  # the authors' methods with no weights loaded
torch.nn.Module.__init__(stub)
stub.config = cfg
pos = mq.Qwen3VLModel.get_rope_index(stub, input_ids=ids, image_grid_thw=grid, video_grid_thw=None, attention_mask=torch.ones_like(ids), mm_token_type_ids=typ)
pos = (pos[0] if isinstance(pos, (tuple, list)) else pos).long()
dev_pos = torch.from_numpy(st("pos-ids").reshape(3, 1, -1)[:, :, :N]).long()
setup = {"rows": N, "picture_pad_rows": int(vmask.sum()), "pos_shape": list(pos.shape), "pos_ids_equal_device": bool(torch.equal(pos.reshape(3, 1, N), dev_pos)),
         "torch": torch.__version__, "bf16_mkldnn": bool(torch.ops.mkldnn._is_mkldnn_bf16_supported())}
assert setup["pos_ids_equal_device"], "the authors' position ids differ from the device's"
text_pos = pos[0] if pos.shape[0] == 4 else None  # as Qwen3VLTextModel.forward
rope_pos = pos[1:] if pos.shape[0] == 4 else pos
rot = mq.Qwen3VLTextRotaryEmbedding(tcfg["sdpa"])


def tower_bf16():  # the authors' tower in bf16 on the host (bf1305.py part b), its outputs kept for arm HB2
    if all((OUT / f"hb2-tower-{n}.npy").exists() for n in ("merged", "deep0", "deep1", "deep2")):
        return
    vc = Qwen3VLVisionConfig(**cfg_json["vision_config"])
    vis = mq.Qwen3VLVisionModel(vc).eval()
    vis.load_state_dict(weights("model.visual."), strict=True)
    vis = vis.to(torch.bfloat16)
    with torch.no_grad():
        out = vis(torch.from_numpy(st("pixels")).to(torch.bfloat16), grid_thw=grid)
    merged = next(x for k, x in out.items() if isinstance(x, torch.Tensor) and x.shape[-1] == vc.out_hidden_size)
    for name, x in [("merged", merged)] + [(f"deep{i}", d) for i, d in enumerate(out.deepstack_features)]:
        save(OUT / f"hb2-tower-{name}.npy", x.float().numpy().reshape(-1, vc.out_hidden_size))
    note({"tower_bf16": "kept"})


def inputs(src):  # the decoder's input rows and the three deepstack levels (picture rows only), fp32 copies
    if src == "dev":
        x = torch.from_numpy(st("merge-out")[:N].astype(np.float32))
        deep = []
        for i in range(3):
            d = st(f"merge-deep{i}")[:N]
            assert not np.abs(d[~vmask[0].numpy()]).any()
            deep.append(torch.from_numpy(d[vmask[0].numpy()].astype(np.float32)))
        return x, deep
    emb = weights("model.language_model.embed_tokens.")["weight"]
    x = emb[ids[0]].float()
    del emb
    if src == "cpu":
        tw = [np.load(T5 / f"post/cpu-tower-{n}.npy", allow_pickle=False) for n in ("merged", "deep0", "deep1", "deep2")]
    else:
        tower_bf16()
        tw = [np.load(OUT / f"hb2-tower-{n}.npy", allow_pickle=False) for n in ("merged", "deep0", "deep1", "deep2")]
    tw = [torch.from_numpy(t.reshape(-1, x.shape[1]).astype(np.float32)) for t in tw]
    assert tw[0].shape[0] == int(vmask.sum())
    x = x.unsqueeze(0).masked_scatter(vmask.unsqueeze(-1).expand(1, N, x.shape[1]), tw[0])[0]  # as Qwen3VLModel.forward
    return x, tw[1:]


state, deep, done, pe, mask = {}, {}, {}, {}, {}
for a in ARMS:
    dt, src, impl = SPEC[a]
    (OUT / a).mkdir(parents=True, exist_ok=True)
    done[a] = max([int(p.name[1:3]) for p in (OUT / a).glob("L[0-9][0-9].npy")], default=0)
    if done[a] >= LAST:
        continue
    if done[a]:
        x, dp = torch.from_numpy(np.load(OUT / a / f"L{done[a]:02d}.npy", allow_pickle=False)), inputs(src)[1]
    else:
        x, dp = inputs(src)
        if src == "dev" and "dev_inputs" not in setup:
            emb = weights("model.language_model.embed_tokens.")["weight"]
            e = emb[ids[0]].float()
            del emb
            t = ~vmask[0]
            setup["dev_inputs"] = {"text_rows_max_abs_vs_embedding": float((x[t] - e[t]).abs().max()),
                                   "bf16_exact": bool(torch.equal(x.to(torch.bfloat16).float(), x))}
    state[a] = x.to(DT[dt]).unsqueeze(0)
    deep[a] = [d.to(DT[dt]) for d in dp]
    with torch.no_grad():
        cos, sin = rot(state[a], rope_pos)
        pe[a] = (cos, sin)
        mask[a] = create_causal_mask(config=tcfg[impl], inputs_embeds=state[a], attention_mask=torch.ones_like(ids), past_key_values=None, position_ids=text_pos)
    setup[a] = {"dtype": str(DT[dt]), "input": src, "attention": impl, "resumed_after_layer": done[a],
                "mask": None if mask[a] is None else [str(mask[a].dtype), list(mask[a].shape)], "rope_dtype": str(cos.dtype)}
note({"setup": setup})

layer = {}
for i in range(LAST):
    todo = [a for a in ARMS if done[a] <= i]
    if not todo:
        continue
    sd = weights(f"model.language_model.layers.{i}.")
    for dt in sorted({SPEC[a][0] for a in todo}):
        if dt not in layer:
            layer[dt] = mq.Qwen3VLTextDecoderLayer(tcfg["sdpa"], 0).eval().to(DT[dt])
        layer[dt].load_state_dict(sd, strict=True)  # bf16 as shipped; the fp32 copy is exact
    del sd
    for a in todo:
        dt, src, impl = SPEC[a]
        lay = layer[dt]
        lay.self_attn.config = tcfg[impl]
        with torch.no_grad():
            h = lay(state[a], attention_mask=mask[a], position_ids=text_pos, past_key_values=None, position_embeddings=pe[a])
            if i < len(deep[a]):
                h = mq.Qwen3VLTextModel._deepstack_process(None, h, vmask, deep[a][i])
        assert h.dtype == DT[dt] and h.shape == (1, N, 5120)
        state[a] = h
        arr = h[0].float().numpy()
        save(OUT / a / f"L{i + 1:02d}.npy", arr)
        done[a] = i + 1
        rn = np.linalg.norm(arr.astype(np.float64), axis=1)
        note({"arm": a, "layer": i + 1, "finite": bool(np.isfinite(arr).all()), "median_row_norm": float(np.median(rn)),
              "rows_over_5x_median": [int(v) for v in np.flatnonzero(rn > 5 * np.median(rn))[:24]]})
note({"done": ARMS, "last_layer": LAST})
