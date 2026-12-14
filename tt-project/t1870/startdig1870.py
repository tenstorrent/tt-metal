# t1870: digests of the start state of the CONSTRUCTED CPU reference beside the device job's (arm v6), part by part,
# so a reader can see which non-voice parts of the two starts are matched (ltx-rt-mac's note 14e2619b8e43ece6).
# sha256 over the float32 little-endian C-order bytes of each part's rows. Rows: [condition | target]; video condition
# = first picture then last picture (the two endpoints), audio condition = the voice.
#   <venv>/bin/python -I startdig1870.py --dev <device dump> --ref <folder with start-rows.pt> --text <text-state.pt>
#       --noise <noise folder> --out <json> --md <markdown>
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch

p = argparse.ArgumentParser()
for k in ("dev", "ref", "text", "noise", "out", "md"):
    p.add_argument("--" + k, required=True)
a = p.parse_args()


def dig(x):
    x = np.ascontiguousarray(np.asarray(x, dtype="<f4"))
    return hashlib.sha256(x.tobytes()).hexdigest()


def fsha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


meta = json.loads((Path(a.dev) / "meta.json").read_text())
den = meta["denoise"][0]
ref = torch.load(Path(a.ref) / "start-rows.pt", map_location="cpu", weights_only=True)
rows = []
for key, name, cond in (("x", "start-video.npy", int(den["cond_video_rows"])), ("xa", "start-audio.npy", int(den["cond_audio_rows"]))):
    dev = np.load(Path(a.dev) / name, allow_pickle=False)
    dev = dev.reshape(-1, dev.shape[-1])
    got = ref[key].float().numpy().reshape(-1, dev.shape[-1])
    parts = [("video target rows (start noise)" if key == "x" else "audio target rows (start noise)", cond, dev.shape[0], "noise")]
    if key == "x":
        parts += [("first picture rows (endpoint 1)", 0, cond // 2, "picture"), ("last picture rows (endpoint 2)", cond // 2, cond, "picture")]
    else:
        parts += [("voice rows", 0, cond, "voice")]
    for part, lo, hi, kind in parts:
        d, r = dig(dev[lo:hi]), dig(got[lo:hi])
        rows.append(dict(part=part, kind=kind, rows=hi - lo, width=int(dev.shape[-1]), device_sha256=d, reference_sha256=r, equal=d == r))


class _Stub:
    def __init__(self, *args, **kw):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"state": state})


class _Unp(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in ("torch", "collections", "numpy", "builtins", "_codecs"):
            return super().find_class(module, name)
        return type(name, (_Stub,), {})


class _Mod:
    Unpickler = _Unp
    load = staticmethod(pickle.load)
    __name__ = "pickle"


text = dict(file=a.text, file_sha256=fsha(a.text))
try:
    st = torch.load(a.text, map_location="cpu", weights_only=False, pickle_module=_Mod)
    def find(o, key, depth=0):
        if isinstance(o, dict):
            if torch.is_tensor(o.get(key)):
                return o[key]
            vals = list(o.values())
        elif isinstance(o, (list, tuple)):
            vals = list(o)
        elif hasattr(o, "__dict__") and not isinstance(o, type):
            vals = [vars(o)]
        else:
            return None
        for v in vals if depth < 6 else []:
            r = find(v, key, depth + 1)
            if r is not None:
                return r
        return None

    pe = find(st, "prompt_embeds")
    if torch.is_tensor(pe):
        text.update(prompt_embeds_shape=list(pe.shape), prompt_embeds_dtype=str(pe.dtype), prompt_embeds_sha256=dig(pe.float().numpy()))
    tt = find(st, "text_token_tags")
    if torch.is_tensor(tt):
        text.update(text_token_tags_shape=list(tt.shape), text_token_tags_sha256=hashlib.sha256(np.ascontiguousarray(tt.numpy().astype("<i8")).tobytes()).hexdigest())
except Exception as e:  # the file hash stays as the digest
    text["load_error"] = f"{type(e).__name__}: {e}"[:300]
noise = {f.name: fsha(f) for f in sorted(Path(a.noise).glob("*.pt"))}
lay = json.loads((Path(a.ref) / "layout.json").read_text())
res = dict(what="start state digests, constructed CPU reference beside the device job (arm v6, seed 42, 6 forwards)",
           device_tree=meta["tree"], device_build=meta["build"], parts=rows, reference_text_state=text,
           device_text="the device job's prompt embedding is not dumped (its own text encode on the device, bf16); prompt rows "
           f"{den['prompt_rows']}, reference text rows {lay['text_rows']}",
           device_start_sha20=den["start_sha20"], device_noise_sha20=den["noise"], reference_noise_files=noise,
           layout_equals_device=lay["equals_device_layout"], layout_tensors={k: v["sha256"] for k, v in lay["tensors"].items()},
           start_rows_file_sha256=fsha(Path(a.ref) / "start-rows.pt"))
Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
md = ["| Part of forward 1's input | Kind | Rows x width | Device (arm v6) sha256 | Constructed reference sha256 | Equal |", "| --- | --- | --- | --- | --- | --- |"]
for r in rows:
    md.append(f"| {r['part']} | {r['kind']} | {r['rows']} x {r['width']} | {r['device_sha256'][:16]} | {r['reference_sha256'][:16]} | {'yes' if r['equal'] else 'no'} |")
md.append(f"| prompt embeddings | text | {text.get('prompt_embeds_shape', '?')} | not dumped (device text encode, bf16) | "
          f"{text.get('prompt_embeds_sha256', text['file_sha256'])[:16]}{'' if 'prompt_embeds_sha256' in text else ' (file)'} | not comparable |")
md.append(f"| positions, token tags, row indices (5 tensors) | layout | {lay['sequence_length']} tokens | same | same | {'yes' if lay['equals_device_layout'] else 'no'} |")
Path(a.md).write_text("\n".join(md) + "\n")
print("\n".join(md))
print("text:", json.dumps(text)[:500])
