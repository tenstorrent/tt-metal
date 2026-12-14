"""t1881: encode the voice the authors' way (own hop-aligned length) and ours (zero-pad to 604 hops, trim). CPU, fp32."""
import json, math, sys, torch, soundfile as sf
sys.path.insert(0, "/home/smarton/fasth3/data/t1881")
from vae_audio_mod import AutoencoderKLMiniMaxH3Audio
from safetensors.torch import load_file
torch.set_num_threads(8)
W = "/home/smarton/models/minimax-h3/audio_vae"
cfg = json.load(open(W + "/config.json")); cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
m = AutoencoderKLMiniMaxH3Audio(**cfg).eval(); m.load_state_dict(load_file(W + "/diffusion_pytorch_model.safetensors"))
wav, sr = sf.read(sys.argv[1], dtype="float32"); wav = torch.from_numpy(wav).T.contiguous()  # (2, n)
print("wav", tuple(wav.shape), sr)
n = wav.shape[-1]; rows = math.ceil(n / 800)
def enc(x):
    with torch.no_grad(): return m.encode(x[:, None], return_dict=False)[0].mode()  # (2, C, T)
auth = enc(wav)
res = {"rows": rows}
for hops in (604, rows + 1, rows + 2, rows + 4, rows + 8, rows + 16):
    x = torch.nn.functional.pad(wav, (0, hops * 800 - n)); ours = enc(x)[:, :, :rows]
    g = auth.pow(2).mean().sqrt()
    per = ((ours - auth).pow(2).mean(dim=(0, 1)).sqrt() / g)  # per-row gap over global rms
    res[hops] = per[-20:].tolist(); res[f"{hops}_first_rows_rel"] = float(per[:rows - 20].pow(2).mean().sqrt())
    print(hops, "last20 per-row", [round(v, 3) for v in per[-20:].tolist()], "rows<235 rms", round(res[f'{hops}_first_rows_rel'], 5), flush=True)
json.dump(res, open(sys.argv[2], "w"))
