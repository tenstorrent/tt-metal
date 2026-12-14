"""t1881 receipt run: encode voice.wav at 204000 samples (authors') and at 483200 (604 hops, ours); trim to 255 rows,
normalize, channel-major rows; compare each with the saved author rows (forward00.pt xa[:510]) and saved port rows
(start-audio.npy[:510]). CPU fp32, torch only."""
import hashlib, json, math, sys, numpy as np, torch, soundfile as sf
sys.path.insert(0, "/home/smarton/fasth3/data/t1881")
from vae_audio_mod import AutoencoderKLMiniMaxH3Audio
from safetensors.torch import load_file
import diffusers
torch.set_num_threads(8)
D = "/home/smarton/fasth3/data/t1881"; W = "/home/smarton/models/minimax-h3/audio_vae"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
cfg = json.load(open(W + "/config.json")); mean = torch.tensor(cfg["latents_mean"]); std = torch.tensor(cfg["latents_std"])
cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
m = AutoencoderKLMiniMaxH3Audio(**cfg).eval(); m.load_state_dict(load_file(W + "/diffusion_pytorch_model.safetensors"))
wav, sr = sf.read(sys.argv[1], dtype="float32"); wav = torch.from_numpy(wav).T.contiguous(); n = wav.shape[-1]; rows = math.ceil(n / 800)
short = wav; padded = torch.nn.functional.pad(wav, (0, 604 * 800 - n))
rec = {"host": "blx04 (cpu fp32, 8 threads, nice 19)", "torch": torch.__version__, "diffusers": diffusers.__version__,
       "sha256": {"voice.wav": sha(sys.argv[1]), "weights": sha(W + "/diffusion_pytorch_model.safetensors"), "config": sha(W + "/config.json"),
                  "vae_module_authors(d26u08 diffusers)": sha(D + "/vae_audio_authors.py"), "tail_cmp2.py": sha(sys.argv[0]),
                  "wave204000": hashlib.sha256(short.numpy().tobytes()).hexdigest(), "wave483200": hashlib.sha256(padded.numpy().tobytes()).hexdigest()}}
def enc(x):
    with torch.no_grad(): z = m.encode(x[:, None], return_dict=False)[0].mode().float().transpose(1, 2)  # (2,T,C)
    return ((z[:, :rows] - mean) / std).reshape(-1, 32).numpy()
arms = {"short204000": enc(short), "padded483200": enc(padded)}
ref = torch.load(D + "/forward00.pt", map_location="cpu", weights_only=False)["xa"]; ref = (ref[0] if isinstance(ref, (list, tuple)) else ref)
ref = torch.as_tensor(ref).float().reshape(-1, 32).numpy()[:510]
port = np.load(D + "/start-audio.npy").astype(np.float32).reshape(-1, 32)[:510]
rec["sha256"]["forward00.pt"] = sha(D + "/forward00.pt"); rec["sha256"]["start-audio.npy"] = sha(D + "/start-audio.npy")
sets = {"authors_saved": ref, "port_saved": port, **arms}
def stats(a, b):  # rows (510,32): per-channel half = 255 rows; rows 0-239 and 240-254 of each half
    idx = lambda r0, r1: np.r_[r0:r1, 255 + r0:255 + r1]
    out = {}
    for nm, ix in (("rows0-239", idx(0, 240)), ("rows240-254", idx(240, 255)), ("row254", idx(254, 255)), ("all", np.arange(510))):
        d = a[ix] - b[ix]; out[nm + "_rel_rms_pct"] = round(100 * float(np.sqrt((d ** 2).mean() / (b[ix] ** 2).mean())), 3)
    d = np.linalg.norm(a[idx(254, 255)] - b[idx(254, 255)]) / np.linalg.norm(b[idx(254, 255)]); out["row254_norm_delta_pct"] = round(100 * float(d), 2)
    g = np.sqrt((b ** 2).mean()); pr = np.sqrt(((a - b) ** 2).mean(1)) / g
    out["last8_per_row_gap_over_global_rms"] = [round(float(v), 3) for v in (pr[247:255] + 0 * pr[247:255])]  # left channel
    return out
rec["compare"] = {f"{x}_vs_{y}": stats(sets[x], sets[y]) for x, y in (("padded483200", "authors_saved"), ("short204000", "authors_saved"),
    ("padded483200", "port_saved"), ("short204000", "port_saved"), ("port_saved", "authors_saved"), ("padded483200", "short204000"))}
json.dump(rec, open(D + "/receipt.json", "w"), indent=1); print(json.dumps(rec["compare"], indent=1)); print(json.dumps(rec["sha256"], indent=1))
