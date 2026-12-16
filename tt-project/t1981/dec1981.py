"""Task 1981: decode audio latents that task 1940 kept from the authors' transformer (ComfyUI on CPU, ErosMax fast)
with the authors' audio decoder and vocoder (official Diffusers AutoencoderKLMiniMaxH3Audio, fp32, host CPUs), the
same two calls as tt-project/t1980/ref1980.py.

  python -I dec1981.py <audio_vae folder> <p2-latent-audio.npy (1, 32, 2, T)> <out dir> <label>

The file does not say whether its latents are normalized, so both readings are decoded: <label>-denorm.npy
(latents * latents_std + latents_mean first, as our pipeline does before its decoder) and <label>-asis.npy.
Each is float32 (2, T * 800): left and right, the raw vocoder output."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3Audio


def main():
    model, lat_p, out, label = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    torch.set_num_threads(4)
    cfg = json.loads((model / "config.json").read_text())
    mean = torch.tensor(cfg["latents_mean"], dtype=torch.float32)[None, :, None]
    std = torch.tensor(cfg["latents_std"], dtype=torch.float32)[None, :, None]
    x = torch.from_numpy(np.load(lat_p)).to(torch.float32)
    assert x.ndim == 4 and x.shape[0] == 1 and x.shape[1] == 32 and x.shape[2] == 2, x.shape
    x = x[0].permute(1, 0, 2).contiguous()  # (2, 32, T): the two stereo channels as two batch items
    m = AutoencoderKLMiniMaxH3Audio.from_pretrained(str(model), torch_dtype=torch.float32).eval()
    for name, lat in (("denorm", x * std + mean), ("asis", x)):
        with torch.no_grad():
            wav = m.decoder(m.dec_in_proj(lat))
        w = wav[:, 0].numpy().astype(np.float32)
        np.save(out / f"{label}-{name}.npy", w)
        print("T1981 dec " + json.dumps({"variant": name, "lat": list(lat.shape), "lat_std": round(float(lat.std()), 3), "wav": list(w.shape),
                                         "peak": round(float(np.abs(w).max()), 4), "rms": round(float(np.sqrt((w ** 2).mean())), 4)}), flush=True)


if __name__ == "__main__":
    main()
