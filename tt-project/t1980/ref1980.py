"""Task 1980 check B: the authors' audio decoder and vocoder, fp32 on host CPUs, on the latents our
device decoder got.

  ref1980.py <audio_vae folder> <lat-N.npy> <out dir>

Uses the official Diffusers class (AutoencoderKLMiniMaxH3Audio). The latents are the denormalized
ones our pipeline hands to its decoder, so the two stages are called directly: dec_in_proj, then
the BigVGAN decoder (which ends with the clamp to +-1). Saves ref-proj.npy (B, 2048, T) and
ref-wav.npy (B, 1, T * 800), and prints one `T1980 ref {json}` line.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3Audio


def main():
    model, lat_p, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    m = AutoencoderKLMiniMaxH3Audio.from_pretrained(str(model), torch_dtype=torch.float32).eval()
    lat = torch.from_numpy(np.load(lat_p)).to(torch.float32)
    with torch.no_grad():
        proj = m.dec_in_proj(lat)
        wav = m.decoder(proj)
        via_decode = m.decode(lat, return_dict=False)[0]
    np.save(out / "ref-proj.npy", proj.numpy())
    np.save(out / "ref-wav.npy", wav.numpy())
    cfg = json.loads((model / "config.json").read_text())
    w = model / "diffusion_pytorch_model.safetensors"
    print("T1980 ref " + json.dumps({
        "lat": list(lat.shape), "proj": list(proj.shape), "wav": list(wav.shape),
        "dtype": str(next(m.decoder.parameters()).dtype),
        "decode_equals_stages": bool(torch.equal(via_decode, wav)),
        "decode_max_diff": float((via_decode - wav).abs().max()),
        "weights_sha256": hashlib.sha256(w.read_bytes()).hexdigest(),
        "sampling_rate": cfg.get("sampling_rate", cfg.get("sample_rate")),
        "torch": torch.__version__}), flush=True)


if __name__ == "__main__":
    main()
