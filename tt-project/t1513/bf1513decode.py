# task 1513: the authors' float32 CPU video VAE decode of one latent (1,24,32,48,84), same call as ref1437.py stage_decode.
import argparse, os, sys, time
p = argparse.ArgumentParser()
p.add_argument("--comfy", required=True); p.add_argument("--vae", required=True)
p.add_argument("--latent", required=True); p.add_argument("--out", required=True)
p.add_argument("--threads", type=int, default=16)
a = p.parse_args()
sys.argv = [sys.argv[0], "--cpu", "--fp32-unet", "--fp32-vae", "--fp32-text-enc", "--disable-dynamic-vram"]
sys.path.insert(0, a.comfy)
import comfy.options
comfy.options.enable_args_parsing()
import numpy as np, torch
torch.set_num_threads(a.threads)
import comfy.sd, comfy.utils
from PIL import Image
os.makedirs(a.out + "/frames", exist_ok=True)
with torch.inference_mode():
    sd, md = comfy.utils.load_torch_file(a.vae, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=md)
    video = torch.from_numpy(np.load(a.latent)).float()
    t = time.time()
    images = vae.decode(video)
    if len(images.shape) == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    for i, f in enumerate(images):
        Image.fromarray((f.clamp(0, 1) * 255.0).round().byte().cpu().numpy()).save(f"{a.out}/frames/{i:04d}.png")
    print(f"decoded {tuple(images.shape)} in {time.time()-t:.0f} s", flush=True)
    open(a.out + "/decode.done", "w").write(f"{tuple(images.shape)} {time.time()-t:.0f}\n")
