import sys, time
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t808")
import numpy as np, torch, torch.nn.functional as F
from h3_latent_upscaler import load_upscaler
torch.set_num_threads(16)
W = "/home/smarton/fasth3/data/t808/weights/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
MEAN = torch.tensor([0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075, -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975, -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923, -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543, -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279, -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264]).view(1, -1, 1, 1, 1)
STD = torch.tensor([1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037, 1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987, 0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647, 0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877, 2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264, 3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523]).view(1, -1, 1, 1, 1)
m = load_upscaler(W)
print("training", m.training)
def pcc(a, b):
    return torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
def report(name, out, x):
    back = F.avg_pool3d(out, (1, 2, 2))
    per = [pcc(back[:, c], x[:, c]) for c in range(24)]
    print(name, "pcc all %.3f" % pcc(back, x), "per-ch min %.3f mean %.3f" % (min(per), sum(per) / 24),
          "out mean %.2f std %.2f | in mean %.2f std %.2f" % (out.mean(), out.std(), x.mean(), x.std()))
    print("  per-ch", [round(p, 2) for p in per])
    print("  out ch mean", [round(v, 2) for v in out.mean((0, 2, 3, 4)).tolist()])
    print("  out ch std ", [round(v, 2) for v in out.std((0, 2, 3, 4)).tolist()])

x = torch.from_numpy(np.load(sys.argv[1])).float()[:, :, 16:24]
def same(name, a, b):
    per = [pcc(a[:, c], b[:, c]) for c in range(24)]
    rel = ((a - b).pow(2).mean() / b.pow(2).mean()).sqrt().item()
    print(name, "pcc all %.3f per-ch min %.3f mean %.3f rel-rms-err %.3f" % (pcc(a, b), min(per), sum(per) / 24, rel))
with torch.no_grad():
    for name, xin in (("as-is", x), ("node-normalized", (x - MEAN) / STD), ("x/STD", x / STD), ("x*STD+MEAN", x * STD + MEAN)):
        t = time.time(); same("scale 1.0 " + name, m.forward_segment(xin, 1.0), xin)
        o = m.forward_segment(xin, 1.25); same("scale 1.25 " + name + " vs trilinear", o, F.interpolate(xin, size=o.shape[2:], mode="trilinear")); print("  s", round(time.time() - t, 1))
