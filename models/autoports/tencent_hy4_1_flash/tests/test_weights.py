"""Weights.layers puts exactly the bytes of the image files into DRAM, chip by chip.   python tests/test_weights.py 0 2 1"""
import sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

ls, ok = [int(a) for a in sys.argv[1:]], True
with mesh("FABRIC_1D_RING") as m:
    t0 = time.time()
    w = Weights(m).layers(ls)
    print(f"RES {len(ls)} layers in {time.time() - t0:.1f} s")
    for l in ls:
        want = np.fromfile(I.load(l)[0].filename, np.uint32).reshape(4, -1)
        for c, t in enumerate(ttnn.get_device_tensors(w.buf[l])):
            a = ttnn.to_torch(t).numpy().reshape(-1)
            ok &= np.array_equal(a.view(np.uint32) if a.itemsize == 4 else a.astype(np.uint32), want[c])
print("RES", "PASS" if ok else "FAIL")
sys.exit(not ok)
