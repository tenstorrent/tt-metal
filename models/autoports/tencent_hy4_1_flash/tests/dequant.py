"""Matrices as the device sees them: a segment of a layer's image, dequantised, as [outputs, inputs] (host only)."""
import numpy as np
from models.autoports.tencent_hy4_1_flash.tests.test_image import decode
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L


def matrix(layer, name, shape):
    img, off = I.load(layer)
    out = np.zeros(shape, np.float32)
    for c in range(4):
        for b in range(8):
            for r in range(4):
                at = off["streams"][r][0]
                for s in L.static(layer, c, b, r):
                    if s.name == name:
                        bank = img[c, :, b].reshape(-1)
                        nr, nc = s.shape
                        d = decode(np.array(bank[at : at + nr * nc * L.TILE[s.fmt, s.th]]).reshape(nr * nc, -1), s.fmt, s.th)[0]
                        n = 0
                        for c0 in range(0, nc, s.ct):
                            cc = min(s.ct, nc - c0)
                            t = d[n : n + nr * cc].reshape(nr, cc, s.th, 32).transpose(0, 2, 1, 3).reshape(nr * s.th, cc * 32)
                            n += nr * cc
                            o = s.outs[c0 * 32 : (c0 + cc) * 32]
                            k = o >= 0
                            out[np.ix_(o[k], s.ins)] = t[:, k].T
                    at += s.bytes
    return out
