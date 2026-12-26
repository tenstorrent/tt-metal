"""Checks the parts of a sliding-window run that test_p_swa left in work/pk/dump.npz (DUMP=1; host only): parked rows, and per core
queries, K, V, exponentials of the last pass against fp64. For finding which stage is wrong."""
import ast
import numpy as np
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.tests.test_image import decode
from models.autoports.tencent_hy4_1_flash.tt.prefill import swa
from models.autoports.tencent_hy4_1_flash.tt.weights.image import Source

z = np.load("/home/ttuser/bringup-hy41-opus56/work/pk/dump.npz")
D, (layer, T, start, end), g = ast.literal_eval(str(z["defs"])), z["args"], Golden(str(z["text"]))
l1, R, P, n = z["l1"], T // 32, min(16, start // 32), end - start
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)


def f16(a):
    return (np.ascontiguousarray(a).view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def mat(t, r, c):
    """[r * c, 1024] tiles -> matrix"""
    return t.reshape(r, c, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(r * 32, c * 32)


u = lambda k: np.ascontiguousarray(z[k]).astype(np.int64).astype(np.uint32)
qa = np.concatenate([mat(f16(u("qa")[r]).reshape(32, 1024), 1, 32) for r in range(R)])[:n]
print("parked q_a", rel(qa, g.stage(layer, "q_a_norm")[start:end].numpy()))
kr = np.concatenate([mat(u("kr")[v].view(np.float32).reshape(2, 1024), 1, 2) for v in range(R + P)])[: P * 32 + n]
krw = g.stage(layer, "k_rot")[start - P * 32 : end].numpy().astype(np.float64)
print("parked keys", rel(kr, krw))
lat = np.concatenate([mat(f16(u("lat")[v]).reshape(20, 1024)[:16], 1, 16) for v in range(R + P)])[: P * 32 + n]
latw = g.stage(layer, "latent")[start - P * 32 : end].numpy().astype(np.float64)
print("parked latents", rel(lat, latw))
gate = f16(u("gate")).reshape(R, 16, 8, 1024)
gm = np.concatenate([mat(gate[r].reshape(128, 1024), 1, 128) for r in range(R)])[:n]
print("parked gates", rel(gm, g.stage(layer, "attn_gate")[start:end].numpy().reshape(n, -1)[:, :4096]))
W = decode(swa.weights(Source(), layer)[0].reshape(-1, swa.T8), "bfp8", 32)[0].reshape(16, 480, 32, 32)
Q = W[:, :256].reshape(16, 32, 8, 32, 32).transpose(0, 2, 4, 1, 3).reshape(16, 256, 1024)
KV = W[:, 256:].reshape(16, 14, 16, 32, 32).transpose(0, 1, 3, 2, 4).reshape(16, 448, 512)
G, A, two = D["PK_G"], D["PK_ATT"], D["PK_PASSES"] == 2
at = lambda c, k, by: l1[c, D[k] // 4 :][: by // 4].copy()
qaw = np.concatenate([g.stage(layer, "q_a_norm")[start:end].numpy(), np.zeros((T - n, 1024))]).astype(np.float64)
ang = np.arange(start, start + T)[:, None] * 1e4 ** (-np.arange(0, 64, 2) / 64)
pad = lambda a: np.concatenate([a, np.zeros((T - n, a.shape[1]))])
latw, krw = pad(latw), pad(krw)
for c in range(110):
    x, y = c % 11, c // 11
    grp, j = (x, y) if y < 8 else (3 + y, x) if x < 8 else (99, 0)
    if grp >= (13 if two else 12):
        continue
    gi, h = (grp, 8 + j) if two else (grp % G, grp // G * 8 + j)
    a, b = min(gi * A, R), min(gi * A + A, R)
    if a >= b or j not in (0, 5, 7):
        continue
    out = f"core {c:3d} head {h:2d} rows {a}-{b - 1}:"


    q0 = qaw[a * 32 : b * 32] @ Q[h].T * 1.4426950216293335 / 16
    e, o, an = q0[:, 192::2].copy(), q0[:, 193::2].copy(), ang[a * 32 : b * 32]
    q0[:, 192::2], q0[:, 193::2] = e * np.cos(an) - o * np.sin(an), o * np.cos(an) + e * np.sin(an)
    raw = at(c, "P_Q", (b - a) * 20480).reshape(b - a, -1)
    qp = np.concatenate([mat(f16(r[: 12288 // 4]).reshape(6, 1024), 1, 6) for r in raw])
    qr = np.concatenate([mat(r[12288 // 4 :].view(np.float32).reshape(2, 1024), 1, 2) for r in raw])
    out += f" q {rel(qp, q0[:, :192]):.1e} rot {rel(qr, q0[:, 192:]):.1e}"
    v0, v1 = max(0, a + P - 16), b + P
    kv = latw[v0 * 32 : v1 * 32] @ KV[h].T
    k = decode(at(c, "P_K", (v1 - v0) * 6 * 1088).view(np.uint8).reshape(-1, 1088), "bfp8", 32)[0].reshape(v1 - v0, 6, 32, 32)
    k = k.transpose(0, 3, 1, 2).reshape(-1, 192)
    v = f16(at(c, "P_V", (v1 - v0) * 16384)).reshape(v1 - v0, 8, 1024)
    v = np.concatenate([mat(t, 8, 1).T for t in v])
    r2 = np.concatenate([mat(t.view(np.float32).reshape(2, 1024), 1, 2) for t in at(c, "P_KR", (v1 - v0) * 8192).reshape(v1 - v0, -1)])
    m = min(len(kv), P * 32 + n - v0 * 32)
    out += f" K {rel(k[:m], kv[:m, :192]):.1e} V {rel(v[:m], kv[:m, 192:]):.1e} keys {rel(r2[:m], krw[v0 * 32 : v1 * 32][:m]):.1e}"
    if c > 32:  # the last row's exponentials (the first 33 cores used the place for the ring)
        t = b - 1
        w0 = max(0, t + P - 16)
        S = q0[(t - a) * 32 :][:32]
        s = S[:, :192] @ kv[(w0 - v0) * 32 :, :192].T + S[:, 192:] @ krw[w0 * 32 : v1 * 32].T
        pos, up = np.arange(t * 32, t * 32 + 32)[:, None] + P * 32, np.arange(w0 * 32, v1 * 32)[None]
        E = np.exp2(s) * ((up <= pos) & (up > pos - 512))
        ed = mat(f16(at(c, "P_E", 2 * 17 * 2048)).reshape(2, 17, 1024)[(b - a - 1) & 1, : v1 - w0], 1, v1 - w0)
        out += f" E {rel(ed, E):.1e} masked wrong {int(((ed != 0) != (E != 0)).sum())} ones {np.unique(f16(at(c, "P_ONES", 2048)))[:4]} sum {rel(mat(at(c, "P_SUM", 4096).view(np.float32).reshape(1, 1024), 1, 1)[:, 0], 1 / (E.sum(1) + 1)):.1e}"
    print(out)
