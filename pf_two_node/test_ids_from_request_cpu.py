"""CPU: ids_from_request returns exactly what the adapter's device read-back reconstructs (server order inverse with WindowGeometry.server_rows semantics,
replicated here in numpy), for starts on and off the chunk/W grids, partial chunks, and falls back without req_ids."""
import numpy as np

from pf_two_node import ids_from_request as M

PAD = M.PAD_ID


def server_rows(start, chunk, w, sp):  # tt/attention.py WindowGeometry.server_rows
    intra, c_start = start % w, (start // w) % sp
    j = np.arange(w)
    out = []
    for r in range(sp):
        k = (r - c_start) % sp
        out.append(np.where(j < w - intra, j, chunk - w + j) if k == 0 else k * w - intra + j)
    return np.stack(out)


def ring_sdpa_reshuffle(tokens, c_start, intra, n_c, w):  # tests/bringup/contract/server_rules.py
    inp = np.asarray(tokens).reshape(-1)
    vol = n_c * w
    out = np.empty(vol, dtype=inp.dtype)
    out[c_start * w : c_start * w + (w - intra)] = inp[: w - intra]
    out[c_start * w + (w - intra) : c_start * w + w] = inp[vol - intra :]
    for k in range(1, n_c):
        col = (c_start + k) % n_c
        s = (w - intra) + (k - 1) * w
        out[col * w : col * w + w] = inp[s : s + w]
    return out


def server_payload(ids, start, end, chunk, sp):
    w = chunk // sp
    buf = np.full(chunk, PAD, dtype=np.uint32)
    buf[: end - start] = np.asarray(ids[start:end]).astype(np.uint32)
    if sp > 1:
        buf = ring_sdpa_reshuffle(buf, (start // w) % sp, start % w, sp, w)
    return buf.reshape(sp, 1, w)


def readback(payload, start, end, chunk, sp):  # adapter._host_ids on the host
    w = chunk // sp
    srv = (payload.reshape(sp, w).astype(np.int64)) & 0xFFFFFFFF
    nat = np.empty(chunk, dtype=np.int64)
    nat[server_rows(start, chunk, w, sp).reshape(-1)] = srv.reshape(-1)
    nat[end - start :] = PAD
    return nat


def test_equivalent_to_readback():
    rng = np.random.default_rng(0)
    chunk, sp = 5120, 8
    ids = rng.integers(0, 129000, 40000, dtype=np.int64)
    n = 0
    for start, end in [(0, 5120), (0, 3000), (5120, 10240), (15360, 20480), (2688, 7808), (12000 // 32 * 32, 12000 // 32 * 32 + 4000), (640, 5760), (30720, 35840), (35840, 39999), (20000 // 32 * 32, 20000 // 32 * 32 + 5120)]:
        pl = server_payload(ids, start, end, chunk, sp)
        ref = readback(pl, start, end, chunk, sp)
        got = M.natural_ids(ids, start, end, chunk)
        assert np.array_equal(ref, got), (start, end, np.nonzero(ref != got)[0][:5])
        n += 1
    print(f"equivalent on {n} (start, end) cases")


class _Cfg:
    chunk_size = 5120


class _Rt:
    config = _Cfg()

    def __init__(self):
        self.reads = 0

    def _host_ids(self, inp, start, end):
        self.reads += 1
        return np.full(5120, 7, dtype=np.int64)

    def prefill_chunk(self, inp, kv, **kw):
        return self._host_ids(inp, kw["actual_start"], kw["actual_end"])


def test_wrapper_and_fallback():
    rt = _Rt()
    ctx = M.install(rt, verify=0)
    ids = np.arange(20000, dtype=np.int64)
    out = rt.prefill_chunk(None, None, actual_start=5120, actual_end=10240, req_ids=ids)
    assert rt.reads == 0 and out[0] == 5120 and out[-1] == 10239
    out = rt.prefill_chunk(None, None, actual_start=5120, actual_end=10240)  # no ids: device read-back
    assert rt.reads == 1 and out[0] == 7
    out = rt.prefill_chunk(None, None, actual_start=15000 // 32 * 32, actual_end=30000, req_ids=ids)  # range beyond ids: fallback
    assert rt.reads == 2
    assert ctx.ids is None


def test_verify_mode_detects_mismatch():
    rt = _Rt()
    ctx = M.install(rt, verify=2)
    ids = np.arange(20000, dtype=np.int64)
    out = rt.prefill_chunk(None, None, actual_start=0, actual_end=5120, req_ids=ids)  # fake read-back returns 7s -> mismatch: logged, read-back returned, feature disabled
    assert ctx.disabled and out[0] == 7
    reads = rt.reads
    rt.prefill_chunk(None, None, actual_start=5120, actual_end=10240, req_ids=ids)
    assert rt.reads == reads + 1  # disabled: every later chunk uses the read-back


if __name__ == "__main__":
    test_equivalent_to_readback()
    test_wrapper_and_fallback()
    test_verify_mode_detects_mismatch()
    print("OK")
