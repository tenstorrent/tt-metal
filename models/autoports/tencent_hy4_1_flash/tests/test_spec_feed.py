"""The host's lookup loop (tt/engram/engram.cpp) under rounds in turns: no boards. This process plays the device.

  python tests/test_spec_feed.py [rounds]

Two or three texts take turns in random order, up to two rounds ahead, the reload of the next text given before, while or after the line of the round before it comes. For every
round the rows that the loop has laid out must be those of its own text: behind a reload its anchor and drafts, else what the line before it said. Planted: a
reload that carries another text's tokens, and one with a number that a line has already used."""
import ctypes as C
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E

MORE = """
#include "%s"
extern "C" int eng_line(void* lp, uint64_t seq, const int32_t* tok) {  // the device's line, nothing waited for
    auto* p = (Loop*)lp;
    alignas(64) uint32_t w[MAXB];
    for (int b = 0; b < MAXB; b++) w[b] = (uint32_t)seq << 17 | ((uint32_t)tok[b] & 0x1ffff);
    _mm512_stream_si512((__m512i*)p->host, _mm512_load_si512(w));
    _mm_sfence();
    return 0;
}
extern "C" int eng_wait(void* lp, uint64_t seq, uint8_t* out) {  // the rows of feed `seq`, the last one that can be served now
    auto* p = (Loop*)lp;
    const double t0 = now_us();
    while (p->served.load(std::memory_order_acquire) != seq) {
        if (now_us() - t0 > 3e6 || p->error.load()) return 1;
        _mm_pause();
    }
    for (int l = 0; l < L; l++) memcpy(out + l * p->layer_bytes, p->stage(l, seq), p->layer_bytes);
    return 0;
}
"""
K, NONE = 3, 0x1FFFF


def library():
    tmp = tempfile.TemporaryDirectory(prefix="spec_feed_")
    d = tmp.name
    src = f"{d}/more.cpp"
    open(src, "w").write(MORE % f"{E.HERE}/engram.cpp")
    out = f"{d}/more.so"
    subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-pthread", f"-I{E.HERE}/../../../../../tt_metal/third_party/umd/tt-kmd-lib/src", src, "-o", out])
    E._lib = None
    cdll = C.CDLL
    C.CDLL = lambda p: cdll(out)  # the module's own signatures on this build
    lib = E.lib()
    C.CDLL = cdll
    lib.eng_line.argtypes, lib.eng_wait.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p], [C.c_void_p, C.c_uint64, C.c_void_p]
    return lib


def play(lib, tables, texts, rounds, seed, fault=None):
    """-> rounds whose rows are wrong, loop errors"""
    rng = np.random.default_rng(seed)
    lp = E.TokenLoop(tables, [], np.zeros((4, 5), np.uint32), fmt=E.RAW, pull=True, slots=1, cpus=(-1, -1))
    pool = np.random.default_rng(9).integers(0, 120000, (60, 3 + K)).tolist()  # two tokens before the anchor, the anchor, drafts. Few, as the rows come from disk
    words, rows = lambda i: list(pool[int(rng.integers(len(pool)))]), {}
    state = {i: words(i) for i in range(texts)}  # what the host knows of each text
    feed, wrong, late, buf = 0, 0, [], np.empty((4, lp.layer_bytes), np.uint8)
    at, queue = None, []  # queue: rounds given to the device: (feed whose rows it uses, text, its rows' tokens or None: the line's)

    def reload(i):
        nonlocal feed
        feed += 1
        t = state[i] if fault != "text" or rng.random() > 0.02 else state[(i + 1) % texts]
        seq = feed if fault != "number" or feed < 200 else feed - 1
        lp.reload(seq, [t[j : j + 3] if j <= K else [tables.pad] * 3 for j in range(16)], [3 * (j <= K) for j in range(16)])

    def ahead(i):
        """the host: one more round of text i"""
        nonlocal feed, at
        if at != i:
            reload(i)
            at = i
        queue.append((feed, i, None if at is None else list(state[i])))
        feed += 1  # its line

    try:
        ahead(0)
        line = None
        for r in range(rounds):
            f, i, t = queue[0]
            go_on = line is not None and line[0] == f  # the rows come from the line of this text's last round
            if lib.eng_wait(lp.h, f, buf.ctypes.data):
                return wrong, f"feed {f} not served: {lp.look()}"
            t = line[1] if go_on else t
            want = rows.setdefault(tuple(t), None)
            if want is None:
                want = rows[tuple(t)] = tables.raw(t, 1)[:, : K + 1].copy()
            have = buf[:, : (K + 1) * 16 * 98].reshape(4, K + 1, 16, 98)
            wrong += not np.array_equal(want, have)
            new = words(i)
            out = np.full(16, NONE, np.int32)
            out[: 3 + K] = new
            other = [j for j in range(texts) if j != i]
            nxt = i if rng.random() < 0.3 else int(rng.choice(other))
            when = rng.integers(0, 3) if nxt != i else 0
            queue.pop(0)
            th = None
            if nxt != i and when == 0:  # before the line: the usual case with two rounds under way
                ahead(nxt)
            elif nxt != i and when == 1:  # at the same moment, from another thread
                th = threading.Thread(target=ahead, args=(nxt,))
                th.start()
            lib.eng_line(lp.h, f + 1, out.ctypes.data)
            if th:
                th.join()
            line = (f + 1, new)
            if nxt != i and when == 2:  # late: the loop has already answered the line that nobody follows
                if rng.random() < 0.5:
                    time.sleep(1e-4)
                ahead(nxt)
            state[i] = new
            if nxt == i:
                queue.append((feed, i, None))
                feed += 1
            if np.array_equal(lp.tokens(f + 1), out) is False:
                late.append(f)
        return wrong + len(late), None
    except (OSError, TimeoutError, KeyError) as e:
        return wrong, f"{type(e).__name__}: {e}"
    finally:
        E.lib().eng_loop_close(lp.h)


def main(rounds):
    lib = library()
    tables = E.Tables(ram=False, populate=False, keep_warm=0)
    fail = 0
    for texts in (2, 3):
        t = time.time()
        w, e = play(lib, tables, texts, rounds, texts)
        print(f"RES {'ok   ' if not w and not e else 'WRONG'} {texts} texts in turns, {rounds} rounds: {w} with wrong rows, {e or 'no error'} [{time.time() - t:.0f} s]", flush=True)
        fail += bool(w or e)
        for f in ("text", "number"):
            w, e = play(lib, tables, texts, 1500, texts, f)
            print(f"RES {'ok   ' if w or e else 'WRONG'} planted, {f}: {w} rounds with wrong rows, {str(e)[:150]}", flush=True)
            fail += not (w or e)
    print("RES", "FAIL" if fail else "PASS")
    sys.exit(bool(fail))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6000)
