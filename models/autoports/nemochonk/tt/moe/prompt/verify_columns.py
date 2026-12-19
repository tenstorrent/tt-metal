# SPDX-License-Identifier: Apache-2.0
"""Host replay of the projection reader and paired-column K loops."""

import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRELUDE = r"""
#include <cassert>
#include <cstdint>
#define NEMO_PAIR_COLUMNS 2
#define NEMO_PROJECTION_PIECES 4
#define NEMO_DUAL_EXPERT 1
constexpr unsigned kind = ROLE, batch = 4096, weights = 26, result = 28;
constexpr unsigned per_bank = kind == 24 ? 2 : 3;
constexpr unsigned get_compile_time_arg_val(unsigned i) { return i == 0 ? kind : batch; }
unsigned worker;
template <typename T>
T get_arg_val(unsigned i) {
    return i == 0 ? worker / per_bank : i == 1 ? worker % per_bank : 0;
}
constexpr unsigned capacity(unsigned cb) {
    return cb == 3 ? 30 : cb == 4 ? 48 : cb == 26 ? 72 : cb == 27 ? 96 : 4;
}
unsigned writes[32], consumed[32], end_k[2], sigmoid, packed, packets;
unsigned tag[32][96];
uint32_t get_write_ptr(unsigned cb) { return cb << 24; }
template <bool dram>
uint64_t get_noc_addr_from_bank_id(unsigned bank, unsigned base) {
    assert(dram && bank < 8 && !base);
    return uint64_t(bank) << 32;
}
void noc_async_read_one_packet(uint64_t src, unsigned dst, unsigned n) {
    const unsigned cb = dst >> 24;
    const unsigned page = (dst & 0xffffff) / 2048;
    assert((cb == 3 || cb == 26 || cb == 27) && n == 8192);
    assert(page + 4 <= capacity(cb) && (dst & 8191) == 0);
    assert((src & 8191) == 0 && uint32_t(src) < per_bank * 96 * 2048);
    const unsigned offset = (src >> 32) * per_bank * 96 + uint32_t(src) / 2048;
    for (unsigned i = 0; i < 4; ++i) {
        assert(tag[cb][page + i] == 0);
        tag[cb][page + i] = offset + i + 1;
    }
    ++packets;
}
void noc_async_read_barrier() { assert(packets == 48); }
void cb_reserve_back(unsigned cb, unsigned n) {
    assert(cb < 32 && n <= capacity(cb));
    assert(writes[cb] % capacity(cb) + n <= capacity(cb));
    assert(writes[cb] + n - consumed[cb] <= capacity(cb));
}
void cb_push_back(unsigned cb, unsigned n) {
    cb_reserve_back(cb, n);
    writes[cb] += n;
}
void cb_wait_front(unsigned cb, unsigned n) {
    if (cb == 4) {
        assert(n == 24);
        cb_push_back(4, n);
    }
    assert(consumed[cb] + n <= writes[cb]);
    assert(consumed[cb] % capacity(cb) + n <= capacity(cb));
}
void cb_pop_front(unsigned cb, unsigned n) {
    assert(consumed[cb] + n <= writes[cb]);
    consumed[cb] += n;
}
void compute_kernel_hw_startup(unsigned x, unsigned w, unsigned y) { assert(x == 4 && w == 26 && y == 28); }
template<bool>
void matmul_block_init(unsigned x, unsigned w, unsigned trans, unsigned c, unsigned r, unsigned k) {
    assert(x == 4 && w == 26 && !trans && c == 1 && r == 1 && k == 96);
}
template<bool>
void matmul_block_k(unsigned x, unsigned w, unsigned a, unsigned b, unsigned c,
                    unsigned trans, unsigned ct, unsigned rt, unsigned k, unsigned n, unsigned s) {
    assert(x == 4 && c < 2 && a + 8 <= 24 && b + 8 <= writes[w]);
    assert(!trans && ct == 1 && rt == 1 && k == 96 && n == 8 && s == 1);
    for (unsigned i = 0; i < n; ++i) {
        assert(consumed[x] + a + i == packed * 96 + end_k[c]);
        assert(tag[w][b+i] == 1 + ((worker & ~1u) + c) * 96 + end_k[c]);
        ++end_k[c];
    }
}
template<unsigned cols>
void pack_untilize_dest_init(unsigned cb) { assert(cols == 2 && cb == result); }
template<unsigned cols>
void pack_untilize_dest(unsigned cb) {
    assert(cols == 2 && cb == result && packed * 2 == writes[cb]);
    ++packed;
}
void pack_untilize_uninit(unsigned cb) { cb_pop_front(cb, 2); }
void sigmoid_tile_init() { assert(kind == 24); }
void sigmoid_tile(unsigned col) { assert(col == sigmoid && end_k[col] == 96); ++sigmoid; }
void tile_regs_acquire() { end_k[0] = end_k[1] = sigmoid = 0; }
void tile_regs_commit() { assert(end_k[0] == 96 && end_k[1] == 96 && sigmoid == (kind == 24 ? 2u : 0u)); }
void tile_regs_wait() {}
void tile_regs_release() {}
"""
TEST = r"""
int main() {
    for (worker = 0; worker < per_bank * 8; ++worker) {
        for (unsigned i = 0; i < 32; ++i) {
            writes[i] = consumed[i] = 0;
            for (auto& t : tag[i]) t = 0;
        }
        packets = packed = 0;
        read_projection();
        paired_columns();
        assert(packed == 64 && consumed[4] == 6144);
        for (unsigned i = 0; i < 32; ++i) assert(consumed[i] == writes[i]);
    }
}
"""

if __name__ == "__main__":
    reader = (HERE / "projection_reader.hpp").read_text().split('#include "shared_width.hpp"')[1]
    compute = (HERE / "projection.hpp").read_text()
    pair = compute[compute.index("inline void paired_columns()") : compute.index("#endif\n\nvoid run()")]
    src = PRELUDE + '\n#include "shared_width.hpp"\n' + reader + pair + TEST
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "columns"
        for role in (24, 32):
            flags = ["-std=c++17", "-O1", "-Wall", "-Werror", "-no-pie", "-fno-pie"]
            flags += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", f"-DROLE={role}"]
            cmd = ["g++", *flags, "-I", str(HERE), "-x", "c++", "-", "-o", str(target)]
            subprocess.run(cmd, input=src, text=True, env=dict(os.environ, TMPDIR=tmp), check=True)
            subprocess.run([target], check=True)
    print("Checked 40 paired readers and 491520 ordered tile matmuls")
