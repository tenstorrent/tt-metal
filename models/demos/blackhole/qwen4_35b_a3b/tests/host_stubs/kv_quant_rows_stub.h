// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Host recording stubs for ttnn/fused/qsa_q4/kernels/kv_quant_rows.cpp
// (tests/test_kv_quant_rows_host_trace_no_device.py): the kernel is compiled with the host g++ against this one header
// (the test writes one-line shims named like the device headers) and every NoC op, barrier, CB reserve and L1 access of
// the core is printed as an event line. Reads land at issue (zero latency, functional), so the data path works; ORDER
// is what the test compares against kv_quant_rows_plan.core_trace. The quantizer is NOT the real one: a row counts one
// NaN iff the first word of its (stub-landed) source row, the source page id, equals NAN_ROW.
#pragma once
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

static uint8_t L1[1 << 21];
static uint32_t ARGS[16];
static uint32_t CB_PTR = 0;
static uint32_t NAN_ROW = 0xFFFFFFFFu;
static uint32_t DRAM_IDS[4096 * 256];

static inline void ev(const char* f, ...) {
    va_list ap;
    va_start(ap, f);
    vprintf(f, ap);
    va_end(ap);
    putchar('\n');
}

template <class T>
static inline T get_arg_val(int i) {
    return (T)ARGS[i];
}
static inline void invalidate_l1_cache() { ev("INV"); }

template <class T>
struct CoreLocalMem {
    uint32_t addr;
    explicit CoreLocalMem(uint32_t a) : addr(a) {}
    struct Ref {
        uint32_t a;
        operator uint32_t() const {
            ev("L1R %u", a);
            uint32_t v;
            memcpy(&v, L1 + a, 4);
            return v;
        }
        Ref& operator=(uint32_t v) {
            ev("L1W %u", a);
            memcpy(L1 + a, &v, 4);
            return *this;
        }
    };
    Ref operator[](uint32_t i) const { return Ref{addr + 4 * i}; }
};

template <uint32_t N>
struct TensorAccessorArgs {
    constexpr TensorAccessorArgs() {}
    constexpr uint32_t next_compile_time_args_offset() const { return N + 1; }
};
struct TensorAccessor {  // kind = the compile-arg offset of the tensor: 0 source, 1 ids, 2 pool, 3 flag
    uint32_t kind, addr;
    template <uint32_t N>
    TensorAccessor(TensorAccessorArgs<N>, uint32_t a) : kind(N), addr(a) {}
};

struct CircularBuffer {
    explicit CircularBuffer(uint32_t) {}
    void reserve_back(int n) { ev("CBRESERVE %d", n); }
    uint32_t get_write_ptr() const { return CB_PTR; }
};

struct PageArgs {
    uint32_t page_id = 0;
    uint32_t offset_bytes = 0;
};
struct OffArgs {
    uint32_t offset_bytes = 0;
};
struct Noc {
    Noc() {}
    void async_read(const TensorAccessor& s, CoreLocalMem<uint32_t> d, uint32_t sz, PageArgs sa, OffArgs da) const {
        uint32_t dst = d.addr + da.offset_bytes;
        ev("RD kind=%u page=%u dst=%u size=%u", s.kind, sa.page_id, dst, sz);
        if (s.kind == 1) {
            memcpy(L1 + dst, (uint8_t*)DRAM_IDS + (size_t)sa.page_id * 1024, sz);
        } else {
            memset(L1 + dst, 0x11, sz);
            memcpy(L1 + dst, &sa.page_id, 4);
        }
    }
    template <class T>
    void async_write(CoreLocalMem<T> s, const TensorAccessor& d, uint32_t sz, PageArgs, PageArgs da) const {
        ev("WR kind=%u page=%u src=%u size=%u off=%u", d.kind, da.page_id, s.addr, sz, da.offset_bytes);
    }
    void async_read_barrier() const { ev("RBAR"); }
    void async_write_barrier() const { ev("WBAR"); }
};

namespace kv_quant {
template <bool KS>
constexpr uint32_t row_bytes() {
    return KS ? 576 : 512;
}
template <bool KS, class S, class D>
inline void write_row_rm(S s, D d, uint32_t& n) {
    ev("Q src=%u dst=%u", s.addr, d.addr);
    uint32_t row;
    memcpy(&row, L1 + s.addr, 4);
    n = row == NAN_ROW ? 1 : 0;
}
}  // namespace kv_quant
