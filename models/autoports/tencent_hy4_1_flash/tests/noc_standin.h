// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Stand-in for api/dataflow/dataflow_api.h: a data-movement kernel's own source on the host, one core (test_noc_order.py). A NoC write
// reads its source at the latest at a flush and lands at the latest at a barrier; before that it lands when `policy` says: 0 at once,
// 1 as late as the code allows (only when the kernel waits and nothing else can happen), 2 at random. Unicast writes and counts keep their
// order, multicasts theirs, one kind may overtake the other. Reads, circular buffers: nothing happens but the driver's hooks.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <string>
#include <vector>
#define tt_l1_ptr
namespace fake {
constexpr uint32_t BASE = 0x20000000, BYTES = 0x200000;  // L1; low, since kernels keep addresses in 32 bits
inline uint8_t* mem(uint32_t a) { return reinterpret_cast<uint8_t*>((uintptr_t)a); }
inline uint32_t& word(uint32_t a) { return *reinterpret_cast<uint32_t*>(mem(a)); }
struct Write {
    int id;
    uint32_t src, dst, len;  // a count: len is what is added
    bool multicast, own, count, left = false;
    std::vector<uint8_t> was_src, was_dst, data;
};
inline std::deque<Write> fly;                          // on their way
inline std::deque<std::function<void()>> others;       // what the other cores, chips will do
inline std::vector<std::string> found;
inline std::function<void(const Write&)> on_left;      // a write has left: the others can react
inline std::function<void()> on_compute;               // the kernel waits for its compute threads
inline uint32_t policy = 0, state = 1, x = 5, y = 5, args[64], common[256];
inline int ids = 0, idle = 0;
inline uint32_t rnd(uint32_t n) { return state = state * 1103515245 + 12345, (state >> 16) % n; }
inline void note(const char* what, const Write& w, uint32_t at) {
    char t[200];
    snprintf(t, sizeof t, "%s: %s write to 0x%x, %u B, at +0x%x", what, w.multicast ? "multicast" : "unicast", w.dst - BASE, w.len, at & ~3u);
    found.push_back(t);
}
inline void leave(Write& w) {
    if (w.left) return;
    w.left = true;
    if (!w.count) {
        w.data.assign(mem(w.src), mem(w.src) + w.len);
        for (uint32_t k = 0; k < w.len; ++k)
            if (w.data[k] != w.was_src[k]) { note("source changed before it had left", w, k); break; }
    }
    if (on_left) on_left(w);
}
inline void land(size_t i) {
    leave(fly[i]);
    const Write w = fly[i];
    fly.erase(fly.begin() + i);
    if (!w.own) return;
    if (w.count) { word(w.dst) += w.len; return; }
    for (uint32_t k = 0; k < w.len; ++k)
        if (mem(w.dst)[k] != w.was_dst[k]) { note("this core wrote where a write had not landed", w, k); break; }
    for (auto& o : fly)  // later writes to the same place start from what this one leaves
        for (uint32_t k = 0; o.own && !o.count && k < w.len; ++k)
            if (w.dst + k >= o.dst && w.dst + k < o.dst + o.len) o.was_dst[w.dst + k - o.dst] = w.data[k];
    memcpy(mem(w.dst), w.data.data(), w.len);
}
inline void land_one() {  // the oldest of a kind
    const bool kind = fly[rnd(fly.size())].multicast;
    for (size_t i = 0; i < fly.size(); ++i) if (fly[i].multicast == kind) return land(i);
}
inline void put(uint32_t dst, const void* data, uint32_t len) {  // from another core
    for (auto& o : fly)
        for (uint32_t k = 0; o.own && !o.count && k < len; ++k)
            if (dst + k >= o.dst && dst + k < o.dst + o.len) { note("another core wrote where a write had not landed", o, dst + k - o.dst); k = len; }
    memcpy(mem(dst), data, len);
}
inline void read(uint32_t at, uint32_t len) {  // by a compute thread: reported if a write to it is on its way, which then lands
    for (size_t i = 0; i < fly.size(); ++i)
        if (fly[i].own && !fly[i].count && fly[i].dst < at + len && at < fly[i].dst + fly[i].len) {
            note("a compute thread read where a write had not landed", fly[i], 0);
            while (!fly.empty()) land(0);
        }
}
inline void poll() {
    if (!others.empty() && (policy != 2 || fly.empty() || rnd(2))) {
        auto f = std::move(others.front());
        others.pop_front();
        f();
        idle = 0;
    } else if (!fly.empty()) {
        if (policy != 2 || rnd(4) == 0) land_one();
    } else if (++idle > 100000) {
        printf("the kernel waits for something that never comes\n");
        exit(3);
    }
}
inline void add(uint32_t src, uint32_t dst, uint32_t len, bool multicast, bool own, bool count = false) {
    Write w{ids++, src, dst, len, multicast, own, count};
    if (!count) w.was_src.assign(mem(src), mem(src) + len);
    if (!count && own) w.was_dst.assign(mem(dst), mem(dst) + len);
    fly.push_back(w);
    if (policy == 0) while (!fly.empty()) land(0);
}
// a linked train: until its last multicast nothing else may be asked of the NoC, and all of it goes to one rectangle; else the NoC stops
inline uint64_t open_box = 0;
inline void ask(uint64_t box = 0, bool more = false) {  // box 0: any request that is no multicast
    if (open_box && box != open_box) {
        printf("a request inside an open linked train: %s\n", box ? "a multicast to another rectangle" : "no multicast");
        exit(4);
    }
    open_box = more ? box : 0;
}
inline bool here(uint64_t a) { return (a >> 32 & 0xFF) == x && (a >> 40 & 0xFF) == y; }
}  // namespace fake
constexpr uint32_t noc_index = 1;
inline void invalidate_l1_cache() { fake::poll(); }
inline uint32_t get_timestamp_32b() { return 0; }
template <class T> T get_arg_val(int i) { return fake::args[i]; }
template <class T> T get_common_arg_val(int i) { return fake::common[i]; }
inline uint64_t get_noc_addr(uint32_t x, uint32_t y, uint32_t a) { return (uint64_t)y << 40 | (uint64_t)x << 32 | a; }
inline uint64_t get_noc_addr(uint32_t a) { return get_noc_addr(fake::x, fake::y, a); }
template <bool> uint64_t get_noc_addr_from_bank_id(uint32_t, uint32_t a) { return get_noc_addr(200, 200, a); }
inline uint64_t get_noc_multicast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t a) { return (uint64_t)(1u << 31 | (x0 & 63) << 18 | (y0 & 63) << 12 | (x1 & 63) << 6 | (y1 & 63)) << 32 | a; }
constexpr uint32_t read_cmd_buf = 0, write_cmd_buf = 1, write_reg_cmd_buf = 2, write_at_cmd_buf = 3;
inline bool noc_cmd_buf_ready(uint32_t, uint32_t) { return true; }
inline void noc_async_write(uint32_t s, uint64_t d, uint32_t n) { fake::ask(); fake::add(s, (uint32_t)d, n, false, fake::here(d)); }
inline void noc_async_write_one_packet(uint32_t s, uint64_t d, uint32_t n) { noc_async_write(s, d, n); }
inline void noc_async_write_multicast(uint32_t s, uint64_t d, uint32_t n, uint32_t, bool more = false) { fake::ask(d >> 32, more); fake::add(s, (uint32_t)d, n, true, false); }
inline void noc_async_write_multicast_loopback_src(uint32_t s, uint64_t d, uint32_t n, uint32_t, bool more = false) { fake::ask(d >> 32, more); fake::add(s, (uint32_t)d, n, true, true); }
inline void noc_semaphore_inc(uint64_t d, uint32_t v) { fake::ask(); fake::add(0, (uint32_t)d, v, false, fake::here(d), true); }
inline void noc_async_writes_flushed() {
    while (fake::policy == 2 && !fake::fly.empty() && fake::rnd(4)) fake::land_one();
    for (size_t i = 0; i < fake::fly.size(); ++i) fake::leave(fake::fly[i]);
}
inline void noc_async_write_barrier() { while (!fake::fly.empty()) fake::land_one(); }
inline void noc_async_full_barrier() { noc_async_write_barrier(); }
inline void noc_async_read(uint64_t, uint32_t, uint32_t) { fake::ask(); }
inline void noc_async_read_barrier() {}
inline void noc_async_read_one_packet_set_state(uint64_t, uint32_t) { fake::ask(); }
inline void noc_async_read_one_packet_with_state(uint32_t, uint32_t) { fake::ask(); }
inline void cb_wait_front(uint32_t, uint32_t) { if (fake::on_compute) fake::on_compute(); }
inline void cb_pop_front(uint32_t, uint32_t) {}
inline void cb_reserve_back(uint32_t, uint32_t) {}
inline void cb_push_back(uint32_t, uint32_t) {}
