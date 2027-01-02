// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Engram host work in C++ (ENGRAM_HOST_IMPL=cpp): the n-gram hash, the bfloat8_b packer and the gather of packed
// table rows into TILE bytes; the same integer arithmetic as tt/engram_bfp8.py's numba kernels, bit for bit
// (tests/test_engram_host_cpp.py). Built and loaded by tt/engram_host_cpp.py (torch.utils.cpp_extension.load; no
// ttnn build). Every entry point takes raw pointers the Python wrapper checked, releases the GIL once for the whole
// call and splits the work over a persistent pool of std::threads (``threads`` a call, the caller among them).

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <climits>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace py = pybind11;

namespace {

// ---------------------------------------------------------------------------------------------- the thread pool
// A call with ``threads`` wakes workers 0 .. threads - 2 only (each its own futex word: the others keep sleeping);
// they and the caller take task indices from one atomic counter. A woken worker spins ``spin_us`` after its last task
// (the next round of the same call, e.g. the gather after the hash, starts on hot threads), then sleeps. One call at a
// time (callers from several Python threads queue on run_mutex).
inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

inline void futex_wait(std::atomic<uint32_t>* addr, uint32_t seen) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
}

inline void futex_wake(std::atomic<uint32_t>* addr) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}

// UC.1 (HOST_UCLAMP, tt/host_clamp.py): the util_min a pool worker or the chain thread sets on itself when it starts
// (they start lazily, after the model load's sweep of /proc/self/task); -1 = keep what the thread inherited.
std::atomic<int> g_uclamp_min{-1};

struct SchedAttr {  // (struct sched_attr, include/uapi/linux/sched/types.h)
    uint32_t size;
    uint32_t sched_policy;
    uint64_t sched_flags;
    int32_t sched_nice;
    uint32_t sched_priority;
    uint64_t sched_runtime;
    uint64_t sched_deadline;
    uint64_t sched_period;
    uint32_t sched_util_min;
    uint32_t sched_util_max;
};

inline void apply_uclamp_self() {
#ifdef SYS_sched_setattr
    const int v = g_uclamp_min.load(std::memory_order_relaxed);
    if (v < 0) {
        return;
    }
    SchedAttr a{};
    a.size = sizeof(a);
    a.sched_flags = 0x08 | 0x10 | 0x20;  // SCHED_FLAG_KEEP_POLICY | SCHED_FLAG_KEEP_PARAMS | SCHED_FLAG_UTIL_CLAMP_MIN
    a.sched_util_min = static_cast<uint32_t>(v);
    syscall(SYS_sched_setattr, 0, &a, 0);  // (best effort: the Python sweep already warned if the kernel refuses)
#endif
}

class Pool {
public:
    std::atomic<int64_t> spin_us{100};

    void parallel_for(int64_t n_tasks, int threads, const std::function<void(int64_t)>& fn) {
        if (n_tasks <= 0) {
            return;
        }
        threads = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>({threads, n_tasks, kMaxWorkers + 1})));
        if (threads == 1) {
            for (int64_t i = 0; i < n_tasks; ++i) {
                fn(i);
            }
            return;
        }
        std::lock_guard<std::mutex> run(run_mutex_);
        grow(threads - 1);
        fn_ = &fn;
        n_tasks_ = n_tasks;
        next_.store(0, std::memory_order_relaxed);
        pending_.store(threads - 1, std::memory_order_relaxed);
        for (int i = 0; i < threads - 1; ++i) {
            slots_[i].word.fetch_add(1, std::memory_order_release);
            futex_wake(&slots_[i].word);
        }
        drain();
        while (pending_.load(std::memory_order_acquire) != 0) {
            cpu_relax();
        }
        fn_ = nullptr;
    }

private:
    static constexpr int kMaxWorkers = 255;

    struct alignas(64) Slot {
        std::atomic<uint32_t> word{0};  // (bumped once a call that wakes this worker: the futex word)
    };

    void grow(int n) {
        while (n_workers_ < n) {
            const int idx = n_workers_++;
            std::thread(&Pool::loop, this, idx, slots_[idx].word.load()).detach();  // (lives as long as the process)
        }
    }

    void drain() {
        for (;;) {
            int64_t i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_tasks_) {
                return;
            }
            (*fn_)(i);
        }
    }

    void loop(int idx, uint32_t seen) {
        std::atomic<uint32_t>& word = slots_[idx].word;
        apply_uclamp_self();
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto spin = std::chrono::microseconds(spin_us.load(std::memory_order_relaxed));
            uint32_t g;
            int k = 0;
            while ((g = word.load(std::memory_order_acquire)) == seen) {
                cpu_relax();
                if ((++k & 255) == 0 && std::chrono::steady_clock::now() - t0 > spin) {
                    futex_wait(&word, seen);  // (returns at once if the word moved on: no lost wake-up)
                }
            }
            seen = g;
            drain();
            pending_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    Slot slots_[kMaxWorkers];
    int n_workers_ = 0;
    std::mutex run_mutex_;
    const std::function<void(int64_t)>* fn_ = nullptr;
    int64_t n_tasks_ = 0;
    std::atomic<int64_t> next_{0};
    std::atomic<int> pending_{0};
};

Pool& pool() {
    static Pool* p = new Pool();  // (never destroyed: no join at interpreter exit while a worker may still sleep)
    return *p;
}

// ---------------------------------------------------------------------------------------------- the n-gram hash
struct HashArgs {
    const int64_t* ids;        // [s]
    const int64_t* tail;       // [tail_len]
    const int64_t* token_map;  // [vocab]
    const int64_t* mult;       // [m]
    const int64_t* primes;     // [m - 1, heads]
    const int64_t* offsets;    // [(m - 1) * heads]
    int64_t s, tail_len, vocab, m, heads, pad_id, dead;
    int64_t* out;          // [s, (m - 1) * heads]
    int64_t num_rows = 0;  // > 0: also count the rows outside [0, num_rows) (the gather's range check, fused)
};

constexpr int64_t kHashBlock = 256;
constexpr int64_t kNoRow = -1;  // (reference/ngram.NO_ROW)

// engram_bfp8._hash_kernel: per position the rolling XOR of tok * mult[shift] (int64 multiply wrapping), the
// remainder with Python's sign rule (the divisor's sign), plus the (n, head) offset. Returns ids outside the vocab;
// adds the rows outside the table to ``bad_rows`` (num_rows > 0).
int64_t hash_block(const HashArgs& a, int64_t blk, std::atomic<int64_t>& bad_rows) {
    int64_t out_of_table = 0;
    const int64_t t0 = blk * kHashBlock, t1 = std::min(a.s, t0 + kHashBlock);
    const int64_t width = (a.m - 1) * a.heads;
    int64_t bad = 0;
    for (int64_t t = t0; t < t1; ++t) {
        bool blocked = false;
        uint64_t rolling = 0;
        for (int64_t shift = 0; shift < a.m; ++shift) {
            const int64_t j = a.tail_len - shift + t;
            int64_t src;
            if (j < a.tail_len) {
                src = a.tail[j];
            } else {
                const int64_t id = a.ids[j - a.tail_len];
                if (id < 0 || id >= a.vocab) {
                    ++bad;
                    src = a.dead;
                } else {
                    src = a.token_map[id];
                }
            }
            if (src == a.dead) {
                if (shift == 0) {  // (a dead position: an image token - no row, so zeros)
                    std::fill_n(a.out + t * width, width, kNoRow);
                    break;
                }
                blocked = true;
            }
            const int64_t tok = blocked ? a.pad_id : src;
            const uint64_t prod = static_cast<uint64_t>(tok) * static_cast<uint64_t>(a.mult[shift]);
            if (shift == 0) {
                rolling = prod;
                continue;
            }
            rolling ^= prod;
            const int64_t r0 = static_cast<int64_t>(rolling);
            for (int64_t h = 0; h < a.heads; ++h) {
                const int64_t p = a.primes[(shift - 1) * a.heads + h];
                int64_t r = r0 % p;
                if (r != 0 && ((r < 0) != (p < 0))) {
                    r += p;
                }
                const int64_t c = (shift - 1) * a.heads + h;
                const int64_t row = r + a.offsets[c];
                a.out[t * width + c] = row;
                out_of_table += (row < 0) | (row >= a.num_rows);
            }
        }
    }
    if (a.num_rows > 0 && out_of_table) {
        bad_rows += out_of_table;
    }
    return bad;
}

int64_t run_hash(const HashArgs& a, int threads, std::atomic<int64_t>& bad_rows) {
    std::atomic<int64_t> bad{0};
    const int64_t blocks = (a.s + kHashBlock - 1) / kHashBlock;
    pool().parallel_for(blocks, threads, [&](int64_t b) {
        int64_t n = hash_block(a, b, bad_rows);
        if (n) {
            bad += n;
        }
    });
    return bad.load();
}

// ---------------------------------------------------------------------------------------------- the TILE gather
struct TileArgs {
    const uint8_t* packed;  // [num_rows, row_bytes] (g exponent bytes, then g * 16 magnitudes)
    int64_t num_rows, row_bytes;
    const int64_t* ids;  // [>= valid, slots]
    int64_t slots, valid, q;
    std::vector<uint8_t*> outs;  // per chip [q * slots * g * 16 * 17 / 16]
};

constexpr int64_t kTileRows = 32;

// engram_bfp8._tile_chips_kernel for rows [32 b, 32 b + 32) of the chunk (a tile row of one chip: q % 32 == 0).
void tile_block(const TileArgs& a, int64_t blk) {
    // (every field in a local: the uint8_t stores may alias anything, so fields read through ``a`` reload each store)
    const int64_t g = a.row_bytes / 17, row_bytes = a.row_bytes, slots = a.slots, q = a.q, valid = a.valid;
    const int64_t tcols = slots * g / 2;
    const int64_t s = q * static_cast<int64_t>(a.outs.size());
    const uint8_t* const packed = a.packed;
    const int64_t* const ids = a.ids;
    const int64_t t0 = blk * kTileRows, t1 = std::min(s, t0 + kTileRows);
    for (int64_t t = t0; t < t1; ++t) {
        uint8_t* const out = a.outs[t / q];
        const int64_t lt = t % q;
        const int64_t tr = lt / 32, ri = lt % 32;
        const int64_t fr = ri / 16, rr = ri % 16;
        for (int64_t j = 0; j < slots; ++j) {
            const int64_t rid = t < valid ? ids[t * slots + j] : -1;
            const uint8_t* const row = rid < 0 ? nullptr : packed + rid * row_bytes;
            for (int64_t k = 0; k < g; ++k) {
                const int64_t col = j * g + k;  // (16-column group: c0 = 16 col)
                const int64_t f = fr * 2 + (col & 1);
                uint8_t* const tile = out + (tr * tcols + (col >> 1)) * 1088;
                uint8_t* const mo = tile + 64 + f * 256 + rr * 16;
                if (row == nullptr) {
                    tile[f * 16 + rr] = 0;
                    std::memset(mo, 0, 16);
                } else {
                    tile[f * 16 + rr] = row[k];
                    std::memcpy(mo, row + g + k * 16, 16);
                }
            }
        }
    }
}

int64_t count_bad(const TileArgs& a, int threads) {
    const int64_t s = a.q * static_cast<int64_t>(a.outs.size());
    const int64_t n = std::min(a.valid, s);
    std::atomic<int64_t> bad{0};
    pool().parallel_for((n + 1023) / 1024, threads, [&](int64_t b) {
        const int64_t e = std::min(n, (b + 1) * 1024) * a.slots;
        int64_t c = 0;
        for (int64_t i = b * 1024 * a.slots; i < e; ++i) {
            c += (a.ids[i] < kNoRow) | (a.ids[i] >= a.num_rows);
        }
        if (c) {
            bad += c;
        }
    });
    return bad.load();
}

// Returns the ids outside the table (then no byte is written), else 0. ``checked``: the caller counted them.
int64_t run_tile(const TileArgs& a, int threads, bool checked = false) {
    const int64_t bad = checked ? 0 : count_bad(a, threads);
    if (bad) {
        return bad;
    }
    const int64_t s = a.q * static_cast<int64_t>(a.outs.size());
    // (contiguous rows a thread, as numba's static prange: each thread streams through its own chips' bytes)
    const int64_t blocks = (s + kTileRows - 1) / kTileRows;
    const int64_t parts = std::min<int64_t>(threads, blocks);
    pool().parallel_for(parts, threads, [&](int64_t p) {
        for (int64_t b = blocks * p / parts; b < blocks * (p + 1) / parts; ++b) {
            tile_block(a, b);
        }
    });
    return 0;
}

// ---------------------------------------------------------------------------------------------- the bfp8 packer
// engram_bfp8._numba_kernel (pack): per 16 values the largest (exp_t[b] + scale) of the non-zero bytes (from 0),
// stored as uint8 (wraps as numba's store), and per value byte_t[b, min(gap, 31)] (0 for +-0).
constexpr int64_t kPackBlock = 64;

}  // namespace

// ---------------------------------------------------------------------------------------------- the bindings
int64_t ngram_hash(
    uintptr_t ids,
    uintptr_t tail,
    uintptr_t token_map,
    uintptr_t mult,
    uintptr_t primes,
    uintptr_t offsets,
    int64_t s,
    int64_t tail_len,
    int64_t vocab,
    int64_t m,
    int64_t heads,
    int64_t pad_id,
    int64_t dead,
    uintptr_t out,
    int threads) {
    HashArgs a{
        reinterpret_cast<const int64_t*>(ids),
        reinterpret_cast<const int64_t*>(tail),
        reinterpret_cast<const int64_t*>(token_map),
        reinterpret_cast<const int64_t*>(mult),
        reinterpret_cast<const int64_t*>(primes),
        reinterpret_cast<const int64_t*>(offsets),
        s,
        tail_len,
        vocab,
        m,
        heads,
        pad_id,
        dead,
        reinterpret_cast<int64_t*>(out)};
    std::atomic<int64_t> unused{0};
    return run_hash(a, threads, unused);
}

int64_t tile_chips(
    uintptr_t packed,
    int64_t num_rows,
    int64_t row_bytes,
    uintptr_t ids,
    int64_t slots,
    int64_t valid,
    const std::vector<uintptr_t>& outs,
    int64_t q,
    int threads) {
    TileArgs a{
        reinterpret_cast<const uint8_t*>(packed),
        num_rows,
        row_bytes,
        reinterpret_cast<const int64_t*>(ids),
        slots,
        valid,
        q,
        {}};
    for (auto p : outs) {
        a.outs.push_back(reinterpret_cast<uint8_t*>(p));
    }
    return run_tile(a, threads);
}

// The HOST_HIDE job of one engram layer in one call (one GIL release): the hash of ids [valid] into h [valid, slots],
// then those rows' TILE bytes into every chip's share. Returns (ids outside the vocab, rows outside the table).
std::pair<int64_t, int64_t> hash_tile_chips(
    uintptr_t ids,
    uintptr_t tail,
    uintptr_t token_map,
    uintptr_t mult,
    uintptr_t primes,
    uintptr_t offsets,
    int64_t valid,
    int64_t tail_len,
    int64_t vocab,
    int64_t m,
    int64_t heads,
    int64_t pad_id,
    int64_t dead,
    uintptr_t h,
    uintptr_t packed,
    int64_t num_rows,
    int64_t row_bytes,
    const std::vector<uintptr_t>& outs,
    int64_t q,
    int threads) {
    HashArgs ha{
        reinterpret_cast<const int64_t*>(ids),
        reinterpret_cast<const int64_t*>(tail),
        reinterpret_cast<const int64_t*>(token_map),
        reinterpret_cast<const int64_t*>(mult),
        reinterpret_cast<const int64_t*>(primes),
        reinterpret_cast<const int64_t*>(offsets),
        valid,
        tail_len,
        vocab,
        m,
        heads,
        pad_id,
        dead,
        reinterpret_cast<int64_t*>(h),
        num_rows};
    std::atomic<int64_t> bad_rows{0};
    const int64_t bad_ids = run_hash(ha, threads, bad_rows);
    if (bad_ids || bad_rows.load()) {
        return {bad_ids, bad_rows.load()};
    }
    TileArgs ta{
        reinterpret_cast<const uint8_t*>(packed),
        num_rows,
        row_bytes,
        reinterpret_cast<const int64_t*>(h),
        (m - 1) * heads,
        valid,
        q,
        {}};
    for (auto p : outs) {
        ta.outs.push_back(reinterpret_cast<uint8_t*>(p));
    }
    return {0, run_tile(ta, threads, /*checked=*/true)};
}

// TtEngramRows.fill_tp's host work (HOST_HIDE=on, resident table) in one call: the valid prefix of the chunk's ids
// (``valid`` < 0: up to the first id outside the vocabulary, the engine's pad, as TtEngramRows._valid), the new tail
// (TtEngramRows.next_tail; checked against ``want_tail`` when given), the hash of ids [valid] and those rows' TILE
// bytes into every chip's share (rows past valid 0). ids int64 or int32 (``ids_int32``). Returns (valid, ids outside
// the vocabulary, rows outside the table, tail matches want_tail, hash us, gather us); on a bad id / row nothing is
// written to ``outs``.
py::tuple engram_job(
    uintptr_t ids_p,
    bool ids_int32,
    int64_t s,
    int64_t valid,
    uintptr_t tail_p,
    uintptr_t want_tail_p,
    uintptr_t new_tail_p,
    uintptr_t token_map,
    uintptr_t mult,
    uintptr_t primes,
    uintptr_t offsets,
    int64_t tail_len,
    int64_t vocab,
    int64_t m,
    int64_t heads,
    int64_t pad_id,
    int64_t dead,
    uintptr_t packed,
    int64_t num_rows,
    int64_t row_bytes,
    const std::vector<uintptr_t>& outs,
    int64_t q,
    int threads) {
    int64_t r_valid = 0, r_bad_ids = 0, r_bad_rows = 0;
    bool tail_ok = true;
    double hash_us = 0, tile_us = 0;
    {
        py::gil_scoped_release nogil;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int64_t> ids64;
        const int64_t* ids = reinterpret_cast<const int64_t*>(ids_p);
        if (ids_int32) {
            const int32_t* i32 = reinterpret_cast<const int32_t*>(ids_p);
            ids64.assign(i32, i32 + s);
            ids = ids64.data();
        }
        if (valid < 0) {
            valid = s;
            for (int64_t t = 0; t < s; ++t) {
                if (ids[t] < 0 || ids[t] >= vocab) {
                    valid = t;
                    break;
                }
            }
        }
        valid = std::max<int64_t>(0, std::min(valid, s));
        r_valid = valid;
        // the new tail: [tail | token_map[ids[valid - tail_len : valid]]][-tail_len:]
        const int64_t* tail = reinterpret_cast<const int64_t*>(tail_p);
        const int64_t* tmap = reinterpret_cast<const int64_t*>(token_map);
        std::vector<int64_t> comp(tail, tail + tail_len);
        for (int64_t t = std::max<int64_t>(0, valid - tail_len); t < valid; ++t) {
            comp.push_back(ids[t] >= 0 && ids[t] < vocab ? tmap[ids[t]] : dead);
        }
        int64_t* new_tail = reinterpret_cast<int64_t*>(new_tail_p);
        for (int64_t i = 0; i < tail_len; ++i) {
            new_tail[i] = comp[comp.size() - tail_len + i];
        }
        if (want_tail_p) {
            const int64_t* want = reinterpret_cast<const int64_t*>(want_tail_p);
            tail_ok = std::equal(new_tail, new_tail + tail_len, want);
        }
        const int64_t slots = (m - 1) * heads;
        std::vector<int64_t> h(static_cast<size_t>(valid * slots));
        std::atomic<int64_t> bad_rows{0};
        if (valid) {
            HashArgs ha{
                ids,
                tail,
                tmap,
                reinterpret_cast<const int64_t*>(mult),
                reinterpret_cast<const int64_t*>(primes),
                reinterpret_cast<const int64_t*>(offsets),
                valid,
                tail_len,
                vocab,
                m,
                heads,
                pad_id,
                dead,
                h.data(),
                num_rows};
            r_bad_ids = run_hash(ha, threads, bad_rows);
        }
        r_bad_rows = bad_rows.load();
        const auto t1 = std::chrono::steady_clock::now();
        if (r_bad_ids == 0 && r_bad_rows == 0) {
            TileArgs ta{reinterpret_cast<const uint8_t*>(packed), num_rows, row_bytes, h.data(), slots, valid, q, {}};
            for (auto p : outs) {
                ta.outs.push_back(reinterpret_cast<uint8_t*>(p));
            }
            run_tile(ta, threads, /*checked=*/true);
        }
        const auto t2 = std::chrono::steady_clock::now();
        hash_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        tile_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    }
    return py::make_tuple(r_valid, r_bad_ids, r_bad_rows, tail_ok, hash_us, tile_us);
}

namespace {

struct GluedOut {
    int64_t bad_ids = 0, bad_rows = 0, bad_tail = -1;
    double hash_us = 0, tile_us = 0;
};

// engram_glued_job's work (the caller holds no GIL): see engram_glued_job. ``valid`` < 0 in a segment row: up to the
// first id outside the vocabulary of its n rows (TtEngramRows._valid; IDS_READ_ASYNC's chain, a single chunk).
GluedOut glued_core(
    const int64_t* segs,
    int64_t n_segs,
    int64_t chunk_rows,
    const uintptr_t* tiles,
    const int64_t* tmap,
    const int64_t* mult,
    const int64_t* primes,
    const int64_t* offsets,
    int64_t tail_len,
    int64_t vocab,
    int64_t m,
    int64_t heads,
    int64_t pad_id,
    int64_t dead,
    const uint8_t* packed,
    int64_t num_rows,
    int64_t row_bytes,
    int threads) {
    GluedOut r;
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t slots = (m - 1) * heads;
    // every row's hashed table rows (-1: a row no segment hashes -> zero bytes, as tile_block's rid < 0)
    std::vector<int64_t> h(static_cast<size_t>(chunk_rows * slots), -1);
    std::vector<HashArgs> args;
    std::vector<std::pair<int64_t, int64_t>> tasks;  // (segment, 256-row block)
    args.reserve(static_cast<size_t>(n_segs));
    for (int64_t k = 0; k < n_segs; ++k) {
        const int64_t* row = segs + 6 * k;
        const int64_t* ids = reinterpret_cast<const int64_t*>(row[0]);
        const int64_t n = row[1], off = row[5];
        int64_t valid = row[2];
        if (valid < 0) {
            valid = n;
            for (int64_t t = 0; t < n; ++t) {
                if (ids[t] < 0 || ids[t] >= vocab) {
                    valid = t;
                    break;
                }
            }
        }
        valid = std::max<int64_t>(0, std::min(valid, n));
        const int64_t* tail = reinterpret_cast<const int64_t*>(row[3]);
        // the new tail: [tail | token_map[ids[valid - tail_len : valid]]][-tail_len:] (checked when wanted)
        if (row[4]) {
            std::vector<int64_t> comp(tail, tail + tail_len);
            for (int64_t t = std::max<int64_t>(0, valid - tail_len); t < valid; ++t) {
                comp.push_back(ids[t] >= 0 && ids[t] < vocab ? tmap[ids[t]] : dead);
            }
            const int64_t* want = reinterpret_cast<const int64_t*>(row[4]);
            if (!std::equal(comp.end() - tail_len, comp.end(), want) && r.bad_tail < 0) {
                r.bad_tail = k;
            }
        }
        args.push_back(HashArgs{
            ids,
            tail,
            tmap,
            mult,
            primes,
            offsets,
            valid,
            tail_len,
            vocab,
            m,
            heads,
            pad_id,
            dead,
            h.data() + off * slots,
            num_rows});
        for (int64_t b = 0; b < (valid + kHashBlock - 1) / kHashBlock; ++b) {
            tasks.emplace_back(k, b);
        }
    }
    std::atomic<int64_t> bad{0}, bad_rows{0};
    pool().parallel_for(static_cast<int64_t>(tasks.size()), threads, [&](int64_t i) {
        const int64_t n = hash_block(args[tasks[i].first], tasks[i].second, bad_rows);
        if (n) {
            bad += n;
        }
    });
    r.bad_ids = bad.load();
    r.bad_rows = bad_rows.load();
    const auto t1 = std::chrono::steady_clock::now();
    if (r.bad_ids == 0 && r.bad_rows == 0) {
        TileArgs ta{packed, num_rows, row_bytes, h.data(), slots, chunk_rows, 32, {}};
        ta.outs.reserve(static_cast<size_t>(chunk_rows / 32));
        for (int64_t j = 0; j < chunk_rows / 32; ++j) {
            ta.outs.push_back(reinterpret_cast<uint8_t*>(tiles[j]));
        }
        run_tile(ta, threads, /*checked=*/true);
    }
    const auto t2 = std::chrono::steady_clock::now();
    r.hash_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    r.tile_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    return r;
}

}  // namespace

// ENGRAM_GLUED_ONECALL=on (EH.1): TtEngramRows.fill_tp_glued's host work for a WHOLE glued chunk in one call (one GIL
// release): ``segs`` [n_segs, 6] int64 rows (ids address (int64, contiguous), rows n, valid rows, tail address, the
// tail it must leave (address, 0: unchecked), model row offset); every segment's valid rows hashed with its own tail
// in ONE parallel_for (256-row blocks of all segments), then every tile row of the chunk gathered in ONE parallel_for
// (``tiles``: the chunk_rows / 32 tile-row addresses in model order, rows 32 a tile row); rows that are no segment's
// valid rows written zero (as a per-segment job writes its rows past valid and the tail pad). The bytes of one
// engram_job a segment (q = 32) plus the zero tail pad. Returns (bad ids, bad rows, the first segment whose tail
// differs or -1, hash us, gather us); on a bad id / row nothing is written to the tiles.
py::tuple engram_glued_job(
    uintptr_t segs_p,
    int64_t n_segs,
    int64_t chunk_rows,
    uintptr_t tiles_p,
    uintptr_t token_map,
    uintptr_t mult,
    uintptr_t primes,
    uintptr_t offsets,
    int64_t tail_len,
    int64_t vocab,
    int64_t m,
    int64_t heads,
    int64_t pad_id,
    int64_t dead,
    uintptr_t packed,
    int64_t num_rows,
    int64_t row_bytes,
    int threads) {
    GluedOut r;
    {
        py::gil_scoped_release nogil;
        r = glued_core(
            reinterpret_cast<const int64_t*>(segs_p),
            n_segs,
            chunk_rows,
            reinterpret_cast<const uintptr_t*>(tiles_p),
            reinterpret_cast<const int64_t*>(token_map),
            reinterpret_cast<const int64_t*>(mult),
            reinterpret_cast<const int64_t*>(primes),
            reinterpret_cast<const int64_t*>(offsets),
            tail_len,
            vocab,
            m,
            heads,
            pad_id,
            dead,
            reinterpret_cast<const uint8_t*>(packed),
            num_rows,
            row_bytes,
            threads);
    }
    return py::make_tuple(r.bad_ids, r.bad_rows, r.bad_tail, r.hash_us, r.tile_us);
}

// ---------------------------------------------------------------------------------------------- IDS_READ_ASYNC (HS.3)
// A chunk's engram host chain on ONE native thread, no Python on the way: wait for the ids read (the main thread
// enqueued column 0's reads and a mesh event behind them, then went on to the setup and layer 0's launches), the ids
// from the reads' host buffers into natural order, the slots' id history, every engram layer's new tail, and the first
// engram layer's hash + TILE gather into its staging (glued_core). The Python engram worker only waits for it (one GIL
// release) and uploads. The thread is started once and lives as long as the process; jobs run in submission order.
namespace {

using WaitFn = int (*)(const void*);

struct ChainJob {
    // the read's completion: wait_fn(wait_arg) blocks until the mesh event completed (0) or the wait raised (1)
    uintptr_t wait_fn = 0, wait_arg = 0;
    // the ids: src[d] (d < chunk) = the flat index r w + j of natural row d in column 0's reads (row r's uint32 ids at
    // rows[r]), -1: ``pad``. -> nat [chunk] int64
    std::vector<uintptr_t> rows;
    int64_t w = 0, chunk = 0, pad = 0;
    const int64_t* src = nullptr;
    int64_t* nat = nullptr;
    // the slots' id history: [n, 4] (history address (int64), start, nat offset, rows)
    std::vector<int64_t> hist;
    // every new tail: [n, 5] (nat offset, rows, valid (-1: up to the first id outside the vocabulary), the tail before
    // (address), the tail it leaves (address, written))
    std::vector<int64_t> tails;
    // the first engram layer's job (glued_core): segment rows [n, 6], tile-row addresses; none when chunk_rows == 0
    std::vector<int64_t> segs;
    std::vector<uintptr_t> tiles;
    int64_t chunk_rows = 0;
    // the hasher's constants and the resident table
    const int64_t *tmap = nullptr, *mult = nullptr, *primes = nullptr, *offsets = nullptr;
    int64_t tail_len = 0, vocab = 0, m = 0, heads = 0, pad_id = 0, dead = 0;
    const uint8_t* packed = nullptr;
    int64_t num_rows = 0, row_bytes = 0;
    int threads = 1;
    // results
    int wait_rc = 0;
    GluedOut out;
    double wait_us = 0, prep_us = 0;
    std::chrono::steady_clock::time_point t_start, t_landed, t_done;
    std::atomic<uint32_t> done{0};
};

void run_chain(ChainJob& j) {
    const auto t0 = std::chrono::steady_clock::now();
    if (j.wait_fn) {
        j.wait_rc = reinterpret_cast<WaitFn>(j.wait_fn)(reinterpret_cast<const void*>(j.wait_arg));
    }
    j.t_landed = std::chrono::steady_clock::now();
    j.wait_us = std::chrono::duration<double, std::micro>(j.t_landed - t0).count();
    if (j.wait_rc != 0) {
        return;
    }
    // natural order (uint32 -> int64, as to_torch(..).to(int64) & 0xFFFFFFFF)
    for (int64_t d = 0; d < j.chunk; ++d) {
        const int64_t s = j.src[d];
        j.nat[d] = s < 0 ? j.pad : static_cast<int64_t>(reinterpret_cast<const uint32_t*>(j.rows[s / j.w])[s % j.w]);
    }
    for (size_t k = 0; k + 4 <= j.hist.size(); k += 4) {
        int64_t* h = reinterpret_cast<int64_t*>(j.hist[k]);
        std::memcpy(h + j.hist[k + 1], j.nat + j.hist[k + 2], static_cast<size_t>(j.hist[k + 3]) * sizeof(int64_t));
    }
    for (size_t k = 0; k + 5 <= j.tails.size(); k += 5) {
        const int64_t* ids = j.nat + j.tails[k];
        const int64_t n = j.tails[k + 1];
        int64_t valid = j.tails[k + 2];
        if (valid < 0) {
            valid = n;
            for (int64_t t = 0; t < n; ++t) {
                if (ids[t] < 0 || ids[t] >= j.vocab) {
                    valid = t;
                    break;
                }
            }
        }
        valid = std::max<int64_t>(0, std::min(valid, n));
        const int64_t* tail = reinterpret_cast<const int64_t*>(j.tails[k + 3]);
        std::vector<int64_t> comp(tail, tail + j.tail_len);
        for (int64_t t = std::max<int64_t>(0, valid - j.tail_len); t < valid; ++t) {
            comp.push_back(ids[t] >= 0 && ids[t] < j.vocab ? j.tmap[ids[t]] : j.dead);
        }
        int64_t* new_tail = reinterpret_cast<int64_t*>(j.tails[k + 4]);
        std::copy(comp.end() - j.tail_len, comp.end(), new_tail);
    }
    const auto t1 = std::chrono::steady_clock::now();
    j.prep_us = std::chrono::duration<double, std::micro>(t1 - j.t_landed).count();
    if (!j.tiles.empty()) {  // (a job with no segment writes every row zero, as glued_job)
        j.out = glued_core(
            j.segs.data(),
            static_cast<int64_t>(j.segs.size() / 6),
            j.chunk_rows,
            j.tiles.data(),
            j.tmap,
            j.mult,
            j.primes,
            j.offsets,
            j.tail_len,
            j.vocab,
            j.m,
            j.heads,
            j.pad_id,
            j.dead,
            j.packed,
            j.num_rows,
            j.row_bytes,
            j.threads);
    }
}

class ChainThread {
public:
    void submit(ChainJob* j) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) {
                std::thread(&ChainThread::loop, this).detach();  // (lives as long as the process)
                started_ = true;
            }
            q_.push_back(j);
        }
        cv_.notify_one();
    }

private:
    void loop() {
        apply_uclamp_self();
        for (;;) {
            ChainJob* j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return !q_.empty(); });
                j = q_.front();
                q_.erase(q_.begin());
            }
            j->t_start = std::chrono::steady_clock::now();
            run_chain(*j);
            j->t_done = std::chrono::steady_clock::now();
            j->done.store(1, std::memory_order_release);
            futex_wake_all(&j->done);
        }
    }

    static void futex_wake_all(std::atomic<uint32_t>* addr) {
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<ChainJob*> q_;
    bool started_ = false;
};

ChainThread& chain_thread() {
    static ChainThread* t = new ChainThread();  // (never destroyed, as the pool)
    return *t;
}

template <typename T>
std::vector<T> table(uintptr_t p, int64_t n) {
    const T* b = reinterpret_cast<const T*>(p);
    return n > 0 ? std::vector<T>(b, b + n) : std::vector<T>();
}

}  // namespace

// Starts a chunk's chain (see above) on the chain thread and returns its handle at once (the GIL kept: the caller
// only copies the small tables). Every address must stay valid until chain_wait returned (the Python wrapper holds
// the objects). ``hist`` [n_hist, 4], ``tails`` [n_tails, 5], ``segs`` [n_segs, 6] int64; ``rows`` [n_rows] and
// ``tiles`` [chunk_rows / 32] uint64 addresses.
uintptr_t chain_start(
    uintptr_t wait_fn,
    uintptr_t wait_arg,
    uintptr_t rows_p,
    int64_t n_rows,
    int64_t w,
    uintptr_t src,
    int64_t chunk,
    int64_t pad,
    uintptr_t nat,
    uintptr_t hist_p,
    int64_t n_hist,
    uintptr_t tails_p,
    int64_t n_tails,
    uintptr_t segs_p,
    int64_t n_segs,
    uintptr_t tiles_p,
    int64_t chunk_rows,
    uintptr_t token_map,
    uintptr_t mult,
    uintptr_t primes,
    uintptr_t offsets,
    int64_t tail_len,
    int64_t vocab,
    int64_t m,
    int64_t heads,
    int64_t pad_id,
    int64_t dead,
    uintptr_t packed,
    int64_t num_rows,
    int64_t row_bytes,
    int threads) {
    auto* j = new ChainJob();
    j->wait_fn = wait_fn;
    j->wait_arg = wait_arg;
    j->rows = table<uintptr_t>(rows_p, n_rows);
    j->w = w;
    j->src = reinterpret_cast<const int64_t*>(src);
    j->chunk = chunk;
    j->pad = pad;
    j->nat = reinterpret_cast<int64_t*>(nat);
    j->hist = table<int64_t>(hist_p, 4 * n_hist);
    j->tails = table<int64_t>(tails_p, 5 * n_tails);
    j->segs = table<int64_t>(segs_p, 6 * n_segs);
    j->tiles = chunk_rows > 0 ? table<uintptr_t>(tiles_p, chunk_rows / 32) : std::vector<uintptr_t>();
    j->chunk_rows = chunk_rows;
    j->tmap = reinterpret_cast<const int64_t*>(token_map);
    j->mult = reinterpret_cast<const int64_t*>(mult);
    j->primes = reinterpret_cast<const int64_t*>(primes);
    j->offsets = reinterpret_cast<const int64_t*>(offsets);
    j->tail_len = tail_len;
    j->vocab = vocab;
    j->m = m;
    j->heads = heads;
    j->pad_id = pad_id;
    j->dead = dead;
    j->packed = reinterpret_cast<const uint8_t*>(packed);
    j->num_rows = num_rows;
    j->row_bytes = row_bytes;
    j->threads = threads;
    chain_thread().submit(j);
    return reinterpret_cast<uintptr_t>(j);
}

// HS.4 (HOST_SETUP_CPP=on): a chunk's host setup before layer 0 in ONE call for every segment, then the chain (above)
// started: the un-shuffle map ``src`` (single: the server's row order of the chunk's start; packed: each segment's
// model rows from its engine rows), every engram layer's tail before the chunk for every item (fresh: dead; window: the
// engine's ids before the start, tt-d-gen's prefill_token_window, compressed as take_engram_tail; history: the slot's
// ids before the start, as note_tail; carried: a copy of the slot's tail) into ``tails`` [2, n_layers, n_items,
// tail_len] (0: before, 1: the one the chain writes, the slot's from now on), the id-history notes, the chain's tails
// table and the first engram layer's job table (as TtDS41Model._chain_plan builds them in Python). ``items`` [n, 13]
// int64: (key, nat offset, rows, valid (-1: up to the first id outside the vocabulary), mode (0 fresh, 1 carried,
// 2 window, 3 history), history address (0: none), start, prev count, prev ids x3, history note (1: write the
// chunk's ids into the history at start), engine offset). ``carry`` [n_layers, n_items] uint64 tail addresses
// (carried items only; 0 elsewhere). Returns the chain handle, or 0 with ``bad`` (an id outside the vocabulary in
// a window / history tail) set; nothing is started then.
namespace {

constexpr int kItemW = 13;

}  // namespace

py::tuple chunk_setup(
    uintptr_t wait_fn,
    uintptr_t wait_arg,
    uintptr_t rows_p,
    int64_t n_rows,
    int64_t w,
    int64_t chunk,
    int64_t pad,
    uintptr_t nat,
    uintptr_t src_p,
    int64_t src_kind,
    int64_t sp,
    int64_t src_start,
    int64_t src_valid,
    uintptr_t items_p,
    int64_t n_items,
    uintptr_t carry_p,
    uintptr_t tails_p,
    int64_t n_layers,
    int64_t job_on,
    uintptr_t tiles_p,
    int64_t chunk_rows,
    uintptr_t token_map,
    uintptr_t mult,
    uintptr_t primes,
    uintptr_t offsets,
    int64_t tail_len,
    int64_t vocab,
    int64_t m,
    int64_t heads,
    int64_t pad_id,
    int64_t dead,
    uintptr_t packed,
    int64_t num_rows,
    int64_t row_bytes,
    int threads) {
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t* items = reinterpret_cast<const int64_t*>(items_p);
    const int64_t* tmap = reinterpret_cast<const int64_t*>(token_map);
    const uint64_t* carry = reinterpret_cast<const uint64_t*>(carry_p);
    int64_t* tails = reinterpret_cast<int64_t*>(tails_p);
    int64_t* src = reinterpret_cast<int64_t*>(src_p);
    const int64_t k = tail_len;
    int64_t bad = 0;
    // the un-shuffle map
    if (src_kind == 0) {  // single: AttentionGeometry.server_rows(start) inverted (natural row d <- its read index)
        const int64_t intra = src_start % w, c_start = (src_start / w) % sp;
        for (int64_t r = 0; r < sp; ++r) {
            const int64_t q = ((r - c_start) % sp + sp) % sp;
            for (int64_t j = 0; j < w; ++j) {
                const int64_t d = q == 0 ? (j < w - intra ? j : chunk - w + j) : q * w - intra + j;
                src[d] = r * w + j;
            }
        }
        for (int64_t d = std::max<int64_t>(0, src_valid); d < chunk; ++d) {
            src[d] = -1;
        }
    } else {  // packed: each item's model rows [off, off + rows) from engine rows [eng, eng + rows)
        std::fill(src, src + chunk, int64_t{-1});
        for (int64_t i = 0; i < n_items; ++i) {
            const int64_t* it = items + i * kItemW;
            for (int64_t t = 0; t < it[2]; ++t) {
                src[it[1] + t] = it[12] + t;
            }
        }
    }
    // the tails before (every layer: the same compressed ids; the slot's own tail per layer when carried)
    const int64_t per_layer = n_items * k;
    for (int64_t i = 0; i < n_items; ++i) {
        const int64_t* it = items + i * kItemW;
        const int64_t mode = it[4], start = it[6];
        std::vector<int64_t> t(k, dead);
        if (mode == 2 && start > 0) {
            const int64_t np = std::min<int64_t>(it[7], 3);
            const int64_t n = std::min(np, k);
            for (int64_t q = 0; q < n; ++q) {
                const int64_t id = it[8 + (np - n) + q] & 0xFFFFFFFFLL;
                if (id == 0xFFFFFFFFLL) {
                    continue;
                }
                if (id >= vocab) {
                    ++bad;
                    continue;
                }
                t[k - n + q] = tmap[id];
            }
        } else if (mode == 3 && start > 0) {
            const int64_t* h = reinterpret_cast<const int64_t*>(it[5]);
            const int64_t a = std::max<int64_t>(0, start - k);
            for (int64_t p = a; p < start; ++p) {
                const int64_t id = h[p];
                if (id < 0 || id >= vocab) {
                    ++bad;
                    continue;
                }
                t[k - (start - p)] = tmap[id];
            }
        }
        for (int64_t l = 0; l < n_layers; ++l) {
            int64_t* dst = tails + l * per_layer + i * k;
            if (mode == 1 && start > 0) {
                std::memcpy(dst, reinterpret_cast<const int64_t*>(carry[l * n_items + i]), k * sizeof(int64_t));
            } else {
                std::copy(t.begin(), t.end(), dst);
            }
        }
    }
    if (bad) {
        return py::make_tuple(uintptr_t{0}, bad, 0.0);
    }
    auto* j = new ChainJob();
    j->wait_fn = wait_fn;
    j->wait_arg = wait_arg;
    j->rows = table<uintptr_t>(rows_p, n_rows);
    j->w = w;
    j->src = src;
    j->chunk = chunk;
    j->pad = pad;
    j->nat = reinterpret_cast<int64_t*>(nat);
    const int64_t new_base = n_layers * per_layer;
    for (int64_t i = 0; i < n_items; ++i) {
        const int64_t* it = items + i * kItemW;
        if (it[11]) {
            j->hist.insert(j->hist.end(), {it[5], it[6], it[1], it[2]});
        }
    }
    for (int64_t l = 0; l < n_layers; ++l) {  // (layer, then item order: _chain_plan's)
        for (int64_t i = 0; i < n_items; ++i) {
            const int64_t* it = items + i * kItemW;
            const int64_t valid = it[3];
            const int64_t n = valid < 0 ? chunk - it[1] : valid;
            j->tails.insert(
                j->tails.end(),
                {it[1],
                 n,
                 valid,
                 static_cast<int64_t>(reinterpret_cast<uintptr_t>(tails + l * per_layer + i * k)),
                 static_cast<int64_t>(reinterpret_cast<uintptr_t>(tails + new_base + l * per_layer + i * k))});
        }
    }
    if (job_on) {
        for (int64_t i = 0; i < n_items; ++i) {
            const int64_t* it = items + i * kItemW;
            const int64_t valid = it[3];
            const int64_t v = valid < 0 ? chunk - it[1] : valid;
            if (v) {
                j->segs.insert(
                    j->segs.end(),
                    {static_cast<int64_t>(reinterpret_cast<uintptr_t>(j->nat + it[1])),
                     v,
                     valid,
                     static_cast<int64_t>(reinterpret_cast<uintptr_t>(tails + i * k)),
                     int64_t{0},
                     it[1]});
            }
        }
        j->tiles = chunk_rows > 0 ? table<uintptr_t>(tiles_p, chunk_rows / 32) : std::vector<uintptr_t>();
        j->chunk_rows = chunk_rows;
    }
    j->tmap = tmap;
    j->mult = reinterpret_cast<const int64_t*>(mult);
    j->primes = reinterpret_cast<const int64_t*>(primes);
    j->offsets = reinterpret_cast<const int64_t*>(offsets);
    j->tail_len = tail_len;
    j->vocab = vocab;
    j->m = m;
    j->heads = heads;
    j->pad_id = pad_id;
    j->dead = dead;
    j->packed = reinterpret_cast<const uint8_t*>(packed);
    j->num_rows = num_rows;
    j->row_bytes = row_bytes;
    j->threads = threads;
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    chain_thread().submit(j);
    return py::make_tuple(reinterpret_cast<uintptr_t>(j), int64_t{0}, us);
}

// Waits for a chain (the GIL released; any thread, any number of times) -> (wait rc, bad ids, bad rows, the first
// segment whose tail differs or -1, wait us, prep us, hash us, gather us, and the job's start, the read's completion
// and the job's end as steady_clock us).
py::tuple chain_wait(uintptr_t handle) {
    auto* j = reinterpret_cast<ChainJob*>(handle);
    {
        py::gil_scoped_release nogil;
        while (j->done.load(std::memory_order_acquire) == 0) {
            futex_wait(&j->done, 0);
        }
    }
    auto us = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::micro>(t.time_since_epoch()).count();
    };
    return py::make_tuple(
        j->wait_rc,
        j->out.bad_ids,
        j->out.bad_rows,
        j->out.bad_tail,
        j->wait_us,
        j->prep_us,
        j->out.hash_us,
        j->out.tile_us,
        us(j->t_start),
        us(j->t_landed),
        us(j->t_done));
}

// Waits for a chain (GIL released) and frees it; the handle is invalid after.
void chain_free(uintptr_t handle) {
    auto* j = reinterpret_cast<ChainJob*>(handle);
    {
        py::gil_scoped_release nogil;
        while (j->done.load(std::memory_order_acquire) == 0) {
            futex_wait(&j->done, 0);
        }
    }
    delete j;
}

// steady_clock now in us (the chain's time base; probes only).
double steady_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void pack(
    uintptr_t w,
    int64_t w_stride,
    uintptr_t s,
    int64_t s_stride,
    int64_t n,
    int64_t d,
    int64_t n_scales,
    uintptr_t exps,
    int64_t e_stride,
    uintptr_t mags,
    int64_t m_stride,
    uintptr_t exp_t,
    uintptr_t zero_t,
    uintptr_t byte_t,
    int64_t gaps,
    int threads) {
    const uint8_t* W = reinterpret_cast<const uint8_t*>(w);
    const uint8_t* S = reinterpret_cast<const uint8_t*>(s);
    uint8_t* E = reinterpret_cast<uint8_t*>(exps);
    uint8_t* M = reinterpret_cast<uint8_t*>(mags);
    const int32_t* ET = reinterpret_cast<const int32_t*>(exp_t);
    const uint8_t* ZT = reinterpret_cast<const uint8_t*>(zero_t);  // (bool bytes)
    const uint8_t* BT = reinterpret_cast<const uint8_t*>(byte_t);  // [256, gaps]
    const int64_t per_scale = d / n_scales;
    pool().parallel_for((n + kPackBlock - 1) / kPackBlock, threads, [&](int64_t b) {
        const int64_t r1 = std::min(n, (b + 1) * kPackBlock);
        for (int64_t r = b * kPackBlock; r < r1; ++r) {
            const uint8_t* wr = W + r * w_stride;
            const uint8_t* sr = S + r * s_stride;
            uint8_t* mr = M + r * m_stride;
            for (int64_t k = 0; k < d / 16; ++k) {
                const int32_t sc = sr[(k * 16) / per_scale];
                int64_t mx = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t v = wr[k * 16 + j];
                    if (!ZT[v]) {
                        mx = std::max<int64_t>(mx, ET[v] + sc);
                    }
                }
                E[r * e_stride + k] = static_cast<uint8_t>(mx);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t v = wr[k * 16 + j];
                    mr[k * 16 + j] = ZT[v] ? 0 : BT[v * gaps + std::min<int64_t>(mx - (ET[v] + sc), gaps - 1)];
                }
            }
        }
    });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    mod.doc() = "engram host work (hash, bfp8 pack, TILE gather) in C++; see tt/engram_host_cpp.py";
    auto nogil = py::call_guard<py::gil_scoped_release>();
    mod.def("ngram_hash", &ngram_hash, nogil);
    mod.def("tile_chips", &tile_chips, nogil);
    mod.def("hash_tile_chips", &hash_tile_chips, nogil);
    mod.def("pack", &pack, nogil);
    mod.def("engram_job", &engram_job);  // (releases the GIL itself: it builds its result tuple after)
    mod.def("engram_glued_job", &engram_glued_job);  // (likewise)
    mod.def("chain_start", &chain_start);            // (HS.3: returns at once; the GIL kept)
    mod.def("chunk_setup", &chunk_setup);            // (HS.4: the setup + chain start; the GIL kept)
    mod.def("chain_wait", &chain_wait);              // (releases the GIL itself while it waits)
    mod.def("chain_free", &chain_free);
    mod.def("steady_us", &steady_us);
    mod.def("set_spin_us", [](int64_t us) { pool().spin_us.store(us); });
    mod.def("set_uclamp_min", [](int v) { g_uclamp_min.store(v); });  // (UC.1, tt/host_clamp.py)
}
