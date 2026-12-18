// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../kernels/fabric_worker.h"
#include "../kernels/front_io.hpp"
#include "../controller/dm.hpp"
#include "../attention/sdpa_dm.hpp"
#include "../moe/writer.hpp"
#include "../conv/dm.hpp"
#include "args.hpp"

namespace ink::decoder {
constexpr unsigned routes = args + 27;
struct Rows {
    unsigned offset;
    void read(unsigned b, unsigned row, unsigned addr) const {
        constexpr auto a = TensorAccessorArgs<0>();
        auto src = TensorAccessor(a, get_arg_val<uint32_t>(offset + b));
        noc_async_read(src.get_noc_addr(row), addr, 9216);
    }
};

static __attribute__((noinline)) void prepare(const Plan& p, bool mlp) {
    unsigned n = p.blocks + (mlp && p.save);
    auto params = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(args + 17 + mlp));
    Rows states{args + (mlp ? 7u : 0u)};
    if (!p.control) {
        deliver<true>(states, params, p.worker, p.rows, n, mlp ? 1 : p.groups(), routes);
        return;
    }
    Group grid(routes);
    const unsigned local = p.worker % 24;
    DataflowBuffer landing(2), result(7);
    landing.reserve_back(72);
    bool send = local < p.rows && (!mlp || p.worker < 24);
    if (!mlp || p.worker < 24) {
        unsigned branch = mlp ? 3 : p.worker / 24;
        control::writer<true>(local, p.rows, n, branch, {peers + p.worker - local}, states, params);
        if (send) {
            result.wait_front(3);
            grid.send(result.get_read_ptr(), local, mlp ? 0 : branch + 1);
        }
    }
    grid.finish(p.worker, send, mlp ? p.rows : 3 * p.rows);
    if (send) {
        result.pop_front(3);
    }
    landing.push_back(72);
}

// All channel stripes must retire their writes before the MLP token owners can read a complete row.
inline void sync(const attn::Grid& grid) {
    Semaphore<> ready(0);
    auto addr = get_semaphore(0);
    noc_semaphore_inc(grid.remote(0, addr), 1);
    if (!grid.worker) {
        ready.wait(72);
        ready.set(0);
        for (unsigned j = 1; j < 72; ++j) {
            noc_semaphore_inc(grid.remote(j, addr), 1);
        }
    } else {
        ready.wait(1);
        ready.set(0);
    }
}
}  // namespace ink::decoder

void kernel_main() {
    using namespace ink;
    using namespace ink::decoder;
    const Plan p;
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    constexpr auto f = TensorAccessorArgs<e.next_compile_time_args_offset()>();
    auto state = [&](unsigned i) { return TensorAccessor(a, get_arg_val<uint32_t>(args + i)); };
    const auto raw = TensorAccessor(b, get_arg_val<uint32_t>(args + 19));
    const auto kv = TensorAccessor(c, get_arg_val<uint32_t>(args + 20));
    const auto pos = TensorAccessor(d, get_arg_val<uint32_t>(args + 21));
    const auto pages = TensorAccessor(e, get_arg_val<uint32_t>(args + 22));
    attn::Grid grid{p.worker, peers, 0, 2};
    prepare(p, false);
    attn::prologue_write(grid, p.rows, raw, kv, p.chunk);
    attn::sdpa_write(grid);
    fabric_writer(link);
    conv::convolve(
        p.worker,
        p.rows,
        p.chunk,
        !p.save,
        state(14),
        state(15),
        state(23),
        TensorAccessor(f, get_arg_val<uint32_t>(args + 25)),
        pos,
        pages);
    sync(grid);
    prepare(p, true);
    DataflowBuffer signal(34), ready(35);
    signal.wait_front(1);
    signal.pop_front(1);
    ready.reserve_back(1);
    ready.push_back(1);
    moe::writer(p.worker, p.rows);
    fabric_writer(link);
    conv::convolve(
        p.worker,
        p.rows,
        p.chunk,
        true,
        state(15),
        state(16),
        state(24),
        TensorAccessor(f, get_arg_val<uint32_t>(args + 26)),
        pos,
        pages);
}
