// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// PLAN2 (DESIGN.md 2.118): the planner's worker threads, shared by its searches. A search hands the pool work whose
// results do not depend on the thread or the order it runs in (pure functions of their inputs: the price of a candidate,
// its bound), and combines them on the calling thread in its own fixed order, so a plan is the same at any thread count
// (env AMM_PLAN_THREADS; 1: the calling thread only).
// - PlanPool: process-wide, created on first use and kept (the workers' thread-local memos stay warm for the next calls);
//   a forked child makes its own. Tasks run in submission order; no task waits on another, so any number of planning
//   threads may share it.
// - plan_threads(): AMM_PLAN_THREADS, else half the cores, at most 8. thread_budget(): the threads of a collective's
//   parallel searches in all (AMM_PLAN_THREADS, else half the cores, at most 32), shared out with CapScope.
// - PlanScopes: the calling thread's thread-local planning scopes (the fabric bit, the clock model, the BANDS scope), set
//   again on a worker for the duration of a task.
// - par_for(n, fn): fn(i) for every i in [0, n) on the pool and the calling thread; returns once every fn has returned;
//   the first failing index's exception (in index order) is rethrown.
// - par_tasks(k, body, on_caller): the collectives' form (ccl_model.cpp plan_2d_multi): body on k workers and the caller.
// - Ahead<R>: a branch and bound's prices computed ahead. The search walks its candidates in bound order on the calling
//   thread exactly as before and takes each price it needs from take(i); the workers price the candidates in that order
//   ahead of it, and stop once a candidate's bound reaches the least price any of them has seen x tie (never above the
//   walk's best, so a stop only leaves candidates to the walk). take(i) returns a worker's price, else prices i on the
//   calling thread (while a worker holds i, the calling thread prices the next free candidate meanwhile);
//   wait_or_skip(i) waits for a worker's price of i or leaves i to the caller unpriced.
// - Nested: a pool task (and the collectives' searches on the caller, NestedScope) plans on its own thread only; a
//   collective's search under CapScope(k) on at most k (its own and k - 1 workers).

#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <unistd.h>

#include "../amm_hw.hpp"
#include "../amm_lock_scheme.hpp"
#include "clock.hpp"

namespace ttnn::experimental::prim::automatmul::plan_pool {

// no nested parallelism: inside a pool task, or a caller's share of one (NestedScope), plan_threads() is 1
inline thread_local int t_nested = 0;
struct NestedScope {
    NestedScope() { ++t_nested; }
    ~NestedScope() { --t_nested; }
    NestedScope(const NestedScope&) = delete;
    NestedScope& operator=(const NestedScope&) = delete;
};
// a share of the threads instead (the collectives' parallel searches, CapScope(k)): plan_threads() is at most k there,
// also inside a pool task
inline thread_local unsigned t_cap = 0;
struct CapScope {
    explicit CapScope(unsigned k) : nested_(t_nested), cap_(t_cap) {
        t_nested = 0;
        t_cap = k;
    }
    ~CapScope() {
        t_nested = nested_;
        t_cap = cap_;
    }
    CapScope(const CapScope&) = delete;
    CapScope& operator=(const CapScope&) = delete;

private:
    int nested_;
    unsigned cap_;
};

class PlanPool {
public:
    static PlanPool& get(unsigned workers) {
        static std::mutex gmu;
        static PlanPool* p = nullptr;  // (never destroyed: the workers are detached and outlive static destruction)
        std::lock_guard<std::mutex> g(gmu);
        if (p == nullptr || p->pid_ != getpid()) {
            p = new PlanPool();  // (a fork's child: the parent's workers do not exist here; the old object is left)
        }
        p->grow(workers);
        return *p;
    }
    void post(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> g(mu_);
            q_.push_back(std::move(task));
        }
        cv_.notify_one();
    }

private:
    PlanPool() : pid_(getpid()) {}
    void grow(unsigned n) {
        std::lock_guard<std::mutex> g(mu_);
        for (; nth_ < n; ++nth_) {
            std::thread([this] { loop(); }).detach();
        }
    }
    void loop() {
        for (;;) {
            std::function<void()> t;
            {
                std::unique_lock<std::mutex> l(mu_);
                cv_.wait(l, [&] { return !q_.empty(); });
                t = std::move(q_.front());
                q_.pop_front();
            }
            const NestedScope nested;
            t();
        }
    }
    pid_t pid_;
    unsigned nth_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> q_;
};

inline unsigned plan_threads() {
    if (t_nested > 0) {
        return 1;
    }
    unsigned n = std::max(1U, std::min(8U, std::thread::hardware_concurrency() / 2));
    if (const char* e = std::getenv("AMM_PLAN_THREADS"); e != nullptr && *e) {
        n = unsigned(std::clamp(std::atoi(e), 1, 16));
    }
    return t_cap > 0 ? std::min(n, t_cap) : n;
}

// the threads one planning call may keep busy in all (the collectives' parallel searches, each with its own
// speculation, and the planner beside them): AMM_PLAN_THREADS (1..64), else half the cores, at most 32
inline unsigned thread_budget() {
    if (const char* e = std::getenv("AMM_PLAN_THREADS"); e != nullptr && *e) {
        return unsigned(std::clamp(std::atoi(e), 1, 64));
    }
    return std::max(1U, std::min(32U, std::thread::hardware_concurrency() / 2));
}

struct PlanScopes {
    bool fab = fabric_bit();
    clk::ModelPtr mdl = clk::model_ptr();
    bool head = hw::bands_head_scope();
    template <typename F>
    void run(F&& f) const {
        const FabricScope fab_scope(fab);
        const clk::ModelScope clk_scope(mdl);
        const hw::BandsHeadScope head_scope(head);
        f();
    }
};

// fn(i) for i in [0, n): see the header comment. fn must not throw past an index it fails on (its exception is kept)
inline void par_for(size_t n, const std::function<void(size_t)>& fn, unsigned nth = plan_threads()) {
    if (nth <= 1 || n < 2) {
        for (size_t i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }
    struct State {
        const std::function<void(size_t)>* fn;
        size_t n;
        std::atomic<size_t> next{0};
        std::vector<std::exception_ptr> err;
        std::mutex mu;
        std::condition_variable cv;
        bool stop = false;
        int running = 0;
    };
    auto s = std::make_shared<State>();
    s->fn = &fn;
    s->n = n;
    s->err.resize(n);
    auto drain = [](State& st) {
        for (;;) {
            const size_t i = st.next.fetch_add(1);
            if (i >= st.n) {
                return;
            }
            try {
                (*st.fn)(i);
            } catch (...) {
                st.err[i] = std::current_exception();
            }
        }
    };
    const PlanScopes sc;
    auto& pool = PlanPool::get(nth - 1);
    for (unsigned k = 0; k + 1 < std::min<size_t>(nth, n); ++k) {
        pool.post([s, sc, drain] {
            {
                std::lock_guard<std::mutex> g(s->mu);
                if (s->stop) {
                    return;
                }
                ++s->running;
            }
            sc.run([&] { drain(*s); });
            {
                std::lock_guard<std::mutex> g(s->mu);
                --s->running;
            }
            s->cv.notify_all();
        });
    }
    drain(*s);
    {
        std::unique_lock<std::mutex> l(s->mu);
        s->stop = true;
        s->cv.wait(l, [&] { return s->running == 0; });
    }
    for (const auto& e : s->err) {
        if (e) {
            std::rethrow_exception(e);
        }
    }
}

// body() on up to k pool workers (each at most once) while the calling thread runs on_caller() (if any) and then body()
// itself; returns once every body that started has returned (a body not started by then is dropped). The workers run
// with the pool's default thread-local state: body sets the scopes it needs (the collectives' searches do)
inline void par_tasks(unsigned k, const std::function<void()>& body, const std::function<void()>& on_caller) {
    struct State {
        const std::function<void()>* body;
        std::mutex mu;
        std::condition_variable cv;
        bool stop = false;
        int running = 0;
        std::exception_ptr err;
    };
    auto s = std::make_shared<State>();
    s->body = &body;
    if (k > 0) {
        auto& pool = PlanPool::get(k);
        for (unsigned i = 0; i < k; ++i) {
            pool.post([s] {
                {
                    std::lock_guard<std::mutex> g(s->mu);
                    if (s->stop) {
                        return;
                    }
                    ++s->running;
                }
                try {
                    (*s->body)();
                } catch (...) {
                    std::lock_guard<std::mutex> g(s->mu);
                    if (!s->err) {
                        s->err = std::current_exception();
                    }
                }
                {
                    std::lock_guard<std::mutex> g(s->mu);
                    --s->running;
                }
                s->cv.notify_all();
            });
        }
    }
    std::exception_ptr mine;
    try {
        if (on_caller) {
            on_caller();
        }
        body();
    } catch (...) {
        mine = std::current_exception();
    }
    {
        std::unique_lock<std::mutex> l(s->mu);
        s->stop = true;
        s->cv.wait(l, [&] { return s->running == 0; });
    }
    if (mine) {
        std::rethrow_exception(mine);
    }
    if (s->err) {
        std::rethrow_exception(s->err);
    }
}

template <typename R>
class Ahead {
public:
    // n candidates in bound order; price(i) -> R; bound(i) -> candidate i's lower bound; t_of(r) -> r's price; best0: the
    // walk's starting best (its bound, or infinity); tie: the walk's stop factor (1 + TIE)
    Ahead(size_t n, std::function<R(size_t)> price, std::function<double(size_t)> bound,
          std::function<double(const R&)> t_of, double best0, double tie, unsigned nth = plan_threads()) :
        s_(std::make_shared<State>(n, std::move(price), std::move(bound), std::move(t_of), best0, tie)) {
        if (nth <= 1 || n < 2) {
            return;
        }
        const PlanScopes sc;
        auto& pool = PlanPool::get(nth - 1);
        for (unsigned k = 0; k + 1 < std::min<size_t>(nth, n); ++k) {
            pool.post([s = s_, sc] { work(*s, sc); });
        }
    }
    Ahead(const Ahead&) = delete;
    Ahead& operator=(const Ahead&) = delete;
    ~Ahead() { finish(); }
    R take(size_t i) {
        State& s = *s_;
        for (;;) {
            int e = 0;
            if (s.state[i].compare_exchange_strong(e, 1) || e == 3) {
                R r = s.price(i);  // (claimed here, or a worker passed it by)
                note(s, s.t_of(r));
                return r;
            }
            if (e == 2) {
                if (s.err[i]) {
                    std::rethrow_exception(s.err[i]);
                }
                return std::move(*s.res[i]);
            }
            if (!step(s)) {
                std::unique_lock<std::mutex> l(s.mu);
                s.cv.wait(l, [&] { return s.state[i].load() >= 2; });
            }
        }
    }
    // without pricing here: true when a worker has priced i (waiting for one that holds it), false when none had taken
    // it (it is then left to the caller; no worker takes it later)
    bool wait_or_skip(size_t i) {
        State& s = *s_;
        int e = 0;
        if (s.state[i].compare_exchange_strong(e, 3)) {
            return false;
        }
        if (e == 1) {
            std::unique_lock<std::mutex> l(s.mu);
            s.cv.wait(l, [&] { return s.state[i].load() >= 2; });
        }
        return s.state[i].load() == 2;
    }
    // stop the workers and wait for those inside a price (they read the caller's candidates)
    void finish() {
        State& s = *s_;
        std::unique_lock<std::mutex> l(s.mu);
        s.stop = true;
        s.cv.wait(l, [&] { return s.running == 0; });
    }

private:
    struct State {
        State(size_t n_, std::function<R(size_t)> p, std::function<double(size_t)> b, std::function<double(const R&)> t,
              double best0, double tie_) :
            n(n_), price(std::move(p)), bound(std::move(b)), t_of(std::move(t)), state(n_), res(n_), err(n_), best(best0),
            tie(tie_) {}
        size_t n;
        std::function<R(size_t)> price;
        std::function<double(size_t)> bound;
        std::function<double(const R&)> t_of;
        std::vector<std::atomic<int>> state;  // 0 free, 1 claimed, 2 priced (res / err), 3 passed by a worker
        std::vector<std::optional<R>> res;
        std::vector<std::exception_ptr> err;
        std::atomic<double> best;
        double tie;
        std::atomic<size_t> next{0};
        std::atomic<bool> done{false};  // a bound has reached the best seen x tie: nothing further to take
        std::mutex mu;
        std::condition_variable cv;
        bool stop = false;
        int running = 0;
    };
    static void note(State& s, double t) {
        double b = s.best.load();
        while (t < b && !s.best.compare_exchange_weak(b, t)) {
        }
    }
    // claim the next free candidate and price it: false when none is left to take
    static bool step(State& s) {
        for (;;) {
            if (s.done.load()) {
                return false;
            }
            const size_t k = s.next.fetch_add(1);
            if (k >= s.n) {
                return false;
            }
            int e = 0;
            if (!s.state[k].compare_exchange_strong(e, 1)) {
                continue;  // (the walk took it)
            }
            if (s.bound(k) >= s.best.load() * s.tie) {  // (and every later one: the bounds ascend)
                s.done.store(true);
                {
                    std::lock_guard<std::mutex> g(s.mu);
                    s.state[k].store(3);
                }
                s.cv.notify_all();
                return false;
            }
            try {
                s.res[k] = s.price(k);
                note(s, s.t_of(*s.res[k]));
            } catch (...) {
                s.err[k] = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> g(s.mu);
                s.state[k].store(2);
            }
            s.cv.notify_all();
            return true;
        }
    }
    static void work(State& s, const PlanScopes& sc) {
        {
            std::lock_guard<std::mutex> g(s.mu);
            if (s.stop) {
                return;
            }
            ++s.running;
        }
        sc.run([&] {
            for (;;) {
                {
                    std::lock_guard<std::mutex> g(s.mu);
                    if (s.stop) {
                        break;
                    }
                }
                if (!step(s)) {
                    break;
                }
            }
        });
        {
            std::lock_guard<std::mutex> g(s.mu);
            --s.running;
        }
        s.cv.notify_all();
    }
    std::shared_ptr<State> s_;
};

}  // namespace ttnn::experimental::prim::automatmul::plan_pool
