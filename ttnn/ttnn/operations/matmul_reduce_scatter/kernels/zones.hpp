// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Per-stage device zones of the matmul_reduce_scatter kernels. They are permanent in the source, but compiled in
// only when the host sets the MRS_STAGE_ZONES define (TT_MRS_STAGE_ZONES=1 in the environment): the zones run per
// step and per K-window (~20 per RISC per call), and the eval/ccl_perf.py protocol reads 600 programs per profiler
// read, whose per-RISC DRAM buffer holds ~6 markers per program (1000 programs x (2 id + 4 guaranteed markers)).
// With the zones in, that buffer fills after ~300 programs and the measurement loses programs. A breakdown run
// (few calls) turns them on. This checkout has no kernel_lib/perf_instrumentation.hpp, so the macro lives here.
#include "api/debug/kernel_profiler.hpp"

#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

// Ablation switches for the perf breakdown (references/speed-of-light.md, /perf-measure "Ablation profiling"):
// each stubs one stage's PAYLOAD and keeps its synchronization (CB handshakes, semaphores, barriers, packet and
// multicast counts). Compiled in only when the host sets TT_MRS_ABLATE (comma-separated tokens: W_DRAM, A_DRAM,
// MCAST, MATMUL, ADD, FABRIC, HANDOFF, STORE); the output is wrong by design under any of them.
#if defined(MRS_ABLATE_W_DRAM)
constexpr bool kAblateWDram = true;  // reader: no W DRAM reads (the multicast rounds still run)
#else
constexpr bool kAblateWDram = false;
#endif
#if defined(MRS_ABLATE_A_DRAM)
constexpr bool kAblateADram = true;  // reader: no A DRAM reads
#else
constexpr bool kAblateADram = false;
#endif
#if defined(MRS_ABLATE_MCAST)
constexpr bool kAblateMcast = true;  // reader: every multicast carries 64 B (handshakes kept)
#else
constexpr bool kAblateMcast = false;
#endif
#if defined(MRS_ABLATE_MATMUL)
constexpr bool kAblateMatmul = true;  // compute: no matmul_block_k (CB waits kept)
#else
constexpr bool kAblateMatmul = false;
#endif
#if defined(MRS_ABLATE_ADD)
constexpr bool kAblateAdd = true;  // compute: no arrival add (CB wait / pop kept)
#else
constexpr bool kAblateAdd = false;
#endif
#if defined(MRS_ABLATE_FABRIC)
constexpr bool kAblateFabric = true;  // port: header-only packets (atomic inc kept, no payload)
#else
constexpr bool kAblateFabric = false;
#endif
#if defined(MRS_ABLATE_HANDOFF)
constexpr bool kAblateHandoff = true;  // writer: no chunk write to the port's staging slot (mailbox inc kept)
#else
constexpr bool kAblateHandoff = false;
#endif
#if defined(MRS_ABLATE_STORE)
constexpr bool kAblateStore = true;  // writer: no output page writes
#else
constexpr bool kAblateStore = false;
#endif
