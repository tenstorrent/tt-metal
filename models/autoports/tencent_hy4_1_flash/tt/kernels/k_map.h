// The K cores' L1 block as their senders see it (W cores: q, latent core: the token's row): offsets from its base
#pragma once
#include <cstdint>
namespace kmap {
constexpr uint32_t K = 16, H = 16;                  // K cores, heads per chip
constexpr uint32_t CNT_Q = 0, CNT_ROT = 16, Q_DONE = 32, CNT_D = 48, WIN = 64, CNT_KV = 80, BAD = 96;
constexpr uint32_t OFF_Q = 256, NQ = 20;            // q tiles [16 heads x 32]: 16 of qv, 2 of q_rot high, 2 low
constexpr uint32_t EMPTY = 0xFFFFFFFF;               // never a pair of packed bf16 values
constexpr uint32_t SLOT = 1040;                     // a [16 heads x 32] bf16 tile and 16 B with its sequence number
constexpr uint32_t TOKEN = 1280;                    // the token's row: 640 bf16, latent 512, k_rot high 64, low 64
}  // namespace kmap
