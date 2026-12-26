// CBs of the user cores in the sparse layers: the names the selection's block asks for, and those of the attention
#pragma once
#include <cstdint>
#define V_CBS
namespace vs {
constexpr uint32_t C_F32 = 0, C_Q = 6, C_KEY = 6, C_S = 4, KR = 31, VSB = 31, VGO = 31;  // not used on these cores
constexpr uint32_t C_INT = 20, C_INTO = 21, VR = 26;
}
namespace d16 {
constexpr uint32_t A_IN0 = 6, A_IN1 = 12, A_O32 = 7;                                   // formats: bf16, bf16, fp32 (all 32 x 32)
constexpr uint32_t RD_A = 14, RD_B = 15, FR_A = 16, FR_B = 17, QRD = 18;               // batch read by RISC A, B; batch used, for A, B; query ready
}
