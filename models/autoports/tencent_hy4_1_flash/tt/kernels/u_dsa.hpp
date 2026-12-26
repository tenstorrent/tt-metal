// Sparse attention for all 16 users at once (HAS_DSA == 2). The selection is the block v_*.hpp (24 K cores, user cores, lanes); user
// core u then attends for user u, over the chosen tokens that live on this chip (group g of 4 tokens on chip g % 4):
//   in       W cores -> user cores: the token's latent, rotary part, key and head weights over the owners (as in a window layer), the
//            index query of 4 of the 16 heads and the query on the latents of 8 of the 32 heads; both go round, every chip needs all heads
//   units    32 tokens, 18 tiles [32 tokens x 32 values] (16 latent, 2 rotary). P = exp(Q . L^T / 16), sums O += P . L and P . 1, in
//            batches of 7 units; a user's units are always added in the order of its list
//   out      the parts of heads 8 c .. 8 c + 7 to chip c, which adds the four chips' parts in order, divides, and writes the user's row
//            into the W cores of the heads
// A packet between chips ends in a word made of the item's number, so nothing counts packets.
#pragma once
#include "u.hpp"
namespace d16 {
constexpr uint32_t LATD = 23;                     // owners of the token's 736 values: latent 512, rotary 64, key 128, head weights 16 (+ 16)
constexpr uint32_t S_UIQ = 160, S_UQV = 176;      // user core: the W cores' parts of the index query and of the query on the latents
constexpr uint32_t VBK = 0xBC000, VKK = 0x42000;  // K cores: the selection's block; the constants and inboxes for new keys (cores 16-23)
constexpr uint32_t IPK = H16 + TAIL, QPK = 12 * 256 + TAIL, OPK = 4352;  // packets: index query; 12 of the 36 pieces [8 heads x 16]; o: 16 pieces, 4 divisors [16 fp32]
// user cores
constexpr uint32_t UIQ = 0x77000, UIT = UIQ + 0x2000, UIP = UIT + 0x800, UQST = UIP + 0x1100, UQT = UQST + 0x9100, UPT = UQT + 18 * 2048, UOS = UPT + 8 * 2048,
                   UOB = UOS + 17 * T32, UCH = UOB + 16 * 2048, UDT = UCH + 8 * OPK, URC = UDT + T32, UOF = URC + T32, UHW = UOF + 2 * T32, UONES = UHW + T32, USINK = UONES + 2048,
                   UBD = USINK + 0x300, URDY = UBD + 32, UCL = UBD + 48, VUK = USINK + 0x400, VUK_BYTES = 0x10400;
constexpr uint32_t BU = 7, BG = 8 * BU, BP = 2 * BU;  // a batch: units of 8 groups, groups, parts of 4 groups. Behind two batches: 16 groups on their way
constexpr uint32_t UNITB = 18 * 2048, NUNIT = 16, UUN = VUK + VUK_BYTES, UUN_END = UUN + NUNIT * UNITB;
constexpr uint32_t UQM = UOB;  // the rotary query of every pass (U_ROT): the compute kernel alone writes here, and the output it is for comes after the last score
// lanes: the selection's block, then a slot per packet
constexpr uint32_t LVK = LDSA, LIQ = LDSA + 0x5800, LQV = 0xB0000, LOC = 0xC2400, LDSA_END = LOC + 48 * OPK;
constexpr uint32_t ULOG = 0xF6000;  // hub: a word per item, distinct experts; 512 B on, the clock when its output was sent
}  // namespace d16
// an item for the selection's block: positions and slots from the step's header
#define U_SEL_JOB(seq, sub) vs::Job{seq, sub, reinterpret_cast<const volatile uint32_t*>(B + d16::HDR + 4 * d16::H_POS), reinterpret_cast<const volatile uint32_t*>(B + d16::HDR + 4 * d16::H_SLOT)}
