// Prefill, glue: the 16 experts of every token and their weights, all cores at once. Core c has tokens c, c + 110, ..: the first data
// movement core fetches their scores and keys (score + bias), the three compute threads scan a token each in turn, their results go to
// the index cores, where the experts stage wants them. G_TOP: the tokens' slots, offset from X. Counters and flags lie in the experts'
// scratch SCR, which the shuffle before has cleared with the experts' tables; the experts stage does not expect zeros there.
#pragma once
#include "p_x.hpp"
constexpr uint32_t TOP_KEY = 2048, TOP_IDS = 2048, TOP_WTS = 2112, TOP_SLOT = 4096;  // a slot: 512 scores, 512 keys; the results replace keys
constexpr uint32_t TOP_READY = SCR, TOP_DONE = SCR + 16;                              // tokens that are here; tokens that thread i has done, 16 bytes each
constexpr uint32_t TOP_READ = SCR + 64;  // on a tile row's core: tokens of the row that have been fetched
constexpr uint32_t top_tokens(uint32_t core) { return core < PT ? (PT - core + NHOME - 1) / NHOME : 0; }
