// Host shim for tests/test_moe_front_host.py: g++ -shared -fPIC -DMF_HOST -O1 mf_topk8_host.cpp
#include "mf_topk8.h"

extern "C" {
// logits: [ntok][256] bf16 bits; ids/scores: [ntok][8]
void mf_top8_softmax_256(const uint16_t* logits, uint32_t ntok, uint16_t* ids, uint16_t* scores) {
    for (uint32_t t = 0; t < ntok; ++t) {
        uint16_t v[8];
        mf::top8_slots<8, 16>(reinterpret_cast<const volatile uint32_t*>(logits + t * 256), ids + t * 8, v);
        mf::softmax8(v, scores + t * 8);
    }
}
// slots of 80 B (64 B of logits + a 16 B tail), the layout of the token workers' landing buffer
void mf_top8_padded(const uint16_t* padded, uint16_t* ids, uint16_t* scores) {
    uint16_t v[8];
    mf::top8_slots<8, 20>(reinterpret_cast<const volatile uint32_t*>(padded), ids, v);
    mf::softmax8(v, scores);
}
// 8 bf16 tiles page_words u32 apart (face layout), token row r
void mf_top8_tiles(const uint16_t* tiles, uint32_t page_words, uint32_t r, uint16_t* ids, uint16_t* scores) {
    uint16_t v[8];
    mf::top8_tiles<8>(reinterpret_cast<const volatile uint32_t*>(tiles), page_words, r, ids, v);
    mf::softmax8(v, scores);
}
uint32_t mf_bf16_key(uint32_t b) { return mf::bf16_key(b); }
uint32_t mf_ratio_bf16(uint32_t e, uint32_t S) { return mf::ratio_bf16(e, S); }
uint32_t mf_exp_neg_q24(uint32_t d) { return mf::exp_neg_q24(d); }
}
