# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exhaustively verify active banks and merge order using the actual attention traversal on CPU."""

import subprocess
import tempfile
from pathlib import Path

FIXTURE = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "attention_common.hpp"
namespace cascade_attention {
constexpr uint32_t q=11,k=13;
uint32_t pages, slots, lane, next_child, cursor;
uint32_t read_tile_value(int,int,int part) { return part ? slots*256+lane : (pages-1)*128; }
void cb_wait_front(int,int) {}
void cb_pop_front(int,int) {}
void cb_reserve_back(int,int) {}
void cb_push_back(int,int) {}
void matmul_init(int,int) {}
void reconfig_data_format(int,int) {}
void pack_reconfig_data_format(int) {}
void recip_block_inplace(int,int) {}
template<int,int,bool,bool,bool> void online_mul_add_fp32(int,int,int) {}

struct Segment { unsigned start, end; };
Segment state[49], published[96];
void put(unsigned bank, Segment s) {
    assert(bank==17 || bank==20 || (bank>=37 && bank<=46 && (bank-37)%3==0));
    assert(!state[bank].end && s.start < s.end);
    state[bank]=s;
}
Segment take(unsigned bank) {
    assert(bank<49 && state[bank].end);
    Segment s=state[bank];
    state[bank]={};
    return s;
}
void stack_push(unsigned bank,unsigned saved) {
    assert(saved<49 && !state[saved].end);
    put(saved,take(bank));
}
void page_step(bool first,bool masked,unsigned old,unsigned target) {
    assert(cursor < pages && masked == (cursor==pages-1));
    Segment s{cursor%96,cursor%96+1};
    if (!first) {
        assert(cursor>=96 && old!=target);
        Segment prev=take(old);
        assert(prev.start==s.start && prev.end==s.end);
    } else {
        assert(cursor<96);
    }
    put(target,s);
    cursor+=96;
    if (cursor>=pages) cursor=cursor%96+1;
}
void merge_child(unsigned left,unsigned target,unsigned right=23) {
    assert(left!=right && left!=target && right!=target);
    Segment a=take(left);
    Segment b;
    if (right==23) {
        assert(lane+next_child<workers(pages,slots));
        b=published[lane+next_child];
        next_child*=2;
    } else {
        b=take(right);
    }
    // Every merge joins adjacent siblings, truncating only the last.
    auto width=a.end-a.start;
    assert(width && !(width & (width-1)) && a.start%(width*2)==0);
    assert(a.end==b.start && b.end-a.end<=width);
    assert(b.end==leaves(pages) || b.end-a.end==width);
    put(target,{a.start,b.end});
}
"""
DRIVER = r"""
int main() {
    using namespace cascade_attention;
    unsigned cases=0;
    for (pages=1; pages<=8193; ++pages) {
        for (slots=6; slots<=96; slots*=2) {
            for (lane=workers(pages,slots); lane--;) {
                cursor=lane*span(pages,slots);
                next_child=1;
                mixer(lane);
                assert(cursor==stop(pages,lane,slots));
                Segment s=take(published_state(pages,lane,slots));
                assert(s.start==lane*span(pages,slots));
                if (!lane) assert(s.end==leaves(pages));
                published[lane]=s;
                for (auto bank:state) assert(!bank.end);
                ++cases;
            }
        }
    }
    std::printf("All %u worker assignments matched\n",cases);
}
"""


def check():
    headers = Path(__file__).with_name("kernels")
    writer = (headers / "attention_writer.hpp").read_text()
    compute = (headers / "attention_compute.hpp").read_text()
    publish = writer[writer.index("inline uint32_t published_state(") : writer.index("inline void receive(")]
    body = compute[compute.index("inline void mixer(") :]
    fixture = FIXTURE + publish + "\n}\n" + body + DRIVER
    with tempfile.TemporaryDirectory() as folder:
        binary = Path(folder) / "check"
        for defines in ([], ["-DCASCADE_FUSED_GQA=1"]):
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O2",
                    "-DBATCH_SIZE=16",
                    *defines,
                    "-I",
                    headers,
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    binary,
                ],
                input=fixture.encode(),
                check=True,
            )
            subprocess.run([binary], cwd=folder, check=True)


if __name__ == "__main__":
    check()
