# SPDX-License-Identifier: Apache-2.0
"""Replay the 48-page W1 ring, including its switch to 24-tile expansion rows."""

import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRELUDE = r"""
#include <cassert>
#include <cstdint>
#define NEMO_SPLIT_SHARED 1
#define NEMO_HIDDEN_L1 1
#define NEMO_W1_PIECES 4
#define NEMO_STAGE_SHARED 4096
#define NEMO_PAIRED_SHARED 1
#define NEMO_NORM_L1 24
#define NEMO_PACK_SHARED 1
#define NEMO_FAST_PROMPT_PROJECTION 1
#define NEMO_PROMPT_ACTIVATION 1
constexpr unsigned ct[] = {0,0,4096,16,2};
constexpr unsigned get_compile_time_arg_val(unsigned i) { return ct[i]; }
template<typename T> T get_arg_val(unsigned i) { return i ? 0 : 1; }

#ifdef NEMO_ASSIST_INPUT
constexpr unsigned capacity=48, pages=24;
#else
constexpr unsigned capacity=96, pages=32;
#endif
bool expansion = false;
unsigned ordered[3], ring, stripe, tiles, activated, triplets, packed, waits, outputs, input_rows;
void cb_wait_front(unsigned cb,unsigned n) {
    if (cb==26) { assert(n==192); return; }
    if (cb==25) { assert(expansion&&n==32); return; }
    assert(cb==27 && n==(expansion?pages:24) && ring+n<=capacity);
    ++waits;
}
void cb_pop_front(unsigned cb,unsigned n) {
    if (cb==26) { assert(n==192); expansion=true; return; }
    if (cb==25) { assert(expansion&&n==32); return; }
    assert(cb==27 && n==(expansion?pages:24) && ring+n<=capacity);
    ring=(ring+n)%capacity;
    stripe=expansion?0:(stripe+1)%4;
}
void cb_reserve_back(unsigned cb,unsigned n) {
    if (cb==27) assert(expansion&&n==pages&&ring+n<=capacity);
    else if (cb==28) assert(!expansion&&n==2);
    else assert(expansion&&cb==30&&n==3);
}
void cb_push_back(unsigned cb,unsigned n) {cb_reserve_back(cb,n);}
void compute_kernel_hw_startup(unsigned x,unsigned w,unsigned t) {assert(x==25&&w==26&&t==27);}
void pack_reconfig_data_format(unsigned t){assert(t==27);}
template<bool> void fast_tilize_init_with_dt(unsigned x,unsigned n,unsigned t) {
    assert(expansion&&x==25&&n==24&&t==27);
}
template<bool> void fast_tilize_block(unsigned x,unsigned n,unsigned t) {
    fast_tilize_init_with_dt<true>(x,n,t);
    assert(ring+n<=capacity);
    ++input_rows;
}
template<bool> void fast_tilize_uninit(unsigned x,unsigned t,unsigned n) {fast_tilize_init_with_dt<true>(x,n,t);}
template<bool> void matmul_block_init(unsigned x,unsigned w,unsigned trans,unsigned c,unsigned r,unsigned k) {
    assert(x==27&&w==26&&!trans&&c==1&&r==1&&k==(expansion?32:96));
}
template<bool> void matmul_block_k(unsigned x,unsigned w,unsigned a,unsigned b,unsigned dst,
                    unsigned trans,unsigned c,unsigned r,unsigned k,unsigned n,unsigned step) {
    matmul_block_init<true>(x,w,trans,c,r,k);
    assert(dst<(expansion?3:2) && n==8 && step==1 && a+8<=24 && ring+a+8<=capacity);
    assert(a+stripe*24==ordered[dst]);
    const unsigned origin=expansion?((triplets%2)*3+dst)*24:dst*96;
    assert(b==origin+ordered[dst]);
    ordered[dst]+=8;
    tiles+=8;
}
void sigmoid_tile_init(){assert(false);}
void sigmoid_tile(unsigned){assert(false);}
void tanh_tile_init(){assert(!expansion);}
template<unsigned> void activate_prompt(unsigned c){assert(!expansion&&c==activated%2&&ordered[c]==96);++activated;}
void tile_regs_acquire(){ordered[0]=ordered[1]=ordered[2]=0;}
void tile_regs_commit(){
    for (unsigned c=0;c<(expansion?3:2);++c) assert(ordered[c]==(expansion?24:96));
}
void tile_regs_wait(){}
void tile_regs_release(){}
void pack_tile(unsigned c,unsigned y){assert(!expansion&&c==packed%2&&y==28);++packed;}
template<unsigned cols> void pack_untilize_dest_init(unsigned y){assert(expansion&&cols==3&&y==30);}
template<unsigned cols> void pack_untilize_dest(unsigned y,unsigned n=1){
    assert(expansion&&cols==3&&y==30&&n==1);++triplets;
}
void pack_untilize_uninit(unsigned y){assert(expansion&&y==30);++outputs;}
"""
TEST = r"""
int main(){
    projection::run();
    assert(expansion && !stripe && waits==640 && tiles==43008);
    assert(packed==256 && activated==256 && triplets==256 && outputs==128 && input_rows==128);
}
"""
if __name__ == "__main__":
    code = re.sub(r"^#(include|pragma once).*$", "", (HERE / "projection.hpp").read_text(), flags=re.M)
    source = PRELUDE + '\n#include "shared_width.hpp"\n' + code + TEST
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "w1"
        for flags in ([], ["-DNEMO_ASSIST_INPUT=1"]):
            cmd = ["g++", "-std=c++17", "-O1", "-Wall", "-Werror", "-fno-pie", "-no-pie"]
            cmd += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", *flags]
            cmd += ["-I", str(HERE), "-x", "c++", "-", "-o", str(target)]
            subprocess.run(cmd, input=source, text=True, env=dict(os.environ, TMPDIR=tmp), check=True)
            subprocess.run([target], check=True)
    print("Both W1 rings checked through 128 W1 and 128 expansion blocks")
