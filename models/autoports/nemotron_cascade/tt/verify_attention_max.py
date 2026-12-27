# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise TT page schedules, offsets and mask coverage at every call in reference.compare's 1M replay."""

import subprocess
import tempfile
from pathlib import Path

DRIVER = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "attention_prefill_common.hpp"
#include "attention_common.hpp"

using U=uint32_t;
constexpr U length=1<<20, decode=length-384;
constexpr U page_size=128;
constexpr U table(U page){return page+1;}
constexpr U tile(U absolute,U col){return 16*table(absolute/128)+4*((absolute%128)/32)+col;}
constexpr U max_tile=(1+8192)*16;
static_assert(tile(length-1,3)+1==max_tile);


#define tt_l1_ptr
constexpr uint32_t MEM_ZEROS_SIZE=64;
constexpr uintptr_t MEM_ZEROS_BASE=0;
template<bool> struct InterleavedAddrGen {
    uintptr_t get_noc_addr(U,U) const{return 0;}
};
uintptr_t get_noc_addr(uintptr_t p){return p;}
void noc_async_read(uintptr_t src,uintptr_t dst,U bytes){
    __builtin_memcpy((void*)dst,(const void*)src,bytes);
}
void noc_async_read_barrier(){}
U mask_tiles[2048];
uintptr_t get_write_ptr(int){return (uintptr_t)mask_tiles;}
void cb_reserve_back(int,int){}
void cb_push_back(int,int){}
#include "attention_dataflow.hpp"
namespace cascade_prefill {
    // INSERT MASK
}
namespace cascade_attention {
    // INSERT TAIL
}
void check_mask(U first,U end,U page,bool prefill){
    std::fill_n(mask_tiles,2048,0x12345678u);
    if(prefill)cascade_prefill::make_mask((uintptr_t)mask_tiles,first,end,page);
    else cascade_attention::mask_tail(end-page*128);
    for(U row=0;row<32;row++){
        U limit=prefill?std::min(first+row+1,end):end;
        for(U col=0;col<128;col++){
            U offset=col/32*2048+cascade_attention::half_row(row,col%32/16)+col%16*2;
            U bits=(mask_tiles[offset/4]>>(offset%4*8))&0xffff;
            assert(bits==(page*128+col<limit?0u:0xff80u));
        }
    }
}

int main() {
    using namespace cascade_prefill;
    uint64_t reads=0, masks=0, heads_visited=0;
    std::array<U,1024*8/32> visits;
    // One-based physical page map, row zero. The exact final T640
    // suffix uses T512 and T128 under the committed tail thresholds.
    for(U start=0;start<decode;) {
        const U capacity=decode-start>=1024?1024:decode-start>=512?512:128;
        const U n=valid_length(capacity,capacity,0);
        assert(start%128==0 && n==capacity && !single_page(start,n));
        if ((n==1024)==(worker_count==110)) {
            const U pages=(start+n+127)/128;
            const U bytes=((pages+15)/16)*64;
            assert(pages<=8189 && bytes<=32768 && 4*pages<=bytes);
            for(U row=0;row<n;row+=32) {
                U a=start+row;
                check_mask(a,a+32,a/128,true);
                for(U col=0;col<4;col++) {
                    U target=table(a/128)*16+(a%128)/32*4+col;
                    assert(target==tile(a,col) && target<max_tile);
                    assert((target-16)/4*32==a);
                }
            }
            visits.fill(0);
            U total=count(n);
            for(U core=serial?wave:0; core<(serial?worker_count:std::min(wave,worker_count));core++) {
                for(U work=first_work(core);work<work_limit(total,lanes);work+=next_work) {
                    U item=work_item(core,work/lanes,total);
                    U lane=work%lanes;
                    U first=start+first_row(item);
                    U end=start+minimum(end_row(item),n);
                    U stripes=active(first);
                    if(lane>=stripes)continue;
                    assert(end==first+32 && end<=start+n && stripes<=12);
                    for(U j=0;j<heads;j++) {
                        U h=item*heads+j;
                        assert(h<n/32*8 && first-start==h/8*32);
                        assert(!(visits[h]&(1u<<lane)));
                        visits[h]|=1u<<lane;
                    }
                    U steps=0, complete=0, masked=0;
                    for(U page=lane;page*128<end;page+=stripes) {
                        assert(page<pages && table(page)*16+15<max_tile);
                        const bool mask=page*128+128>first+1;
                        if(mask) {
                            assert(page==first/128);
                            ++masked;
                        }else{
                            assert(page<first/128);
                            ++complete;
                        }
                        ++steps;
                    }
                    assert(steps==((end+127)/128+stripes-1-lane)/stripes);
                    assert(masked==(first/128%stripes==lane));
                    assert(complete==((first+1)/128+stripes-1-lane)/stripes);
                    reads+=steps;
                    masks+=masked*heads;
                }
            }
            for(U j=0;j<n/32*8;j++) {
                U expected=(!extra || ((j<4)==serial))?((1u<<active(start+j/8*32))-1):0;
                assert(visits[j]==expected);
                heads_visited+=(expected!=0);
            }
        }
        start+=n;
    }
    assert(masks==heads_visited);
    std::printf("grid=%u heads=%u query head tiles=%llu masks=%llu page visits=%llu\n",
       worker_count,heads,(unsigned long long)heads_visited,(unsigned long long)masks,(unsigned long long)reads);
    if(worker_count!=100)return 0;
    using namespace cascade_attention;
    uint64_t steps=0;
    for(U pos=decode;pos<length;pos++) {
        auto pages=pages_for(pos);
        check_mask(pos,pos+1,pages-1,false);
        for (U lane=0; lane<96;lane++){
            U keys=0,values=0;
            for(U j=0;j<16;j++){
                keys|=1u<<tile_order<false>(j,lane,true);
                values|=1u<<tile_order<true>(j,lane,true);
            }
            assert(keys==0xffff && values==0xffff);
        }
        U seen[8192]={};
        U appends=0;
        assert(pages>=8190 && pages<=8192 && ((pages+15)/16)*64<=32768);
        for(U lane=0;lane<workers(pages,group);lane++) {
            for(U leaf=lane*span(pages,group);leaf<stop(pages,lane,group);leaf++) {
                for(U page=leaf;page<pages;page+=96) {
                    assert(!seen[page]++);
                    ++steps;
                    if(page+1==pages) {
                        assert(lane==((pages-1)%96)/span(pages,group));
                        ++appends;
                        U tr=(pos%128)/32;
                        for(U col=0;col<4;col++) {
                            assert(tile(pos,col)==table(page)*16+tr*4+col);
                            for(U side=0;side<2;side++){
                                U dst=cascade_attention::half_row(pos%32,side);
                                assert(dst+32<=2048 && dst==cascade_prefill::half_row(pos%32,side));
                            }
                        }
                    }
                }
            }
        }
        assert(appends==1 && std::count(seen,seen+pages,1u)==pages);
    }
    std::printf("decode calls=%u page visits=%llu\n", length-decode,(unsigned long long)steps);
}
"""


def main():
    kernels = Path(__file__).with_name("kernels")
    prefill = (kernels / "attention_prefill_reader.cpp").read_text()
    decode = (kernels / "attention_reader.hpp").read_text()
    a = prefill[prefill.index("inline void make_mask(") : prefill.index("inline void causal_mask(")]
    b = decode[decode.index("inline void mask_tail(") : decode.index("inline void scatter_current(")]
    # The host uses 64-bit pointers, but leaves all row, page and bit arithmetic unchanged.
    fixture = DRIVER.replace("// INSERT MASK", a.replace("uint32_t base", "uintptr_t base")).replace(
        "// INSERT TAIL", b
    )
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "address_check"
        for workers, heads in ((110, 4), (110, 2), (100, 4)):
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O2",
                    "-DBATCH_SIZE=1",
                    "-DKV_LANES=12",
                    f"-DQ_HEADS={heads}",
                    f"-DPREFILL_WORKERS={workers}",
                    "-DCASCADE_LONG_TAILS=1",
                    "-I",
                    Path(__file__).with_name("kernels"),
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    binary,
                ],
                input=fixture.encode(),
                check=True,
            )
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
