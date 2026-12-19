# SPDX-License-Identifier: Apache-2.0
"""Exercise the real early TP release table with reordered producer signals on a CPU."""
import subprocess
import tempfile
from pathlib import Path

CPP = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>
%s
struct Signal { unsigned peer, sem, end; };

template<class Send, class Ready>
void test(unsigned bits, Send send, Ready ready) {
    std::mt19937 rng(bits);
    std::vector<Signal> messages;
    for(unsigned peer=0;peer<32;++peer) messages.push_back({peer,0,16});
    for(unsigned peer=32;peer<56;++peer) {
        unsigned n=0;
        send([&](unsigned start){ assert(start==n); n+=2; },
             [&](unsigned id){messages.push_back({peer,id,n});});
        assert(n==16);
    }
    for(unsigned i=0;i<8192;++i){
        // Even an earlier signal which arrives later cannot strand
        // another wait or enable a wave before every column is ready.
        std::shuffle(messages.begin(),messages.end(),rng);
        unsigned slots[8]={}, rows[56]={}, copies[16]={};
        bool signaled[56][8]={};
        unsigned end=0;
        for(auto m:messages){
            assert(m.sem==0||m.sem==3||m.sem==5||m.sem==6);
            assert(!signaled[m.peer][m.sem]);
            signaled[m.peer][m.sem]=true;
            rows[m.peer]=std::max(rows[m.peer],m.end);
            ++slots[m.sem];
            while(end<16){
                const auto id=ready(end);
                const unsigned count=end?24:56;
                if(slots[id]!=count) break;
                slots[id]=0;
                do {
                    for(unsigned link=0;link<2;++link){
                        const unsigned row=end+link;
                        for(auto r:rows) assert(row<r);
                        ++copies[row];
                    }
                    end+=2;
                } while(end<16 && !ready(end));
            }
        }
        for(auto n:copies) assert(n==1);
        for(auto n:slots) assert(!n);
    }
    assert(messages.size()==56u+24u*__builtin_popcount(bits));
}
int main(){
%s
}
"""


def main():
    # Instantiate the same header once for each possible schedule.
    header = Path(__file__).with_name("early_tp.hpp").read_text()
    copies, calls = [], []
    for mask in range(1, 8):
        name = f"trial{mask}"
        copies.append(header.replace("#pragma once", "").replace("early_tp", name).replace("NEMO_EARLY_TP", str(mask)))
        calls.append(f"test({mask}, [](auto a,auto b){{ {name}::send_columns(a,b); }}, {name}::ready);")
        if mask & 1:
            calls.append(
                f"test({mask}, [](auto a,auto b){{ {name}::send_columns<0,8>(a,b);"
                f" {name}::send_columns<8,16>(a,b); }}, {name}::ready);"
            )
    with tempfile.TemporaryDirectory() as tmp:
        exe = str(Path(tmp) / "verify")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-fsanitize=address,undefined",
                "-Wall",
                "-Werror",
                "-x",
                "c++",
                "-",
                "-o",
                exe,
            ],
            input=CPP % ("\n".join(copies), "\n".join(calls)),
            text=True,
            check=True,
        )
        subprocess.run([exe], check=True)
    print("Verified 7 masks and 4 pipelined variants, 90112 shuffled delivery schedules")


if __name__ == "__main__":
    main()
