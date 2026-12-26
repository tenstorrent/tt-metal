#!/bin/bash
# lib_for_copy.sh <copy of the model folder>: the host library from the copy's own engram.cpp, with this checkout's driver headers (a copy has none)
D=$(cd "$(dirname "$0")" && pwd); mkdir -p "$1/tt/engram/build"
exec g++ -O3 -march=native -std=c++17 -Wall -pthread -shared -fPIC \
    -I"$D/../../../../../tt_metal/third_party/umd/tt-kmd-lib/src" "$1/tt/engram/engram.cpp" -o "$1/tt/engram/build/libengram.so"
