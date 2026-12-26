#!/bin/bash
# build.sh <out.so>: the host library (plain g++, no tt-metal libraries)
D=$(cd "$(dirname "$0")" && pwd)
exec g++ -O3 -march=native -std=c++17 -Wall -pthread -shared -fPIC \
    -I"$D/../../../../../tt_metal/third_party/umd/tt-kmd-lib/src" "$D/engram.cpp" -o "$1"
