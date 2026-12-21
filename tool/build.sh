#!/bin/sh
# Compiles the single translation unit next to this script into bin/kintrawl.
set -e
cd "$(dirname "$0")"
PATH="/opt/nbb-agent-env/bin:$PATH"
export PATH
mkdir -p bin
flags="-std=c++17 -O3 -ffast-math -mavx2 -mfma -mbmi -mbmi2 -pthread"
# Static runtime libraries make the binary independent of the build prefix.
"${CXX:-g++}" $flags -o bin/kintrawl src/main.cpp -static-libstdc++ -static-libgcc ||
  "${CXX:-g++}" $flags -o bin/kintrawl src/main.cpp
