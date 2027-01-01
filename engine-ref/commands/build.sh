#!/bin/bash
# Build the bern candidate-stream library into engine-ref/build.
# Sequence depends on libstdc++ distributions; must match production train_bin's g++.
set -euo pipefail
source "$(dirname "$0")/common.sh"
version=$(g++ --version | head -1)
if [ "$version" != "$GXX_EXPECTED" ]; then
  die "g++ is '$version', expected '$GXX_EXPECTED' (bern 抽样依赖 libstdc++ 分布，须与编 train_bin 的 g++ 一致). 本机若只有 11.4：到 sxmb（已有 11.5）执行 make build，共享盘上的 build/librefstream.so 可直接在本机 make align / make e01"
fi
mkdir -p "$E01_ROOT/build"
src=$E01_ROOT/csrc/stream.cpp
tmp=$LIB.tmp
g++ -O2 -std=c++17 -fPIC -Wall -Wextra -shared -o "$tmp" "$src"
mv "$tmp" "$LIB"
{
  echo "built=$(date -Is) host=$(hostname)"
  echo "gxx=$version"
  echo "note=libstdc++ distributions must match production train_bin"
  echo "source_sha256=$(sha256sum "$src" | cut -d' ' -f1)"
  echo "lib_sha256=$(sha256sum "$LIB" | cut -d' ' -f1)"
} | tee "$E01_ROOT/build/BUILD_INFO.txt"
echo "built $LIB"
