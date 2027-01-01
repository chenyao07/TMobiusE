#!/usr/bin/env bash
# Environment preflight for make doctor. Does not train.
set -euo pipefail
cd "$(dirname "$0")"

fail=0
note() { echo "$*"; }
bad() { echo "FAIL: $*" >&2; fail=1; }

DATA_ROOT="${DATA_ROOT:-}"
if [[ -z "$DATA_ROOT" ]]; then
  for c in ../../data ../data; do
    [[ -d "$c" ]] && DATA_ROOT=$(cd "$c" && pwd) && break
  done
fi

note "==== doctor host=$(hostname) date=$(date -Is) ===="
uname -s | grep -qx Linux || bad "need Linux"
uname -m | grep -qx x86_64 || bad "need x86_64"

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
  ngpu=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
  [[ "$ngpu" -ge 4 ]] || bad "need 4 GPUs, found $ngpu"
  nvidia-smi topo -p2p r 2>/dev/null || nvidia-smi topo -m || true
else
  bad "nvidia-smi missing"
fi

if [[ -x /usr/local/cuda/bin/nvcc ]]; then
  /usr/local/cuda/bin/nvcc --version | tail -1
else
  bad "nvcc missing at /usr/local/cuda/bin/nvcc"
fi

nccl_ok=0
for d in /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64 \
         "$HOME/.local/lib/python3.8/site-packages/nvidia/nccl/lib" \
         "$HOME/.local/lib/python3.12/site-packages/nvidia/nccl/lib"; do
  if [[ -e "$d/libnccl.so.2" || -e "$d/libnccl.so" ]]; then
    note "NCCL $d"
    nccl_ok=1
    break
  fi
done
[[ "$nccl_ok" = 1 ]] || bad "libnccl.so.2 not found"

command -v g++ >/dev/null || bad "g++ missing"
g++ --version | head -1
command -v git-lfs >/dev/null || git lfs version >/dev/null 2>&1 || bad "git-lfs missing"

note "cpu_threads=$(nproc)"
free -g | awk '/Mem:/{print "mem_gb="$2}'
df -h . /tmp | awk 'NR==1 || /\/$|\/tmp/'

FB_PLACES="${FB_PLACES:-config/omp_places_fb.txt}"
if [[ -f "$FB_PLACES" ]]; then
  python3 - "$FB_PLACES" <<'PY'
import hashlib, sys
p = sys.argv[1]
b = open(p, "rb").read()
print("FB_PLACES bytes=%d sha256=%s" % (len(b), hashlib.sha256(b).hexdigest()))
if len(b) != 310 or hashlib.sha256(b).hexdigest() != "c5387437915243cb0c065b791da56a5b1b461ae72850d8055778ddb43684f855":
    raise SystemExit("FB_PLACES hash mismatch")
PY
else
  bad "missing $FB_PLACES"
fi

python3 -c 'import torch,numpy' 2>/dev/null && note "python3 torch/numpy OK" || bad "python3 cannot import torch,numpy (needed for E01)"

if [[ -n "$DATA_ROOT" ]]; then
  note "DATA_ROOT=$DATA_ROOT"
else
  note "WARN DATA_ROOT unset"
fi

if [[ "$fail" -ne 0 ]]; then
  echo "doctor FAIL"
  exit 1
fi
echo "doctor OK"
