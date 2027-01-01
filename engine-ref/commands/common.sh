# E01 shared settings. Sourced by other commands; does nothing by itself.
E01_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
V2_ROOT="$(cd "$E01_ROOT/.." && pwd)"
DIST="$V2_ROOT/mobiuse-dist"
KERNEL="$V2_ROOT/mobiuse-kernel"
LIB="$E01_ROOT/build/librefstream.so"
# Data: E01_DATA, or DATA_ROOT/FB15k, or ../../data/FB15k then ../data/FB15k relative to repo.
_DATA_ROOT="${DATA_ROOT:-}"
if [ -z "$_DATA_ROOT" ]; then
  for _cand in "$V2_ROOT/../data" "$V2_ROOT/data"; do
    if [ -d "$_cand" ]; then _DATA_ROOT="$_cand"; break; fi
  done
fi
_DATA_ROOT="${_DATA_ROOT:-$V2_ROOT/../data}"
DATA="${E01_DATA:-$_DATA_ROOT/FB15k}"
TRAIN_BIN="${E01_TRAIN_BIN:-$DIST/train_bin}"
EVAL_BIN="${E01_EVAL_BIN:-$KERNEL/eval_bin}"
PART="$DIST/partitions/FB15k_P1.txt"
RESULTS="$E01_ROOT/results"
# Prefer a torch+CUDA python; fall back to PATH python3 (override with E01_PYTHON).
if [ -n "${E01_PYTHON:-}" ]; then
  PY=$E01_PYTHON
elif python3 -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
  PY=python3
else
  PY=python3
fi
# Same g++ as production train_bin (libstdc++ distributions). Override with E01_GXX_EXPECTED if needed.
GXX_EXPECTED="${E01_GXX_EXPECTED:-g++ (Ubuntu 11.5.0-10ubuntu1~20~ppa3) 11.5.0}"
GPU="${E01_GPU:-0}"

# Dedicated UINT8 arm (production train_bin) — Task E01 hyper-parameters.
NATIVE_ARGS=(--data "$DATA" --gpus 1 --partition "$PART"
  --neg-mode bern --neg-sample-size 5 --batch-size 1024 --num-rings 5120
  --margin 75000 --k 1 --lr-shift 3 --max-step 0 --init-spread 0 --seed 1 --filter)
# Reference FP32 / UINT8 — same hyper-parameters.
REF_ARGS=(--hidden_dim 10240 --bern 5 --batch_size 1024 --margin 75000 --k 1 --lr_shift 3
  --max_step 0 --filter --init_spread 0 --seed 1 --stream_lib "$LIB")

# NCCL for production train_bin (single-GPU still links it). NCCL_LIBDIR / NCCL_HOME override.
_nccl_ok=
if [ -n "${NCCL_LIBDIR:-}" ] && { [ -e "$NCCL_LIBDIR/libnccl.so.2" ] || [ -e "$NCCL_LIBDIR/libnccl.so" ]; }; then
  export LD_LIBRARY_PATH="$NCCL_LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  _nccl_ok=1
elif [ -n "${NCCL_HOME:-}" ] && { [ -e "$NCCL_HOME/lib/libnccl.so.2" ] || [ -e "$NCCL_HOME/lib/libnccl.so" ]; }; then
  export LD_LIBRARY_PATH="$NCCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  _nccl_ok=1
fi
if [ -z "$_nccl_ok" ]; then
  _py_nccl=$("$PY" -c 'import pathlib,site
for p in list(site.getsitepackages())+[site.getusersitepackages()]:
  lib=pathlib.Path(p)/"nvidia/nccl/lib"
  if (lib/"libnccl.so.2").exists() or (lib/"libnccl.so").exists():
    print(lib); break' 2>/dev/null || true)
  for _nccl in $_py_nccl /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu; do
    if [ -n "$_nccl" ] && { [ -e "$_nccl/libnccl.so.2" ] || [ -e "$_nccl/libnccl.so" ]; }; then
      export LD_LIBRARY_PATH="$_nccl${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      break
    fi
  done
fi
export PATH="/usr/local/cuda/bin${PATH:+:$PATH}"
export PYTHONPATH=$E01_ROOT PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

die() { echo "E01 refused: $*" >&2; exit 3; }

run_native() {
  # $@ = extra train_bin args after NATIVE_ARGS
  "$TRAIN_BIN" "${NATIVE_ARGS[@]}" "$@"
}

run_ref() {
  # $1=engine fp32|uint8; remaining = extra train_ref args
  local engine=$1; shift
  "$PY" "$E01_ROOT/train_ref.py" --engine "$engine" --data_path "$DATA" "${REF_ARGS[@]}" "$@"
}

need_lib() { [ -f "$LIB" ] || die "missing $LIB (run commands/build.sh)"; }
need_bin() { [ -x "$TRAIN_BIN" ] || die "missing $TRAIN_BIN"; }
need_data() {
  [ -f "$DATA/train.txt" ] || die "missing $DATA/train.txt"
  [ -f "$PART" ] || die "missing $PART"
}
