#!/usr/bin/env bash
# e=3 memory shorts for make verify-memory-main. Writes results/memory_main.
set -euo pipefail
cd "$(dirname "$0")"

DATA_ROOT="${DATA_ROOT:-$(python3 -c 'import os; print(os.path.realpath("../../data") if os.path.isdir("../../data") else os.path.realpath("../data"))')}"
export PATH="/usr/local/cuda/bin${PATH:+:$PATH}"
export LD_LIBRARY_PATH="${NCCL_LIBDIR:+$NCCL_LIBDIR:}${LD_LIBRARY_PATH:-}"

OUT="${MEM_OUT:-results/memory_main}"
E_SHORT="${E_SHORT:-3}"
ARM=./run_arm.sh
mkdir -p "$OUT"

die() { echo "error: $*" >&2; exit 1; }
[ -x ./train_bin ] || die "missing ./train_bin"
[ -x ./build/fb/train_bin_fb ] || die "missing ./build/fb/train_bin_fb"
[ -x ./run_arm.sh ] || die "missing ./run_arm.sh"
[ -f config/omp_places_fb.txt ] || die "missing config/omp_places_fb.txt"

export CUDA_VISIBLE_DEVICES=0
$ARM "$OUT/fb15k_p1" - -- ./train_bin --data "$DATA_ROOT/FB15k_weighted" --gpus 1 \
  --num-rings 5120 --neg-mode shared --neg-sample-size 32 --batch-size 1024 \
  --margin 60000 --lr-shift 5 --max-step 0 --filter --deg-neg 0.5 --hard 16 \
  --epochs "$E_SHORT" --seed 1 --checkpoint /tmp/mem_fb15k_p1.bin

$ARM "$OUT/wn18_p1_w06" - -- ./train_bin --data "$DATA_ROOT/WN18" --gpus 1 \
  --epochs "$E_SHORT" --seed 1 --num-rings 5120 --neg-mode independent --neg-sample-size 2 \
  --batch-size 1536 --lr-shift 3 --max-step 8 --margin 200000 --filter \
  --checkpoint /tmp/mem_wn18_p1.bin

$ARM "$OUT/w5m_p1" - -- ./train_bin --data "$DATA_ROOT/Wikidata5M" --gpus 1 \
  --partition partitions/Wikidata5M_P1.txt --epochs "$E_SHORT" --neg-mode independent \
  --num-rings 512 --neg-sample-size 64 --batch-size 8192 --margin 10000 \
  --lr-shift 5 --rel-lr-shift 7 --max-step 8 --init-spread 64 --deg-neg 0 --seed 11 \
  --adv-cand 64 --adv-uniform 0 --adv-temp 3200 --adv-with-replace --adv-head-rel 32 \
  --checkpoint /tmp/mem_w5m_p1.bin

$ARM "$OUT/freebase_p1_d80" - -- \
  env OMP_PROC_BIND=close OMP_PLACES="$(cat config/omp_places_fb.txt)" \
  ./build/fb/train_bin_fb --data "$DATA_ROOT/Freebase" --gpus 1 \
  --num-rings 40 --margin 1250 --batch-size 16384 --neg-sample-size 128 \
  --lr-shift 5 --max-step 8 --init-spread 32 --deg-neg 1.0 --seed 1 --epochs "$E_SHORT" \
  --checkpoint /tmp/mem_fb_p1_d80.bin

export CUDA_VISIBLE_DEVICES=0,1,2,3
$ARM "$OUT/fb15k_p4" - -- ./train_bin --data "$DATA_ROOT/FB15k_weighted" --gpus 4 \
  --partition partitions/FB15k_P4.txt \
  --num-rings 5120 --neg-mode shared --neg-sample-size 32 --batch-size 1024 \
  --margin 60000 --lr-shift 5 --max-step 0 --filter --deg-neg 0.5 --hard 16 \
  --epochs "$E_SHORT" --seed 1 --checkpoint /tmp/mem_fb15k_p4.bin

$ARM "$OUT/wn18_p4_w06" - -- ./train_bin --data "$DATA_ROOT/WN18" --gpus 4 \
  --partition partitions/WN18_P4.txt \
  --epochs "$E_SHORT" --seed 1 --num-rings 5120 --neg-mode independent --neg-sample-size 2 \
  --batch-size 1536 --lr-shift 3 --max-step 8 --margin 200000 --filter \
  --checkpoint /tmp/mem_wn18_p4.bin

$ARM "$OUT/w5m_p4_b8192" - -- ./train_bin --data "$DATA_ROOT/Wikidata5M" --gpus 4 \
  --partition partitions/Wikidata5M_P4.txt --epochs "$E_SHORT" --neg-mode independent \
  --num-rings 512 --neg-sample-size 64 --batch-size 8192 --margin 10000 \
  --lr-shift 5 --rel-lr-shift 7 --max-step 8 --init-spread 64 --deg-neg 0 --seed 11 \
  --adv-cand 64 --adv-uniform 0 --adv-temp 3200 --adv-with-replace --adv-head-rel 32 \
  --rel-sumgrad --shared-hubs 5000 \
  --checkpoint /tmp/mem_w5m_p4_b8192.bin

$ARM "$OUT/freebase_p4_d80" - -- \
  env OMP_PROC_BIND=close OMP_PLACES="$(cat config/omp_places_fb.txt)" \
  ./build/fb/train_bin_fb --data "$DATA_ROOT/Freebase" --gpus 4 \
  --partition partitions/Freebase_P4.txt \
  --num-rings 40 --margin 1250 --batch-size 16384 --neg-sample-size 128 \
  --lr-shift 5 --max-step 8 --init-spread 32 --deg-neg 1.0 --seed 1 --epochs "$E_SHORT" \
  --checkpoint /tmp/mem_fb_p4_d80.bin

$ARM "$OUT/freebase_p4_d256_e3" - -- \
  env OMP_PROC_BIND=close OMP_PLACES="$(cat config/omp_places_fb.txt)" \
  ./build/fb/train_bin_fb --data "$DATA_ROOT/Freebase" --gpus 4 \
  --partition partitions/Freebase_P4.txt \
  --num-rings 128 --margin 4000 --batch-size 16384 --neg-sample-size 128 \
  --lr-shift 5 --max-step 8 --init-spread 32 --deg-neg 1.0 --seed 1 --epochs "$E_SHORT" \
  --checkpoint /tmp/mem_fb_p4_d256.bin

echo "==== mem peaks ===="
grep -n "peak_gpu_mem_mib" "$OUT"/*/train.log
echo "verify-memory-main OK"
