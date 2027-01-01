#!/bin/bash
# Formal E01: after align PASS, run three arms serially on one exclusive GPU for 76 epochs.
# Timing = sum of per-epoch train times (excludes save/eval). Eval uses eval_bin (UINT8) /
# eval_ref.py (FP32), tie_rule=average.
#   E01_GPU=0 commands/run_e01.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
EPOCHS=76
need_lib
need_bin
need_data
[ -x "$EVAL_BIN" ] || die "missing $EVAL_BIN"
align_ok=$RESULTS/align_e2/RESULT.txt
if [ ! -f "$align_ok" ] || ! grep -q 'ALIGN PASS' "$align_ok"; then
  die "short align not PASS yet (run commands/align.sh 2 first; see $align_ok)"
fi
out=$RESULTS/e76
mkdir -p "$out"
rm -f "$out"/*.bin "$out"/*.log "$out"/*.acc "$out"/eval_*.log

echo "==== E01 formal e=$EPOCHS gpu=$GPU host=$(hostname) $(date -Is) ====" | tee "$out/RUN_INFO.txt"
cat "$E01_ROOT/build/BUILD_INFO.txt" >> "$out/RUN_INFO.txt" 2>/dev/null || true

echo "---- dedicated UINT8 ----"
run_native --epochs "$EPOCHS" --checkpoint "$out/native.bin" 2>&1 | tee "$out/native.log"
echo "---- reference UINT8 ----"
run_ref uint8 --epochs "$EPOCHS" --save_path "$out/uint8.bin" --gpu 0 2>&1 | tee "$out/uint8.log"
echo "---- reference FP32 ----"
run_ref fp32 --epochs "$EPOCHS" --save_path "$out/fp32.bin" --gpu 0 2>&1 | tee "$out/fp32.log"

echo "---- eval Test (tie_rule=average) ----"
# UINT8 arms: production eval_bin
CUDA_VISIBLE_DEVICES=$GPU "$EVAL_BIN" --data "$DATA" --checkpoint "$out/native.bin" --split test \
  2>&1 | tee "$out/eval_native.log"
CUDA_VISIBLE_DEVICES=$GPU "$EVAL_BIN" --data "$DATA" --checkpoint "$out/uint8.bin" --split test \
  2>&1 | tee "$out/eval_uint8.log"
# FP32: generic tensor evaluator
"$PY" "$E01_ROOT/eval_ref.py" --checkpoint "$out/fp32.bin" --data_path "$DATA" --split test --gpu 0 \
  --tag e76_fp32 2>&1 | tee "$out/eval_fp32.log"

"$PY" - "$out" <<'EOF' | tee "$out/SUMMARY.txt"
import re, sys
from pathlib import Path
out = Path(sys.argv[1])

def train_sec(path):
    m = re.search(r'train_total_time_sec=([0-9.]+)', Path(path).read_text())
    return float(m.group(1)) if m else None

def peak_mib(path):
    text = Path(path).read_text()
    m = re.search(r'"peak_allocated_mib":\s*([0-9.]+|null)', text)
    if m and m.group(1) != 'null':
        return float(m.group(1))
    # native: nvidia-smi style not in log; leave None
    return None

def mrr_eval_bin(path):
    # eval_bin prints MRR=...
    text = Path(path).read_text()
    m = re.search(r'\bMRR=([0-9.]+)', text)
    return float(m.group(1)) if m else None

def mrr_ref(path):
    text = Path(path).read_text()
    m = re.search(r'tie_rule=average MR=.*? MRR=([0-9.]+)', text)
    return float(m.group(1)) if m else None

rows = [
    ('dedicated_uint8', 'native.log', 'eval_native.log', mrr_eval_bin),
    ('ref_uint8', 'uint8.log', 'eval_uint8.log', mrr_eval_bin),
    ('ref_fp32', 'fp32.log', 'eval_fp32.log', mrr_ref),
]
print('arm\ttrain_sec\tpeak_alloc_MiB\tTest_MRR_avg')
for name, train, ev, fn in rows:
    print('{}\t{}\t{}\t{}'.format(
        name, train_sec(out / train), peak_mib(out / train), fn(out / ev)))
print('NOTE: compare UINT8 loss_sum/checkpoint to dedicated; FP32 MRR may differ by ~1e-4')
EOF
echo "E01 formal done: $out"
