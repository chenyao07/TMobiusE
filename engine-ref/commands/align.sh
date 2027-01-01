#!/bin/bash
# Short alignment (default 2 epochs): init bytes, loss_sum, UINT8 checkpoint must match train_bin.
# Stops on any mismatch; do not run 76 epochs until this PASSes.
#   E01_GPU=0 commands/align.sh [epochs]
set -euo pipefail
source "$(dirname "$0")/common.sh"
epochs=${1:-2}
need_lib
need_bin
need_data
out=$RESULTS/align_e${epochs}
mkdir -p "$out"
rm -f "$out"/*.bin "$out"/*.log "$out"/*.acc "$out"/RESULT.txt

echo "==== E01 align e=$epochs gpu=$GPU host=$(hostname) $(date -Is) ====" | tee "$out/RUN_INFO.txt"
echo "data=$DATA train_bin=$TRAIN_BIN lib=$LIB python=$PY" | tee -a "$out/RUN_INFO.txt"
[ -f "$E01_ROOT/build/BUILD_INFO.txt" ] && cat "$E01_ROOT/build/BUILD_INFO.txt" >> "$out/RUN_INFO.txt"

echo "---- init bytes (epochs=0) ----"
run_native --epochs 0 --checkpoint "$out/native_init.bin" 2>&1 | tee "$out/native_init.log"
run_ref uint8 --epochs 0 --save_path "$out/uint8_init.bin" --gpu 0 2>&1 | tee "$out/uint8_init.log"
if ! cmp -s "$out/native_init.bin" "$out/uint8_init.bin"; then
  echo "FAIL: init checkpoint bytes differ (stop before short train)" | tee "$out/RESULT.txt"
  exit 1
fi
echo "PASS: init checkpoint identical" | tee -a "$out/RUN_INFO.txt"

echo "---- dedicated UINT8 (train_bin) ----"
run_native --epochs "$epochs" --checkpoint "$out/native.bin" 2>&1 | tee "$out/native.log"

echo "---- reference UINT8 ----"
run_ref uint8 --epochs "$epochs" --save_path "$out/uint8.bin" --gpu 0 2>&1 | tee "$out/uint8.log"

echo "---- reference FP32 (report only; not bit-equal) ----"
run_ref fp32 --epochs "$epochs" --save_path "$out/fp32.bin" --gpu 0 2>&1 | tee "$out/fp32.log"

"$PY" - "$out" "$epochs" <<'EOF' | tee "$out/RESULT.txt"
import filecmp, hashlib, re, sys
from pathlib import Path

out, n = Path(sys.argv[1]), int(sys.argv[2])

def losses(path):
    text = Path(path).read_text()
    return [int(float(m.group(1))) for m in re.finditer(r'^epoch \d+ .*?loss_sum=(\S+)', text, re.M)]

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def init_sha(path):
    m = re.search(r'init_sha256":\s*"([0-9a-f]+)"', Path(path).read_text())
    if m:
        return m.group(1)
    # native log has no init_sha; compare via epoch-0 checkpoint when epochs==0 only.
    return None

native_l = losses(out / 'native.log')
uint8_l = losses(out / 'uint8.log')
fp32_l = losses(out / 'fp32.log')
ok = True

print('loss_sum native:', native_l)
print('loss_sum uint8 :', uint8_l)
print('loss_sum fp32  :', fp32_l)
if native_l != uint8_l or len(native_l) != n:
    print('FAIL: UINT8 loss_sum != dedicated train_bin')
    ok = False
else:
    print('PASS: UINT8 loss_sum matches train_bin for {} epochs'.format(n))

same = filecmp.cmp(out / 'native.bin', out / 'uint8.bin', shallow=False)
print('UINT8 checkpoint == native checkpoint: {}'.format(same))
ok = ok and same
if same:
    print('PASS: checkpoint sha256={}'.format(sha(out / 'native.bin')))
else:
    print('FAIL: checkpoint bytes differ')
    print('  native', sha(out / 'native.bin'))
    print('  uint8 ', sha(out / 'uint8.bin'))

# Init fingerprint from reference config vs native table after 0 epochs is covered by e>=1 table match
# when loss and final table agree; also print ref init sha for the log.
ref_init = None
cfg = re.search(r'E01_REF_CONFIG (\{.*\})', Path(out / 'uint8.log').read_text())
if cfg:
    import json
    ref_init = json.loads(cfg.group(1)).get('init_sha256')
    print('ref init_sha256={}'.format(ref_init))

print('ALIGN ' + ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
EOF
