#!/usr/bin/env bash
# Orchestrate reproduce-all / reproduce-quick. RESUME=1 reuses completed stages.
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-all}"
RESUME="${RESUME:-0}"
RETRAIN="${RETRAIN:-0}"
RUN_DIR="${RUN_DIR:-results/repro}"
MANIFEST="$RUN_DIR/manifest.json"
mkdir -p "$RUN_DIR/logs"

mark() {
  local stage="$1" status="$2"
  python3 - "$MANIFEST" "$stage" "$status" <<'PY'
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1])
data = json.loads(p.read_text()) if p.is_file() else {"stages": {}}
data.setdefault("stages", {})[sys.argv[2]] = {"status": sys.argv[3], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
p.write_text(json.dumps(data, indent=2) + "\n")
PY
}

done_ok() {
  local stage="$1"
  [[ "$RESUME" = 1 ]] || return 1
  python3 - "$MANIFEST" "$stage" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file():
    raise SystemExit(1)
data = json.loads(p.read_text())
st = data.get("stages", {}).get(sys.argv[2], {})
raise SystemExit(0 if st.get("status") == "ok" else 1)
PY
}

run_stage() {
  local stage="$1"
  shift
  if done_ok "$stage"; then
    echo "==== resume skip $stage ===="
    return 0
  fi
  echo "==== $stage start $(date -Is) ===="
  mark "$stage" running
  if "$@"; then
    mark "$stage" ok
  else
    mark "$stage" fail
    return 1
  fi
}

if [[ "$MODE" = quick ]]; then
  run_stage doctor ./doctor.sh
  run_stage fetch-fb15k env DATA_ROOT="${DATA_ROOT}" ./fetch_data.sh fb15k
  run_stage build make
  run_stage smoke-fb15k make smoke
  run_stage quality-fb15k make quality-fb15k_p1 quality-fb15k_p4
  run_stage ptq-fb15k bash -lc './run_uint4_ptq.sh --item fb15k_p1 --run && ./run_uint4_ptq.sh --all --item fb15k_p4 --run && ./run_uint2_ptq.sh --item fb15k_p1 --quantize && ./run_uint2_ptq.sh --item fb15k_p1 --eval && ./run_uint2_ptq.sh --all --item fb15k_p4 --quantize && ./run_uint2_ptq.sh --all --item fb15k_p4 --eval'
  run_stage report make report
  echo "reproduce-quick OK"
  exit 0
fi

run_stage doctor ./doctor.sh
run_stage partitions python3 check_data.py --root "${DATA_ROOT}" --dist "$(pwd)" --what partitions
run_stage fetch-data env DATA_ROOT="${DATA_ROOT}" ./fetch_data.sh all
run_stage build make
run_stage smoke make smoke
run_stage engine-python python3 -c 'import torch,numpy'
if [[ "$RETRAIN" = 1 ]]; then
  run_stage verify-all make verify-all RETRAIN=1
else
  run_stage verify-all make verify-all
fi
run_stage report make report
echo "reproduce-all OK"
