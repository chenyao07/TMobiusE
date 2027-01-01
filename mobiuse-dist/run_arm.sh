#!/usr/bin/env bash
# One run of a formal ablation arm (make verify-ablation).
#   run_arm.sh [--log NAME] OUTDIR CKPT -- command...
# Writes OUTDIR/NAME.log (default train), samples per-GPU memory.used with nvidia-smi every 500 ms
# and appends "peak_gpu_mem_mib max=... per_gpu=..." to the log; hashes CKPT into OUTDIR/model.sha256
# (CKPT "-" = none). Skips when OUTDIR/.done_NAME exists unless ABL_RERUN=1.
# ABL_KEEP_CKPT=0 deletes CKPT (and CKPT.e*) after hashing. memory.used covers every process on the
# GPU, so peaks are only meaningful on otherwise idle cards.
set -uo pipefail

name=train
if [ "${1:-}" = --log ]; then
    name=$2
    shift 2
fi
out=$1
ckpt=$2
shift 2
[ "${1:-}" = -- ] && shift

done_mark=$out/.done_$name
if [ -f "$done_mark" ] && [ "${ABL_RERUN:-0}" != 1 ]; then
    echo "==== skip $out/$name.log (done; ABL_RERUN=1 to rerun)"
    exit 0
fi
mkdir -p "$out"
rm -f "$done_mark"
log=$out/$name.log
mem=$out/gpu_mem_$name.csv
{
    echo "==== $name start $(date -Is) host=$(hostname)"
    echo "cmd: $*"
} | tee "$log"

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 500 > "$mem" 2>/dev/null &
smi=$!
"$@" 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}
kill "$smi" 2>/dev/null
wait "$smi" 2>/dev/null

awk -F', *' '{ if (!($1 in peak) || $2 + 0 > peak[$1]) peak[$1] = $2 + 0 }
    END {
        n = 0; max = 0; list = ""
        for (g in peak) idx[n++] = g + 0
        for (i = 0; i < n; ++i) for (j = i + 1; j < n; ++j) if (idx[j] < idx[i]) { t = idx[i]; idx[i] = idx[j]; idx[j] = t }
        for (i = 0; i < n; ++i) { v = peak[idx[i]]; list = list (i ? "," : "") v; if (v > max) max = v }
        if (n) printf "peak_gpu_mem_mib max=%d per_gpu=%s\n", max, list
    }' "$mem" | tee -a "$log"
echo "==== $name end $(date -Is) rc=$rc" | tee -a "$log"
[ "$rc" = 0 ] || exit "$rc"

if [ "$ckpt" != - ]; then
    [ -f "$ckpt" ] || { echo "checkpoint $ckpt missing" | tee -a "$log"; exit 1; }
    sha256sum "$ckpt" | awk '{print $1}' > "$out/model.sha256"
    if [ "${ABL_KEEP_CKPT:-1}" = 0 ]; then
        rm -f "$ckpt" "$ckpt".e*
    fi
fi
touch "$done_mark"
