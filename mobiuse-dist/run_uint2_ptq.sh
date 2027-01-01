#!/usr/bin/env bash
# UINT8 frozen checkpoints -> UINT2 PTQ -> existing UINT8 eval.
# Default: print the plan only. Does not train, does not overwrite frozen files.
# GPU eval starts only with an explicit --eval after cards are idle.
#
#   ./run_uint2_ptq.sh                 # plan (main table)
#   ./run_uint2_ptq.sh --all           # plan (main + extra)
#   ./run_uint2_ptq.sh --quantize      # write results/uint2_ptq/*.u2.bin
#   ./run_uint2_ptq.sh --eval          # eval existing *.u2.bin
set -euo pipefail
cd "$(dirname "$0")"

DATA_ROOT="${DATA_ROOT:-}"
if [[ -z "$DATA_ROOT" ]]; then
  for c in ../../data ../data /home/ltt/local/data; do
    [[ -d "$c/FB15k" ]] && DATA_ROOT=$(cd "$c" && pwd) && break
  done
fi

OUT_DIR="${UINT2_PTQ_DIR:-results/uint2_ptq}"
PYTHON="${PYTHON:-python3}"
GPU1="${UINT2_GPU1:-0}"
GPUS4="${UINT2_GPUS4:-0,1,2,3}"
MODE=plan
SCOPE=main
ONLY_ITEM=""

usage() {
  cat <<'EOF'
usage: ./run_uint2_ptq.sh [--plan] [--quantize] [--eval] [--all] [--item NAME]

Default is --plan: print commands, do not quantize, do not eval.
Main items: fb15k_p1 wn18_p1 w5m_p1 freebase_p4_d256
Extra items (--all): wn18_p4 fb15k_p4 w5m_p4 freebase_p1_d80 freebase_p4_d80
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --plan) MODE=plan ;;
    --quantize) MODE=quantize ;;
    --eval) MODE=eval ;;
    --all) SCOPE=all ;;
    --item)
      shift
      [[ $# -gt 0 ]] || { echo "error: --item needs a name"; exit 1; }
      ONLY_ITEM="$1"
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument $1"; usage; exit 1 ;;
  esac
  shift
done

# name|input|eval_kind|data_subdir|gpus
MAIN_ITEMS=(
  "fb15k_p1|checkpoints/fb_w_k32_h16_s5_p1_e60.bin|eval_bin|FB15k|1"
  "wn18_p1|checkpoints/wn_w06_s3_m200000_e200_seed7.bin|eval_bin|WN18|1"
  "w5m_p1|checkpoints/L29_v2_adv_head_rel32_e20.bin|eval_full_filtered_diag|Wikidata5M|1"
  "freebase_p4_d256|sweeps_fb/fb_p4_d256_e40_host.bin|eval_fb_bin|Freebase|4"
)
EXTRA_ITEMS=(
  "wn18_p4|checkpoints/wn_bernoulli_k16_s5.bin.e350|eval_bin|WN18|1"
  "fb15k_p4|checkpoints/fb_w_k32_h16_s5_d05_p4_e60.bin|eval_bin|FB15k|1"
  "w5m_p4|checkpoints/L35_p4_b2048_hubs5000_e20.bin|eval_full_filtered_diag|Wikidata5M|4"
  "freebase_p1_d80|sweeps_fb/fb_d80_g1_m1250_e40_fast.bin|eval_fb_bin|Freebase|4"
  "freebase_p4_d80|sweeps_fb/fb_d80_g4_b16384_m1250_e40_fast.bin|eval_fb_bin|Freebase|4"
)

ITEMS=("${MAIN_ITEMS[@]}")
if [[ "$SCOPE" == "all" ]]; then
  ITEMS+=("${EXTRA_ITEMS[@]}")
fi

selected=()
for row in "${ITEMS[@]}"; do
  name="${row%%|*}"
  if [[ -n "$ONLY_ITEM" && "$name" != "$ONLY_ITEM" ]]; then
    continue
  fi
  selected+=("$row")
done
if [[ ${#selected[@]} -eq 0 ]]; then
  echo "error: no items selected (check --item / --all)"
  exit 1
fi

u2_path() {
  local src="$1"
  local base
  base=$(basename "$src")
  echo "$OUT_DIR/${base}.u2.bin"
}

eval_cmd() {
  local kind="$1" data_subdir="$2" gpus="$3" ckpt="$4"
  case "$kind" in
    eval_bin)
      echo "CUDA_VISIBLE_DEVICES=$GPU1 ../mobiuse-kernel/eval_bin --data $DATA_ROOT/$data_subdir --checkpoint $ckpt --split test"
      ;;
    eval_full_filtered_diag)
      if [[ "$gpus" == "4" ]]; then
        echo "CUDA_VISIBLE_DEVICES=$GPUS4 ./eval_full_filtered_diag --data $DATA_ROOT/$data_subdir --checkpoint $ckpt --split test --gpus 4 --query-batch 32 --train-entities"
      else
        echo "CUDA_VISIBLE_DEVICES=$GPU1 ./eval_full_filtered_diag --data $DATA_ROOT/$data_subdir --checkpoint $ckpt --split test --gpus 1 --query-batch 32 --train-entities"
      fi
      ;;
    eval_fb_bin)
      echo "CUDA_VISIBLE_DEVICES=$GPUS4 ./eval_fb_bin --data $DATA_ROOT/$data_subdir --checkpoint $ckpt --split test --max-triples 0 --sample-plan eval_plans/fb_eval_seed1_g4.bin"
      ;;
    *) echo "error: unknown eval kind $kind"; exit 1 ;;
  esac
}

print_plan() {
  echo "==== UINT2 PTQ plan (no quantize, no eval) ===="
  echo "DATA_ROOT=${DATA_ROOT:-<unset>}"
  echo "OUT_DIR=$OUT_DIR"
  echo "mode=$MODE scope=$SCOPE"
  local row name src kind data_subdir gpus dst
  for row in "${selected[@]}"; do
    IFS='|' read -r name src kind data_subdir gpus <<<"$row"
    dst=$(u2_path "$src")
    echo
    echo "[$name]"
    echo "  in:  $src"
    echo "  out: $dst"
    echo "  quant: $PYTHON ./quant_uint2.py --in $src --out $dst"
    echo "  eval:  $(eval_cmd "$kind" "$data_subdir" "$gpus" "$dst")"
    echo "  log:   $OUT_DIR/${name}.eval.log"
  done
  echo
  extra=""
  [[ "$SCOPE" == "all" ]] && extra="$extra --all"
  [[ -n "$ONLY_ITEM" ]] && extra="$extra --item $ONLY_ITEM"
  echo "To quantize: ./run_uint2_ptq.sh --quantize$extra"
  echo "To eval:     ./run_uint2_ptq.sh --eval$extra"
}

need_data_root() {
  [[ -n "${DATA_ROOT:-}" ]] || { echo "error: set DATA_ROOT"; exit 1; }
}

need_eval_bins() {
  local row name src kind data_subdir gpus
  for row in "${selected[@]}"; do
    IFS='|' read -r name src kind data_subdir gpus <<<"$row"
    case "$kind" in
      eval_bin) [[ -x ../mobiuse-kernel/eval_bin ]] || { echo "error: missing ../mobiuse-kernel/eval_bin"; exit 1; } ;;
      eval_full_filtered_diag) [[ -x ./eval_full_filtered_diag ]] || { echo "error: missing ./eval_full_filtered_diag"; exit 1; } ;;
      eval_fb_bin) [[ -x ./eval_fb_bin ]] || { echo "error: missing ./eval_fb_bin"; exit 1; } ;;
    esac
  done
}

run_quantize() {
  mkdir -p "$OUT_DIR"
  local row name src kind data_subdir gpus dst
  for row in "${selected[@]}"; do
    IFS='|' read -r name src kind data_subdir gpus <<<"$row"
    dst=$(u2_path "$src")
    [[ -f "$src" ]] || { echo "error: missing $src"; exit 1; }
    echo "==== quantize $name ===="
    "$PYTHON" ./quant_uint2.py --in "$src" --out "$dst" --force
  done
}

run_eval() {
  need_data_root
  need_eval_bins
  mkdir -p "$OUT_DIR"
  local row name src kind data_subdir gpus dst log cmd
  for row in "${selected[@]}"; do
    IFS='|' read -r name src kind data_subdir gpus <<<"$row"
    dst=$(u2_path "$src")
    log="$OUT_DIR/${name}.eval.log"
    [[ -f "$dst" ]] || { echo "error: missing quantized checkpoint $dst"; exit 1; }
    cmd=$(eval_cmd "$kind" "$data_subdir" "$gpus" "$dst")
    echo "==== eval $name start $(date -Is) ====" | tee "$log"
    # shellcheck disable=SC2086
    eval "$cmd" 2>&1 | tee -a "$log"
  done
  write_summary
}

write_summary() {
  local summary="$OUT_DIR/summary.md"
  {
    echo "# UINT2 PTQ vs frozen UINT8"
    echo
    echo "Generated $(date -Is). UINT8 numbers are the frozen main-table Test values."
    echo "UINT4-PTQ numbers are the 2026-12-24 main-table results in results/uint4_ptq/."
    echo
    echo "| item | UINT8 MRR | UINT4-PTQ MRR | UINT2-PTQ MRR |"
    echo "|---|---:|---:|---:|"
    local row name src kind data_subdir gpus log u2
    for row in "${selected[@]}"; do
      IFS='|' read -r name src kind data_subdir gpus <<<"$row"
      log="$OUT_DIR/${name}.eval.log"
      u2=$(extract_mrr "$kind" "$log" || true)
      echo "| $name | $(frozen_mrr "$name") | $(uint4_mrr "$name") | ${u2:-pending} |"
    done
  } >"$summary"
  echo "wrote $summary"
}

frozen_mrr() {
  case "$1" in
    fb15k_p1) echo 0.8088 ;;
    fb15k_p4) echo 0.7910 ;;
    wn18_p1) echo 0.9477 ;;
    wn18_p4) echo 0.9466 ;;
    w5m_p1) echo 0.2976 ;;
    w5m_p4) echo 0.2948 ;;
    freebase_p4_d256) echo "uf 0.8761 / paper 0.7261" ;;
    freebase_p1_d80) echo "uf 0.8813 / paper 0.7220" ;;
    freebase_p4_d80) echo "uf 0.8578 / paper 0.7187" ;;
    *) echo "?" ;;
  esac
}

uint4_mrr() {
  case "$1" in
    fb15k_p1) echo 0.8060 ;;
    wn18_p1) echo 0.9473 ;;
    w5m_p1) echo 0.2878 ;;
    freebase_p4_d256) echo "uf 0.8746 / paper 0.7246" ;;
    *) echo "n/a" ;;
  esac
}

extract_mrr() {
  local kind="$1" log="$2"
  [[ -f "$log" ]] || return 1
  case "$kind" in
    eval_bin)
      awk '/^test_pessimistic / { for (i=1;i<=NF;i++) if ($i ~ /^MRR=/) { sub(/^MRR=/,"",$i); print $i; exit } }' "$log"
      ;;
    eval_full_filtered_diag)
      awk '/tie_rule=pessimistic/ { for (i=1;i<=NF;i++) if ($i ~ /^MRR=/) { sub(/^MRR=/,"",$i); print $i; exit } }' "$log"
      ;;
    eval_fb_bin)
      awk '
        /^uniform_filtered \(/ { for (i=1;i<=NF;i++) if ($i ~ /^MRR=/) { sub(/^MRR=/,"",$i); uf=$i } }
        /^paper \(/ { for (i=1;i<=NF;i++) if ($i ~ /^MRR=/) { sub(/^MRR=/,"",$i); paper=$i } }
        END { if (uf != "" && paper != "") print "uf " uf " / paper " paper }
      ' "$log"
      ;;
  esac
}

case "$MODE" in
  plan) print_plan ;;
  quantize) run_quantize ;;
  eval) run_eval ;;
esac
