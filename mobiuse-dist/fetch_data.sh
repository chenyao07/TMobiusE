#!/usr/bin/env bash
# Download missing datasets, run frozen prep, then check §8.7 counts and §8.17 hashes.
set -euo pipefail
cd "$(dirname "$0")"

DATA_ROOT="${DATA_ROOT:?DATA_ROOT is required}"
PYTHON="${PYTHON:-python3}"
ONLY="${1:-all}"

need() { [[ -s "$1" ]]; }

download() {
  local url="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  echo "download $url -> $dest"
  if command -v curl >/dev/null; then
    curl -L --fail --retry 3 -o "$dest" "$url"
  else
    wget -O "$dest" "$url"
  fi
}

fetch_fb15k() {
  local d="$DATA_ROOT/FB15k"
  mkdir -p "$d"
  local base="https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding/raw/master/data/FB15k"
  for s in train valid test; do
    need "$d/$s.txt" || download "$base/$s.txt" "$d/$s.txt"
  done
  if ! need "$DATA_ROOT/FB15k_weighted/train.txt"; then
    "$PYTHON" prep_train_weighted.py --src "$d" --out "$DATA_ROOT/FB15k_weighted" --seed 1
  fi
}

fetch_wn18() {
  local d="$DATA_ROOT/WN18"
  mkdir -p "$d"
  local base="https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding/raw/master/data/wn18"
  for s in train valid test; do
    need "$d/$s.txt" || download "$base/$s.txt" "$d/$s.txt"
  done
}

fetch_w5m() {
  local d="$DATA_ROOT/Wikidata5M"
  mkdir -p "$d/raw"
  if ! need "$d/train.bin"; then
    local tar="$d/wikidata5m_transductive.tar.gz"
    need "$tar" || download "https://zenodo.org/records/5546383/files/wikidata5m_transductive.tar.gz?download=1" "$tar"
    tar -tzf "$tar" >/dev/null
    tar -xzf "$tar" -C "$d/raw"
    "$PYTHON" prep_wikidata5m.py --raw "$d/raw" --out "$d"
  fi
}

fetch_freebase() {
  local d="$DATA_ROOT/Freebase"
  mkdir -p "$d/raw"
  if ! need "$d/train.bin"; then
    local zip="$d/Freebase.zip"
    need "$zip" || download "https://thunlp.oss-cn-qingdao.aliyuncs.com/openke/Freebase.zip" "$zip"
    unzip -n "$zip" -d "$d/raw"
    "$PYTHON" prep_freebase.py --raw "$d/raw" --out "$d" --seed 0
  fi
}

case "$ONLY" in
  all) fetch_fb15k; fetch_wn18; fetch_w5m; fetch_freebase ;;
  fb15k) fetch_fb15k ;;
  wn18) fetch_wn18 ;;
  wikidata5m) fetch_w5m ;;
  freebase) fetch_freebase ;;
  *) echo "usage: $0 [all|fb15k|wn18|wikidata5m|freebase]" >&2; exit 2 ;;
esac

"$PYTHON" check_data.py --root "$DATA_ROOT" --dist "$(pwd)" --what data --only "$ONLY"
echo "fetch-data OK"
