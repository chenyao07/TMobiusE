#!/usr/bin/env python3
"""Check §8.17 data, partition, sample-plan, and OMP-places hashes. Exit 1 on mismatch."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REF = REPO / "reference" / "frozen_checksums.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_lines(path: Path) -> int:
    n = 0
    with path.open("rb") as f:
        for _ in f:
            n += 1
    return n


def fail(msg: str) -> None:
    print("FAIL:", msg, file=sys.stderr)
    raise SystemExit(1)


def check_file(path: Path, spec: dict, label: str) -> None:
    if not path.is_file():
        fail(f"missing {label}: {path}")
    size = path.stat().st_size
    if "bytes" in spec and size != spec["bytes"]:
        fail(f"{label} bytes {size} != {spec['bytes']}: {path}")
    if spec.get("sha256"):
        got = sha256(path)
        if got != spec["sha256"]:
            fail(f"{label} sha256 {got} != {spec['sha256']}: {path}")
    if spec.get("md5"):
        got = md5(path)
        if got != spec["md5"]:
            fail(f"{label} md5 {got} != {spec['md5']}: {path}")
    if spec.get("magic"):
        magic = path.read_bytes()[:8]
        if magic != spec["magic"].encode("ascii"):
            fail(f"{label} magic {magic!r} != {spec['magic']}: {path}")
    if spec.get("lines") is not None:
        n = count_lines(path)
        if n != spec["lines"]:
            fail(f"{label} lines {n} != {spec['lines']}: {path}")
    print(f"OK {label} {path}")


def check_partition_shape(path: Path, n_ent: int, n_parts: int, label: str) -> None:
    vals = path.read_text().split()
    if len(vals) != n_ent:
        fail(f"{label} entities {len(vals)} != {n_ent}: {path}")
    parts = {int(x) for x in vals}
    if parts != set(range(n_parts)):
        fail(f"{label} parts {sorted(parts)} != 0..{n_parts - 1}: {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="DATA_ROOT")
    ap.add_argument("--dist", type=Path, default=HERE)
    ap.add_argument("--what", choices=("all", "data", "partitions"), default="all")
    ap.add_argument("--only", choices=("all", "fb15k", "wn18", "wikidata5m", "freebase"), default="all")
    args = ap.parse_args()
    spec = json.loads(REF.read_text())
    dist = args.dist
    root = args.root

    if args.what in ("all", "partitions"):
        for rel, item in spec["partitions"].items():
            path = dist / rel
            check_file(path, item, rel)
            if "entities" in item:
                n_parts = item.get("parts", 1)
                if rel.endswith("_P2.txt"):
                    n_parts = 2
                elif rel.endswith("_P4.txt") or "P4" in Path(rel).name:
                    n_parts = item.get("parts", 4)
                check_partition_shape(path, item["entities"], n_parts, rel)
        check_file(dist / "eval_plans/fb_eval_seed1_g4.bin", spec["sample_plan"], "sample_plan")
        check_file(dist / "config/omp_places_fb.txt", spec["omp_places"], "omp_places")

    if args.what in ("all", "data"):
        prefixes = {
            "fb15k": ("FB15k/", "FB15k_weighted/"),
            "wn18": ("WN18/",),
            "wikidata5m": ("Wikidata5M/",),
            "freebase": ("Freebase/",),
        }
        for rel, item in spec["data"].items():
            if args.only != "all" and not rel.startswith(prefixes[args.only]):
                continue
            path = root / rel
            if rel.startswith("Wikidata5M/raw/") and not path.is_file() and (root / "Wikidata5M/train.bin").is_file():
                print(f"SKIP {rel} (raw absent; Wikidata5M bins present)")
                continue
            check_file(path, item, rel)
        if args.only in ("all", "freebase"):
            meta = (root / "Freebase/meta.txt").read_text().strip()
            if meta != spec["freebase_meta"]:
                fail(f"Freebase meta {meta!r} != {spec['freebase_meta']!r}")
        if args.only in ("all", "wikidata5m"):
            w5m_meta = root / "Wikidata5M/meta.txt"
            if w5m_meta.is_file():
                got = w5m_meta.read_text().strip()
                if got != spec["w5m_meta"]:
                    fail(f"Wikidata5M meta {got!r} != {spec['w5m_meta']!r}")
        print("OK data hashes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
