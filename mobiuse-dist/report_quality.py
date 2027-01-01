#!/usr/bin/env python3
"""Summarize make verify-quality against paper-protocol frozen snapshots.

Usage: report_quality.py --dir results/quality --item NAME ORIGINAL_TRAIN_LOG [--item ...]
Reads DIR/NAME.test.log. Formal rows:
  FB15k / WN18: test_pessimistic
  Wikidata5M: test tie_rule=pessimistic (train-entity)
  Freebase: uniform_filtered and paper (dist <= pos)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

METRIC = r"MR=([\d.]+) MRR=([\d.]+) HIT@10=([\d.]+) HIT@3=([\d.]+) HIT@1=([\d.]+)"
METRIC_FB = r"MR=([\d.]+) MRR=([\d.]+) HIT@1=([\d.]+) HIT@3=([\d.]+) HIT@10=([\d.]+)"
PROTOCOLS = {
    "filtered_pessimistic": (re.compile(r"^test_pessimistic " + METRIC, re.M), False),
    "w5m_pessimistic": (re.compile(r"^test tie_rule=pessimistic " + METRIC, re.M), False),
    "uniform_filtered": (re.compile(r"^uniform_filtered \(.*?\): " + METRIC_FB, re.M), True),
    "paper": (re.compile(r"^paper \(.*?\): " + METRIC_FB, re.M), True),
}
TRAIN_RE = re.compile(r"train_total_time_sec=([\d.]+)")
FALLBACK = {
    "fb15k_p1": Path("sweeps/T38_fb15k_p1.train.log"),
    "fb15k_p4": Path("sweeps/T38_fb15k_p4.train.log"),
    "wn18_p1": Path("sweeps/wn_w06_seed7.train.log"),
    "wn18_p1_seed1": Path("sweeps/T38_wn18_p1.train.log"),
    "wn18_p4": Path("sweeps/T38_wn18_p4_bern_e350.train.log"),
    "w5m_p1": Path("sweeps/L36_p1_e20.train.log"),
    "w5m_p4": Path("sweeps/L35_p4_b2048_hubs5000_e20.train.log"),
    "w5m_p4_b8192": Path("sweeps/L35_p4_b8192_hubs5000_e20.train.log"),
    "freebase_p4_d256": Path("sweeps/T38_freebase_p4_d256.train.log"),
    "freebase_p1_d80": Path("sweeps_fb/fb_d80_g1_m1250_e40_host.train.log"),
    "freebase_p4_d80": Path("sweeps_fb/fb_d80_g4_b16384_m1250_e40_host.train.log"),
}

# Snapshot tuples: (MR, MRR, H1, H3, H10) from cangku.md §8.5 / frozen eval logs.
FROZEN = {
    "fb15k_p1": {"filtered_pessimistic": (86.33, 0.8088, 0.7641, 0.8390, 0.8854)},
    "fb15k_p4": {"filtered_pessimistic": (114.19, 0.7910, 0.7482, 0.8195, 0.8637)},
    "wn18_p1": {"filtered_pessimistic": (466.57, 0.9477, 0.9439, 0.9497, 0.9549)},
    "wn18_p1_seed1": {"filtered_pessimistic": (464.62, 0.9475, 0.9433, 0.9501, 0.9550)},
    "wn18_p4": {"filtered_pessimistic": (617.67, 0.9466, 0.9430, 0.9485, 0.9529)},
    "w5m_p1": {"w5m_pessimistic": (96046.639, 0.2976, 0.2555, 0.3191, 0.3708)},
    "w5m_p4": {"w5m_pessimistic": (108196.061, 0.2948, 0.2481, 0.3212, 0.3767)},
    "w5m_p4_b8192": {"w5m_pessimistic": (100703.984, 0.2854, 0.2395, 0.3089, 0.3657)},
    "freebase_p4_d256": {
        "uniform_filtered": (15.540, 0.8761, 0.8534, 0.8870, 0.9195),
        "paper": (32.558, 0.7261, 0.6763, 0.7451, 0.8291),
    },
    "freebase_p1_d80": {
        "uniform_filtered": (8.543, 0.8813, 0.8541, 0.8949, 0.9357),
        "paper": (20.350, 0.7220, 0.6686, 0.7433, 0.8308),
    },
    "freebase_p4_d80": {
        "uniform_filtered": (17.882, 0.8578, 0.8316, 0.8707, 0.9078),
        "paper": (36.786, 0.7187, 0.6674, 0.7391, 0.8248),
    },
    "freebase_p4_d256_e68": {
        "uniform_filtered": (14.935, 0.8819, 0.8602, 0.8925, 0.9230),
        "paper": (31.903, 0.7362, 0.6881, 0.7553, 0.8339),
    },
    "fb15k_p1_d2560": {"filtered_pessimistic": (106.40, 0.7935, 0.7458, 0.8256, 0.8755)},
}


def parse_metrics(text: str, protocol: str):
    regex, fb_order = PROTOCOLS[protocol]
    m = regex.search(text)
    if not m:
        return None
    v = [float(x) for x in m.groups()]
    if fb_order:
        return (v[0], v[1], v[2], v[3], v[4])
    return (v[0], v[1], v[4], v[3], v[2])


def train_time(qdir: Path, name: str, original: Path):
    cands = [qdir / name / "train.log", qdir / f"{name}.train.log", original]
    if name in FALLBACK:
        cands.append(FALLBACK[name])
    for path in cands:
        if path.is_file():
            m = TRAIN_RE.search(path.read_text(errors="replace"))
            if m:
                return float(m.group(1)), path
    return None, None


def matches(name: str, got, want) -> bool:
    mr_tol = 5e-3 if name.startswith("w5m_") else max(0.006, abs(want[0]) * 1e-6)
    return abs(got[0] - want[0]) <= mr_tol and all(abs(g - w) <= 5e-5 for g, w in zip(got[1:], want[1:]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--item", nargs=2, action="append", metavar=("NAME", "TRAIN_LOG"), required=True)
    args = ap.parse_args()

    print("| recipe | protocol | MR | MRR | H@1 | H@3 | H@10 | train s | frozen |")
    print("|---|---|---|---|---|---|---|---|---|")
    failed = []
    for name, original in args.item:
        test_log = args.dir / f"{name}.test.log"
        text = test_log.read_text(errors="replace") if test_log.is_file() else ""
        secs, src = train_time(args.dir, name, Path(original))
        tcell = f"{secs:.1f}" if secs is not None else "-"
        if src is not None:
            try:
                src.resolve().relative_to(args.dir.resolve())
            except ValueError:
                tcell += " (orig)"
        frozen = FROZEN.get(name)
        if not frozen:
            print(f"| {name} | - | - | - | - | - | - | {tcell} | NO_SNAPSHOT |")
            failed.append(name)
            continue
        for protocol, want in frozen.items():
            got = parse_metrics(text, protocol)
            if got is None:
                print(f"| {name} | {protocol} | - | - | - | - | - | {tcell} | MISSING |")
                failed.append(name)
                continue
            ok = matches(name, got, want)
            if not ok:
                failed.append(name)
            mr_fmt = ".3f" if name.startswith("w5m_") else ".2f"
            print(
                f"| {name} | {protocol} | {got[0]:{mr_fmt}} | {got[1]:.4f} | {got[2]:.4f} | {got[3]:.4f} | {got[4]:.4f} "
                f"| {tcell} | {'OK' if ok else f'DIFF (MR {want[0]:{mr_fmt}} MRR {want[1]:.4f})'} |"
            )
    if failed:
        print(f"\nverify-quality: mismatch or missing for {', '.join(sorted(set(failed)))}")
        return 1
    print("\nverify-quality: all recipes match the frozen paper-protocol snapshots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
