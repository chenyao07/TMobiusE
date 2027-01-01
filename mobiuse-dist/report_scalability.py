#!/usr/bin/env python3
"""Aggregate scalability timings from this run's train logs. No training."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

# Paper / frozen reference seconds. Formal table uses measured train_total_time_sec.
PAPER = {
    "fb15k": {"p1": 107.0, "p2": 60.2, "p4": 31.7, "batch": 1024},
    "wn18": {"p1": 29.6, "p2": 15.6, "p4": 8.5, "batch": 1536},
    "freebase_d80": {"p1": 1455.7, "p2": 887.0, "p4": 451.7, "batch": 16384},
    "w5m_b8192": {"p1": 5789.6, "p2": 3011.7, "p4": 1664.3, "batch": 8192},
}

# (quality log, fallback scalability arm log)
LOGS = {
    "fb15k": {
        "p1": ("results/quality/fb15k_p1/train.log", "fb15k_p1/train.log"),
        "p2": (None, "fb15k_p2/train.log"),
        "p4": ("results/quality/fb15k_p4/train.log", "fb15k_p4/train.log"),
    },
    "wn18": {
        "p1": (None, "wn18_p1/train.log"),
        "p2": (None, "wn18_p2/train.log"),
        "p4": (None, "wn18_p4/train.log"),
    },
    "w5m_b8192": {
        "p1": ("results/quality/w5m_p1/train.log", "w5m_p1/train.log"),
        "p2": (None, "w5m_p2_b8192/train.log"),
        "p4": ("results/quality/w5m_p4_b8192/train.log", "w5m_p4_b8192/train.log"),
    },
    "freebase_d80": {
        "p1": ("results/quality/freebase_p1_d80/train.log", "freebase_p1_d80/train.log"),
        "p2": (None, "freebase_p2_d80/train.log"),
        "p4": ("results/quality/freebase_p4_d80/train.log", "freebase_p4_d80/train.log"),
    },
}

UNITS_RE = re.compile(r"units=(\d+)")
DIST_RE = re.compile(r"^epoch (\d+) .*?\bdist_sec=([\d.]+)", re.M)
WAIT_RE = re.compile(r"prepare_sec wait=([\d.]+)")
PUSH_RE = re.compile(r"plan_pushes=([\d.]+)")
TIME_RE = re.compile(r"train_total_time_sec=([0-9.]+)")
PEAK_RE = re.compile(r"peak_gpu_mem_mib max=(\d+) per_gpu=([0-9,]+)")


def parse_log(path: Path | None):
    if path is None or not path.is_file():
        return None
    text = path.read_text(errors="replace")
    t = TIME_RE.search(text)
    m = PEAK_RE.search(text)
    out = {"path": path, "text": text, "train_s": float(t.group(1)) if t else None}
    if m:
        per = [int(x) for x in m.group(2).split(",") if x]
        out["peak_max"] = max(per[:2]) if len(per) >= 2 else int(m.group(1))
    else:
        out["peak_max"] = None
    return out


def first_log(sca: Path, dist: Path, quality_rel: str | None, sca_rel: str):
    cands = []
    if quality_rel:
        cands.append(dist / quality_rel)
    cands.append(sca / sca_rel)
    for p in cands:
        parsed = parse_log(p)
        if parsed and parsed.get("train_s") is not None:
            return parsed
    return None


def load_imbalance(text: str):
    units = [int(x) for x in UNITS_RE.findall(text.split("startup_time_sec", 1)[0])]
    if len(units) < 2:
        return None
    mean = sum(units) / len(units)
    return max(units) / mean - 1.0


def mean_dist(text: str, lo: int, hi: int):
    vals = [float(d) for e, d in DIST_RE.findall(text) if lo <= int(e) <= hi]
    return sum(vals) / len(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="results/scalability_p2")
    ap.add_argument("repo_dist", nargs="?", default=".", help="mobiuse-dist root")
    args = ap.parse_args()
    sca = Path(args.dir)
    dist = Path(args.repo_dist)

    print("# Scalability (per-GPU batch = single-GPU recipe)")
    print()
    print("| dataset | batch/gpu | 1 GPU s | 2 GPU s | 4 GPU s | 1→2× | 1→4× | 2 GPU peak MiB | paper 1→4× |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    missing = []
    parsed = {}
    for key, arms in LOGS.items():
        paper = PAPER[key]
        row = {}
        for gpu in ("p1", "p2", "p4"):
            q, s = arms[gpu]
            row[gpu] = first_log(sca, dist, q, s)
            if row[gpu] is None:
                missing.append(f"{key}_{gpu}")
        parsed[key] = row
        p1 = row["p1"]["train_s"] if row["p1"] else None
        p2 = row["p2"]["train_s"] if row["p2"] else None
        p4 = row["p4"]["train_s"] if row["p4"] else None
        peak = row["p2"]["peak_max"] if row["p2"] else None
        s12 = (p1 / p2) if p1 and p2 else None
        s14 = (p1 / p4) if p1 and p4 else None
        paper14 = paper["p1"] / paper["p4"]
        print(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {:.2f}× |".format(
                key,
                paper["batch"],
                "{:.1f}".format(p1) if p1 is not None else "**TBD**",
                "{:.1f}".format(p2) if p2 is not None else "**TBD**",
                "{:.1f}".format(p4) if p4 is not None else "**TBD**",
                "{:.2f}×".format(s12) if s12 else "—",
                "{:.2f}×".format(s14) if s14 else "—",
                peak if peak is not None else "—",
                paper14,
            )
        )

    print()
    print("## Load imbalance (4 GPU units)")
    print()
    print("| dataset | max/mean-1 | log |")
    print("|---|---:|---|")
    imbalances = []
    for key in LOGS:
        row = parsed[key]["p4"]
        if not row:
            print(f"| {key} | — | missing |")
            continue
        imb = load_imbalance(row["text"])
        if imb is None:
            print(f"| {key} | — | {row['path']} |")
            continue
        imbalances.append(imb)
        print(f"| {key} | {imb * 100:.2f}% | {row['path']} |")
    if imbalances:
        print()
        print(f"max load imbalance: {max(imbalances) * 100:.2f}% (paper 5.3%)")

    fb1 = parsed["freebase_d80"]["p1"]
    fb4 = parsed["freebase_d80"]["p4"]
    print()
    print("## Freebase d=80 body numbers")
    print()
    if fb1 and fb4:
        d1 = mean_dist(fb1["text"], 2, 40)
        d4 = mean_dist(fb4["text"], 2, 40)
        w1 = WAIT_RE.search(fb1["text"])
        w4 = WAIT_RE.search(fb4["text"])
        push = PUSH_RE.search(fb4["text"])
        t1, t4 = fb1["train_s"], fb4["train_s"]
        if d1 and d4:
            print(f"GPU0 dist speedup epochs 2-40: {d1 / d4:.2f}× (paper 3.63×)")
        if w1 and t1:
            print(f"1 GPU host wait: {float(w1.group(1)) / t1 * 100:.1f}% (paper 56.9%)")
        if w4 and t4:
            print(f"4 GPU host wait: {float(w4.group(1)) / t4 * 100:.1f}% (paper 14.2%)")
        if push and t4:
            print(f"4 GPU replica-push plan: {float(push.group(1)) / t4 * 100:.1f}% (paper 26.7%)")
    else:
        print("Freebase d=80 1/4 GPU logs missing")

    print()
    print("Sources: this run's `train_total_time_sec`. Paper seconds are reference only.")
    print("W5M multi-GPU arms use `--rel-sumgrad --shared-hubs 5000`; single-GPU does not.")
    if missing:
        print("INCOMPLETE timings:", ", ".join(missing))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
