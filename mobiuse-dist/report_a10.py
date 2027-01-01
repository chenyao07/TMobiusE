#!/usr/bin/env python3
"""A10: parse train_bin startup logs for edge-side load vs schedule units max/mean."""
from __future__ import annotations

import argparse
import math
import re
import sys


GPU_RE = re.compile(
    r"gpu\s+(\d+):\s+owned=(\d+)\s+replicas=(\d+)\s+rows=(\d+)\s+"
    r"edges\s+full=(\d+)\s+tail_half=(\d+)\s+head_half=(\d+)\s+units=(\d+)"
)
HEADER_RE = re.compile(r"steps/epoch=(\d+).*?\bcut=([0-9.]+)")
CONS_RE = re.compile(r"consistency\s+replica_mismatch=(\d+)\s+relation_mismatch=(\d+)")


def max_mean(xs: list[float]) -> tuple[float, float, float]:
    mean = sum(xs) / len(xs)
    mx = max(xs)
    return mx, mean, mx / mean if mean else float("nan")


def parse(path: str) -> dict:
    text = open(path, encoding="utf-8", errors="replace").read()
    gpus = []
    for m in GPU_RE.finditer(text):
        full, tail, head = int(m.group(5)), int(m.group(6)), int(m.group(7))
        gpus.append(
            {
                "gpu": int(m.group(1)),
                "owned": int(m.group(2)),
                "replicas": int(m.group(3)),
                "full": full,
                "tail": tail,
                "head": head,
                "units": int(m.group(8)),
                "side": 2 * full + tail + head,
            }
        )
    # Keep the last startup block (re-runs append).
    if not gpus:
        raise SystemExit("no gpu lines in %s" % path)
    # Deduplicate by taking the last contiguous block of P gpus starting at 0.
    last = {}
    for g in gpus:
        last[g["gpu"]] = g
    gpus = [last[i] for i in sorted(last)]
    headers = list(HEADER_RE.finditer(text))
    cons = list(CONS_RE.finditer(text))
    if not headers:
        raise SystemExit("no steps/epoch/cut header in %s" % path)
    h = headers[-1]
    c = cons[-1] if cons else None
    return {
        "path": path,
        "gpus": gpus,
        "steps": int(h.group(1)),
        "cut": float(h.group(2)),
        "replica_mismatch": int(c.group(1)) if c else None,
        "relation_mismatch": int(c.group(2)) if c else None,
    }


def report(label: str, info: dict) -> None:
    sides = [g["side"] for g in info["gpus"]]
    units = [g["units"] for g in info["gpus"]]
    smx, smean, sratio = max_mean(sides)
    umx, umean, uratio = max_mean(units)
    print("==== A10 %s (%s) ====" % (label, info["path"]))
    print(
        "steps/epoch=%d cut=%.4f replica_mismatch=%s relation_mismatch=%s"
        % (info["steps"], info["cut"], info["replica_mismatch"], info["relation_mismatch"])
    )
    for g in info["gpus"]:
        print(
            "  gpu %d: replicas=%d full=%d tail=%d head=%d side=%d units=%d"
            % (g["gpu"], g["replicas"], g["full"], g["tail"], g["head"], g["side"], g["units"])
        )
    print(
        "side_load max/mean=%.6f (max=%d mean=%.2f)  units max/mean=%.6f (max=%d mean=%.2f)"
        % (sratio, smx, smean, uratio, umx, umean)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off_log", help="train.log for refine-off (METIS only)")
    parser.add_argument("on_log", help="train.log for refine-on")
    args = parser.parse_args()
    off = parse(args.off_log)
    on = parse(args.on_log)
    report("Off (no refine)", off)
    report("On (refined)", on)
    for name, info in (("Off", off), ("On", on)):
        if info["replica_mismatch"] not in (0, None) or info["relation_mismatch"] not in (0, None):
            if info["replica_mismatch"] != 0 or info["relation_mismatch"] != 0:
                print("FAIL %s consistency" % name, file=sys.stderr)
                sys.exit(1)
    print("A10 report ok")


if __name__ == "__main__":
    main()
