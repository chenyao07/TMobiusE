#!/usr/bin/env python3
"""Compare A11 Complete vs --no-cpu-overlap short-train logs and checkpoints."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

LOSS_RE = re.compile(r"epoch\s+(\d+)\s+.*\bloss_sum=(\d+)")
CONS_RE = re.compile(r"consistency\s+replica_mismatch=(\d+)\s+relation_mismatch=(\d+)")
CPU_OV_RE = re.compile(r"cpu_overlap=(\d+)")
OVERLAP_RE = re.compile(r"\boverlap=(\d+)")


def parse_log(path: Path) -> dict:
    text = path.read_text(errors="replace")
    losses = {int(m.group(1)): m.group(2) for m in LOSS_RE.finditer(text)}
    cons = CONS_RE.search(text)
    cpu = CPU_OV_RE.search(text)
    ov = OVERLAP_RE.search(text)
    return {
        "losses": losses,
        "replica_mismatch": int(cons.group(1)) if cons else None,
        "relation_mismatch": int(cons.group(2)) if cons else None,
        "cpu_overlap": int(cpu.group(1)) if cpu else None,
        "overlap": int(ov.group(1)) if ov else None,
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if len(sys.argv) != 5:
        print(
            "usage: report_a11.py on_train.log off_train.log on_model.bin off_model.bin",
            file=sys.stderr,
        )
        return 2
    on_log, off_log, on_ckpt, off_ckpt = map(Path, sys.argv[1:])
    on_info = parse_log(on_log)
    off_info = parse_log(off_log)
    on_hash = sha256(on_ckpt)
    off_hash = sha256(off_ckpt)

    print("A11 CPU–GPU overlap short-train report")
    print(
        "  Complete: cpu_overlap=%s overlap=%s replica_mismatch=%s relation_mismatch=%s"
        % (
            on_info["cpu_overlap"],
            on_info["overlap"],
            on_info["replica_mismatch"],
            on_info["relation_mismatch"],
        )
    )
    print(
        "  Off:      cpu_overlap=%s overlap=%s replica_mismatch=%s relation_mismatch=%s"
        % (
            off_info["cpu_overlap"],
            off_info["overlap"],
            off_info["replica_mismatch"],
            off_info["relation_mismatch"],
        )
    )

    ok = True
    if on_info["cpu_overlap"] != 1:
        print("FAIL: Complete arm expected cpu_overlap=1")
        ok = False
    if off_info["cpu_overlap"] != 0:
        print("FAIL: Off arm expected cpu_overlap=0")
        ok = False
    if on_info["overlap"] != 1 or off_info["overlap"] != 1:
        print("FAIL: both arms must keep GPU overlap=1 (A11 must not use --no-overlap)")
        ok = False
    for arm, info in (("Complete", on_info), ("Off", off_info)):
        if info["replica_mismatch"] not in (0, None) or info["relation_mismatch"] not in (0, None):
            if info["replica_mismatch"] != 0 or info["relation_mismatch"] != 0:
                print("FAIL: %s mismatch non-zero" % arm)
                ok = False

    epochs = sorted(set(on_info["losses"]) | set(off_info["losses"]))
    if not epochs:
        print("FAIL: no loss_sum lines found")
        ok = False
    for e in epochs:
        a = on_info["losses"].get(e)
        b = off_info["losses"].get(e)
        match = a is not None and a == b
        print("  epoch %d loss_sum on=%s off=%s %s" % (e, a, b, "OK" if match else "MISMATCH"))
        if not match:
            ok = False

    print("  checkpoint sha256 on =%s" % on_hash)
    print("  checkpoint sha256 off=%s" % off_hash)
    if on_hash != off_hash:
        print("FAIL: checkpoint hashes differ")
        ok = False
    else:
        print("  checkpoint hashes match")

    print("RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
