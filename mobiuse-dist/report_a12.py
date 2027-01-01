#!/usr/bin/env python3
"""Compare A12 Complete vs --no-comm-overlap short-train logs and checkpoints."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

LOSS_RE = re.compile(r"epoch\s+(\d+)\s+.*\bloss_sum=(\d+)")
CONS_RE = re.compile(r"consistency\s+replica_mismatch=(\d+)\s+relation_mismatch=(\d+)")
CPU_OV_RE = re.compile(r"cpu_overlap=(\d+)")
COMM_OV_RE = re.compile(r"comm_overlap=(\d+)")
OVERLAP_RE = re.compile(r"\boverlap=(\d+)")
PUSH_RE = re.compile(r"push_entries_total=(\d+)\s+push_app_bytes_total=(\d+)")
HOST_RE = re.compile(
    r"host_sec launch=([0-9.]+) schedule=([0-9.]+) prepare=([0-9.]+) upload=([0-9.]+) "
    r"plan_pushes=([0-9.]+) launch_push=([0-9.]+)"
)


def parse_log(path: Path) -> dict:
    text = path.read_text(errors="replace")
    losses = {int(m.group(1)): m.group(2) for m in LOSS_RE.finditer(text)}
    cons = CONS_RE.search(text)
    cpu = CPU_OV_RE.search(text)
    comm = COMM_OV_RE.search(text)
    ov = OVERLAP_RE.search(text)
    push = PUSH_RE.search(text)
    host = HOST_RE.search(text)
    return {
        "losses": losses,
        "replica_mismatch": int(cons.group(1)) if cons else None,
        "relation_mismatch": int(cons.group(2)) if cons else None,
        "cpu_overlap": int(cpu.group(1)) if cpu else None,
        "comm_overlap": int(comm.group(1)) if comm else None,
        "overlap": int(ov.group(1)) if ov else None,
        "push_entries": int(push.group(1)) if push else None,
        "push_bytes": int(push.group(2)) if push else None,
        "prepare_sec": float(host.group(3)) if host else None,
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
            "usage: report_a12.py on_train.log off_train.log on_model.bin off_model.bin",
            file=sys.stderr,
        )
        return 2
    on_log, off_log, on_ckpt, off_ckpt = map(Path, sys.argv[1:])
    on_info = parse_log(on_log)
    off_info = parse_log(off_log)
    on_hash = sha256(on_ckpt)
    off_hash = sha256(off_ckpt)

    print("A12 cross-GPU comm overlap short-train report")
    print(
        "  Complete: cpu_overlap=%s comm_overlap=%s overlap=%s "
        "push_entries=%s push_bytes=%s prepare=%.3fs mismatch=%s/%s"
        % (
            on_info["cpu_overlap"],
            on_info["comm_overlap"],
            on_info["overlap"],
            on_info["push_entries"],
            on_info["push_bytes"],
            on_info["prepare_sec"] if on_info["prepare_sec"] is not None else -1.0,
            on_info["replica_mismatch"],
            on_info["relation_mismatch"],
        )
    )
    print(
        "  Off:      cpu_overlap=%s comm_overlap=%s overlap=%s "
        "push_entries=%s push_bytes=%s prepare=%.3fs mismatch=%s/%s"
        % (
            off_info["cpu_overlap"],
            off_info["comm_overlap"],
            off_info["overlap"],
            off_info["push_entries"],
            off_info["push_bytes"],
            off_info["prepare_sec"] if off_info["prepare_sec"] is not None else -1.0,
            off_info["replica_mismatch"],
            off_info["relation_mismatch"],
        )
    )

    ok = True
    if on_info["comm_overlap"] != 1:
        print("FAIL: Complete arm expected comm_overlap=1")
        ok = False
    if off_info["comm_overlap"] != 0:
        print("FAIL: Off arm expected comm_overlap=0")
        ok = False
    if on_info["cpu_overlap"] != 1 or off_info["cpu_overlap"] != 1:
        print("FAIL: both arms must keep cpu_overlap=1 (A12 must not use --no-cpu-overlap)")
        ok = False
    if on_info["overlap"] != 1 or off_info["overlap"] != 1:
        print("FAIL: both arms must keep overlap=1 (A12 must not use --no-overlap)")
        ok = False
    for arm, info in (("Complete", on_info), ("Off", off_info)):
        if info["replica_mismatch"] not in (0, None) or info["relation_mismatch"] not in (0, None):
            if info["replica_mismatch"] != 0 or info["relation_mismatch"] != 0:
                print("FAIL: %s mismatch non-zero" % arm)
                ok = False

    if on_info["push_entries"] is None or off_info["push_entries"] is None:
        print("FAIL: missing push_entries_total lines")
        ok = False
    elif on_info["push_entries"] != off_info["push_entries"] or on_info["push_bytes"] != off_info["push_bytes"]:
        print("FAIL: push volume differs between arms")
        ok = False
    else:
        print(
            "  push volume match: entries=%s bytes=%s"
            % (on_info["push_entries"], on_info["push_bytes"])
        )

    # CPU still prepares ahead on both arms: Off must not collapse prepare into a post-sync path
    # the way --no-overlap would. Relative magnitude varies with load; require Off prepare > 0
    # when Complete prepare > 0 (host still did ahead-of-time work accounting).
    if on_info["prepare_sec"] is not None and off_info["prepare_sec"] is not None:
        if on_info["prepare_sec"] > 0 and off_info["prepare_sec"] <= 0:
            print("FAIL: Off arm prepare_sec=0; CPU ahead prepare may be missing")
            ok = False
        else:
            print(
                "  prepare_sec Complete=%.3f Off=%.3f (CPU ahead path still accounted)"
                % (on_info["prepare_sec"], off_info["prepare_sec"])
            )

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
