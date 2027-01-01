#!/usr/bin/env python3
"""Compare A13 ondemand vs --replica-push full short-train logs and checkpoints."""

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
REPLICA_PUSH_RE = re.compile(r"replica_push=(\w+)")
REPLICA_TOTAL_RE = re.compile(r"^replica_total=(\d+)\s*$", re.M)
PUSH_RE = re.compile(r"push_entries_total=(\d+)\s+push_app_bytes_total=(\d+)")
CHECK_RE = re.compile(
    r"replica_push_check replica_total=(\d+)\s+steps=(\d+)\s+step_entry_mismatch=(\d+)\s+"
    r"mean_entries_per_step=([0-9.]+)"
)


def parse_log(path: Path) -> dict:
    text = path.read_text(errors="replace")
    losses = {int(m.group(1)): m.group(2) for m in LOSS_RE.finditer(text)}
    cons = CONS_RE.search(text)
    cpu = CPU_OV_RE.search(text)
    comm = COMM_OV_RE.search(text)
    ov = OVERLAP_RE.search(text)
    mode = REPLICA_PUSH_RE.search(text)
    total = REPLICA_TOTAL_RE.search(text)
    push = PUSH_RE.search(text)
    check = CHECK_RE.search(text)
    return {
        "losses": losses,
        "replica_mismatch": int(cons.group(1)) if cons else None,
        "relation_mismatch": int(cons.group(2)) if cons else None,
        "cpu_overlap": int(cpu.group(1)) if cpu else None,
        "comm_overlap": int(comm.group(1)) if comm else None,
        "overlap": int(ov.group(1)) if ov else None,
        "replica_push": mode.group(1) if mode else None,
        "replica_total": int(total.group(1)) if total else None,
        "push_entries": int(push.group(1)) if push else None,
        "push_bytes": int(push.group(2)) if push else None,
        "check_total": int(check.group(1)) if check else None,
        "check_steps": int(check.group(2)) if check else None,
        "check_mismatch": int(check.group(3)) if check else None,
        "mean_entries": float(check.group(4)) if check else None,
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
            "usage: report_a13.py ondemand_train.log full_train.log ondemand_model.bin full_model.bin",
            file=sys.stderr,
        )
        return 2
    on_log, full_log, on_ckpt, full_ckpt = map(Path, sys.argv[1:])
    on_info = parse_log(on_log)
    full_info = parse_log(full_log)
    on_hash = sha256(on_ckpt)
    full_hash = sha256(full_ckpt)

    print("A13 ondemand vs full replica-push short-train report")
    print(
        "  Ondemand: replica_push=%s overlap=%s/%s/%s push_entries=%s replica_total=%s mismatch=%s/%s"
        % (
            on_info["replica_push"],
            on_info["overlap"],
            on_info["cpu_overlap"],
            on_info["comm_overlap"],
            on_info["push_entries"],
            on_info["replica_total"],
            on_info["replica_mismatch"],
            on_info["relation_mismatch"],
        )
    )
    print(
        "  Full:     replica_push=%s overlap=%s/%s/%s push_entries=%s replica_total=%s "
        "step_mismatch=%s mean_entries=%.4f mismatch=%s/%s"
        % (
            full_info["replica_push"],
            full_info["overlap"],
            full_info["cpu_overlap"],
            full_info["comm_overlap"],
            full_info["push_entries"],
            full_info["replica_total"],
            full_info["check_mismatch"],
            full_info["mean_entries"] if full_info["mean_entries"] is not None else -1.0,
            full_info["replica_mismatch"],
            full_info["relation_mismatch"],
        )
    )

    ok = True
    if on_info["replica_push"] != "ondemand":
        print("FAIL: Complete arm expected replica_push=ondemand")
        ok = False
    if full_info["replica_push"] != "full":
        print("FAIL: full arm expected replica_push=full")
        ok = False
    for arm, info in (("Ondemand", on_info), ("Full", full_info)):
        if info["overlap"] != 1 or info["cpu_overlap"] != 1 or info["comm_overlap"] != 1:
            print("FAIL: %s must keep overlap/cpu_overlap/comm_overlap=1" % arm)
            ok = False
        if info["replica_mismatch"] not in (0, None) or info["relation_mismatch"] not in (0, None):
            if info["replica_mismatch"] != 0 or info["relation_mismatch"] != 0:
                print("FAIL: %s mismatch non-zero" % arm)
                ok = False

    if full_info["replica_total"] is None or full_info["check_mismatch"] is None:
        print("FAIL: full arm missing replica_total / replica_push_check")
        ok = False
    else:
        if full_info["check_mismatch"] != 0:
            print("FAIL: full arm step_entry_mismatch=%s (want 0)" % full_info["check_mismatch"])
            ok = False
        if full_info["mean_entries"] is None or abs(full_info["mean_entries"] - full_info["replica_total"]) > 1e-6:
            print(
                "FAIL: full arm mean_entries_per_step=%s != replica_total=%s"
                % (full_info["mean_entries"], full_info["replica_total"])
            )
            ok = False
        else:
            print(
                "  full arm 4-GPU sum per step == replica_total=%s (mismatch steps=%s)"
                % (full_info["replica_total"], full_info["check_mismatch"])
            )

    if on_info["replica_total"] != full_info["replica_total"]:
        print("FAIL: replica_total differs between arms")
        ok = False

    epochs = sorted(set(on_info["losses"]) | set(full_info["losses"]))
    if not epochs:
        print("FAIL: no loss_sum lines found")
        ok = False
    for e in epochs:
        a = on_info["losses"].get(e)
        b = full_info["losses"].get(e)
        match = a is not None and a == b
        print("  epoch %d loss_sum ondemand=%s full=%s %s" % (e, a, b, "OK" if match else "MISMATCH"))
        if not match:
            ok = False

    print("  checkpoint sha256 ondemand=%s" % on_hash)
    print("  checkpoint sha256 full    =%s" % full_hash)
    if on_hash != full_hash:
        print("FAIL: checkpoint hashes differ")
        ok = False
    else:
        print("  checkpoint hashes match")

    print("RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
