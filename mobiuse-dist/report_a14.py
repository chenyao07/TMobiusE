#!/usr/bin/env python3
"""Compare A14 reduce-scatter vs --rel-gather short-train logs and checkpoints."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

LOSS_RE = re.compile(r"epoch\s+(\d+)\s+.*\bloss_sum=(\d+)")
CONS_RE = re.compile(r"consistency\s+replica_mismatch=(\d+)\s+relation_mismatch=(\d+)")
REL_SYNC_RE = re.compile(r"rel_sync=(\w+)")
PROFILE_RE = re.compile(r"profile_rel=(\d+)")
COMM_RE = re.compile(
    r"comm_app_bytes rel_remote_read=(\d+)\s+rel_remote_write=(\d+)\s+rel_total=(\d+)\s+"
    r"replica_push_entries=(\d+)\s+replica_push_bytes=(\d+)"
)
PROF_RE = re.compile(r"rel_sync_profile steps=(\d+)\s+maxgpu_ms_sum=([0-9.]+)\s+mean_ms_per_step=([0-9.]+)")


def parse_log(path: Path) -> dict:
    text = path.read_text(errors="replace")
    losses = {int(m.group(1)): m.group(2) for m in LOSS_RE.finditer(text)}
    cons = CONS_RE.search(text)
    sync = REL_SYNC_RE.search(text)
    prof = PROFILE_RE.search(text)
    comm = COMM_RE.search(text)
    timing = PROF_RE.search(text)
    return {
        "losses": losses,
        "replica_mismatch": int(cons.group(1)) if cons else None,
        "relation_mismatch": int(cons.group(2)) if cons else None,
        "rel_sync": sync.group(1) if sync else None,
        "profile_rel": int(prof.group(1)) if prof else None,
        "rel_read": int(comm.group(1)) if comm else None,
        "rel_write": int(comm.group(2)) if comm else None,
        "rel_total": int(comm.group(3)) if comm else None,
        "push_entries": int(comm.group(4)) if comm else None,
        "push_bytes": int(comm.group(5)) if comm else None,
        "prof_steps": int(timing.group(1)) if timing else None,
        "prof_ms_sum": float(timing.group(2)) if timing else None,
        "prof_ms_mean": float(timing.group(3)) if timing else None,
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
            "usage: report_a14.py reduce_train.log gather_train.log reduce_model.bin gather_model.bin",
            file=sys.stderr,
        )
        return 2
    red_log, gat_log, red_ckpt, gat_ckpt = map(Path, sys.argv[1:])
    red = parse_log(red_log)
    gat = parse_log(gat_log)
    red_hash = sha256(red_ckpt)
    gat_hash = sha256(gat_ckpt)

    print("A14 relation sync short-train report")
    print(
        "  Reduce: rel_sync=%s profile_rel=%s rel_read=%s rel_write=%s rel_total=%s "
        "push_entries=%s mean_rel_ms=%s mismatch=%s/%s"
        % (
            red["rel_sync"],
            red["profile_rel"],
            red["rel_read"],
            red["rel_write"],
            red["rel_total"],
            red["push_entries"],
            red["prof_ms_mean"],
            red["replica_mismatch"],
            red["relation_mismatch"],
        )
    )
    print(
        "  Gather: rel_sync=%s profile_rel=%s rel_read=%s rel_write=%s rel_total=%s "
        "push_entries=%s mean_rel_ms=%s mismatch=%s/%s"
        % (
            gat["rel_sync"],
            gat["profile_rel"],
            gat["rel_read"],
            gat["rel_write"],
            gat["rel_total"],
            gat["push_entries"],
            gat["prof_ms_mean"],
            gat["replica_mismatch"],
            gat["relation_mismatch"],
        )
    )

    ok = True
    if red["rel_sync"] != "reduce":
        print("FAIL: Complete arm expected rel_sync=reduce")
        ok = False
    if gat["rel_sync"] != "gather":
        print("FAIL: gather arm expected rel_sync=gather")
        ok = False
    if red["profile_rel"] != 1 or gat["profile_rel"] != 1:
        print("FAIL: both arms must use --profile-rel")
        ok = False
    for arm, info in (("Reduce", red), ("Gather", gat)):
        if info["replica_mismatch"] not in (0, None) or info["relation_mismatch"] not in (0, None):
            if info["replica_mismatch"] != 0 or info["relation_mismatch"] != 0:
                print("FAIL: %s mismatch non-zero" % arm)
                ok = False

    if red["push_entries"] is None or gat["push_entries"] is None:
        print("FAIL: missing comm_app_bytes lines")
        ok = False
    elif red["push_entries"] != gat["push_entries"] or red["push_bytes"] != gat["push_bytes"]:
        print("FAIL: replica push volume differs (A14 must only change relation sync)")
        ok = False
    else:
        print("  replica push volume match: entries=%s bytes=%s" % (red["push_entries"], red["push_bytes"]))

    if red["rel_total"] is None or gat["rel_total"] is None:
        print("FAIL: missing relation payload totals")
        ok = False
    else:
        print(
            "  relation app payload reduce_total=%s gather_total=%s (gather should be >= reduce)"
            % (red["rel_total"], gat["rel_total"])
        )
        if gat["rel_total"] < red["rel_total"]:
            print("FAIL: gather rel_total < reduce rel_total")
            ok = False

    epochs = sorted(set(red["losses"]) | set(gat["losses"]))
    if not epochs:
        print("FAIL: no loss_sum lines found")
        ok = False
    for e in epochs:
        a = red["losses"].get(e)
        b = gat["losses"].get(e)
        match = a is not None and a == b
        print("  epoch %d loss_sum reduce=%s gather=%s %s" % (e, a, b, "OK" if match else "MISMATCH"))
        if not match:
            ok = False

    print("  checkpoint sha256 reduce=%s" % red_hash)
    print("  checkpoint sha256 gather=%s" % gat_hash)
    if red_hash != gat_hash:
        print("FAIL: checkpoint hashes differ")
        ok = False
    else:
        print("  checkpoint hashes match")

    if red["prof_ms_mean"] is not None and gat["prof_ms_mean"] is not None:
        print(
            "  rel_sync mean_ms/step reduce=%.4f gather=%.4f (informational for short train)"
            % (red["prof_ms_mean"], gat["prof_ms_mean"])
        )

    print("RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
