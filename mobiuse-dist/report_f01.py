#!/usr/bin/env python3
"""F01: METIS vs Random partition short-train report (cut, load, replicas, mismatch)."""
from __future__ import annotations

import argparse
import re
import sys


GPU_RE = re.compile(
    r"gpu\s+(\d+):\s+owned=(\d+)\s+replicas=(\d+)\s+rows=(\d+)\s+"
    r"edges\s+full=(\d+)\s+tail_half=(\d+)\s+head_half=(\d+)\s+units=(\d+)"
)
HEADER_RE = re.compile(r"steps/epoch=(\d+).*?\bcut=([0-9.]+)")
CONS_RE = re.compile(r"consistency\s+replica_mismatch=(\d+)\s+relation_mismatch=(\d+)")
EPOCH_RE = re.compile(
    r"epoch\s+(\d+)\s+triples=\d+\s+loss_sum=(\d+)\s+loss_mean=[0-9.]+\s+time=([0-9.]+)s"
)
COMM_RE = re.compile(
    r"comm_app_bytes rel_remote_read=(\d+)\s+rel_remote_write=(\d+)\s+rel_total=(\d+)\s+"
    r"replica_push_entries=(\d+)\s+replica_push_bytes=(\d+)"
)
MEM_RE = re.compile(r"(?:peak_?mem(?:ory)?[_ ]*mib|max memory)=([0-9.]+)", re.I)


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
    if not gpus:
        raise SystemExit("no gpu lines in %s" % path)
    last = {}
    for g in gpus:
        last[g["gpu"]] = g
    gpus = [last[i] for i in sorted(last)]
    headers = list(HEADER_RE.finditer(text))
    cons = list(CONS_RE.finditer(text))
    epochs = list(EPOCH_RE.finditer(text))
    if not headers:
        raise SystemExit("no steps/epoch/cut header in %s" % path)
    h = headers[-1]
    c = cons[-1] if cons else None
    ep = epochs[-1] if epochs else None
    comm = list(COMM_RE.finditer(text))
    cm = comm[-1] if comm else None
    mems = [float(x) for x in MEM_RE.findall(text)]
    return {
        "path": path,
        "gpus": gpus,
        "steps": int(h.group(1)),
        "cut": float(h.group(2)),
        "replica_mismatch": int(c.group(1)) if c else None,
        "relation_mismatch": int(c.group(2)) if c else None,
        "last_epoch": int(ep.group(1)) if ep else None,
        "loss_sum": ep.group(2) if ep else None,
        "s_epoch": float(ep.group(3)) if ep else None,
        "peak_mem_mib": max(mems) if mems else None,
        "rel_total": int(cm.group(3)) if cm else None,
        "push_entries": int(cm.group(4)) if cm else None,
        "push_bytes": int(cm.group(5)) if cm else None,
    }


def report(label: str, info: dict) -> None:
    sides = [g["side"] for g in info["gpus"]]
    units = [g["units"] for g in info["gpus"]]
    reps = [g["replicas"] for g in info["gpus"]]
    smx, smean, sratio = max_mean(sides)
    umx, umean, uratio = max_mean(units)
    print("==== F01 %s (%s) ====" % (label, info["path"]))
    print(
        "steps/epoch=%d cut=%.4f replica_mismatch=%s relation_mismatch=%s"
        % (info["steps"], info["cut"], info["replica_mismatch"], info["relation_mismatch"])
    )
    if info["last_epoch"] is not None:
        print(
            "last epoch=%d loss_sum=%s s/epoch=%s"
            % (info["last_epoch"], info["loss_sum"], info["s_epoch"])
        )
    if info["peak_mem_mib"] is not None:
        print("peak_mem_mib=%.1f" % info["peak_mem_mib"])
    if info["rel_total"] is not None:
        print(
            "comm_app_bytes rel_total=%s push_entries=%s push_bytes=%s"
            % (info["rel_total"], info["push_entries"], info["push_bytes"])
        )
    for g in info["gpus"]:
        print(
            "  gpu %d: owned=%d replicas=%d full=%d tail=%d head=%d side=%d units=%d"
            % (
                g["gpu"],
                g["owned"],
                g["replicas"],
                g["full"],
                g["tail"],
                g["head"],
                g["side"],
                g["units"],
            )
        )
    print(
        "side_load max/mean=%.6f (max=%d mean=%.2f)  units max/mean=%.6f (max=%d mean=%.2f)  "
        "replicas sum=%d"
        % (sratio, smx, smean, uratio, umx, umean, sum(reps))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metis_log", help="train.log for METIS-refined partition")
    parser.add_argument("random_log", help="train.log for Random-refined partition")
    args = parser.parse_args()
    metis = parse(args.metis_log)
    random = parse(args.random_log)
    report("METIS", metis)
    report("Random", random)
    print("---- F01 delta (Random - METIS) ----")
    print("cut: METIS=%.4f Random=%.4f delta=%+.4f" % (metis["cut"], random["cut"], random["cut"] - metis["cut"]))
    m_reps = sum(g["replicas"] for g in metis["gpus"])
    r_reps = sum(g["replicas"] for g in random["gpus"])
    print("replicas_sum: METIS=%d Random=%d delta=%+d" % (m_reps, r_reps, r_reps - m_reps))
    if metis["s_epoch"] is not None and random["s_epoch"] is not None:
        print(
            "s/epoch: METIS=%.3f Random=%.3f speedup_vs_random=%.3fx"
            % (metis["s_epoch"], random["s_epoch"], random["s_epoch"] / metis["s_epoch"])
        )
    if metis["push_bytes"] is not None and random["push_bytes"] is not None:
        print(
            "push_bytes: METIS=%s Random=%s"
            % (metis["push_bytes"], random["push_bytes"])
        )
    for name, info in (("METIS", metis), ("Random", random)):
        if info["replica_mismatch"] is None or info["relation_mismatch"] is None:
            print("FAIL %s missing consistency line (train likely aborted)" % name, file=sys.stderr)
            sys.exit(1)
        if info["replica_mismatch"] != 0 or info["relation_mismatch"] != 0:
            print("FAIL %s consistency" % name, file=sys.stderr)
            sys.exit(1)
    print("F01 report ok (checkpoint/loss need not match across arms)")


if __name__ == "__main__":
    main()
