#!/usr/bin/env python3
"""Summarize formal ablation arms written by run_arm.sh (make verify-ablation).

Usage: report_ablation.py --title T --check equiv|quality|none [--ref-log LOG] NAME=DIR [NAME=DIR ...]
  equiv    every arm must reproduce the first arm's per-epoch loss_sum and checkpoint sha256; with
           --ref-log, the first arm must also match that log's first epochs (frozen production run)
  quality  arms named <group>_s<seed>; per-group mean / std of Valid/Test metrics (A04)
  none     report only (partition arms: different partitions, different training)
Time per epoch is the mean over epochs 2..N (epoch 1 includes warm-up).
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

EPOCH_RE = re.compile(r"^epoch (\d+) .*?\bloss_sum=(\d+) .*?\btime=([\d.]+)s", re.M)
TOTAL_RE = re.compile(r"train_total_time_sec=([\d.]+)")
STARTUP_RE = re.compile(r"startup_time_sec=([\d.]+)")
CONS_RE = re.compile(r"consistency replica_mismatch=(\d+) relation_mismatch=(\d+)")
COMM_RE = re.compile(r"comm_app_bytes .*?rel_total=(\d+) replica_push_entries=(\d+) replica_push_bytes=(\d+)")
REPLICA_RE = re.compile(r"^replica_total=(\d+)", re.M)
RELPROF_RE = re.compile(r"rel_sync_profile steps=(\d+) maxgpu_ms_sum=([\d.]+) mean_ms_per_step=([\d.]+)")
WAIT_RE = re.compile(r"prepare_sec wait=([\d.]+)")
PEAK_RE = re.compile(r"peak_gpu_mem_mib max=(\d+) per_gpu=([\d,]+)")
HEAD_RE = re.compile(r"\bepochs=(\d+)\b.*?\bgpus=(\d+)")
METRIC = r"MR=([\d.]+) MRR=([\d.]+) HIT@10=([\d.]+) HIT@3=([\d.]+) HIT@1=([\d.]+)"
EVAL_RES = {
    "test": [
        re.compile(r"^test_pessimistic " + METRIC, re.M),
        re.compile(r"^test tie_rule=pessimistic " + METRIC, re.M),
        re.compile(r"^test " + METRIC, re.M),
        re.compile(r"^test tie_rule=average " + METRIC, re.M),
    ],
    "valid": [
        re.compile(r"^valid_pessimistic " + METRIC, re.M),
        re.compile(r"^valid tie_rule=pessimistic " + METRIC, re.M),
        re.compile(r"^valid " + METRIC, re.M),
        re.compile(r"^valid tie_rule=average " + METRIC, re.M),
    ],
}


def read(path: Path) -> str:
    return path.read_text(errors="replace") if path.is_file() else ""


def metrics(text: str, split: str):
    for regex in EVAL_RES[split]:
        m = regex.search(text)
        if m:
            mr, mrr, h10, h3, h1 = (float(x) for x in m.groups())
            return {"MR": mr, "MRR": mrr, "H1": h1, "H3": h3, "H10": h10}
    return None


def parse_arm(name: str, d: Path) -> dict:
    text = read(d / "train.log")
    epochs = [(int(e), int(l), float(t)) for e, l, t in EPOCH_RE.findall(text)]
    times = [t for _, _, t in epochs]
    arm = {
        "name": name,
        "dir": d,
        "ok": bool(text) and TOTAL_RE.search(text) is not None,
        "loss": [l for _, l, _ in epochs],
        "epochs": len(epochs),
        "s_epoch": statistics.mean(times[1:]) if len(times) > 1 else (times[0] if times else None),
        "total": float(TOTAL_RE.search(text).group(1)) if TOTAL_RE.search(text) else None,
        "startup": float(STARTUP_RE.search(text).group(1)) if STARTUP_RE.search(text) else None,
        "cons": tuple(int(x) for x in CONS_RE.search(text).groups()) if CONS_RE.search(text) else None,
        "comm": tuple(int(x) for x in COMM_RE.search(text).groups()) if COMM_RE.search(text) else None,
        "replica_total": int(REPLICA_RE.search(text).group(1)) if REPLICA_RE.search(text) else None,
        "relprof": float(RELPROF_RE.search(text).group(3)) if RELPROF_RE.search(text) else None,
        "wait": float(WAIT_RE.search(text).group(1)) if WAIT_RE.search(text) else None,
        "peak": int(PEAK_RE.search(text).group(1)) if PEAK_RE.search(text) else None,
        "sha": read(d / "model.sha256").strip() or None,
        "test": metrics(read(d / "test.log"), "test"),
        "valid": metrics(read(d / "valid.log"), "valid"),
    }
    return arm


def fmt(v, spec="{:.2f}"):
    return "-" if v is None else spec.format(v)


def gib(b):
    return None if b is None else b / 2**30


def timing_table(arms: list[dict]) -> list[str]:
    base = arms[0]["s_epoch"]
    rows = [
        "| arm | epochs | s/epoch | vs first | train s | startup s | wait s | rel sync ms/step "
        "| rel GiB | push entries | push GiB | replicas | peak MiB | mismatch |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in arms:
        ratio = a["s_epoch"] / base if a["s_epoch"] and base else None
        comm = a["comm"] or (None, None, None)
        cons = "-" if a["cons"] is None else f"{a['cons'][0]}/{a['cons'][1]}"
        rows.append(
            f"| {a['name']} | {a['epochs']} | {fmt(a['s_epoch'], '{:.3f}')} | {fmt(ratio, '{:.3f}x')} "
            f"| {fmt(a['total'], '{:.1f}')} | {fmt(a['startup'], '{:.1f}')} | {fmt(a['wait'], '{:.1f}')} "
            f"| {fmt(a['relprof'], '{:.4f}')} | {fmt(gib(comm[0]))} | {fmt(comm[1], '{:d}')} "
            f"| {fmt(gib(comm[2]))} | {fmt(a['replica_total'], '{:d}')} | {fmt(a['peak'], '{:d}')} | {cons} |"
        )
    return rows


def metric_table(arms: list[dict]) -> list[str]:
    rows = ["| arm | split | MR | MRR | H@1 | H@3 | H@10 |", "|---|---|---|---|---|---|---|"]
    for a in arms:
        for split in ("valid", "test"):
            m = a[split]
            if m:
                rows.append(
                    f"| {a['name']} | {split} | {m['MR']:.2f} | {m['MRR']:.4f} | {m['H1']:.4f} "
                    f"| {m['H3']:.4f} | {m['H10']:.4f} |"
                )
    return rows


def check_equiv(arms: list[dict], ref_log: Path | None) -> list[str]:
    problems = []
    first = arms[0]
    if ref_log is not None:
        ref = [int(l) for _, l, _ in EPOCH_RE.findall(read(ref_log))]
        n = len(first["loss"])
        if not ref:
            problems.append(f"reference log {ref_log} has no epochs")
        elif ref[:n] != first["loss"]:
            problems.append(f"{first['name']}: loss_sum differs from production reference {ref_log} (first {n} epochs)")
    for a in arms[1:]:
        if a["loss"] != first["loss"]:
            problems.append(f"{a['name']}: per-epoch loss_sum differs from {first['name']}")
        if a["sha"] is None or a["sha"] != first["sha"]:
            problems.append(f"{a['name']}: checkpoint sha256 differs from {first['name']}")
    return problems


def quality_summary(arms: list[dict]) -> list[str]:
    groups: dict[str, list[dict]] = {}
    for a in arms:
        groups.setdefault(re.sub(r"_s\d+$", "", a["name"]), []).append(a)
    rows = [
        "| group | seeds | split | MR | MRR | H@1 | H@3 | H@10 | train s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for g, members in groups.items():
        for split in ("valid", "test"):
            ms = [a[split] for a in members if a[split]]
            if not ms:
                continue
            cells = []
            for k in ("MR", "MRR", "H1", "H3", "H10"):
                vals = [m[k] for m in ms]
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                cells.append(f"{statistics.mean(vals):.2f}±{sd:.2f}" if k == "MR" else f"{statistics.mean(vals):.4f}±{sd:.4f}")
            totals = [a["total"] for a in members if a["total"] is not None]
            t = f"{statistics.mean(totals):.1f}" if totals else "-"
            rows.append(f"| {g} | {len(ms)} | {split} | " + " | ".join(cells) + f" | {t} |")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True)
    ap.add_argument("--check", choices=("equiv", "quality", "none"), default="none")
    ap.add_argument("--ref-log", type=Path)
    ap.add_argument("arms", nargs="+", metavar="NAME=DIR")
    args = ap.parse_args()

    arms = []
    for spec in args.arms:
        name, _, d = spec.partition("=")
        arms.append(parse_arm(name, Path(d)))

    print(f"## {args.title}\n")
    problems = [f"{a['name']}: train log missing or incomplete ({a['dir']}/train.log)" for a in arms if not a["ok"]]
    for a in arms:
        if a["cons"] is not None and a["cons"] != (0, 0):
            problems.append(f"{a['name']}: replica/relation mismatch {a['cons']}")
    print("\n".join(timing_table(arms)))
    if any(a["test"] or a["valid"] for a in arms):
        print()
        print("\n".join(metric_table(arms)))
    if args.check == "quality":
        print()
        print("\n".join(quality_summary(arms)))
    if args.check == "equiv":
        problems += check_equiv(arms, args.ref_log)
        ref = f"; first arm vs {args.ref_log}" if args.ref_log else ""
        print(f"\nequivalence: per-epoch loss_sum + checkpoint sha256 vs {arms[0]['name']}{ref}")
    print()
    if problems:
        for p in problems:
            print(f"FAIL {p}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
