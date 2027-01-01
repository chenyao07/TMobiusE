#!/usr/bin/env python3
"""Collect nvidia-smi peak memory from formal run_arm logs. No training."""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def parse_peak(text: str):
    m = re.search(r"peak_gpu_mem_mib max=(\d+) per_gpu=([0-9,]+)", text)
    if not m:
        return None
    per = [int(x) for x in m.group(2).split(",") if x]
    return int(m.group(1)), per


def _n_gpu(name: str) -> int:
    return 4 if "_p4" in name else 1


def _emit_arm_peak_rows(root: Path):
    """Rows from run_arm OUTDIR/train.log trees."""
    rows = 0
    if not root.is_dir():
        return 0
    for log in sorted(root.glob("*/train.log")):
        rows += 1
        name = log.parent.name
        parsed = parse_peak(log.read_text(errors="replace"))
        if not parsed:
            print("| {} | — | — | {} |".format(name, log))
            continue
        mx, per = parsed
        n_gpu = _n_gpu(name)
        show = per[:n_gpu] if n_gpu <= len(per) else per
        print(
            "| {} | {} | {} | {} |".format(
                name,
                n_gpu,
                max(show) if show else mx,
                ",".join(str(x) for x in show),
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sca-dir", default="results/scalability_p2")
    ap.add_argument("--quality-dir", default="results/quality")
    ap.add_argument("--mem-main-dir", default="results/memory_main")
    ap.add_argument("--e01-peak", default="../engine-ref/results/e76_mem_short/PEAK_ALL.txt")
    args = ap.parse_args()

    print("# Memory (nvidia-smi `memory.used`)")
    print()
    print("Primary paper table: `{}` e=3 shorts from `make verify-memory-main`.".format(args.mem_main_dir))
    print("Also lists formal `run_arm` peaks under `{}` and `{}`.".format(args.sca_dir, args.quality_dir))
    print()
    print("## Dual-GPU scalability peaks (formal run_arm)")
    print()
    print("Report **max** over the two active GPUs (`per_gpu[0]`, `per_gpu[1]`); ignore idle cards.")
    print()
    print("| run | max MiB | GPU0 | GPU1 | log |")
    print("|---|---:|---:|---:|---|")
    sca = Path(args.sca_dir)
    rows = 0
    if sca.is_dir():
        for log in sorted(sca.glob("*/train.log")):
            rows += 1
            parsed = parse_peak(log.read_text(errors="replace"))
            if not parsed:
                print("| {} | — | — | — | {} |".format(log.parent.name, log))
                continue
            _mx, per = parsed
            used = per[:2] if len(per) >= 2 else per + [None] * (2 - len(per))
            g0, g1 = used[0], used[1] if len(used) > 1 else "—"
            print(
                "| {} | {} | {} | {} | {} |".format(
                    log.parent.name, max(used[:2]), g0, g1, log
                )
            )
    if not rows:
        print("| *(none yet — run make verify-scalability)* | | | | |")
    print()
    print("## Quality 1/4 GPU formal peaks (run_arm under `{}`)".format(args.quality_dir))
    print()
    print("| run | GPUs | max MiB | per_gpu |")
    print("|---|---:|---:|---|")
    q_rows = _emit_arm_peak_rows(Path(args.quality_dir))
    if not q_rows:
        print("| *(none yet — train via verify-quality / quality-* when ckpt missing)* | | | |")
    print()
    print("## Main-recipe 1/4 GPU short peaks (`{}`)".format(args.mem_main_dir))
    print()
    print("| run | GPUs | max MiB | per_gpu |")
    print("|---|---:|---:|---|")
    main_dir = Path(args.mem_main_dir)
    main_rows = []
    if main_dir.is_dir():
        for log in sorted(main_dir.glob("*/train.log")):
            parsed = parse_peak(log.read_text(errors="replace"))
            if not parsed:
                main_rows.append((log.parent.name, "—", "—", "—"))
                continue
            mx, per = parsed
            name = log.parent.name
            n_gpu = _n_gpu(name)
            show = per[:n_gpu] if n_gpu <= len(per) else per
            main_rows.append(
                (
                    name,
                    n_gpu,
                    max(show) if show else mx,
                    ",".join(str(x) for x in show),
                )
            )
    required = [
        "w5m_p1",
        "w5m_p4_b8192",
        "freebase_p1_d80",
        "freebase_p4_d80",
        "freebase_p4_d256_e3",
    ]
    present = {row[0] for row in main_rows}
    missing = [name for name in required if name not in present]
    if not main_rows:
        print("| *(missing — run make verify-memory-main)* | | | |")
    for name, n_gpu, mx, per_s in main_rows:
        print("| {} | {} | {} | {} |".format(name, n_gpu, mx, per_s))
    if missing:
        print()
        print("verify-memory: missing memory_main logs:", ", ".join(missing))
        return 1
    print()
    print("## Optional: E01 short e=3 nvidia-smi (not the formal e76 table)")
    e01 = Path(args.e01_peak)
    if e01.is_file():
        print("```")
        print(e01.read_text().rstrip())
        print("```")
        print("Path:", e01)
        print("Formal E01 e76: `make abl-e01` / `../engine-ref/results/e76/SUMMARY.txt` "
              "(peak_alloc ≠ nvidia-smi).")
    else:
        print("*(absent — OK; formal E01 is under verify-ablation / abl-e01)*")
    print()
    print("Do not compare PyTorch `peak_allocated_mib` to nvidia-smi in the same column.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
