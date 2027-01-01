#!/usr/bin/env python3
"""Build the reproduction report from this run's logs vs reference/."""
from __future__ import annotations

import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REF = REPO / "reference"
OUT = HERE / "results" / "report"
RUN = HERE / "results" / "repro"

METRIC = r"MR=([\d.]+) MRR=([\d.]+) HIT@10=([\d.]+) HIT@3=([\d.]+) HIT@1=([\d.]+)"
PESS = re.compile(r"^test_pessimistic " + METRIC, re.M)
W5M = re.compile(r"^test tie_rule=pessimistic " + METRIC, re.M)
UF = re.compile(r"^uniform_filtered \(.*?\): MR=([\d.]+) MRR=([\d.]+)", re.M)
SF = re.compile(r"^paper \(.*?\): MR=([\d.]+) MRR=([\d.]+)", re.M)
TIME = re.compile(r"train_total_time_sec=([\d.]+)")


def read(path: Path) -> str:
    return path.read_text(errors="replace") if path.is_file() else ""


def paper_round(value: float, digits: int) -> Decimal:
    quant = Decimal("1").scaleb(-digits)
    return Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP)


def paper_mrr(name: str, got: float, paper: float) -> str:
    digits = 3
    ok = paper_round(got, digits) == paper_round(paper, digits)
    return "OK" if ok else "DIFF"


def row(exp, paper, repro, status):
    diff = ""
    if paper is not None and repro is not None:
        try:
            diff = f"{float(repro) - float(paper):+.4g}"
        except (TypeError, ValueError):
            diff = ""
    return f"| {exp} | {paper if paper is not None else '-'} | {repro if repro is not None else '-'} | {diff or '-'} | {status} |"


def quality_rows(paper):
    rows = []
    q = HERE / "results" / "quality"
    mapping = [
        ("fb15k_p1", "filtered"),
        ("fb15k_p4", "filtered"),
        ("wn18_p1", "filtered"),
        ("wn18_p4", "filtered"),
        ("w5m_p1", "w5m"),
        ("w5m_p4", "w5m"),
        ("w5m_p4_b8192", "w5m"),
        ("freebase_p4_d256", "fb"),
        ("freebase_p1_d80", "fb"),
        ("freebase_p4_d80", "fb"),
        ("freebase_p4_d256_e68", "fb"),
        ("fb15k_p1_d2560", "filtered"),
    ]
    for name, kind in mapping:
        text = read(q / f"{name}.test.log")
        pref = paper["quality"].get(name, {})
        if kind == "filtered":
            m = PESS.search(text)
            got = float(m.group(2)) if m else None
            pref_v = pref.get("MRR")
            status = "MISSING" if got is None else paper_mrr(name, got, pref_v)
            rows.append(row(f"{name} MRR", pref_v, None if got is None else f"{got:.4f}", status))
        elif kind == "w5m":
            m = W5M.search(text)
            got = float(m.group(2)) if m else None
            pref_v = pref.get("MRR")
            status = "MISSING" if got is None else paper_mrr(name, got, pref_v)
            rows.append(row(f"{name} MRR", pref_v, None if got is None else f"{got:.4f}", status))
        else:
            uf = UF.search(text)
            sf = SF.search(text)
            got_uf = float(uf.group(2)) if uf else None
            got_sf = float(sf.group(2)) if sf else None
            pref_uf = pref.get("UF_MRR")
            pref_sf = pref.get("SF_MRR")
            st_uf = "MISSING" if got_uf is None else paper_mrr(name, got_uf, pref_uf)
            st_sf = "MISSING" if got_sf is None else paper_mrr(name, got_sf, pref_sf)
            rows.append(row(f"{name} UF MRR", pref_uf, None if got_uf is None else f"{got_uf:.4f}", st_uf))
            rows.append(row(f"{name} SF MRR", pref_sf, None if got_sf is None else f"{got_sf:.4f}", st_sf))
        tlog = q / name / "train.log"
        tm = TIME.search(read(tlog))
        if pref.get("train_s") is not None:
            got_t = float(tm.group(1)) if tm else None
            rows.append(row(f"{name} time", pref.get("train_s"), None if got_t is None else f"{got_t:.3f}", "仅报告"))
    return rows


def main() -> int:
    paper = json.loads((REF / "paper_results.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Reproduction report",
        "",
        "Measured numbers come from this run. Paper values are reference only.",
        "",
        "## 1 Quality",
        "",
        "| Experiment | Paper | Reproduced | Difference | Status |",
        "|---|---:|---:|---:|---|",
    ]
    lines.extend(quality_rows(paper))
    lines += ["", "## 2 Scalability and memory", ""]
    sca = HERE / "results/scalability_p2/scalability.md"
    mem = HERE / "results/memory/memory.md"
    mem_main = HERE / "results/memory_main"
    lines.append(f"- scalability: `{sca}` exists={sca.is_file()}")
    lines.append(f"- memory: `{mem}` exists={mem.is_file()}")
    lines.append(f"- memory-main: `{mem_main}` exists={mem_main.is_dir()}")
    lines += ["", "## 3 PTQ", ""]
    ptq = HERE / "results/ptq/ptq.md"
    lines.append(f"- `{ptq}` exists={ptq.is_file()}")
    lines += ["", "## 4 Ablation", ""]
    abl = HERE / "ablation/formal/summary.md"
    e01 = REPO / "engine-ref/results/e76/SUMMARY.txt"
    lines.append(f"- `{abl}` exists={abl.is_file()}")
    lines.append(f"- `{e01}` exists={e01.is_file()}")
    lines += ["", "## 5 Our FULL / T / Freebase points", ""]
    lines.append("| Experiment | Paper | Reproduced | Difference | Status |")
    lines.append("|---|---:|---:|---:|---|")
    q = HERE / "results" / "quality"
    ours = [
        ("fb15k_p1_d2560 MRR", "fb15k_p1_d2560", "filtered", paper["quality"]["fb15k_p1_d2560"]["MRR"]),
        ("freebase_p4_d256 UF", "freebase_p4_d256", "uf", paper["quality"]["freebase_p4_d256"]["UF_MRR"]),
        ("freebase_p4_d256 SF", "freebase_p4_d256", "sf", paper["quality"]["freebase_p4_d256"]["SF_MRR"]),
        ("freebase_p4_d256_e68 UF", "freebase_p4_d256_e68", "uf", paper["quality"]["freebase_p4_d256_e68"]["UF_MRR"]),
        ("freebase_p4_d256_e68 SF", "freebase_p4_d256_e68", "sf", paper["quality"]["freebase_p4_d256_e68"]["SF_MRR"]),
        ("T FB15k TMobiusE", "fb15k_p4", "filtered", paper["same_machine_t"]["fb15k_tmobiuse"]["MRR"]),
        ("T WN18 TMobiusE", "wn18_w06_p4", "filtered", paper["same_machine_t"]["wn18_tmobiuse"]["MRR"]),
        ("T Wikidata5M TMobiusE", "w5m_p4", "w5m", paper["same_machine_t"]["w5m_tmobiuse"]["MRR"]),
    ]
    for label, name, kind, pref_v in ours:
        log = q / f"{name}.test.log"
        if name == "wn18_w06_p4":
            for cand in (
                q / "wn18_w06_p4.test.log",
                HERE / "results/scalability_p2/wn18_p4.test.log",
                HERE / "results/quality_average/wn18_w06_p4.test.log",
            ):
                if cand.is_file():
                    log = cand
                    break
        text = read(log)
        got = None
        if kind == "filtered":
            m = PESS.search(text)
            got = float(m.group(2)) if m else None
        elif kind == "w5m":
            m = W5M.search(text)
            got = float(m.group(2)) if m else None
        elif kind == "uf":
            m = UF.search(text)
            got = float(m.group(2)) if m else None
        else:
            m = SF.search(text)
            got = float(m.group(2)) if m else None
        status = "MISSING" if got is None else paper_mrr(name, got, pref_v)
        lines.append(row(label, pref_v, None if got is None else f"{got:.4f}", status))
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text)
    (RUN / "report.md").write_text(text)
    print(text)
    print(f"wrote {OUT / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
