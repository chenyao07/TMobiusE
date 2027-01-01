"""RotatE-style low-frequency positive oversampling for text KG datasets (Task §KG的train处理).

Reads <src>/train.txt (lines "h r t"), weights each triple by
    w = 1 / sqrt(n_hr + n_rt + 6)
using counts on the original train only, draws N extra rows with replacement, writes
    <out>/train.txt  = shuffle(original N rows || N draws)   (seeded)
    <out>/valid.txt  = copy of <src>/valid.txt
    <out>/test.txt   = copy of <src>/test.txt
Does not modify <src>. Refuses to overwrite an existing <out>/train.txt.

    python prep_train_weighted.py --src ../data/FB15k --out ../data/FB15k_weighted
    python prep_train_weighted.py --src /mnt/home/ltt/data/FB15k --out /mnt/home/ltt/data/FB15k_weighted --seed 1
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import statistics
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="original dataset directory (train/valid/test.txt)")
    parser.add_argument("--out", type=Path, required=True, help="new dataset directory (created; train.txt must not exist)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    src_train = args.src / "train.txt"
    if not src_train.is_file():
        raise SystemExit(f"missing {src_train}")
    for split in ("valid.txt", "test.txt"):
        if not (args.src / split).is_file():
            raise SystemExit(f"missing {args.src / split}")

    dst_train = args.out / "train.txt"
    if dst_train.exists():
        raise SystemExit(f"refusing to overwrite {dst_train}")

    rows = [line for line in src_train.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Keep raw row text so spacing/tabs match the source line for each index.
    triples = []
    for row in rows:
        parts = row.split()
        if len(parts) < 3:
            raise SystemExit(f"expected h r t columns in {src_train}")
        triples.append((parts[0], parts[1], parts[2]))
    N = len(triples)
    if N == 0:
        raise SystemExit(f"empty {src_train}")

    hr = Counter((h, r) for h, r, t in triples)
    rt = Counter((r, t) for h, r, t in triples)
    weights = [1.0 / math.sqrt(hr[h, r] + rt[r, t] + 6) for h, r, t in triples]

    rng = random.Random(args.seed)
    extra = rng.choices(range(N), weights=weights, k=N)
    indices = list(range(N)) + extra
    rng.shuffle(indices)

    args.out.mkdir(parents=True, exist_ok=True)
    with dst_train.open("x", encoding="utf-8") as f:
        for i in indices:
            f.write(rows[i] + "\n")
    for split in ("valid.txt", "test.txt"):
        dst = args.out / split
        if dst.exists():
            raise SystemExit(f"refusing to overwrite {dst}")
        shutil.copyfile(args.src / split, dst)

    mean_w = statistics.fmean(weights)
    print(f"src={args.src}")
    print(f"out={args.out}")
    print(f"seed={args.seed}")
    print(f"original_rows={N}")
    print(f"weighted_rows={len(indices)}")
    print(f"unique_triples={len(set(triples))}")
    print(f"extra_unique_drawn={len(set(extra))}")
    print(f"weight_mean={mean_w:.6f} weight_min={min(weights):.6f} weight_max={max(weights):.6f}")


if __name__ == "__main__":
    main()
