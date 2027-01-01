"""Full Freebase (86,054,151 entities / 14,824 relations / 338,586,276 triples) for mobiuse-dist.

Source: OpenKE's Freebase dump (the graph DGL-KE ships as Freebase.zip, SIGIR'20 Table 3); the
three stored members of https://thunlp.oss-cn-qingdao.aliyuncs.com/openke/Freebase.zip are
range-fetched by ../data/Freebase/raw/fetch.sh. triple2id.txt lines are "head<TAB>tail<TAB>relation".
As in the paper, the triples are shuffled and split 90% / 5% / 5% into train / valid / test.

Output (int32, row = (h, r, t), ids are the OpenKE ids):
    <out>/train.bin  valid.bin  test.bin  meta.txt ("entities relations train valid test")

    python prep_freebase.py --raw ../data/Freebase/raw --out ../data/Freebase
"""

import argparse
import os
import time

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="../data/Freebase/raw")
    parser.add_argument("--out", default="../data/Freebase")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    begin = time.time()
    with open(os.path.join(args.raw, "entity2id.txt")) as f:
        entities = int(f.readline())
    with open(os.path.join(args.raw, "relation2id.txt")) as f:
        relations = int(f.readline())
    path = os.path.join(args.raw, "triple2id.txt")
    with open(path) as f:
        count = int(f.readline())
    htr = pd.read_csv(path, sep="\t", header=None, skiprows=1, dtype=np.int32, engine="c").to_numpy()
    assert htr.shape == (count, 3), htr.shape
    triples = np.ascontiguousarray(htr[:, [0, 2, 1]])
    del htr
    assert triples[:, [0, 2]].min() >= 0 and triples[:, [0, 2]].max() < entities
    assert triples[:, 1].min() >= 0 and triples[:, 1].max() < relations
    print("read %d triples in %.1fs" % (count, time.time() - begin), flush=True)

    order = np.random.default_rng(args.seed).permutation(count)
    held = int(round(0.05 * count))
    splits = {"test": order[:held], "valid": order[held : 2 * held], "train": order[2 * held :]}
    os.makedirs(args.out, exist_ok=True)
    for name, index in splits.items():
        triples[np.sort(index)].tofile(os.path.join(args.out, name + ".bin"))
    with open(os.path.join(args.out, "meta.txt"), "w") as f:
        f.write("%d %d %d %d %d\n" % (entities, relations, len(splits["train"]), len(splits["valid"]), len(splits["test"])))
    print(
        "entities=%d relations=%d train=%d valid=%d test=%d (%.1fs)"
        % (entities, relations, len(splits["train"]), len(splits["valid"]), len(splits["test"]), time.time() - begin)
    )


if __name__ == "__main__":
    main()
