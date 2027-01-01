"""Wikidata5M transductive (4,594,485 entities / 822 relations / 20,614,279 train triples) for mobiuse-dist.

Source: https://deepgraphlearning.github.io/project/wikidata5m (wikidata5m_transductive.tar.gz);
<raw>/wikidata5m_transductive_{train,valid,test}.txt lines are "head<TAB>relation<TAB>tail" with
Wikidata ids (Q.../P...). The official train / valid / test split is kept. Ids are the positions
in the bytewise-sorted unique names over all three splits, as train.cu does for text datasets.

Output (int32, row = (h, r, t)):
    <out>/train.bin  valid.bin  test.bin  meta.txt ("entities relations train valid test")
    <out>/entities.txt  relations.txt  (line i = name of id i)

    python prep_wikidata5m.py --raw ../data/Wikidata5M/raw --out ../data/Wikidata5M
"""

import argparse
import os
import time

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="../data/Wikidata5M/raw")
    parser.add_argument("--out", default="../data/Wikidata5M")
    args = parser.parse_args()

    begin = time.time()
    splits = {}
    for name in ("train", "valid", "test"):
        path = os.path.join(args.raw, "wikidata5m_transductive_%s.txt" % name)
        splits[name] = pd.read_csv(path, sep="\t", header=None, dtype=str, engine="c", quoting=3).to_numpy()
        assert splits[name].shape[1] == 3, (path, splits[name].shape)
    print("read %s in %.1fs" % ({k: len(v) for k, v in splits.items()}, time.time() - begin), flush=True)

    rows = np.concatenate(list(splits.values()))
    entity_names = np.unique(np.concatenate([rows[:, 0], rows[:, 2]]).astype(np.bytes_))
    relation_names = np.unique(rows[:, 1].astype(np.bytes_))
    os.makedirs(args.out, exist_ok=True)
    for name, ids in splits.items():
        triples = np.empty(ids.shape, dtype=np.int32)
        triples[:, 0] = np.searchsorted(entity_names, ids[:, 0].astype(np.bytes_))
        triples[:, 1] = np.searchsorted(relation_names, ids[:, 1].astype(np.bytes_))
        triples[:, 2] = np.searchsorted(entity_names, ids[:, 2].astype(np.bytes_))
        triples.tofile(os.path.join(args.out, name + ".bin"))
    for file_name, names in (("entities.txt", entity_names), ("relations.txt", relation_names)):
        with open(os.path.join(args.out, file_name), "wb") as f:
            f.write(b"\n".join(names) + b"\n")
    counts = (len(entity_names), len(relation_names), len(splits["train"]), len(splits["valid"]), len(splits["test"]))
    with open(os.path.join(args.out, "meta.txt"), "w") as f:
        f.write("%d %d %d %d %d\n" % counts)
    print("entities=%d relations=%d train=%d valid=%d test=%d (%.1fs)" % (counts + (time.time() - begin,)))


if __name__ == "__main__":
    main()
