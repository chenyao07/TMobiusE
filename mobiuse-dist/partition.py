"""METIS entity partition of a KG for mobiuse-dist.

Relation types are ignored; the train graph is treated as an undirected simple graph and split
into P parts by METIS (pymetis). Vertex weight = degree + 1, so each part carries about the same
number of edge endpoints, i.e. the same training load (intra edges + half of its cross edges).
METIS still leaves ~1% imbalance; a greedy boundary refinement then equalises the loads exactly,
because the trainer packs every step with whole chunks and a part with even one chunk more than
the others needs an extra, heavier step that all GPUs wait for.

Entity ids follow train.cu's loader: sorted unique names over train/valid/test (FB15k, WN18), or
the ids of <data>/train.bin when <data>/meta.txt exists (Wikidata5M, Freebase: prep_*.py). Large
graphs use balance_bulk. Output: one partition id per line, line i = entity i.

    python partition.py --data ../data/FB15k --parts 4 --out partitions/FB15k_P4.txt
    python partition.py --data ../data/WN18 --parts 4 --out partitions/WN18_P4.txt
    python partition.py --data ../data/Wikidata5M --parts 4 --out partitions/Wikidata5M_P4.txt
    python partition.py --data ../data/Freebase --parts 4 --out partitions/Freebase_P4.txt

F01 Random initial partition (equal contiguous entity-ID blocks; record --seed, default 1):

    python partition.py --data ../data/Wikidata5M --parts 4 --method random --seed 1 \\
        --no-refine --out partitions/ablation/f01/Wikidata5M_P4_random_init.txt
"""

import argparse
import os
import time

import numpy as np
import pymetis


def equal_id_parts(n, P):
    """Assign entities 0..n-1 in ID order to P parts with sizes as equal as possible."""
    parts = np.empty(n, dtype=np.int64)
    base, extra = divmod(n, P)
    start = 0
    for p in range(P):
        size = base + (1 if p < extra else 0)
        parts[start : start + size] = p
        start += size
    return parts


def sorted_unique(x, return_inverse=False):
    """np.unique via sort; numpy 2.5's np.unique is ~50x slower than a sort on 1e8 int64."""
    if not return_inverse:
        x = np.sort(x)
        keep = np.empty(len(x), dtype=bool)
        keep[:1] = True
        np.not_equal(x[1:], x[:-1], out=keep[1:])
        return x[keep]
    order = np.argsort(x, kind="stable")
    s = x[order]
    first = np.empty(len(s), dtype=bool)
    first[:1] = True
    np.not_equal(s[1:], s[:-1], out=first[1:])
    inverse = np.empty(len(x), dtype=np.int64)
    inverse[order] = np.cumsum(first) - 1
    return s[first], inverse


def balance(parts, heads, tails, n, P, tol=30):
    """Greedy boundary refinement towards equal loads, in place.

    A part's load in side-units (full edge = 2, half edge = 1) is the sum of its entities' degrees.
    Entities move one at a time from the most overloaded part to an underloaded neighbour part,
    preferring moves that cut the fewest extra edges, until every part is within tol of the mean.
    """
    degree = np.bincount(np.concatenate([heads, tails]), minlength=n)
    keep = heads != tails
    a = np.concatenate([heads[keep], tails[keep]])
    b = np.concatenate([tails[keep], heads[keep]])
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    start = np.searchsorted(a, np.arange(n + 1))
    conn = np.zeros((n, P), dtype=np.int64)
    np.add.at(conn, (a, parts[b]), 1)
    load = np.bincount(parts, weights=degree, minlength=P)
    target = load.sum() / P
    moves = 0
    while True:
        excess = load - target
        p = int(np.argmax(excess))
        if excess[p] <= tol:
            break
        light = excess < 0
        members = np.flatnonzero(parts == p)
        reach = conn[members][:, light]
        q_light = np.flatnonzero(light)
        best_q = q_light[np.argmax(reach, axis=1)]
        gain = reach.max(axis=1) - conn[members, p]
        ok = (reach.max(axis=1) > 0) & (degree[members] <= excess[p] + tol)
        if not ok.any():
            break
        score = np.where(ok, gain * 1e6 - degree[members], -np.inf)
        i = int(np.argmax(score))
        v, q = int(members[i]), int(best_q[i])
        parts[v] = q
        load[p] -= degree[v]
        load[q] += degree[v]
        nb = b[start[v] : start[v + 1]]
        np.add.at(conn, (nb, p), -1)
        np.add.at(conn, (nb, q), 1)
        moves += 1
    print("balance moves=%d load=%s" % (moves, load.astype(int).tolist()))


def balance_bulk(parts, heads, tails, n, P, rel_tol=1e-4, rounds=200):
    """balance() for graphs with millions of entities, in place.

    Each round moves a batch of boundary entities of the most overloaded part at once: those with
    the best cut gain towards an underloaded neighbour part, as many as fit the excess of the
    source and the deficit of each target. Stops when every part is within rel_tol of the mean.
    """
    degree = np.bincount(heads, minlength=n) + np.bincount(tails, minlength=n)
    keep = heads != tails
    a = np.concatenate([heads[keep], tails[keep]])
    b = np.concatenate([tails[keep], heads[keep]])
    load = np.bincount(parts, weights=degree, minlength=P)
    target = load.sum() / P
    tol = max(1.0, rel_tol * target)
    moves = 0
    for _ in range(rounds):
        excess = load - target
        p = int(np.argmax(excess))
        if excess[p] <= tol:
            break
        sel = parts[a] == p
        src = a[sel]
        dst_part = parts[b[sel]]
        members, local = sorted_unique(src, return_inverse=True)
        conn = np.zeros((len(members), P), dtype=np.int64)
        np.add.at(conn, (local, dst_part), 1)
        light = np.flatnonzero(excess < 0)
        best = light[np.argmax(conn[:, light], axis=1)]
        reach = conn[np.arange(len(members)), best]
        gain = reach - conn[:, p]
        deg = degree[members]
        ok = (reach > 0) & (deg <= excess[p] - tol / 2)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            break
        idx = idx[np.lexsort((deg[idx], -gain[idx]))]
        room_src = excess[p] - tol / 2
        room = {int(q): -excess[q] for q in light}
        chosen = []
        for i in idx:
            q = int(best[i])
            d = deg[i]
            if d <= room_src and d <= room[q]:
                chosen.append(i)
                room_src -= d
                room[q] -= d
                if room_src <= 0:
                    break
        if not chosen:
            break
        chosen = np.asarray(chosen)
        v = members[chosen]
        q = best[chosen]
        parts[v] = q
        np.subtract.at(load, p, deg[chosen].sum())
        np.add.at(load, q, deg[chosen])
        moves += len(chosen)
    print("balance_bulk moves=%d load=%s" % (moves, load.astype(np.int64).tolist()), flush=True)


def load_bin(data):
    with open(os.path.join(data, "meta.txt")) as f:
        n = int(f.read().split()[0])
    train = np.fromfile(os.path.join(data, "train.bin"), dtype=np.int32).reshape(-1, 3)
    return n, train[:, 0].astype(np.int64), train[:, 2].astype(np.int64)


def load_text(data):
    splits = {}
    names = set()
    for split in ("train", "valid", "test"):
        rows = [line.split() for line in open(os.path.join(data, split + ".txt"))]
        splits[split] = rows
        for h, _, t in rows:
            names.add(h)
            names.add(t)
    # std::sort on std::string is bytewise; sorting the UTF-8 bytes matches it.
    order = sorted(names, key=lambda s: s.encode())
    index = {name: i for i, name in enumerate(order)}
    heads = np.array([index[h] for h, _, _ in splits["train"]], dtype=np.int64)
    tails = np.array([index[t] for _, _, t in splits["train"]], dtype=np.int64)
    return len(order), heads, tails


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/FB15k")
    parser.add_argument("--parts", type=int, default=4)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ufactor", type=int, default=30, help="METIS load imbalance, 1/1000")
    parser.add_argument("--start", default=None, help="balance this partition instead of running METIS")
    parser.add_argument(
        "--method",
        choices=("metis", "random"),
        default="metis",
        help="initial partition when --start is omitted: metis (default) or equal entity-ID blocks (F01)",
    )
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="skip greedy balance/balance_bulk (A10 Off / F01 init: write METIS/random or --start as-is)",
    )
    args = parser.parse_args()

    begin = time.time()
    large = os.path.exists(os.path.join(args.data, "meta.txt"))
    n, heads, tails = load_bin(args.data) if large else load_text(args.data)
    print("loaded entities=%d train=%d (%.0fs)" % (n, len(heads), time.time() - begin), flush=True)

    method = args.method
    if args.parts == 1:
        parts = np.zeros(n, dtype=np.int64)
        method = "trivial"
    else:
        if args.start:
            parts = np.loadtxt(args.start, dtype=np.int64)
            if parts.shape[0] != n:
                raise SystemExit("--start has %d rows, data has %d entities" % (parts.shape[0], n))
            method = "start"
            print("loaded --start %s (%.0fs)" % (args.start, time.time() - begin), flush=True)
        elif args.method == "random":
            # F01: contiguous equal-size labels by entity ID order; --seed is recorded for the recipe.
            parts = equal_id_parts(n, args.parts)
            counts = np.bincount(parts, minlength=args.parts).tolist()
            print(
                "random equal-id parts=%d seed=%d counts=%s (%.0fs)"
                % (args.parts, args.seed, counts, time.time() - begin),
                flush=True,
            )
        else:
            keep = heads != tails
            a = np.concatenate([heads[keep], tails[keep]])
            b = np.concatenate([tails[keep], heads[keep]])
            pairs = sorted_unique(a * n + b)
            del a, b
            b = (pairs % n).astype(np.int32)
            xadj = np.zeros(n + 1, dtype=np.int64)
            xadj[1:] = np.cumsum(np.bincount(pairs // n, minlength=n))
            del pairs
            degree = np.bincount(heads, minlength=n) + np.bincount(tails, minlength=n)
            print("metis graph vertices=%d adjacency=%d (%.0fs)" % (n, len(b), time.time() - begin), flush=True)
            options = pymetis.Options(seed=args.seed, ufactor=args.ufactor)
            _, parts = pymetis.part_graph(
                args.parts, xadj=xadj, adjncy=b, vweights=(degree + 1).astype(np.int64), options=options
            )
            del xadj, b
            parts = np.asarray(parts, dtype=np.int64)
            print("metis done (%.0fs)" % (time.time() - begin), flush=True)
        if not args.no_refine:
            if large:
                balance_bulk(parts, heads, tails, n, args.parts)
            else:
                balance(parts, heads, tails, n, args.parts)
        else:
            print("refine skipped (--no-refine)", flush=True)

    cross = parts[heads] != parts[tails]
    # Full-edge equivalents (N_full + 0.5*(N_tail+N_head)); side load is 2x these values.
    load = [
        int(((parts[heads] == p) & ~cross).sum()) + 0.5 * int((cross & ((parts[heads] == p) | (parts[tails] == p))).sum())
        for p in range(args.parts)
    ]
    side_load = [int(2 * x) for x in load]
    side_mean = sum(side_load) / max(args.parts, 1)
    side_max_mean = (max(side_load) / side_mean) if side_mean > 0 else 0.0
    print(
        "partition method=%s seed=%d parts=%d entities=%d train=%d cut=%.4f load=%s side_load=%s "
        "side_max_mean=%.6f ideal_speedup=%.3f refine=%d"
        % (
            method,
            args.seed,
            args.parts,
            n,
            len(heads),
            cross.mean(),
            [int(x) for x in load],
            side_load,
            side_max_mean,
            len(heads) / max(load) if load and max(load) > 0 else 0.0,
            0 if args.no_refine or args.parts == 1 else 1,
        ),
        flush=True,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savetxt(args.out, parts, fmt="%d")
    print("wrote %s (%.0fs)" % (args.out, time.time() - begin), flush=True)


if __name__ == "__main__":
    main()
