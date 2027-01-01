# -*- coding: utf-8 -*-
#
# CPU self-tests of the T4.11 code (no GPU, no training run):
#
#   python tests/tmobiuse/test_u11_cpu.py --stream_lib /tmp/u11/libu11stream.so
#
# 1. u8_dist / fp32_dist against a scalar reference of the U00 pair distance and sign (k = 1..3);
# 2. one U02 step against a scalar reference of the U00 step (duplicate ids, filtered and masked
#    cells, inactive hinges, residual Acc, clip, wrap);
# 3. U01 and U02 agree exactly on byte-grid inputs with lr_shift = 0 (no rounding involved);
# 4. the stream library: determinism, per-epoch coverage, same-entity Bern negatives, threaded
#    prefetch = direct calls, FB15k gives the U00 473 steps / epoch;
# 5. the sorted_names mapping equals p1/data/FB15k_bin and the splits contain no repeated triple
#    (so the evaluator's membership mask equals eval_full_filtered's per-occurrence subtraction);
# 6. checkpoint round trip in both layouts.

import argparse
import os
import random
import sys
import tempfile

import numpy as np
import torch as th

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'python'))

from dglke.dataloader.KGDataset import KGDatasetSortedNames  # noqa: E402
from dglke.models.pytorch.tmobiuse import fp32_dist, u8_dist  # noqa: E402
from dglke.models.pytorch.tmobiuse_engine import KnownTriples, TMobiusFP32Engine, TMobiusUINT8Engine  # noqa: E402
from dglke.tmobiuse.checkpoint import read_table, write_table  # noqa: E402
from dglke.tmobiuse.stream import U00Stream  # noqa: E402


def fold(u):
    return min(u, 256 - u)


def ref_dist(x, y, k):
    """Scalar U00 pair distance: (dist, signs d dist / d x)."""
    q, shift = 1 << k, 1 << (8 - k)
    total, signs = 0, []
    for l in range(0, len(x), 2):
        best = None
        for j in range(q):
            u0 = (x[l] - y[l] + j * shift) & 255
            u1 = (x[l + 1] - y[l + 1] + j * shift) & 255
            s = fold(u0) + fold(u1)
            if best is None or s < best:
                best, us = s, (u0, u1)
        total += best
        signs += [1 if u < 128 else -1 for u in us]
    return total, signs


def ref_step(ent, rel, acc_e, acc_r, pos, neg, bern, margin, k, shift, max_step, known):
    dim = len(ent[0])
    ge, gr = {}, {}
    loss = 0

    def add(g, row, vec, scale=1):
        cur = g.setdefault(row, [0] * dim)
        for c in range(dim):
            cur[c] += scale * vec[c]

    for (h, r, t), negs in zip(pos, neg):
        p = [(a + b) & 255 for a, b in zip(ent[h], rel[r])]
        qv = [(a - b) & 255 for a, b in zip(ent[t], rel[r])]
        pd, ps = ref_dist(p, ent[t], k)
        n, st, sh = 0, [0] * dim, [0] * dim
        for tp in negs[:bern]:
            if tp == t or (h, r, tp) in known:
                continue
            nd, ns = ref_dist(p, ent[tp], k)
            if margin + pd - nd > 0:
                loss += margin + pd - nd
                n += 1
                st = [a + b for a, b in zip(st, ns)]
                add(ge, tp, ns, -1)
        for hp in negs[bern:]:
            if hp == h or (hp, r, t) in known:
                continue
            nd, ns = ref_dist(ent[hp], qv, k)
            if margin + pd - nd > 0:
                loss += margin + pd - nd
                n += 1
                sh = [a + b for a, b in zip(sh, ns)]
                add(ge, hp, ns)
        v = [n * s for s in ps]
        add(ge, h, [a - b for a, b in zip(st, v)])
        add(gr, r, [a + b - c for a, b, c in zip(st, sh, v)])
        add(ge, t, [a - b for a, b in zip(v, sh)])

    def apply(table, acc, g):
        for row, grad in g.items():
            for c in range(dim):
                u = acc[row][c] + grad[c]
                step = u >> shift
                if max_step > 0:
                    step = max(-max_step, min(max_step, step))
                acc[row][c] = u & ((1 << shift) - 1)
                table[row][c] = (table[row][c] + step) & 255

    apply(ent, acc_e, ge)
    apply(rel, acc_r, gr)
    return loss


def check(name, condition):
    print('{:<70s} {}'.format(name, 'OK' if condition else 'FAIL'), flush=True)
    if not condition:
        raise SystemExit(1)


def test_distances():
    gen = th.Generator().manual_seed(7)
    for k in (1, 2, 3):
        x = th.randint(0, 256, (64, 10), generator=gen, dtype=th.int16)
        y = th.randint(0, 256, (64, 10), generator=gen, dtype=th.int16)
        y[:8] = x[:8]                      # zero distance
        y[8:16] = (x[8:16] + 128) & 255    # U = 128 boundaries
        y[16:24] = (x[16:24] + 64) & 255   # twist ties for k >= 2
        dist, sign = u8_dist(x, y, k, need_sign=True)
        ok = True
        for i in range(x.shape[0]):
            d, s = ref_dist(x[i].tolist(), y[i].tolist(), k)
            ok &= int(dist[i]) == d and sign[i].tolist() == s
        check('u8_dist == scalar U00 reference, k={}'.format(k), ok)
        fd, fs = fp32_dist(x.float() / 256, y.float() / 256, k, need_sign=True)
        check('fp32_dist == u8_dist / 256 on the byte grid, k={}'.format(k),
              th.equal(fd * 256, dist.float()) and th.equal(fs, sign))


def make_case(seed, n_entities=12, n_relations=3, dim=6, batch=9, bern=3):
    rng = random.Random(seed)
    table = np.array([[rng.randrange(256) for _ in range(dim)] for _ in range(n_entities + n_relations)], np.uint8)
    pos = [(rng.randrange(n_entities), rng.randrange(n_relations), rng.randrange(n_entities)) for _ in range(batch)]
    pos[3] = pos[1]                      # duplicate positive
    neg = [[rng.randrange(n_entities) for _ in range(2 * bern)] for _ in range(batch)]
    neg[0][0] = pos[0][2]                # equals the replaced tail
    neg[2][bern] = pos[2][0]             # equals the replaced head
    known = set(pos) | {(pos[4][0], pos[4][1], neg[4][1]), (neg[5][bern + 1], pos[5][1], pos[5][2])}
    return table, pos, neg, known


def test_u02_step():
    n_entities, bern = 12, 3
    for seed, margin, shift, max_step in ((1, 300, 2, 0), (2, 150, 3, 2), (3, 600, 0, 0), (4, 400, 9, 1)):
        table, pos, neg, known = make_case(seed)
        known_t = KnownTriples(np.array(sorted(known)), n_entities, 3, th.device('cpu'))
        engine = TMobiusUINT8Engine(table, n_entities, 1, margin, shift, max_step, known_t, bern, th.device('cpu'))
        ent = [list(map(int, row)) for row in table[:n_entities]]
        rel = [list(map(int, row)) for row in table[n_entities:]]
        acc_e = [[0] * table.shape[1] for _ in ent]
        acc_r = [[0] * table.shape[1] for _ in rel]
        ok = True
        for _ in range(3):
            loss = ref_step(ent, rel, acc_e, acc_r, pos, neg, bern, margin, 1, shift, max_step, known)
            engine.step(th.tensor(pos), th.tensor(neg))
            ok &= engine.counters.drain()['loss_sum'] == loss
            e, r = engine.tables()
            ok &= e.tolist() == ent and r.tolist() == rel
            ok &= engine.entity.acc.tolist() == acc_e and engine.relation.acc.tolist() == acc_r
        check('U02 3 steps == scalar U00 step (margin={}, lr_shift={}, max_step={})'.format(
            margin, shift, max_step), ok)


def test_u01_vs_u02():
    n_entities, bern = 12, 3
    for seed, margin, max_step in ((5, 300, 0), (6, 500, 3)):
        table, pos, neg, known = make_case(seed)
        known_t = KnownTriples(np.array(sorted(known)), n_entities, 3, th.device('cpu'))
        u01 = TMobiusFP32Engine(table, n_entities, 1, margin, 0, max_step, known_t, bern, th.device('cpu'))
        u02 = TMobiusUINT8Engine(table, n_entities, 1, margin, 0, max_step, known_t, bern, th.device('cpu'))
        ok = True
        for _ in range(3):
            u01.step(th.tensor(pos), th.tensor(neg))
            u02.step(th.tensor(pos), th.tensor(neg))
            a, b = u01.counters.drain(), u02.counters.drain()
            ok &= a == b
            for x, y in zip(u01.tables(), u02.tables()):
                ok &= th.equal((x * 256).round().long() % 256, y.long()) and th.equal(x * 256, (x * 256).round())
        check('U01 == U02 on the byte grid, lr_shift=0 (max_step={})'.format(max_step), ok)


def test_stream(lib, data_root):
    rng = np.random.RandomState(3)
    n_entities, n_relations = 40, 4
    train = np.unique(np.stack([rng.randint(0, n_entities, 300), rng.randint(0, n_relations, 300),
                                rng.randint(0, n_entities, 300)], 1), axis=0).astype(np.int32)
    args = (train, train, n_entities, n_relations, 8, 5, 16, 1, True, 0, lib)
    a, b = U00Stream(*args), U00Stream(*args)
    check('stream init bytes deterministic', np.array_equal(a.init_bytes, b.init_bytes))
    steps = a.steps
    direct = []
    for _ in range(3 * steps):
        pos = np.empty((a.capacity, 3), np.int32)
        neg = np.empty((a.capacity, 10), np.int32)
        epoch, step = np.zeros(1, np.int32), np.zeros(1, np.int32)
        p32 = lambda arr: arr.ctypes.data_as(__import__('ctypes').POINTER(__import__('ctypes').c_int32))  # noqa: E731
        count = a.lib.u11_stream_next(a.handle, p32(pos), p32(neg), p32(epoch), p32(step))
        direct.append((int(epoch[0]), int(step[0]), pos[:count].copy(), neg[:count].copy()))
    threaded = [(e, s, p.numpy().copy(), n.numpy().copy()) for e, s, p, n in b.batches(3 * steps, prefetch=2)]
    same = all(x[0] == y[0] and x[1] == y[1] and np.array_equal(x[2], y[2]) and np.array_equal(x[3], y[3])
               for x, y in zip(direct, threaded))
    check('threaded prefetch == direct calls, digests equal', same and a.digest() == b.digest())
    cover = True
    for epoch in range(3):
        rows = np.concatenate([p for e, _, p, _ in direct if e == epoch])
        cover &= np.array_equal(np.unique(rows, axis=0), train) and rows.shape[0] == train.shape[0]
    check('every epoch uses each training triple exactly once', cover)
    pos_all = np.concatenate([p for _, _, p, _ in direct])
    neg_all = np.concatenate([n for _, _, _, n in direct])
    check('same-entity bern: both halves identical, in range, e != h',
          neg_all.shape[1] == 10 and np.array_equal(neg_all[:, :5], neg_all[:, 5:])
          and neg_all.min() >= 0 and neg_all.max() < n_entities
          and (neg_all[:, :5] != pos_all[:, 0:1]).all())
    gen = b.batches(10 * steps, prefetch=4)
    next(gen)
    gen.close()
    check('early close of the prefetch generator returns', True)
    a.close()
    b.close()

    fb = KGDatasetSortedNames(os.path.join(data_root, 'FB15k'), 'FB15k')
    fb_train = np.stack(fb.train, 1)
    fb_known = np.concatenate([np.stack(s, 1) for s in (fb.train, fb.valid, fb.test)])
    stream = U00Stream(fb_train, fb_known, fb.n_entities, fb.n_relations, 16, 5, 1024, 1, True, 0, lib)
    check('FB15k stream: 473 steps / epoch as U00 (got {})'.format(stream.steps), stream.steps == 473)
    rows = np.concatenate([p.numpy().copy() for _, _, p, _ in stream.batches(stream.steps)])
    check('FB15k epoch 1 covers the training set once',
          rows.shape[0] == fb_train.shape[0] and np.array_equal(np.unique(rows, axis=0), np.unique(fb_train, axis=0)))
    stream.close()
    return fb


def test_mapping(fb, bin_root):
    ok = True
    for split in ('train', 'valid', 'test'):
        ref = np.fromfile(os.path.join(bin_root, split + '.bin'), dtype='<i4').reshape(-1, 3)
        ok &= np.array_equal(ref, np.stack(getattr(fb, split), 1))
    meta = open(os.path.join(bin_root, 'meta.txt')).read().split()
    check('sorted_names ids == p1/data/FB15k_bin (train/valid/test)', ok)
    check('entity / relation counts == meta.txt', [fb.n_entities, fb.n_relations] == [int(meta[0]), int(meta[1])])
    allt = np.concatenate([np.stack(s, 1) for s in (fb.train, fb.valid, fb.test)])
    dup = allt.shape[0] - np.unique(allt, axis=0).shape[0]
    check('no repeated triple over train+valid+test (repeats={})'.format(dup), dup == 0)


def test_checkpoint():
    rng = np.random.RandomState(0)
    with tempfile.TemporaryDirectory() as tmp:
        e8, r8 = rng.randint(0, 256, (5, 4)).astype(np.uint8), rng.randint(0, 256, (2, 4)).astype(np.uint8)
        write_table(os.path.join(tmp, 'a.bin'), e8, r8, 1)
        e, r, k = read_table(os.path.join(tmp, 'a.bin'))
        ok = np.array_equal(e, e8) and np.array_equal(r, r8) and k == 1
        ok &= os.path.getsize(os.path.join(tmp, 'a.bin')) == 20 + 7 * 4
        ef, rf = rng.rand(5, 4).astype(np.float32), rng.rand(2, 4).astype(np.float32)
        write_table(os.path.join(tmp, 'b.bin'), ef, rf, 2)
        e, r, k = read_table(os.path.join(tmp, 'b.bin'))
        ok &= np.array_equal(e, ef) and np.array_equal(r, rf) and k == 2
        try:
            write_table(os.path.join(tmp, 'a.bin'), e8, r8, 1)
            ok = False
        except FileExistsError:
            pass
    check('checkpoint round trip (U00 uint8 layout, fp32 layout, no overwrite)', ok)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stream_lib', required=True)
    parser.add_argument('--data_root', default='/home/ltt/local/data')
    parser.add_argument('--bin_root', default='/home/ltt/local/p1/data/FB15k_bin')
    args = parser.parse_args()
    th.set_num_threads(4)
    test_distances()
    test_u02_step()
    test_u01_vs_u02()
    fb = test_stream(args.stream_lib, args.data_root)
    test_mapping(fb, args.bin_root)
    test_checkpoint()
    print('ALL_CPU_TESTS_PASSED')


if __name__ == '__main__':
    main()
