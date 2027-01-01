# -*- coding: utf-8 -*-
#
# Checkpoints match v2 train_bin SoA layout:
#   UINT8: int32 header [MBSA, rows, dim, E, R, k] then data1 (rows*pairs) then data2.
#   FP32:  same header plus a 7th field 32, then float32 data1 then data2 in [0, 1).
# Entity/relation arrays passed in/out are (n, dim) with columns [data1 | data2].

import hashlib
import os

import numpy as np

from stream import rows_to_soa_planes, soa_planes_to_rows

FP32_TAG = 32
CHECKPOINT_MAGIC = 0x4153424D  # "MBSA"


def write_table(path, entity, relation, k):
    entity = np.ascontiguousarray(entity)
    relation = np.ascontiguousarray(relation)
    n_entities, dim = entity.shape
    n_relations = relation.shape[0]
    if dim % 2:
        raise ValueError('dim must be even')
    table = np.concatenate([entity, relation], 0)
    rows = n_entities + n_relations
    header = [CHECKPOINT_MAGIC, rows, dim, n_entities, n_relations, k]
    if entity.dtype == np.float32:
        header.append(FP32_TAG)
        pairs = dim // 2
        data1 = np.ascontiguousarray(table[:, :pairs], dtype='<f4')
        data2 = np.ascontiguousarray(table[:, pairs:], dtype='<f4')
        payload = data1.tobytes() + data2.tobytes()
    elif entity.dtype == np.uint8:
        payload = rows_to_soa_planes(table).tobytes()
    else:
        raise ValueError('unsupported table dtype {}'.format(entity.dtype))
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    digest = hashlib.sha256()
    with open(path, 'xb') as f:
        for block in (np.asarray(header, dtype='<i4').tobytes(), payload):
            f.write(block)
            digest.update(block)
    return digest.hexdigest()


def write_acc(path, entity_acc, relation_acc):
    """UINT8 Acc dump (debug only; train_bin does not emit Acc). Plane-major after a 6-int header."""
    entity_acc = np.ascontiguousarray(entity_acc)
    relation_acc = np.ascontiguousarray(relation_acc)
    if entity_acc.dtype not in (np.uint8, np.int16) or relation_acc.dtype != entity_acc.dtype:
        raise ValueError('Acc dtype must be uint8 or int16')
    n_entities, dim = entity_acc.shape
    n_relations = relation_acc.shape[0]
    table = np.concatenate([entity_acc, relation_acc], 0)
    pairs = dim // 2
    header = np.asarray(
        [CHECKPOINT_MAGIC, n_entities + n_relations, dim, n_entities, n_relations,
         8 if entity_acc.dtype == np.uint8 else 16],
        dtype='<i4')
    plane1 = np.ascontiguousarray(table[:, :pairs])
    plane2 = np.ascontiguousarray(table[:, pairs:])
    payload = plane1.tobytes() + plane2.tobytes()
    digest = hashlib.sha256()
    with open(path, 'xb') as f:
        for block in (header.tobytes(), payload):
            f.write(block)
            digest.update(block)
    return digest.hexdigest()


def state_bytes(n_entities, n_relations, dim, dtype):
    """Declared embedding / Acc sizes in bytes for the E01 memory breakdown."""
    rows = n_entities + n_relations
    if dtype == 'uint8':
        emb = rows * dim
        acc = rows * dim
    elif dtype == 'float32':
        emb = rows * dim * 4
        acc = 0
    else:
        raise ValueError(dtype)
    return dict(embedding_bytes=emb, acc_bytes=acc, table_rows=rows, dim=dim)


def read_table(path):
    """Returns (entity, relation, k): uint8 or float32 arrays in [data1|data2] row layout."""
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        first = np.frombuffer(f.read(4), dtype='<i4')[0]
        if first == CHECKPOINT_MAGIC:
            rows, dim, n_entities, n_relations, k = np.frombuffer(f.read(20), dtype='<i4').tolist()
            cells = rows * dim
            rest = size - 24
            if rest == cells:
                flat = np.frombuffer(f.read(cells), dtype=np.uint8)
                table = soa_planes_to_rows(flat, rows, dim)
            elif rest == 4 + 4 * cells:
                tag = np.frombuffer(f.read(4), dtype='<i4')[0]
                if tag != FP32_TAG:
                    raise ValueError('bad FP32 tag in {}'.format(path))
                flat = np.frombuffer(f.read(4 * cells), dtype='<f4')
                pairs = dim // 2
                data1 = flat[:rows * pairs].reshape(rows, pairs)
                data2 = flat[rows * pairs:].reshape(rows, pairs)
                table = np.concatenate([data1, data2], axis=1)
            else:
                raise ValueError('size of {} matches neither SoA layout'.format(path))
        else:
            rows, dim, n_entities, n_relations, k = first, *np.frombuffer(f.read(16), dtype='<i4').tolist()
            cells = rows * dim
            if size == 20 + cells:
                table = np.frombuffer(f.read(cells), dtype=np.uint8).reshape(rows, dim)
            elif size == 24 + 4 * cells and np.frombuffer(f.read(4), dtype='<i4')[0] == FP32_TAG:
                table = np.frombuffer(f.read(4 * cells), dtype='<f4').reshape(rows, dim)
            else:
                raise ValueError('size of {} matches neither layout'.format(path))
    if rows != n_entities + n_relations:
        raise ValueError('bad header in {}'.format(path))
    return table[:n_entities], table[n_entities:], k
