# -*- coding: utf-8 -*-
#
# ctypes front end of csrc/stream.cpp: SoA UINT8 init (data1 then data2) and per-step positives /
# same-entity Bern negatives. Prefetch thread releases the GIL like DGL-KE's sampler.

import ctypes
import os
import queue
import threading
import zlib

import numpy as np
import torch as th

DEFAULT_LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build', 'librefstream.so')

_i32p = ctypes.POINTER(ctypes.c_int32)


def _ptr(array):
    return array.ctypes.data_as(_i32p)


def soa_planes_to_rows(flat, n_rows, dim):
    """Plane-major flat (data1 then data2) -> (n_rows, dim) with columns [data1 | data2]."""
    pairs = dim // 2
    plane = n_rows * pairs
    data1 = np.ascontiguousarray(flat[:plane]).reshape(n_rows, pairs)
    data2 = np.ascontiguousarray(flat[plane:2 * plane]).reshape(n_rows, pairs)
    return np.concatenate([data1, data2], axis=1)


def rows_to_soa_planes(table):
    """(n_rows, dim) [data1|data2] -> contiguous plane-major bytes (data1 then data2)."""
    pairs = table.shape[1] // 2
    data1 = np.ascontiguousarray(table[:, :pairs])
    data2 = np.ascontiguousarray(table[:, pairs:])
    return np.concatenate([data1.ravel(), data2.ravel()])


class U00Stream:
    def __init__(self, train, known, n_entities, n_relations, dim, bern, batch_size, seed,
                 filter_on, init_spread=0, lib_path=DEFAULT_LIB):
        lib = ctypes.CDLL(lib_path)
        lib.u11_stream_create.restype = ctypes.c_void_p
        lib.u11_stream_create.argtypes = [
            _i32p, ctypes.c_int64, _i32p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_char_p, ctypes.c_int32]
        for name in ('u11_stream_steps', 'u11_stream_capacity'):
            getattr(lib, name).restype = ctypes.c_int32
            getattr(lib, name).argtypes = [ctypes.c_void_p]
        lib.u11_stream_digest.restype = ctypes.c_uint64
        lib.u11_stream_digest.argtypes = [ctypes.c_void_p]
        lib.u11_stream_next.restype = ctypes.c_int32
        lib.u11_stream_next.argtypes = [ctypes.c_void_p, _i32p, _i32p, _i32p, _i32p]
        lib.u11_stream_destroy.argtypes = [ctypes.c_void_p]
        self.lib = lib
        self.lib_path = lib_path
        self.bern = bern
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.dim = dim
        train = np.ascontiguousarray(train, dtype=np.int32)
        known = np.ascontiguousarray(known if known is not None else np.zeros((0, 3)), dtype=np.int32)
        rows = n_entities + n_relations
        self.init_flat = np.empty(rows * dim, dtype=np.uint8)
        err = ctypes.create_string_buffer(256)
        self.handle = lib.u11_stream_create(
            _ptr(train), train.shape[0], _ptr(known), known.shape[0], n_entities, n_relations, dim, bern,
            batch_size, seed, 1 if filter_on else 0, init_spread,
            self.init_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), err, len(err))
        if not self.handle:
            raise RuntimeError('u11_stream_create: ' + err.value.decode())
        # Engine uses per-row [data1 | data2]; checkpoint / hash compare uses plane-major flat.
        self.init_bytes = soa_planes_to_rows(self.init_flat, rows, dim)
        self.steps = lib.u11_stream_steps(self.handle)
        self.capacity = lib.u11_stream_capacity(self.handle)

    def digest(self):
        return self.lib.u11_stream_digest(self.handle)

    def batches(self, total_steps, prefetch=8):
        """Yields (epoch, step, pos, neg) as pinned int64-convertible CPU tensors for the next
        total_steps steps. Buffers are recycled: a yielded pair is valid until the next one."""
        ring = prefetch + 2
        cap, kneg = self.capacity, 2 * self.bern
        pin = th.cuda.is_available()
        free = queue.Queue()
        for _ in range(ring):
            pos, neg = th.empty((cap, 3), dtype=th.int32), th.empty((cap, kneg), dtype=th.int32)
            free.put((pos.pin_memory(), neg.pin_memory()) if pin else (pos, neg))
        ready = queue.Queue(maxsize=prefetch)
        stop = threading.Event()

        def produce():
            epoch = ctypes.c_int32()
            step = ctypes.c_int32()
            try:
                for _ in range(total_steps):
                    pos, neg = free.get()
                    if stop.is_set():
                        return
                    count = self.lib.u11_stream_next(
                        self.handle, _ptr(pos.numpy()), _ptr(neg.numpy()), ctypes.byref(epoch), ctypes.byref(step))
                    if count < 0:
                        raise RuntimeError('u11_stream_next failed with code {}'.format(count))
                    ready.put((epoch.value, step.value, count, pos, neg))
            except BaseException as error:  # surfaced in the consumer
                ready.put(error)

        worker = threading.Thread(target=produce, name='ref-stream', daemon=True)
        worker.start()
        previous = None
        try:
            for _ in range(total_steps):
                item = ready.get()
                if isinstance(item, BaseException):
                    raise item
                if previous is not None:
                    free.put(previous)
                epoch, step, count, pos, neg = item
                previous = (pos, neg)
                yield epoch, step, pos[:count], neg[:count]
        finally:
            stop.set()
            free.put((None, None))
            while worker.is_alive():
                try:
                    ready.get(timeout=0.1)
                except queue.Empty:
                    pass

    def close(self):
        if self.handle:
            self.lib.u11_stream_destroy(self.handle)
            self.handle = None


def crc_batch(crc, pos, neg):
    """Running CRC32 of the int32 bytes of a step (candidate-stream fingerprint for the logs)."""
    crc = zlib.crc32(pos.numpy().tobytes(), crc)
    return zlib.crc32(neg.numpy().tobytes(), crc)
