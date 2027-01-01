#!/usr/bin/env python3
"""Post-training UINT8 -> UINT4 quantization for MöbiusE MBSA checkpoints.

Each coordinate V8 in {0,...,255} is mapped to 16 circular bins, then written
back on the UINT8 grid so existing UINT8 evaluators can score it:

    V4  = ((V8 + 8) >> 4) % 16
    V8' = 16 * V4          # {0, 16, 32, ..., 240}

Does not train, does not change eval kernels, and refuses to overwrite the
input checkpoint. Frozen files under checkpoints/ and sweeps_fb/ are read-only.

    python3 quant_uint4.py --self-test
    python3 quant_uint4.py --in checkpoints/fb_w_k32_h16_s5_p1_e60.bin \\
        --out results/uint4_ptq/fb_w_k32_h16_s5_p1_e60.u4.bin
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

kCheckpointMagic = 0x4153424D  # "MBSA" — keep in sync with mobius.cuh
HEADER_STRUCT = struct.Struct("<6i")
CHUNK_BYTES = 64 * 1024 * 1024
ALLOWED_U4_GRID = np.arange(0, 256, 16, dtype=np.uint8)

# Paths that this tool may read but must never write.
FROZEN_WRITE_PREFIXES = (
    "checkpoints/",
    "sweeps_fb/",
    "results/quality/",
)


def die(message: str) -> None:
    raise SystemExit(message)


def quantize_u8_array(values: np.ndarray) -> np.ndarray:
    """Map UINT8 coordinates onto the 16-level UINT4 grid, stored as UINT8 bytes."""
    if values.dtype != np.uint8:
        values = values.astype(np.uint8, copy=False)
    wide = values.astype(np.uint16)
    station = ((wide + 8) >> 4) & 15
    return (station << 4).astype(np.uint8)


def read_header(path: Path) -> tuple[int, int, int, int, int, int]:
    with path.open("rb") as handle:
        raw = handle.read(HEADER_STRUCT.size)
    if len(raw) != HEADER_STRUCT.size:
        die(f"short checkpoint header {path}")
    magic, rows, dim, entities, relations, k_alpha = HEADER_STRUCT.unpack(raw)
    if magic != kCheckpointMagic:
        die(f"{path}: expected MBSA magic 0x{kCheckpointMagic:08x}, got 0x{magic & 0xffffffff:08x}")
    if rows <= 0 or dim <= 0 or dim % 2 != 0 or k_alpha < 0 or k_alpha > 8:
        die(f"invalid checkpoint header in {path}")
    return magic, rows, dim, entities, relations, k_alpha


def dist_dir() -> Path:
    return Path(__file__).resolve().parent


def resolve_under_dist(path: Path) -> Path:
    return path if path.is_absolute() else (dist_dir() / path)


def is_frozen_write_target(path: Path) -> bool:
    resolved = resolve_under_dist(path).resolve()
    dist = dist_dir()
    frozen_roots = [dist / prefix.rstrip("/") for prefix in FROZEN_WRITE_PREFIXES]
    return any(resolved == root or root in resolved.parents for root in frozen_roots)


def check_paths(src: Path, dst: Path, force: bool) -> None:
    src = resolve_under_dist(src)
    dst = resolve_under_dist(dst)
    if not src.is_file():
        die(f"missing input checkpoint {src}")
    src_res = src.resolve()
    dst_res = dst.resolve()
    if src_res == dst_res:
        die(f"refusing to overwrite input checkpoint {src}")
    if is_frozen_write_target(dst):
        die(f"refusing to write frozen path {dst}")
    if dst.exists() and not force:
        die(f"output exists (pass --force to replace): {dst}")


def stream_quantize(src: Path, dst: Path) -> dict[str, int]:
    magic, rows, dim, entities, relations, k_alpha = read_header(src)
    body = rows * dim
    actual = src.stat().st_size
    expect = HEADER_STRUCT.size + body
    if actual != expect:
        die(f"{src}: size {actual} != header+body {expect}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    n_in = 0
    changed = 0
    try:
        with src.open("rb") as hin, tmp.open("wb") as hout:
            hout.write(HEADER_STRUCT.pack(magic, rows, dim, entities, relations, k_alpha))
            hin.seek(HEADER_STRUCT.size)
            remaining = body
            while remaining:
                take = min(CHUNK_BYTES, remaining)
                buf = hin.read(take)
                if len(buf) != take:
                    die(f"{src} ended early while reading embeddings")
                raw = np.frombuffer(buf, dtype=np.uint8)
                quant = quantize_u8_array(raw)
                changed += int(np.count_nonzero(quant != raw))
                n_in += raw.size
                hout.write(quant.tobytes())
                remaining -= take
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return {
        "rows": rows,
        "dim": dim,
        "entities": entities,
        "relations": relations,
        "k_alpha": k_alpha,
        "coords": n_in,
        "changed": changed,
    }


def verify_quantized(src: Path, dst: Path) -> None:
    src_header = read_header(src)
    dst_header = read_header(dst)
    if src_header != dst_header:
        die(f"header mismatch: {src} {src_header} vs {dst} {dst_header}")
    _, rows, dim, _, _, _ = dst_header
    body = rows * dim
    if dst.stat().st_size != HEADER_STRUCT.size + body:
        die(f"{dst}: unexpected size {dst.stat().st_size}")
    with dst.open("rb") as handle:
        handle.seek(HEADER_STRUCT.size)
        remaining = body
        while remaining:
            take = min(CHUNK_BYTES, remaining)
            buf = handle.read(take)
            if len(buf) != take:
                die(f"{dst} ended early during verify")
            raw = np.frombuffer(buf, dtype=np.uint8)
            bad = raw[(raw & 15) != 0]
            if bad.size:
                die(f"{dst}: found byte {int(bad[0])} outside {{0,16,...,240}}")
            remaining -= take


def write_synthetic_checkpoint(path: Path, payload: np.ndarray, rows: int, dim: int) -> None:
    header = (kCheckpointMagic, rows, dim, rows - 1, 1, 1)
    path.write_bytes(HEADER_STRUCT.pack(*header) + payload.astype(np.uint8).tobytes())


def self_test() -> None:
    cases = {
        0: 0,
        7: 0,
        8: 16,
        23: 16,
        24: 32,
        37: 32,
        39: 32,
        40: 48,
        247: 240,
        248: 0,
        255: 0,
    }
    raw = np.array(list(cases.keys()), dtype=np.uint8)
    got = quantize_u8_array(raw)
    expect = np.array(list(cases.values()), dtype=np.uint8)
    if not np.array_equal(got, expect):
        die(f"self-test mapping failed: {list(zip(raw.tolist(), got.tolist(), expect.tolist()))}")

    grid = quantize_u8_array(np.arange(256, dtype=np.uint8))
    if set(grid.tolist()) - set(ALLOWED_U4_GRID.tolist()):
        die("self-test produced a byte outside the 16-level grid")
    if not np.array_equal(quantize_u8_array(grid), grid):
        die("self-test is not idempotent on the 16-level grid")

    with tempfile.TemporaryDirectory(prefix="quant_uint4_") as tmpdir:
        tmp = Path(tmpdir)
        src = tmp / "toy.bin"
        dst = tmp / "toy.u4.bin"
        payload = np.arange(256, dtype=np.uint8)
        # rows=2, dim=64 → body = 128 bytes; pad payload to that size.
        body = np.resize(payload, 2 * 64)
        write_synthetic_checkpoint(src, body, rows=2, dim=64)
        stream_quantize(src, dst)
        verify_quantized(src, dst)
        again = tmp / "toy.u4.again.bin"
        stream_quantize(src, again)
        if src.read_bytes() == dst.read_bytes():
            die("self-test quantization left the toy checkpoint unchanged")
        if dst.read_bytes() != again.read_bytes():
            die("self-test quantization is not deterministic")
        # Frozen write guard.
        try:
            check_paths(src, Path("checkpoints/should_not_write.bin"), force=True)
        except SystemExit:
            pass
        else:
            die("self-test failed to refuse writing into checkpoints/")
    print("self-test ok")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="src", type=Path, help="input UINT8 MBSA checkpoint")
    parser.add_argument("--out", dest="dst", type=Path, help="output quantized checkpoint")
    parser.add_argument("--force", action="store_true", help="replace an existing --out file")
    parser.add_argument("--check", type=Path, help="verify an already quantized checkpoint against --in")
    parser.add_argument("--self-test", action="store_true", help="run mapping / round-trip checks and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if args.check is not None:
        if args.src is None:
            die("--check requires --in")
        verify_quantized(resolve_under_dist(args.src), resolve_under_dist(args.check))
        print(f"check ok {args.check}")
        return
    if args.src is None or args.dst is None:
        die("need --in and --out, or --self-test")
    src = resolve_under_dist(args.src)
    dst = resolve_under_dist(args.dst)
    check_paths(src, dst, args.force)
    stats = stream_quantize(src, dst)
    verify_quantized(src, dst)
    print(
        "quantized {src} -> {dst} rows={rows} dim={dim} entities={entities} "
        "relations={relations} k={k_alpha} coords={coords} changed={changed}".format(
            src=src, dst=dst, **stats
        )
    )


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(1)
