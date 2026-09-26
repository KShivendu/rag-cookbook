#!/usr/bin/env python3
"""Pack an hnswlib .bin or faiss IVFFlat .faiss as int8 for download (~4x smaller).

The viz reader (feder) only parses float32 files, so this is a WIRE format only: the
browser (deploy/cloudflare/q8unpack.js) rebuilds the original byte layout with
dequantized float32 vectors and hands that to feder unchanged.

.q8 layout (little endian):
  "Q8PK" | u32 version=1 | u32 dim | u32 nranges | u64 original_len | u64 skeleton_len
  nranges x (u64 offset, u32 nvec)      float32 vector runs inside the original file
  dim x f32 scale                       per-dimension scale (max |x| / 127)
  skeleton bytes                        original file with the vector runs cut out
  int8 codes                            all runs, concatenated, row-major

Usage: q8pack.py <in.bin|in.faiss> <out.q8> [--verify]
"""
import struct, sys

import numpy as np


def hnswlib_runs(b):
    """(offset, nvec, dim) for each element's vector in an hnswlib index."""
    h = struct.unpack_from("<QQQQQQ", b, 0)
    _, _, n, size_per, label_off, data_off = h
    header = 6 * 8 + 4 + 4 + 8 * 3 + 8 + 8  # + maxlevel, enterpoint, maxM, maxM0, M, mult, efc
    dim = (label_off - data_off) // 4
    return [(header + i * size_per + data_off, 1) for i in range(n)], dim


def faiss_ivfflat_runs(path, b):
    """(offset, nvec) for each inverted list's code block, located via faiss itself."""
    import faiss
    index = faiss.read_index(path)  # keep a reference: the ivf view below borrows its memory
    ivf = faiss.extract_index_ivf(index)
    il = faiss.downcast_InvertedLists(ivf.invlists)
    dim, runs, pos = ivf.d, [], 0
    for i in range(ivf.nlist):
        n = il.list_size(i)
        if n == 0:
            continue
        codes = faiss.vector_to_array(il.codes.at(i)).tobytes()
        at = b.find(codes, pos)
        assert at >= 0, f"list {i} codes not found in file"
        runs.append((at, n)); pos = at + len(codes)
    return runs, dim


def pack(src, dst):
    b = open(src, "rb").read()
    runs, dim = hnswlib_runs(b) if src.endswith(".bin") else faiss_ivfflat_runs(src, b)
    vec = np.concatenate([np.frombuffer(b, np.float32, n * dim, off).reshape(n, dim) for off, n in runs])
    scale = (np.abs(vec).max(0) / 127).astype(np.float32)
    scale[scale == 0] = 1
    codes = np.clip(np.round(vec / scale), -127, 127).astype(np.int8)
    skel, last = bytearray(), 0
    for off, n in runs:
        skel += b[last:off]; last = off + n * dim * 4
    skel += b[last:]
    out = bytearray(b"Q8PK") + struct.pack("<IIIQQ", 1, dim, len(runs), len(b), len(skel))
    for off, n in runs:
        out += struct.pack("<QI", off, n)
    out += scale.tobytes() + skel + codes.tobytes()
    open(dst, "wb").write(out)
    print(f"  {src}: {len(b) / 1e6:.1f} MB -> {dst}: {len(out) / 1e6:.1f} MB "
          f"({len(runs)} runs, {vec.shape[0]} vectors x {dim})", flush=True)
    return b


def unpack(q):
    """Python twin of q8unpack.js, used to verify the format round-trips."""
    assert q[:4] == b"Q8PK"
    _, dim, nr, olen, slen = struct.unpack_from("<IIIQQ", q, 4)
    p = 4 + 4 * 3 + 8 * 2
    runs = [struct.unpack_from("<QI", q, p + i * 12) for i in range(nr)]; p += nr * 12
    scale = np.frombuffer(q, np.float32, dim, p); p += dim * 4
    skel = q[p:p + slen]; p += slen
    codes = np.frombuffer(q, np.int8, offset=p).reshape(-1, dim)
    out, sp, last, row = bytearray(olen), 0, 0, 0
    for off, n in runs:
        gap = off - last
        out[last:off] = skel[sp:sp + gap]; sp += gap
        out[off:off + n * dim * 4] = (codes[row:row + n].astype(np.float32) * scale).tobytes()
        row += n; last = off + n * dim * 4
    out[last:] = skel[sp:]
    return bytes(out)


def verify(src, orig, dst):
    rebuilt = unpack(open(dst, "rb").read())
    assert len(rebuilt) == len(orig)
    runs, dim = hnswlib_runs(orig) if src.endswith(".bin") else faiss_ivfflat_runs(src, orig)
    mask = np.ones(len(orig), bool)
    for off, n in runs:
        mask[off:off + n * dim * 4] = False
    same = np.frombuffer(orig, np.uint8)[mask] == np.frombuffer(rebuilt, np.uint8)[mask]
    print(f"  verify: non-vector bytes identical: {same.all()} ({mask.sum():,} bytes)", flush=True)
    A = np.concatenate([np.frombuffer(orig, np.float32, n * dim, o).reshape(n, dim) for o, n in runs])
    B = np.concatenate([np.frombuffer(rebuilt, np.float32, n * dim, o).reshape(n, dim) for o, n in runs])
    cos = (A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)
    print(f"  verify: vector cosine original vs int8 min={cos.min():.5f} mean={cos.mean():.5f}", flush=True)
    if src.endswith(".faiss"):
        import faiss, tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".faiss", delete=False) as t:
            t.write(rebuilt)
        a, b2 = faiss.read_index(src), faiss.read_index(t.name); os.unlink(t.name)
        for ix in (a, b2):
            faiss.extract_index_ivf(ix).nprobe = 8
        q = A[np.random.default_rng(0).choice(len(A), 200, replace=False)]
        _, I1 = a.search(q, 10); _, I2 = b2.search(q, 10)
        ov = np.mean([len(set(x) & set(y)) for x, y in zip(I1, I2)])
        print(f"  verify: faiss search top-10 overlap original vs int8 = {ov:.2f}/10 (200 queries, nprobe 8)", flush=True)
    return same.all()


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    orig = pack(src, dst)
    if "--verify" in sys.argv and not verify(src, orig, dst):
        sys.exit("verify failed")
