#!/usr/bin/env python3
"""Build an HNSW index from a saved embeddings .npy (rows aligned to the
dataset order). Matches the local mxbai pipeline params (M=16, ef_construction=32,
space=l2) so it's comparable to the other embedding indexes.

  python build_index_from_npy.py emb_50000.npy hnsw_index_cities_geonames_50000.bin
"""
import sys

import hnswlib
import numpy as np

emb_path = sys.argv[1]
out_path = sys.argv[2]
M = int(sys.argv[3]) if len(sys.argv) > 3 else 16
ef_construction = int(sys.argv[4]) if len(sys.argv) > 4 else 32

emb = np.load(emb_path).astype(np.float32)
n, dim = emb.shape
print(f"building index from {emb_path}: n={n} dim={dim} M={M} efc={ef_construction}")

idx = hnswlib.Index(space="l2", dim=dim)
idx.init_index(max_elements=n, ef_construction=ef_construction, M=M)
idx.add_items(emb)  # default labels 0..n-1 preserve row order
idx.set_ef(64)
idx.save_index(out_path)
print(f"wrote {out_path}")
