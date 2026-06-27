#!/usr/bin/env python3
"""Build a 'random embeddings' HNSW index: Gaussian-noise 1024-d unit vectors
(mxbai-shaped) with NO structure. Demonstrates how high-dim random data breaks
ANN — distances concentrate (~equal), so the HNSW walk wanders and top-K become
arbitrary / seed-dependent. Row order is preserved so the cities still plot at
their real lat/lon in the viz.

  python build_random_index.py 8000
  python build_random_index.py 50000
"""
import sys

import hnswlib
import numpy as np

n = int(sys.argv[1])
dim = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42

rng = np.random.default_rng(seed)
v = rng.standard_normal((n, dim)).astype("float32")
v /= np.linalg.norm(v, axis=1, keepdims=True)  # unit vectors, like normalized mxbai

idx = hnswlib.Index(space="l2", dim=dim)
idx.init_index(max_elements=n, ef_construction=32, M=16)
idx.add_items(v)
idx.set_ef(64)
out = f"hnsw_index_random_{n}.bin"
idx.save_index(out)
print(f"wrote {out} (n={n} dim={dim} seed={seed})")
