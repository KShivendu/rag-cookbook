"""Embed dataset city strings on a Modal GPU (fastembed mxbai), persist the
embeddings to a Modal Volume. The HNSW index is built locally afterwards
(build_index_from_npy.py) — hnswlib doesn't belong on the GPU box.

Smoke first (cheap, validates CUDA + embed + persist):
  modal run modal_embed_index.py --smoke

Full run (detached so a client/session drop doesn't kill it):
  modal run --detach modal_embed_index.py \
    --inp cities_geonames_50000.json --out-name emb_50000.npy

Then download + build the index locally:
  modal volume get hnsw-emb emb_50000.npy .
  .venv/bin/python build_index_from_npy.py emb_50000.npy hnsw_index_cities_geonames_50000.bin
"""
import modal

app = modal.App("hnsw-embed-cities")
vol = modal.Volume.from_name("hnsw-emb", create_if_missing=True)

# torch wheels bundle their own CUDA/cuDNN — avoids the onnxruntime-gpu vs
# system-CUDA version matching trap. sentence-transformers loads the same mxbai
# weights as fastembed (CLS pooling); normalize_embeddings matches fastembed's
# default so the index stays comparable to the 8k one.
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "sentence-transformers", "torch", "numpy"
)


@app.function(image=image, gpu="a10g", timeout=1800, volumes={"/data": vol})
def embed(texts: list, out_name: str):
    import time
    import numpy as np
    import torch

    # Fail fast if CUDA isn't actually available — don't pay for GPU to run CPU.
    assert torch.cuda.is_available(), "CUDA not available on this worker"

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1", device="cuda")
    t0 = time.perf_counter()
    vecs = model.encode(
        texts, batch_size=256, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    ).astype(np.float32)
    dt = time.perf_counter() - t0
    np.save(f"/data/{out_name}", vecs)
    vol.commit()
    print(f"saved /data/{out_name} shape={tuple(vecs.shape)} in {dt:.1f}s "
          f"(gpu={torch.cuda.get_device_name(0)})")
    return list(vecs.shape), round(dt, 1)


@app.local_entrypoint()
def main(inp: str = "cities_geonames_50000.json",
         out_name: str = "emb_50000.npy",
         smoke: bool = False):
    import json
    texts = json.load(open(inp))
    if smoke:
        texts = texts[:8]
        out_name = "emb_smoke.npy"
    shape, dt = embed.remote(texts, out_name)
    print(f"done: shape={shape} embed={dt}s -> volume hnsw-emb/{out_name}")
    print(f"next: modal volume get hnsw-emb {out_name} .")
