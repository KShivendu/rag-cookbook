"""Can a small in-browser model replace mxbai-embed-large for the /lab/hnsw + /lab/ivf demo?

Reference = the exact mxbai vectors inside the deployed index (hnsw_index_cities_geonames_8000.bin),
read straight from the hnswlib file. Candidates = the same files a browser would download:
8-bit ONNX transformers (transformers.js style) and model2vec "potion" static tables.

For each model, embed the 8,000 city names and report, over 500 sampled cities:
  overlap@10   how many of the city's 10 nearest neighbours match mxbai-large's 10
  country@10   how many of the 10 neighbours are in the same country (a sanity signal)
plus side-by-side neighbours for a few named cities and free-text queries.
Also checks int8 / binary storage of the mxbai vectors (wire-format quantization).

Usage:
  uv run --no-project --with onnxruntime --with tokenizers --with model2vec --with numpy \
      --with huggingface_hub python eval_small_models.py
"""
import json, re, struct, sys, time

import numpy as np
from huggingface_hub import hf_hub_download

t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)

# ---------------------------------------------------------------- data
src = open("words_cities_geonames_8000.js", encoding="utf-8").read()
names = json.loads(re.search(r"mediaUrls\s*=\s*(\[.*?\])\s*\n", src, re.S).group(1))
country = [n.rsplit(",", 1)[-1].strip() for n in names]
log(f"{len(names)} cities, e.g. {names[2]!r}, {names[3]!r}")


def read_hnswlib(path):
    """Vectors + labels from an hnswlib .bin (layout of hnswalg.h saveIndex)."""
    b = open(path, "rb").read()
    off = 0
    def q(fmt):
        nonlocal off
        v = struct.unpack_from(fmt, b, off); off += struct.calcsize(fmt); return v[0]
    offset_level0 = q("<Q"); max_el = q("<Q"); n = q("<Q"); size_per = q("<Q")
    label_off = q("<Q"); data_off = q("<Q")
    level0 = off + 0  # header continues, but level-0 data starts at a fixed spot below
    q("<i"); q("<I"); q("<Q"); q("<Q"); q("<Q"); q("<d"); q("<Q")  # maxlevel, enter, maxM, maxM0, M, mult, efc
    base = off
    dim = (label_off - data_off) // 4
    vecs = np.empty((n, dim), np.float32); labels = np.empty(n, np.int64)
    for i in range(n):
        e = base + i * size_per
        vecs[i] = np.frombuffer(b, np.float32, dim, e + data_off)
        labels[i] = struct.unpack_from("<Q", b, e + label_off)[0]
    out = np.empty_like(vecs); out[labels] = vecs
    return out


ref = read_hnswlib("hnsw_index_cities_geonames_8000.bin")
ref /= np.linalg.norm(ref, axis=1, keepdims=True)
log(f"reference mxbai vectors from the live index: {ref.shape}")
assert ref.shape[0] == len(names)

rng = np.random.default_rng(0)
sample = rng.choice(len(names), 500, replace=False)


def topk(E, idx, k=10):
    S = E[idx] @ E.T
    S[np.arange(len(idx)), idx] = -9  # drop self
    return np.argsort(-S, axis=1)[:, :k]


REF_TOP = topk(ref, sample)


def score(E):
    T = topk(E, sample)
    ov = np.mean([len(set(a) & set(b)) for a, b in zip(T, REF_TOP)])
    ct = np.mean([sum(country[j] == country[i] for j in row) for i, row in zip(sample, T)])
    return ov, ct


# ---------------------------------------------------------------- models
def onnx_embedder(repo, pooling):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    model = hf_hub_download(repo, "onnx/model_quantized.onnx")
    tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
    tok.enable_truncation(128); tok.enable_padding()
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    inputs = {i.name for i in sess.get_inputs()}
    def embed(texts, bs=128):
        out = []
        for s in range(0, len(texts), bs):
            enc = tok.encode_batch(texts[s:s + bs])
            ids = np.array([e.ids for e in enc], np.int64); mask = np.array([e.attention_mask for e in enc], np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in inputs: feed["token_type_ids"] = np.zeros_like(ids)
            h = sess.run(None, feed)[0]
            v = h[:, 0] if pooling == "cls" else (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out.append(v)
        E = np.vstack(out).astype(np.float32)
        return E / np.linalg.norm(E, axis=1, keepdims=True)
    return embed


def potion_embedder(repo):
    from model2vec import StaticModel
    m = StaticModel.from_pretrained(repo)
    def embed(texts):
        E = m.encode(texts).astype(np.float32)
        return E / np.linalg.norm(E, axis=1, keepdims=True)
    return embed


CANDIDATES = [  # (label, browser download MB, factory)
    ("mxbai-large q8 (the query model today)", 337.0, lambda: onnx_embedder("mixedbread-ai/mxbai-embed-large-v1", "cls")),
    ("bge-small-en-v1.5 q8", 33.8, lambda: onnx_embedder("Xenova/bge-small-en-v1.5", "cls")),
    ("mxbai-embed-xsmall-v1 q8", 24.4, lambda: onnx_embedder("mixedbread-ai/mxbai-embed-xsmall-v1", "mean")),
    ("all-MiniLM-L6-v2 q8", 22.8, lambda: onnx_embedder("Xenova/all-MiniLM-L6-v2", "mean")),
    ("paraphrase-MiniLM-L3-v2 q8", 17.4, lambda: onnx_embedder("Xenova/paraphrase-MiniLM-L3-v2", "mean")),
    ("potion-base-8M", 30.2, lambda: potion_embedder("minishlab/potion-base-8M")),
    ("potion-base-4M", 15.1, lambda: potion_embedder("minishlab/potion-base-4M")),
    ("potion-base-2M", 7.6, lambda: potion_embedder("minishlab/potion-base-2M")),
]
SHOW = ["Paris", "Kyoto", "Salyan", "Austin"]
show_idx = [next(i for i, n in enumerate(names) if n.startswith(s + ",")) for s in SHOW if any(n.startswith(s + ",") for n in names)]
FREE = ["coastal town with volcanoes", "capital of Japan", "ski resort in the Alps", "birthplace of samba"]

results, embs, embedders = [], {"mxbai-large (index)": ref}, {}
for label, mb, make in CANDIDATES:
    log(f"== {label} ({mb} MB)")
    try:
        f = make()
        t = time.time(); E = f(names); dt = time.time() - t
    except Exception as e:
        log(f"   FAILED: {e}"); continue
    ov, ct = score(E)
    results.append((label, mb, E.shape[1], ov, ct, dt))
    embs[label] = E; embedders[label] = f
    log(f"   dim={E.shape[1]} overlap@10={ov:.2f}/10 country@10={ct:.2f}/10 embed 8k names in {dt:.1f}s")

ov, ct = score(ref)
log(f"reference mxbai-large (index): country@10={ct:.2f}/10")

# ---------------------------------------------------------------- index quantization (mxbai vectors)
log("== index storage: int8 / binary of the mxbai vectors")
scale = np.abs(ref).max(0, keepdims=True) / 127
q8 = np.round(ref / scale).astype(np.int8).astype(np.float32) * scale
q8 /= np.linalg.norm(q8, axis=1, keepdims=True)
qb = np.where(ref > 0, 1.0, -1.0).astype(np.float32); qb /= np.linalg.norm(qb, axis=1, keepdims=True)
quant = [("float32 (today)", ref.shape[0] * ref.shape[1] * 4, ref), ("int8 per-dim scale", ref.shape[0] * ref.shape[1], q8),
         ("binary (sign bits)", ref.shape[0] * ref.shape[1] // 8, qb)]
for label, nbytes, E in quant:
    o, c = score(E)
    log(f"   {label:22s} {nbytes / 1e6:5.1f} MB  overlap@10={o:.2f}/10 country@10={c:.2f}/10")

# ---------------------------------------------------------------- examples
def nbrs(E, i, k=5):
    s = E @ E[i]; s[i] = -9
    return [names[j].split(",")[0] + " (" + country[j] + ")" for j in np.argsort(-s)[:k]]

print("\n=== neighbours of named cities (top 5)", flush=True)
for i in show_idx:
    print(f"\n* {names[i]}")
    for label in ["mxbai-large (index)"] + [r[0] for r in results]:
        print(f"   {label:40s} {', '.join(nbrs(embs[label], i))}")

print("\n=== free-text queries (top 5 cities)", flush=True)
for qtext in FREE:
    print(f"\n* {qtext!r}")
    for label in [r[0] for r in results]:
        v = embedders[label]([qtext])[0]
        s = embs[label] @ v
        print(f"   {label:40s} {', '.join(names[j].split(',')[0] + ' (' + country[j] + ')' for j in np.argsort(-s)[:5])}")

print("\n=== summary", flush=True)
print(f"{'model':40s} {'MB':>6s} {'dim':>4s} {'overlap@10':>10s} {'country@10':>10s}")
for label, mb, d, o, c, dt in results:
    print(f"{label:40s} {mb:6.1f} {d:4d} {o:10.2f} {c:10.2f}")
print(f"{'(mxbai-large index itself)':40s} {'':6s} {ref.shape[1]:4d} {10:10.2f} {score(ref)[1]:10.2f}")
