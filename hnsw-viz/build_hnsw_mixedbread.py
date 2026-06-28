#!/usr/bin/env python3
"""
Build an HNSW index for hnsw-viz using local FastEmbed embeddings.

Defaults:
- Input words: ./words.js (existing array export)
- Output index: ./hnsw_index.bin

"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import List

import numpy as np

# NOTE: hnswlib / fastembed / tqdm are imported lazily inside the functions
# that use them. This keeps the module importable in the Modal GPU container
# (which only has fastembed-gpu + numpy) when Modal imports it to run the
# remote embed function — top-level imports would otherwise run remotely.


DEFAULT_MODEL = "mixedbread-ai/mxbai-embed-large-v1"


# ---------------------------------------------------------------------------
# Optional Modal (GPU) path. Same FastEmbed model as the local path / the
# query-time embed_server, so index vectors and query vectors stay consistent.
# Activated with `--modal`; defined only if `modal` is importable.
# ---------------------------------------------------------------------------
try:
    import modal  # type: ignore

    _modal_app = modal.App("hnsw-viz-embed")
    # GPU embedding only (no hnswlib here — it compiles from source and the
    # index build is cheap, so we do it locally). fastembed-gpu + numpy are
    # wheels; the CUDA runtime image provides the libs onnxruntime-gpu needs.
    _modal_image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04", add_python="3.11"
        )
        # onnxruntime-gpu 1.27 needs CUDA 13; pin to a CUDA-12 build that
        # matches the cuda:12.3 image (cuDNN 9).
        .pip_install("onnxruntime-gpu==1.22.0", "fastembed-gpu", "numpy")
    )

    @_modal_app.function(gpu="A10G", image=_modal_image, timeout=3600)
    def _modal_embed(words: list, model: str, batch_size: int):
        """Embed on GPU; return raw float32 vector bytes + shape."""
        from fastembed import TextEmbedding
        import numpy as np

        embedder = TextEmbedding(model_name=model, cuda=True)
        vectors = np.array(
            list(embedder.embed(words, batch_size=batch_size)), dtype=np.float32
        )
        n, dim = vectors.shape
        return vectors.tobytes(), int(n), int(dim)

    _HAS_MODAL = True
except ImportError:
    _HAS_MODAL = False


def build_on_modal(words: List[str], args, out_index: Path) -> None:
    if not _HAS_MODAL:
        raise SystemExit("Modal not installed. Run: pip install modal  (and `modal setup`).")
    print(f"Embedding {len(words)} words on Modal GPU ({args.gpu}, model={args.model})…")
    t0 = time.perf_counter()
    fn = _modal_embed.with_options(gpu=args.gpu)
    with modal.enable_output(), _modal_app.run():
        buf, n, dim = fn.remote(words, args.model, args.batch_size)
    vectors = np.frombuffer(buf, dtype=np.float32).reshape(n, dim)
    print(f"Embedded on Modal in {time.perf_counter() - t0:.1f}s; shape={vectors.shape}")
    build_hnsw(
        vectors=vectors, out_index=out_index, space=args.space,
        m=args.m, ef_construction=args.ef_construction, ef_search=args.ef_search,
    )
    print(f"Wrote HNSW index (Modal-embedded, built locally): {out_index}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate hnsw_index.bin from words using Mixedbread embeddings."
    )
    parser.add_argument(
        "--input",
        default="words.js",
        help="Input file: words.js, .txt, .csv, or .json (default: words.js)",
    )
    parser.add_argument(
        "--output-index",
        default="hnsw_index.bin",
        help="Output HNSW index file path (default: hnsw_index.bin)",
    )
    parser.add_argument(
        "--output-words-js",
        default="",
        help="Optional path to write normalized words.js export",
    )
    parser.add_argument(
        "--geo-json",
        default="",
        help="Optional JSON array of {lat, lon} or null per row (same order as input)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"FastEmbed model id (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Embedding batch size passed to FastEmbed (default: 256)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="FastEmbed inference threads (default: auto = CPU cores - 1, min 1)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional FastEmbed model cache directory",
    )
    parser.add_argument(
        "--m",
        type=int,
        default=16,
        help="HNSW M parameter (default: 16)",
    )
    parser.add_argument(
        "--ef-construction",
        type=int,
        default=32,
        help="HNSW ef_construction parameter (default: 32)",
    )
    parser.add_argument(
        "--ef-search",
        type=int,
        default=10,
        help="HNSW ef_search parameter (default: 10)",
    )
    parser.add_argument(
        "--space",
        choices=["l2", "cosine", "ip"],
        default="l2",
        help="HNSW distance space (default: l2)",
    )
    parser.add_argument(
        "--modal",
        action="store_true",
        help="Run embedding + index build on Modal GPU instead of locally (much faster).",
    )
    parser.add_argument(
        "--gpu",
        default="A10G",
        help="Modal GPU type when --modal is set (default: A10G). E.g. T4, A10G, L4, A100.",
    )
    return parser.parse_args()


def parse_words_js(text: str) -> List[str]:
    """
    Parse the first JS array literal assigned to mediaUrls.
    Supports:
    - export const mediaUrls = [ ... ]
    - const mediaUrls = [ ... ]
    """
    pattern = re.compile(r"mediaUrls\s*=\s*(\[[\s\S]*?\])", re.MULTILINE)
    match = pattern.search(text)
    if not match:
        raise ValueError("Could not find `mediaUrls = [...]` in words.js")

    array_literal = match.group(1)
    try:
        words = ast.literal_eval(array_literal)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Failed to parse mediaUrls array literal: {exc}") from exc

    if not isinstance(words, list):
        raise ValueError("Parsed mediaUrls is not a list.")
    return [str(w).strip() for w in words if str(w).strip()]


def load_words(input_path: Path) -> List[str]:
    suffix = input_path.suffix.lower()
    raw = input_path.read_text(encoding="utf-8")

    if suffix == ".js":
        words = parse_words_js(raw)
    elif suffix == ".txt":
        words = [line.strip() for line in raw.splitlines() if line.strip()]
    elif suffix == ".csv":
        rows = list(csv.reader(raw.splitlines()))
        words = []
        for row in rows:
            for cell in row:
                cell = cell.strip()
                if cell:
                    words.append(cell)
    elif suffix == ".json":
        payload = json.loads(raw)
        if isinstance(payload, list):
            words = [str(x).strip() for x in payload if str(x).strip()]
        else:
            raise ValueError("JSON input must be a top-level array of strings.")
    else:
        raise ValueError("Unsupported input format. Use .js, .txt, .csv, or .json.")

    if not words:
        raise ValueError("No words found in input.")
    return words


def embed_words(
    words: List[str],
    model: str,
    batch_size: int,
    threads: int | None,
    cache_dir: str | None,
) -> np.ndarray:
    from fastembed import TextEmbedding
    from tqdm import tqdm

    effective_threads = threads
    if effective_threads is None:
        cpu_count = os.cpu_count() or 1
        effective_threads = max(1, cpu_count - 1)

    model_kwargs = {"model_name": model}
    model_kwargs["threads"] = effective_threads
    if cache_dir:
        model_kwargs["cache_dir"] = cache_dir

    print(
        f"Embedding locally with model={model}, batch_size={batch_size}, threads={effective_threads}"
    )
    embedding_model = TextEmbedding(**model_kwargs)
    vectors_iter = embedding_model.embed(words, batch_size=batch_size)
    vectors = []
    start = time.time()
    progress = tqdm(total=len(words), desc="Embedding words", unit="word")
    try:
        for vector in vectors_iter:
            vectors.append(vector)
            progress.update(1)
    finally:
        progress.close()

    elapsed = max(1e-6, time.time() - start)
    rate = len(vectors) / elapsed
    print(f"Embedded {len(vectors)} words in {elapsed:.1f}s ({rate:.1f} words/s)")

    arr = np.array(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(words):
        raise RuntimeError(
            f"Unexpected embedding matrix shape: {arr.shape}, expected ({len(words)}, D)."
        )
    return arr


def write_words_js(words: List[str], out_path: Path, geo: List | None = None) -> None:
    content = "export const mediaUrls = " + json.dumps(words, ensure_ascii=False) + "\n\n"
    if geo is not None:
        if len(geo) != len(words):
            raise ValueError(f"--geo-json length {len(geo)} != words length {len(words)}")
        content += "export const geoCoords = " + json.dumps(geo, ensure_ascii=False) + "\n\n"
    content += "export default mediaUrls\n"
    out_path.write_text(content, encoding="utf-8")


def build_hnsw(
    vectors: np.ndarray,
    out_index: Path,
    space: str,
    m: int,
    ef_construction: int,
    ef_search: int,
) -> None:
    import hnswlib

    num_elements, dim = vectors.shape
    index = hnswlib.Index(space=space, dim=int(dim))
    index.init_index(
        max_elements=int(num_elements),
        ef_construction=int(ef_construction),
        M=int(m),
    )
    index.add_items(vectors)
    index.set_ef(int(ef_search))
    index.save_index(str(out_index))


def main() -> None:
    args = parse_args()

    input_path = Path(args.input).resolve()
    output_index = Path(args.output_index).resolve()
    output_words_js = Path(args.output_words_js).resolve() if args.output_words_js else None
    geo_path = Path(args.geo_json).resolve() if args.geo_json else None

    words = load_words(input_path)
    print(f"Loaded {len(words)} words from {input_path}")

    if args.modal:
        build_on_modal(words, args, output_index)
    else:
        vectors = embed_words(
            words,
            model=args.model,
            batch_size=args.batch_size,
            threads=args.threads,
            cache_dir=args.cache_dir,
        )
        print(f"Embedding shape: {vectors.shape}")

        build_hnsw(
            vectors=vectors,
            out_index=output_index,
            space=args.space,
            m=args.m,
            ef_construction=args.ef_construction,
            ef_search=args.ef_search,
        )
        print(f"Wrote HNSW index: {output_index}")

    if output_words_js:
        geo = None
        if geo_path:
            geo = json.loads(geo_path.read_text(encoding="utf-8"))
        write_words_js(words, output_words_js, geo=geo)
        print(f"Wrote words.js: {output_words_js}")


if __name__ == "__main__":
    main()

