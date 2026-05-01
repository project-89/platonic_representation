"""01: Compute (or load from cache) embeddings for the 2000-text corpus.

Supports four backends, all optional — install whichever you want to use:
  * openai             (pip install openai)             OPENAI_API_KEY
  * gemini             (pip install google-genai)       GEMINI_API_KEY
  * cohere             (pip install cohere)             COHERE_API_KEY
  * sentence-transformers (pip install sentence-transformers)   no key

Encoder names you can pass via --encoder:
  openai/text-embedding-3-large       (3072d)
  openai/text-embedding-3-small       (1536d)
  openai/text-embedding-ada-002       (1536d)
  gemini/gemini-embedding-001         (768d MRL)
  cohere/embed-english-v3.0           (1024d)
  st/BAAI/bge-large-en-v1.5           (1024d)
  st/intfloat/e5-large-v2             (1024d)
  st/sentence-transformers/all-mpnet-base-v2  (768d)
  st/nomic-ai/nomic-embed-text-v1     (768d)

Cache: embeddings/<encoder-slug>.npy. Skips re-fetch if file exists.

Usage:
    python 01_compute_embeddings.py --encoder st/BAAI/bge-large-en-v1.5
    python 01_compute_embeddings.py --encoder openai/text-embedding-3-small
    python 01_compute_embeddings.py --list-cached
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EMBED_DIR = ROOT / "embeddings"
CORPUS = EMBED_DIR / "corpus.jsonl"


def slug(name: str) -> str:
    return name.replace("/", "__")


def cache_path(encoder: str) -> Path:
    return EMBED_DIR / f"{slug(encoder)}.npy"


def load_corpus() -> list[str]:
    return [json.loads(line)["text"] for line in CORPUS.read_text().splitlines() if line.strip()]


def embed_openai(model: str, texts: list[str]) -> np.ndarray:
    from openai import OpenAI
    client = OpenAI()
    out: list[list[float]] = []
    BATCH = 100
    for i in range(0, len(texts), BATCH):
        chunk = texts[i:i + BATCH]
        for attempt in range(5):
            try:
                resp = client.embeddings.create(model=model, input=chunk)
                out.extend([d.embedding for d in resp.data])
                break
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        print(f"  [openai] {min(i + BATCH, len(texts))}/{len(texts)}", flush=True)
    return np.asarray(out, dtype=np.float64)


def embed_gemini(model: str, texts: list[str], dim: int = 768) -> np.ndarray:
    from google import genai
    from google.genai.types import EmbedContentConfig
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    out: list[list[float]] = []
    BATCH = 100
    cfg = EmbedContentConfig(output_dimensionality=dim)
    for i in range(0, len(texts), BATCH):
        chunk = texts[i:i + BATCH]
        for attempt in range(5):
            try:
                resp = client.models.embed_content(model=model, contents=chunk, config=cfg)
                out.extend([e.values for e in resp.embeddings])
                break
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        print(f"  [gemini] {min(i + BATCH, len(texts))}/{len(texts)}", flush=True)
    return np.asarray(out, dtype=np.float64)


def embed_cohere(model: str, texts: list[str]) -> np.ndarray:
    import cohere
    co = cohere.Client(os.environ["COHERE_API_KEY"])
    out: list[list[float]] = []
    BATCH = 96
    for i in range(0, len(texts), BATCH):
        chunk = texts[i:i + BATCH]
        resp = co.embed(texts=chunk, model=model, input_type="search_document")
        out.extend(resp.embeddings)
        print(f"  [cohere] {min(i + BATCH, len(texts))}/{len(texts)}", flush=True)
    return np.asarray(out, dtype=np.float64)


def embed_sentence_transformers(model: str, texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    import torch
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"  [st] device={device}  loading {model} ...", flush=True)
    st = SentenceTransformer(model, trust_remote_code=True, device=device)
    print(f"  [st] encoding {len(texts)} texts ...", flush=True)
    arr = st.encode(texts, batch_size=32, show_progress_bar=True,
                    normalize_embeddings=False, convert_to_numpy=True)
    return arr.astype(np.float64)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", help="provider/model_id (see file header)")
    ap.add_argument("--gemini-dim", type=int, default=768,
                    help="Gemini MRL output dim (default 768)")
    ap.add_argument("--list-cached", action="store_true",
                    help="list cached embeddings and exit")
    ap.add_argument("--force", action="store_true", help="re-fetch even if cached")
    args = ap.parse_args(argv)

    if args.list_cached:
        for p in sorted(EMBED_DIR.glob("*.npy")):
            arr = np.load(p, mmap_mode="r")
            print(f"  {p.name:60s}  shape={arr.shape}  dtype={arr.dtype}")
        return 0

    if not args.encoder:
        ap.error("--encoder required (or use --list-cached)")

    if "/" not in args.encoder:
        ap.error("encoder must be 'provider/model_id' e.g. openai/text-embedding-3-small")
    provider, model = args.encoder.split("/", 1)

    out = cache_path(args.encoder)
    if out.exists() and not args.force:
        arr = np.load(out, mmap_mode="r")
        print(f"[cache hit] {out.name}  shape={arr.shape}")
        return 0

    print(f"[fetch] provider={provider} model={model}")
    texts = load_corpus()
    print(f"[corpus] N={len(texts)}")

    if provider == "openai":
        arr = embed_openai(model, texts)
    elif provider == "gemini":
        arr = embed_gemini(model, texts, dim=args.gemini_dim)
    elif provider == "cohere":
        arr = embed_cohere(model, texts)
    elif provider == "st":
        arr = embed_sentence_transformers(model, texts)
    else:
        ap.error(f"unknown provider: {provider!r}")

    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr)
    print(f"[saved] {out}  shape={arr.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
