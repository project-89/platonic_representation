# Embeddings

Embedding cache for the 2000-text corpus.

## Bundled

| File | Shape | dtype | Provider |
|---|---|---|---|
| `corpus.jsonl` | 2000 lines | — | The corpus: `{idx, domain, text}` per line |
| `domains.json` | — | — | Domain block layout (10 domains, 200 sentences each) |
| `gemini-embedding-001.npy` | (2000, 768) | float64 | Google `gemini-embedding-001` (MRL-truncated to 768) |
| `openai-text-embedding-3-large.npy` | (2000, 3072) | float64 | OpenAI `text-embedding-3-large` |

## Adding more encoders

```bash
# OpenAI (requires OPENAI_API_KEY)
python3 scripts/01_compute_embeddings.py --encoder openai/text-embedding-3-small

# Gemini (requires GEMINI_API_KEY)
python3 scripts/01_compute_embeddings.py --encoder gemini/gemini-embedding-001 --gemini-dim 1536

# Cohere (requires COHERE_API_KEY)
python3 scripts/01_compute_embeddings.py --encoder cohere/embed-english-v3.0

# sentence-transformers (no API key — pulls weights from HuggingFace)
python3 scripts/01_compute_embeddings.py --encoder st/BAAI/bge-large-en-v1.5
python3 scripts/01_compute_embeddings.py --encoder st/intfloat/e5-large-v2
python3 scripts/01_compute_embeddings.py --encoder st/sentence-transformers/all-mpnet-base-v2

# List what's currently cached
python3 scripts/01_compute_embeddings.py --list-cached
```

Cache filenames follow `<provider>__<model_id>.npy` (slashes in model IDs become double
underscores). The CRT scripts auto-detect every `.npy` file in this directory.

## Corpus structure

The 2000 sentences are organized in 10 contiguous blocks of 200 each:

| idx range | domain |
|---|---|
| 0–199 | astronomy |
| 200–399 | neuroscience |
| 400–599 | thermodynamics |
| 600–799 | optics |
| 800–999 | molecular_biology |
| 1000–1199 | cryptography |
| 1200–1399 | compilers |
| 1400–1599 | nlp |
| 1600–1799 | statistics |
| 1800–1999 | mathematics |

Each block contains 200 textbook-style declarative sentences in that domain. Sentences
are independent (not contiguous prose), suitable for paired-anchor retrieval evaluation.
