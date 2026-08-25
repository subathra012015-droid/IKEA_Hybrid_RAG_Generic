# Generic Hybrid RAG Customer Assistant

This project is configured for IKEA FAQ by default, but the Python architecture is generic.

## Runtime

`python update_knowledge.py`
- fetches the configured website
- extracts and validates records
- saves a JSON snapshot
- updates Chroma incrementally

`python main.py`
- does not fetch the website
- loads the saved snapshot
- rebuilds parent/child Documents locally
- reuses Chroma vectors
- builds BM25 in memory
- starts the conversational assistant

## Architecture

1. Deterministic conversation rules
2. Local SentenceTransformer semantic classification
3. OpenAI structured-output fallback only when needed
4. One OpenAI query embedding per retrieval
5. Parent semantic + child semantic + parent BM25 + child BM25 in parallel
6. Reciprocal Rank Fusion
7. LLM reranking
8. Intent-aware evidence selection
9. Grounded answer generation

## Configuration

- `.env` = secrets/model IDs/environment overrides
- `config/*.yaml` = human-maintained behavior
- `config/prompts/*.md` = prompts
- `data/snapshots/*.json` = generated data
- Python = logic
