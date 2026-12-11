# Research Papers Corpus

Place reference papers, Ascend architecture notes, operator optimization write-ups, and benchmark notes in this folder (`.pdf`, `.md`, or `.txt`).

The local zero-infrastructure BM25 RAG module (`src/lib/rag.py`) indexes every document under `papers/` and serves compact top-K excerpts to the Node 7 (`ResearchChunk`) agent so small models stay well within their context budget.

To rebuild and query the index manually:

```bash
python -m lib.rag index --papers-dir papers
python -m lib.rag query "Unified Buffer double buffering MTE2" --papers-dir papers --top-k 5
```
