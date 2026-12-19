# SolarCore: Local Solar Plant Assistant

A fully local assistant that answers questions about solar power plants only. It runs on a laptop with [Ollama](https://ollama.com), needs no cloud, and is built so that numeric answers are never invented by the model.

## Key idea

Questions are routed two ways:

| Question type | Example | How it is answered |
|---|---|---|
| Exact numbers | "Peak output on 5 October?", "What is wrong with INV 91?" | Read directly from **SQLite**. No LLM, instant, cannot hallucinate. |
| Knowledge / explanation | "What is a Buchholz relay?" | **Hybrid search** (embeddings + BM25) feeds the best chunks to the LLM (RAG). |

## Features

- **Incremental ingestion** of DOCX, PDF, TXT, CSV, MD and web pages. Only new or changed files are processed (SHA-1 change detection, stable chunk IDs, atomic manifest).
- **Daily plant brief parser** that turns the brief's tables (KPIs, actions, inverters needing attention, alarms, data quality) into SQLite rows, one set per operating day. Old days are kept; re-ingesting a day replaces it without duplicates.
- **Hybrid retrieval**: `nomic-embed-text` vectors in ChromaDB plus a custom BM25 ranker, combined with reciprocal rank fusion.
- **Day-scoped search** so figures from different dates are never mixed.
- **Date understanding**: "5 October", "2026-10-05", "yesterday", "last 7 days", "this week".
- **Tool-calling prototype**: five JSON-schema-validated tools and an agent loop, as a baseline before fine-tuning a small model.
- **Timing log** for every question (retrieval, LLM, tokens/s, model load) saved to CSV.

## Architecture

```
data/ (docx, pdf, web urls)
        |
        v
Code_Solar_ingest.py ---> ChromaDB (chunks + embeddings)
        |                      |
        +--> Code_Solar_brief.py --> SQLite (solar_data.db)
                                       |
User question --> Code_Solar_Query.py -+--> exact lookup (SQLite)
                                       +--> hybrid search + LLM (Ollama)
```

## Files

| File | Purpose |
|---|---|
| `Code_Solar_ingest.py` | Reads files and URLs, chunks text, creates embeddings, updates ChromaDB and SQLite. Tracks state in `ingested.json`. |
| `Code_Solar_brief.py` | Parses the Daily Plant Brief `.docx` into SQLite tables. |
| `Code_Solar_Query.py` | Question router, hybrid search, LLM answer, timing log. |
| `Code_Solar_Tools.py` | Tool contract (v1): schemas, validation, `calc_pr`, `search_docs`, mock data tools. |
| `Code_Solar_orchestrator.py` | Tool-calling loop with llama3.2. |
| `ingested.json` | Manifest of ingested sources (auto-generated). |
| `query_timing_log.csv` | Per-question timing (auto-generated). |

## Setup

Requirements: Python 3.10+, [Ollama](https://ollama.com).

```bash
pip install chromadb ollama requests beautifulsoup4 pypdf python-docx jsonschema

ollama pull llama3.2
ollama pull nomic-embed-text
```

## Usage

1. Put your documents in a `data/` folder (optionally list web pages in `data/urls.txt`, one URL per line).
2. Ingest:

```bash
python Code_Solar_ingest.py                      # add new or changed files only
python Code_Solar_ingest.py --rebuild            # rebuild the search database
python Code_Solar_ingest.py --remove "file.docx" # remove one source
```

3. Ask questions:

```bash
python Code_Solar_Query.py
```

4. Optional: try the tool-calling prototype.

```bash
python Code_Solar_Tools.py          # self-test of the tool contract
python Code_Solar_orchestrator.py   # agent loop
```

Check how a brief is parsed without saving:

```bash
python Code_Solar_brief.py data/SP100_Daily_Plant_Brief_2026-10-05.docx
```

## Example

```
You: What was the peak output on 5 October?
Assistant: Peak output on 5 October 2026: ...
[route] exact lookup in SQLite (no LLM)

You: What is a Buchholz relay?
[route] search + LLM
[time] retrieval: 0.07s | LLM: 15.2s | total: 15.3s
```

## Configuration

Main settings are constants at the top of each file: `CHAT_MODEL`, `EMBED_MODEL`, `CHUNK_SIZE` (500), `CHUNK_OVERLAP` (50), `TOP_K` (4), `NUM_CTX`, `NUM_PREDICT`. Changing the embedding model or chunk settings triggers a one-time rebuild.

## Current status and roadmap

- Generation, alarm and work-order tools currently return **mock data**; only `search_docs` is real.
- Planned: SQL-backed tools on real plant data, category metadata for document search, a topic guard for off-topic questions, a larger evaluation set, then fine-tuning a small model for tool calling.

## Data note

No plant or client data is included in this repository. Add your own documents to `data/`.
