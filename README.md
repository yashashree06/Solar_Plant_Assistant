# SolarCore: Local Solar Plant Assistant

A local assistant that answers questions about solar power plants only, running on [Ollama](https://ollama.com). Exact numbers come from a SQLite database, and everything else comes from hybrid search (embeddings + BM25) feeding a small LLM.

## How it works

```
Daily brief (.docx) ──► Code_Solar_brief.py ──► solar_data.db   (exact numbers)
      │
      └─► Code_Solar_ingest.py ──► chunks ──► embeddings ──► chroma_db (search)
PDFs / web pages / txt ─────────────┘

Question ──► Code_Solar_Query.py ──► router ─┬─► SQLite answer (no LLM)
                                             └─► hybrid search ──► llama3.2
```

- **Exact route:** questions about the daily brief's numbers (KPIs, inverter table, alarms, actions) are answered by a database lookup, so values cannot be misread or invented by the model.
- **Search route:** other questions retrieve the best chunks (vector search + BM25, merged with reciprocal rank fusion, limited to the relevant day) and pass them to the LLM.
- **Incremental ingestion:** a SHA-1 manifest (`ingested.json`) means only new or changed files are processed. Old data is never deleted when new data is added.
- **Tool calling (experiment):** a schema-validated tool layer and an orchestrator loop let the LLM choose tools. This is groundwork for a fine-tuned small model.

## Files

| File | Purpose |
|---|---|
| `Code_Solar_brief.py` | Parses daily brief tables into SQLite |
| `Code_Solar_ingest.py` | Reads, chunks and embeds documents into ChromaDB |
| `Code_Solar_Query.py` | Question router, hybrid search, LLM answer, timing log |
| `Code_Solar_Tools.py` | Five JSON-schema tools with validation (mock data for now) |
| `Code_Solar_orchestrator.py` | Tool-calling loop with llama3.2 |
| `Internship_code.py` | EDA on 15-minute PV power data (forecasting side) |

## Setup

```bash
pip install ollama chromadb requests beautifulsoup4 pypdf python-docx jsonschema
# for Internship_code.py:
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels

ollama pull llama3.2
ollama pull nomic-embed-text
```

## Usage

```bash
# 1. Put files in data/ (.docx, .pdf, .txt, .csv, .md); optional data/urls.txt with one URL per line
python Code_Solar_ingest.py                    # add new or changed files only
python Code_Solar_ingest.py --rebuild          # rebuild the search database
python Code_Solar_ingest.py --remove "file.pdf"

# 2. Ask questions
python Code_Solar_Query.py

# 3. Tool-calling experiment
python Code_Solar_Tools.py                     # self-test of the tool contract
python Code_Solar_orchestrator.py
```

Example questions: `What was the peak output on 5 October?`, `Show the P1 actions`, `Which reports were blank?`, `What is a Buchholz relay?`

Each answer's timing is appended to `query_timing_log.csv`.

## Data

No plant data is included in this repository. Add your own documents to `data/`.

## Known limitations

- The `category` filter in `search_docs` does not match the stored source names yet.
- Embedding prefixes (`search_query:` / `search_document:`) are not used consistently across files.
- Tools use mock data; they are not yet connected to the SQLite database.
- Off-topic refusal relies on the LLM's system prompt.
