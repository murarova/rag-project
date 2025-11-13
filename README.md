# RAG Pipeline Project

A production-ready Retrieval-Augmented Generation (RAG) pipeline that enables question-answering over PDF presentations and audio transcripts using Google Gemini AI, ChromaDB vector store, and hybrid search (vector similarity + BM25).

## Features

- **Multi-source Document Processing**: Loads and processes both PDF presentations and audio transcripts
- **Hybrid Search**: Combines vector similarity search with BM25 keyword search for improved retrieval accuracy
- **Incremental Re-indexing**: Automatically detects document changes and only re-indexes modified content
- **Metadata Filtering**: Security-critical access control with metadata-based filtering (default: public documents only)
- **Query Expansion**: Automatically expands queries with synonyms and related terms for better matching
- **Simplified Source Citations**: Clean source attribution (e.g., "Source: Audio Transcript" or "Source: Presentation, Page 19")
- **Interactive CLI**: Command-line interface with interactive mode for multiple questions

## Project Structure

```
rag-project/
├── assets/                    # Source documents
│   ├── presentation.pdf      # PDF presentation
│   ├── audio.mp3            # Audio file
│   └── audio_transcript.json # Cached audio transcription
├── vectorstore/              # ChromaDB vector store (generated)
├── .index_manifest.json      # Index manifest for change detection (generated)
├── config.py                 # Configuration and paths
├── document_loaders.py       # PDF and audio document loading
├── models.py                 # LLM and embedding model initialization
├── indexing.py               # Vector store building and incremental indexing
├── retrieval.py              # Hybrid retrieval with BM25 and vector search
├── rag_chain.py              # RAG chain construction
├── cli.py                    # Command-line interface
├── rag_pipeline.py           # Main entry point
└── requirements.txt          # Python dependencies
```

## Installation

### Prerequisites

- Python 3.12 or higher
- Google API key with access to Gemini models

### Setup

1. **Clone or navigate to the project directory:**

   ```bash
   cd rag-project
   ```

2. **Create a virtual environment:**

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate  # On macOS/Linux
   # or
   .venv\Scripts\activate  # On Windows
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   Create a `.env` file in the project root:

   ```bash
   GOOGLE_API_KEY=your_google_api_key_here
   ```

   Or export it in your shell:

   ```bash
   export GOOGLE_API_KEY=your_google_api_key_here
   ```

## Usage

### Interactive Mode

Run the application in interactive mode to ask questions:

```bash
python rag_pipeline.py
```

The application will start in interactive mode, allowing you to ask multiple questions. Type `exit`, `quit`, or `q` to stop.

### Force Rebuild Index

Rebuild the entire vector store from scratch:

```bash
python rag_pipeline.py --force-rebuild
```

## License

This project is provided as-is for educational and development purposes.
