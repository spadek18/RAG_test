# LangChain PDF RAG Demo Design

## Goal

Build a small command-line RAG demo that answers questions about a local PDF using LangChain, a local Chroma vector store, and an OpenAI-compatible API.

The first target document is `D:\RAG\2507.22065v1.pdf`.

## Scope

The first version supports one local PDF, one persistent local vector store, and interactive command-line question answering. It must show source page numbers with each answer so the user can connect generated answers back to the paper.

This version does not include a web UI, multi-file upload, user accounts, agents, rerankers, evaluation dashboards, or local Ollama inference.

## Architecture

The demo has two commands:

- `app\ingest.py` loads a PDF, splits it into chunks, creates embeddings through the configured API, and writes the vectors to a local Chroma directory.
- `app\qa.py` loads the Chroma directory, retrieves relevant chunks for each question, calls the configured chat model, and prints the answer with source page numbers.

Configuration lives in environment variables loaded from `.env`. The code should support OpenAI-compatible providers through `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `CHAT_MODEL`, and `EMBEDDING_MODEL`.

## Data Flow

```text
PDF
  -> PyPDFLoader
  -> RecursiveCharacterTextSplitter
  -> API embeddings
  -> Chroma vector store
  -> Retriever
  -> Prompt
  -> API chat model
  -> Answer with source pages
```

## File Layout

```text
D:\RAG
  app\
    config.py
    ingest.py
    qa.py
  data\
    source\
    chroma\
  tests\
    test_config.py
    test_chunking.py
  docs\
    superpowers\
      specs\
        2026-05-22-langchain-pdf-rag-demo-design.md
  .env.example
  requirements.txt
  README.md
```

## Error Handling

The ingest command should fail clearly when the PDF path does not exist, the API key is missing, or no text can be extracted from the PDF.

The QA command should fail clearly when the vector store has not been built, the API key is missing, or retrieval returns no chunks.

## Testing

Unit tests should cover path/config loading and chunking behavior. The end-to-end smoke test is command-based:

```powershell
python app\ingest.py --pdf D:\RAG\2507.22065v1.pdf
python app\qa.py
```

In the interactive prompt, asking `What is the core idea of RANDLUZZ?` should produce an answer grounded in the paper and list source pages.

## Environment Strategy

Development happens on Windows in `D:\RAG`. Because this project is a Python CLI and not Linux-specific, the first verification can run on Windows. If later work adds Linux service execution, deployment, systemd, or package installation, verification should also run in the Ubuntu VM at `ssh cjs@192.168.121.129`.

## Repository State

`D:\RAG` is not currently a git repository, so this spec cannot be committed until the user initializes git or moves the work into a repository.
