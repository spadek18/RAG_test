# LangChain PDF RAG Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a command-line RAG demo that answers questions about `D:\RAG\2507.22065v1.pdf` using LangChain, Chroma, and an OpenAI-compatible API.

**Architecture:** The app has a separate ingestion command and QA command. Ingestion parses the PDF, chunks text, embeds chunks, and persists them in local Chroma. QA loads the persisted vector store, retrieves relevant chunks, calls the configured chat model, and prints answers with source page numbers.

**Tech Stack:** Python, LangChain, langchain-openai, langchain-community, langchain-chroma, ChromaDB, PyPDF, python-dotenv, pytest.

---

## File Structure

- Create: `D:\RAG\requirements.txt`
  - Python dependencies for the demo and tests.
- Create: `D:\RAG\.env.example`
  - Example API configuration with no secrets.
- Create: `D:\RAG\app\__init__.py`
  - Package marker.
- Create: `D:\RAG\app\config.py`
  - Loads environment variables and centralizes project paths and model settings.
- Create: `D:\RAG\app\documents.py`
  - Loads PDF pages and splits documents while preserving page metadata.
- Create: `D:\RAG\app\ingest.py`
  - CLI command to build the Chroma vector store from a PDF.
- Create: `D:\RAG\app\qa.py`
  - CLI command for interactive document question answering.
- Create: `D:\RAG\tests\test_config.py`
  - Unit tests for config defaults and API key validation.
- Create: `D:\RAG\tests\test_documents.py`
  - Unit tests for chunking and page metadata.
- Create: `D:\RAG\tests\test_qa.py`
  - Unit tests for source formatting.
- Modify: `D:\RAG\README.md`
  - Setup, ingest, QA, and verification commands.

---

## Task 1: Project Scaffold And Configuration

**Files:**
- Create: `D:\RAG\requirements.txt`
- Create: `D:\RAG\.env.example`
- Create: `D:\RAG\app\__init__.py`
- Create: `D:\RAG\app\config.py`
- Create: `D:\RAG\tests\test_config.py`

- [ ] **Step 1: Create dependency and environment files**

Write `D:\RAG\requirements.txt`:

```text
langchain
langchain-community
langchain-openai
langchain-chroma
langchain-text-splitters
chromadb
pypdf
python-dotenv
pytest
```

Write `D:\RAG\.env.example`:

```env
OPENAI_API_KEY=replace-with-your-api-key
OPENAI_BASE_URL=https://api.openai.com/v1
CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
CHROMA_DIR=data/chroma
RETRIEVER_K=4
```

- [ ] **Step 2: Create package directory**

Create `D:\RAG\app\__init__.py`:

```python
"""Local PDF RAG demo package."""
```

- [ ] **Step 3: Write failing config tests**

Create `D:\RAG\tests\test_config.py`:

```python
from pathlib import Path

import pytest

from app.config import RagConfig, get_config, require_api_key


def test_get_config_uses_defaults_without_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("CHAT_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("CHROMA_DIR", raising=False)
    monkeypatch.delenv("RETRIEVER_K", raising=False)

    config = get_config(root=tmp_path)

    assert config.project_root == tmp_path
    assert config.openai_api_key == ""
    assert config.openai_base_url == "https://api.openai.com/v1"
    assert config.chat_model == "gpt-4o-mini"
    assert config.embedding_model == "text-embedding-3-small"
    assert config.chroma_dir == tmp_path / "data" / "chroma"
    assert config.retriever_k == 4


def test_require_api_key_raises_clear_error(tmp_path):
    config = RagConfig(
        project_root=tmp_path,
        openai_api_key="",
        openai_base_url="https://api.openai.com/v1",
        chat_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
        chroma_dir=tmp_path / "data" / "chroma",
        retriever_k=4,
    )

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        require_api_key(config)
```

- [ ] **Step 4: Run tests and verify they fail because config does not exist**

Run:

```powershell
python -m pytest tests\test_config.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.config'` or import failure for `RagConfig`.

- [ ] **Step 5: Implement config**

Create `D:\RAG\app\config.py`:

```python
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RagConfig:
    project_root: Path
    openai_api_key: str
    openai_base_url: str
    chat_model: str
    embedding_model: str
    chroma_dir: Path
    retriever_k: int


def get_config(root: Path = PROJECT_ROOT) -> RagConfig:
    root = Path(root)
    load_dotenv(root / ".env")

    chroma_dir = Path(os.getenv("CHROMA_DIR", "data/chroma"))
    if not chroma_dir.is_absolute():
        chroma_dir = root / chroma_dir

    return RagConfig(
        project_root=root,
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        chat_model=os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        chroma_dir=chroma_dir,
        retriever_k=int(os.getenv("RETRIEVER_K", "4")),
    )


def require_api_key(config: RagConfig) -> None:
    if not config.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required. Copy .env.example to .env and set your API key.")
```

- [ ] **Step 6: Run config tests and verify they pass**

Run:

```powershell
python -m pytest tests\test_config.py -v
```

Expected: PASS for both tests.

- [ ] **Step 7: Commit if git is initialized**

Run:

```powershell
if (Test-Path .git) {
  git add requirements.txt .env.example app\__init__.py app\config.py tests\test_config.py
  git commit -m "chore: add rag demo configuration"
}
```

Expected: If `.git` exists, commit succeeds. If `.git` does not exist, the command exits without action.

---

## Task 2: PDF Loading And Chunking

**Files:**
- Create: `D:\RAG\app\documents.py`
- Create: `D:\RAG\tests\test_documents.py`

- [ ] **Step 1: Write failing document tests**

Create `D:\RAG\tests\test_documents.py`:

```python
from langchain_core.documents import Document

from app.documents import split_documents


def test_split_documents_preserves_page_metadata():
    docs = [
        Document(
            page_content="RANDLUZZ reduces randomness in directed fuzzing. " * 40,
            metadata={"source": "paper.pdf", "page": 1},
        )
    ]

    chunks = split_documents(docs, chunk_size=120, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "paper.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 1 for chunk in chunks)
    assert all("chunk_id" in chunk.metadata for chunk in chunks)
    assert all(chunk.page_content.strip() for chunk in chunks)


def test_split_documents_rejects_empty_input():
    try:
        split_documents([])
    except ValueError as exc:
        assert "No documents" in str(exc)
    else:
        raise AssertionError("split_documents should reject empty input")
```

- [ ] **Step 2: Run tests and verify they fail because documents module does not exist**

Run:

```powershell
python -m pytest tests\test_documents.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.documents'`.

- [ ] **Step 3: Implement PDF loading and chunking**

Create `D:\RAG\app\documents.py`:

```python
from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf_pages(pdf_path: Path) -> list[Document]:
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {pdf_path}")

    loader = PyPDFLoader(str(pdf_path))
    pages = [page for page in loader.load() if page.page_content.strip()]
    if not pages:
        raise ValueError(f"No extractable text found in PDF: {pdf_path}")

    for page in pages:
        page.metadata["source"] = str(pdf_path)
        if "page" in page.metadata:
            page.metadata["page"] = int(page.metadata["page"]) + 1

    return pages


def split_documents(
    documents: list[Document],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    if not documents:
        raise ValueError("No documents were provided for splitting.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = [chunk for chunk in splitter.split_documents(documents) if chunk.page_content.strip()]
    if not chunks:
        raise ValueError("Document splitting produced no text chunks.")

    for index, chunk in enumerate(chunks):
        chunk.page_content = chunk.page_content.strip()
        chunk.metadata["chunk_id"] = index

    return chunks
```

- [ ] **Step 4: Run document tests and verify they pass**

Run:

```powershell
python -m pytest tests\test_documents.py -v
```

Expected: PASS for both tests.

- [ ] **Step 5: Commit if git is initialized**

Run:

```powershell
if (Test-Path .git) {
  git add app\documents.py tests\test_documents.py
  git commit -m "feat: add pdf loading and chunking"
}
```

Expected: If `.git` exists, commit succeeds. If `.git` does not exist, the command exits without action.

---

## Task 3: Ingestion Command

**Files:**
- Create: `D:\RAG\app\ingest.py`

- [ ] **Step 1: Implement ingestion command**

Create `D:\RAG\app\ingest.py`:

```python
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from app.config import RagConfig, get_config, require_api_key
from app.documents import load_pdf_pages, split_documents


def build_embeddings(config: RagConfig) -> OpenAIEmbeddings:
    require_api_key(config)
    return OpenAIEmbeddings(
        model=config.embedding_model,
        api_key=config.openai_api_key,
        base_url=config.openai_base_url,
    )


def reset_chroma_dir(chroma_dir: Path, project_root: Path) -> None:
    chroma_dir = chroma_dir.resolve()
    root = project_root.resolve()
    if root not in chroma_dir.parents and chroma_dir != root:
        raise RuntimeError(f"Refusing to delete a vector store outside the project: {chroma_dir}")
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)


def ingest_pdf(pdf_path: Path, *, reset: bool = False, config: RagConfig | None = None) -> int:
    config = config or get_config()
    if reset:
        reset_chroma_dir(config.chroma_dir, config.project_root)

    pages = load_pdf_pages(pdf_path)
    chunks = split_documents(pages)
    embeddings = build_embeddings(config)

    config.chroma_dir.parent.mkdir(parents=True, exist_ok=True)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(config.chroma_dir),
        collection_name="local_pdf",
    )
    return len(chunks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest a PDF into the local Chroma vector store.")
    parser.add_argument("--pdf", required=True, help="Path to the PDF to ingest.")
    parser.add_argument("--reset", action="store_true", help="Delete the existing generated Chroma store before ingesting.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chunk_count = ingest_pdf(Path(args.pdf), reset=args.reset)
    print(f"Ingested {chunk_count} chunks into {get_config().chroma_dir}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run targeted tests after adding ingestion imports**

Run:

```powershell
python -m pytest tests\test_config.py tests\test_documents.py -v
```

Expected: PASS. If imports fail because dependencies are not installed, run `python -m pip install -r requirements.txt` and rerun the tests.

- [ ] **Step 3: Verify missing API key failure is clear**

Run without creating `.env`:

```powershell
python app\ingest.py --pdf D:\RAG\2507.22065v1.pdf
```

Expected: FAIL with a message containing `OPENAI_API_KEY is required`.

- [ ] **Step 4: Commit if git is initialized**

Run:

```powershell
if (Test-Path .git) {
  git add app\ingest.py
  git commit -m "feat: add pdf ingestion command"
}
```

Expected: If `.git` exists, commit succeeds. If `.git` does not exist, the command exits without action.

---

## Task 4: Question Answering Command

**Files:**
- Create: `D:\RAG\app\qa.py`
- Create: `D:\RAG\tests\test_qa.py`

- [ ] **Step 1: Write failing source formatting tests**

Create `D:\RAG\tests\test_qa.py`:

```python
from langchain_core.documents import Document

from app.qa import format_sources


def test_format_sources_deduplicates_and_sorts_pages():
    docs = [
        Document(page_content="a", metadata={"page": 3}),
        Document(page_content="b", metadata={"page": 1}),
        Document(page_content="c", metadata={"page": 3}),
    ]

    assert format_sources(docs) == "Sources: page 1, page 3"


def test_format_sources_handles_missing_pages():
    docs = [Document(page_content="a", metadata={})]

    assert format_sources(docs) == "Sources: unknown"
```

- [ ] **Step 2: Run QA test and verify it fails because qa module does not exist**

Run:

```powershell
python -m pytest tests\test_qa.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.qa'`.

- [ ] **Step 3: Implement QA command**

Create `D:\RAG\app\qa.py`:

```python
from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.config import RagConfig, get_config, require_api_key
from app.ingest import build_embeddings


SYSTEM_PROMPT = """You are a careful research assistant.
Answer only from the provided context.
If the context does not contain the answer, say that the PDF does not provide enough evidence.
Keep answers concise and technical.
"""


def format_sources(documents: list[Document]) -> str:
    pages = sorted({doc.metadata.get("page") for doc in documents if doc.metadata.get("page") is not None})
    if not pages:
        return "Sources: unknown"
    return "Sources: " + ", ".join(f"page {page}" for page in pages)


def format_context(documents: list[Document]) -> str:
    parts = []
    for doc in documents:
        page = doc.metadata.get("page", "unknown")
        parts.append(f"[page {page}]\n{doc.page_content}")
    return "\n\n".join(parts)


def build_chat_model(config: RagConfig) -> ChatOpenAI:
    require_api_key(config)
    return ChatOpenAI(
        model=config.chat_model,
        api_key=config.openai_api_key,
        base_url=config.openai_base_url,
        temperature=0,
    )


def answer_question(question: str, config: RagConfig | None = None) -> tuple[str, str]:
    config = config or get_config()
    if not config.chroma_dir.exists():
        raise RuntimeError(f"Vector store not found: {config.chroma_dir}. Run app\\ingest.py first.")

    embeddings = build_embeddings(config)
    vector_store = Chroma(
        persist_directory=str(config.chroma_dir),
        embedding_function=embeddings,
        collection_name="local_pdf",
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": config.retriever_k})
    documents = retriever.invoke(question)
    if not documents:
        raise RuntimeError("Retriever returned no context chunks.")

    context = format_context(documents)
    model = build_chat_model(config)
    response = model.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
        ]
    )
    return response.content, format_sources(documents)


def main() -> None:
    print("Ask questions about the ingested PDF. Type 'exit' or 'quit' to stop.")
    while True:
        question = input("\nQuestion> ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        answer, sources = answer_question(question)
        print(f"\n{answer}\n\n{sources}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run all unit tests**

Run:

```powershell
python -m pytest tests -v
```

Expected: PASS for config, documents, and QA tests.

- [ ] **Step 5: Commit if git is initialized**

Run:

```powershell
if (Test-Path .git) {
  git add app\qa.py tests\test_qa.py
  git commit -m "feat: add pdf question answering command"
}
```

Expected: If `.git` exists, commit succeeds. If `.git` does not exist, the command exits without action.

---

## Task 5: README And Manual Verification

**Files:**
- Create or modify: `D:\RAG\README.md`

- [ ] **Step 1: Write README**

Create or replace `D:\RAG\README.md`:

```markdown
# LangChain PDF RAG Demo

This project is a small command-line RAG demo for asking questions about a local PDF.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set:

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```

For an OpenAI-compatible provider, keep the same variable names and set `OPENAI_BASE_URL`, `CHAT_MODEL`, and `EMBEDDING_MODEL` to that provider's values.

## Ingest The PDF

```powershell
python app\ingest.py --pdf D:\RAG\2507.22065v1.pdf --reset
```

## Ask Questions

```powershell
python app\qa.py
```

Example question:

```text
What is the core idea of RANDLUZZ?
```

The answer should include source pages from the PDF.

## Tests

```powershell
python -m pytest tests -v
```

## Environment Note

This first version is a Windows-first Python CLI. When a future change adds Linux service execution, deployment, systemd, package installation, or long-running service behavior, verify those parts in the Ubuntu VM at `ssh cjs@192.168.121.129`.
```

- [ ] **Step 2: Run unit tests**

Run:

```powershell
python -m pytest tests -v
```

Expected: PASS.

- [ ] **Step 3: Run ingestion with real API configuration**

After creating `D:\RAG\.env` with valid provider settings, run:

```powershell
python app\ingest.py --pdf D:\RAG\2507.22065v1.pdf --reset
```

Expected: command prints `Ingested <number> chunks into D:\RAG\data\chroma`, where `<number>` is greater than 0.

- [ ] **Step 4: Run interactive QA smoke test**

Run:

```powershell
python app\qa.py
```

At the prompt, enter:

```text
What is the core idea of RANDLUZZ?
```

Expected: the answer explains that RANDLUZZ uses LLM reasoning to generate reachable seeds and bug-specific mutators for directed fuzzing, and the output includes `Sources: page ...`.

- [ ] **Step 5: Commit if git is initialized**

Run:

```powershell
if (Test-Path .git) {
  git add README.md
  git commit -m "docs: add rag demo usage"
}
```

Expected: If `.git` exists, commit succeeds. If `.git` does not exist, the command exits without action.

---

## Self-Review

- Spec coverage: The plan covers API configuration, one-PDF ingestion, chunking, local Chroma persistence, interactive QA, source pages, README usage, and Windows-first verification.
- Scope check: The plan excludes Ollama, web UI, multi-file upload, agents, rerankers, dashboards, and Linux service work.
- Type consistency: The shared `RagConfig` type is used by ingestion and QA. Chroma collection name is consistently `local_pdf`.
- Test coverage: Tests cover config behavior, chunk metadata, and source page formatting. The real API path is verified by the manual smoke test because it depends on external credentials.
