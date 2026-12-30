# DSA Knowledge Assistant: chat record

Repository: https://github.com/AjayM2004/AjayM2004-CODING_KNOWLEDGE_ASSISTANT

## 1. Code review

**You asked:** can you read the code

**Answer:** The project is a RAG assistant for DSA notes: PyMuPDF extracts text, MiniLM embeds the chunks, ChromaDB stores them, the top 5 go to Gemini, and FastAPI serves a React chat UI. Suggested fixes:

1. New or edited PDFs are not indexed unless `data/vector_db` is deleted.
2. Follow-up questions lack context, because only the current question is sent.
3. Unrelated sources get listed; filtering by `distance` would help.
4. 2 of 25 chunks exceeded MiniLM's 256-token limit; try 700-800 characters.
5. Any chat error, including a 429, shows "Backend offline".
6. Answers are not rendered as Markdown.
7. The repo holds about 170 MB of model files.
8. `/api/chat` has no authentication or rate limit.

The README also needs setup steps, a screenshot and an architecture note.

## 2. PDF document management

**You asked:** for upload, list and delete endpoints that reuse the existing RAG pipeline, which files to replace, and Postman test steps.

### Files to change

| File | Action | What changed |
|---|---|---|
| `main.py` | Replace | New routes, `DELETE` allowed in CORS |
| `requirements.txt` | Replace | Adds `python-multipart` |
| `api/config.py` | Replace | 20 MB limit (`MAX_UPLOAD_MB`) |
| `api/schemas.py` | Replace | Response models |
| `api/startup.py` | Replace | Shares model and database, starts with no PDFs |
| `api/documents.py` | New | The three endpoints |
| `src/data_loader.py` | Replace | Can load a single PDF |
| `src/vectorstore.py` | Replace | Unique chunk IDs, count and delete per document |

Leave `api/routes.py`, `src/embedding.py`, `src/search.py` and `src/generator.py` unchanged. Old `chunk_0` records still work.

## 3. Backend code

### `api/documents.py`

```python
"""Endpoints to upload, list and delete the PDFs in the knowledge base.

WARNING: add authentication to upload and delete before deploying publicly.
"""

import logging
import re
import uuid
from pathlib import Path

import pymupdf
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from api.config import MAX_UPLOAD_BYTES, MAX_UPLOAD_MB, PDF_DIR
from api.schemas import (
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    UploadResponse,
)
from src.data_loader import load_pdf

logger = logging.getLogger("uvicorn.error")
router = APIRouter(prefix="/api/documents", tags=["documents"])


def safe_filename(raw_name: str) -> str:
    """Drop any folder part and unusual characters from an uploaded name."""
    name = (raw_name or "").replace("\\", "/").split("/")[-1]

    if not name.lower().endswith(".pdf"):
        raise HTTPException(415, "Only .pdf files are accepted.")

    stem = re.sub(r"[^\w .()-]", "_", name[:-4]).strip(" .")[:60].strip(" .")

    if not stem:
        raise HTTPException(400, "Invalid filename.")

    return f"{stem}.pdf"


def save_upload(file: UploadFile, destination: Path) -> None:
    """Copy the upload to disk, stopping if it is too large."""
    size = 0

    with destination.open("wb") as output:
        while block := file.file.read(1024 * 1024):
            size += len(block)

            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB} MB.")

            output.write(block)


def validate_pdf(path: Path) -> None:
    with path.open("rb") as handle:
        if b"%PDF-" not in handle.read(1024):
            raise HTTPException(400, "The file is not a valid PDF.")

    try:
        with pymupdf.open(path, filetype="pdf") as pdf:
            locked = bool(pdf.needs_pass)
            pages = pdf.page_count
    except Exception:
        raise HTTPException(400, "The file is not a valid PDF.")

    if locked:
        raise HTTPException(400, "Password-protected PDFs are not supported.")

    if pages == 0:
        raise HTTPException(400, "The PDF has no pages.")


# Plain "def" endpoints run in a thread pool, so embedding does not
# block the event loop.
@router.post("/upload", response_model=UploadResponse, status_code=201)
def upload_document(request: Request, file: UploadFile = File(...)):
    state = request.app.state
    filename = safe_filename(file.filename)

    with state.documents_lock:
        final_path = PDF_DIR / filename

        # Case-insensitive, because Windows and macOS treat A.pdf as a.pdf
        if any(p.name.lower() == filename.lower() for p in PDF_DIR.iterdir()):
            raise HTTPException(409, "A document with this name already exists.")

        # ".part" keeps the unfinished file out of the list and of ingestion
        temp_path = PDF_DIR / f".upload-{uuid.uuid4().hex}.part"
        vectors_started = False

        try:
            save_upload(file, temp_path)
            validate_pdf(temp_path)

            pages = load_pdf(temp_path, source_name=filename)
            chunks = state.embedding_pipeline.chunk_documents(pages)

            if not chunks:
                raise HTTPException(
                    422, "No text found. Scanned PDFs need OCR first."
                )

            embeddings = state.embedding_pipeline.embed_documents(
                [chunk["text"] for chunk in chunks]
            )

            vectors_started = True
            # Clears leftovers if the server was killed during an earlier upload
            state.vectorstore.delete_document(filename)
            state.vectorstore.add_document(filename, chunks, embeddings)

            temp_path.rename(final_path)

        except HTTPException:
            raise
        except Exception:
            logger.exception("Ingestion failed for %s", filename)

            if vectors_started:
                try:
                    state.vectorstore.delete_document(filename)
                except Exception:
                    logger.exception("Vector cleanup failed for %s", filename)

            raise HTTPException(500, "Failed to process the document.")
        finally:
            temp_path.unlink(missing_ok=True)

    return UploadResponse(
        message="Document uploaded and indexed.",
        filename=filename,
        chunks_added=len(chunks),
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(request: Request):
    state = request.app.state

    try:
        with state.documents_lock:
            documents = [
                DocumentInfo(
                    filename=path.name,
                    size_bytes=path.stat().st_size,
                    chunks=state.vectorstore.count_document(path.name),
                )
                for path in sorted(PDF_DIR.glob("*.pdf"))
            ]
    except Exception:
        logger.exception("Listing documents failed")
        raise HTTPException(500, "Failed to list documents.")

    return DocumentListResponse(documents=documents)


@router.delete("/{filename}", response_model=DeleteResponse)
def delete_document(filename: str, request: Request):
    state = request.app.state

    if "/" in filename or "\\" in filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Invalid filename.")

    with state.documents_lock:
        # Only a file that is really inside the PDF folder can match
        path = next(
            (p for p in PDF_DIR.glob("*.pdf") if p.name == filename), None
        )

        if path is None:
            raise HTTPException(404, "Document not found.")

        try:
            # Vectors first: if this fails, the file stays and you can retry
            deleted = state.vectorstore.delete_document(path.name)
            path.unlink()
        except Exception:
            logger.exception("Delete failed for %s", filename)
            raise HTTPException(500, "Failed to delete the document.")

    return DeleteResponse(
        message="Document deleted.",
        filename=filename,
        chunks_deleted=deleted,
    )
```

### `src/vectorstore.py`

```python
import hashlib

import chromadb


def make_document_id(filename):
    """Same filename always gives the same ID."""
    return hashlib.sha256(filename.encode("utf-8")).hexdigest()[:16]


class VectorStore:

    def __init__(self, persist_directory):

        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name="dsa_knowledge",
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, chunks, embeddings):
        """Add chunks from any number of PDFs (used at startup and by app.py)."""
        positions = {}

        for i, chunk in enumerate(chunks):
            positions.setdefault(chunk["source"], []).append(i)

        for source, indexes in positions.items():
            self.add_document(
                source,
                [chunks[i] for i in indexes],
                [embeddings[i] for i in indexes]
            )

    def add_document(self, filename, chunks, embeddings):
        """Add the chunks of one PDF."""
        document_id = make_document_id(filename)
        batch_size = self.client.get_max_batch_size()

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]

            self.collection.add(
                ids=[
                    f"{document_id}_{i}"
                    for i in range(start, start + len(batch))
                ],
                documents=[chunk["text"] for chunk in batch],
                embeddings=[
                    e.tolist()
                    for e in embeddings[start:start + batch_size]
                ],
                metadatas=[
                    {
                        "source": filename,
                        "page": chunk["page"],
                        "document_id": document_id
                    }
                    for chunk in batch
                ]
            )

        print(f"[INFO] Stored {len(chunks)} chunks for {filename}")

    # Both methods below match on "source", which old and new records have.
    def count_document(self, filename):
        return len(
            self.collection.get(where={"source": filename}, include=[])["ids"]
        )

    def delete_document(self, filename):
        deleted = self.count_document(filename)

        if deleted:
            self.collection.delete(where={"source": filename})

        return deleted

    def search(self, query_embedding, top_k=5):

        # ChromaDB rejects n_results=0, e.g. after deleting every PDF
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(
                top_k,
                self.collection.count()
            )
        )

        retrieved = []

        for i in range(len(results["ids"][0])):

            retrieved.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return retrieved

    def count(self):
        return self.collection.count()
```

### `src/data_loader.py`

```python
from pathlib import Path
import pymupdf


def load_pdf(pdf_path, source_name=None):
    """Extract the text of one PDF, one entry per page that has text."""
    pdf_path = Path(pdf_path)
    source_name = source_name or pdf_path.name
    documents = []

    print(f"[INFO] Loading: {source_name}")

    with pymupdf.open(pdf_path, filetype="pdf") as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                documents.append({
                    "text": text,
                    "source": source_name,
                    "page": page_number
                })

    return documents


def load_pdfs(data_dir="data/dsa_pdfs"):
    pdf_files = list(Path(data_dir).glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {data_dir}"
        )

    documents = []

    for pdf_path in pdf_files:
        documents.extend(load_pdf(pdf_path))

    print(f"[INFO] Extracted {len(documents)} pages")

    return documents
```

### `api/startup.py`

```python
"""Creates the RAG components once, when the server starts."""

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import PDF_DIR, VECTOR_DB_DIR
from src.data_loader import load_pdfs
from src.embedding import EmbeddingPipeline
from src.generator import ResponseGenerator
from src.search import RAGSearch
from src.vectorstore import VectorStore

logger = logging.getLogger("uvicorn.error")


def ingest_if_empty(
    embedding_pipeline: EmbeddingPipeline, vectorstore: VectorStore
) -> None:
    """Index the PDFs only when ChromaDB has no vectors yet."""
    if vectorstore.count() > 0:
        logger.info("Existing vectors found. Skipping ingestion.")
        return

    # Lets the server start after every PDF has been deleted
    if not any(PDF_DIR.glob("*.pdf")):
        logger.info("No PDFs found. Upload one to get started.")
        return

    logger.info("Vector database is empty. Ingesting PDFs...")
    documents = load_pdfs(str(PDF_DIR))
    chunks = embedding_pipeline.chunk_documents(documents)

    if not chunks:
        logger.warning("No extractable text found in PDFs.")
        return

    embeddings = embedding_pipeline.embed_documents(
        [chunk["text"] for chunk in chunks]
    )
    vectorstore.add_documents(chunks, embeddings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Created first so that a missing API key fails immediately
    app.state.generator = ResponseGenerator()

    embedding_pipeline = EmbeddingPipeline()
    vectorstore = VectorStore(str(VECTOR_DB_DIR))
    ingest_if_empty(embedding_pipeline, vectorstore)

    app.state.rag_search = RAGSearch(embedding_pipeline, vectorstore)

    # Shared with the document endpoints
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    app.state.embedding_pipeline = embedding_pipeline
    app.state.vectorstore = vectorstore
    app.state.documents_lock = threading.Lock()
    logger.info("DSA Memory API is ready.")
    yield
```

### `api/config.py`

```python
"""Settings used across the API."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root: the folder that contains main.py
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "dsa_pdfs"
VECTOR_DB_DIR = BASE_DIR / "data" / "vector_db"
TOP_K = 5

load_dotenv(BASE_DIR / ".env")

# Largest PDF that can be uploaded (override with MAX_UPLOAD_MB in .env)
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Comma-separated list of React frontend origins
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]
```

### `api/schemas.py`

```python
"""Request and response models."""

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    message: str


class ChatRequest(BaseModel):
    question: str = Field(
        ..., max_length=2000, examples=["Explain House Robber II"]
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty.")
        return value


class Source(BaseModel):
    source: str
    page: int


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


class UploadResponse(BaseModel):
    message: str
    filename: str
    chunks_added: int


class DocumentInfo(BaseModel):
    filename: str
    size_bytes: int
    chunks: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


class DeleteResponse(BaseModel):
    message: str
    filename: str
    chunks_deleted: int
```

### `main.py`

```python
"""Entry point: creates the FastAPI app."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.config import ALLOWED_ORIGINS, BASE_DIR
from api.documents import router as documents_router
from api.routes import router
from api.startup import lifespan

app = FastAPI(title="DSA Knowledge Assistant API", lifespan=lifespan)

# Lets the React frontend call this API from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

app.include_router(router)
app.include_router(documents_router)

# Keep this last, so it does not hide the API routes
DIST = BASE_DIR / "dsa-memory-frontend" / "dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
```

### `requirements.txt`

```text
pymupdf
chromadb
google-genai
python-dotenv
fastapi
uvicorn[standard]
tokenizers<1.0
python-multipart
```

## 4. Run and test

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Keep `GEMINI_API_KEY` in `.env`. Base URL: `http://127.0.0.1:8000`

| Test | Method and URL | Body |
|---|---|---|
| List | `GET /api/documents` | none |
| Upload | `POST /api/documents/upload` | form-data: key `file`, type **File** |
| Chat | `POST /api/chat` | raw JSON: `{"question": "Explain House Robber II"}` |
| Delete | `DELETE /api/documents/yourfile.pdf` | none |

Delete removes the real file, so keep a copy. Swagger UI is at `/docs`: open an endpoint, click **Try it out**, then **Execute**.

### Sample responses

```json
{"documents": [{"filename": "Climbing stairs.pdf", "size_bytes": 310514, "chunks": 7}]}
{"message": "Document uploaded and indexed.", "filename": "Two Sum.pdf", "chunks_added": 1}
{"message": "Document deleted.", "filename": "Two Sum.pdf", "chunks_deleted": 1}
```

The chat response has an `answer` and a list of `sources`.

### Error codes

| Case | Status |
|---|---|
| Duplicate filename | 409 |
| Not a `.pdf` name | 415 |
| Invalid PDF | 400 |
| No extractable text | 422 |
| Over 20 MB | 413 |
| File not found on delete | 404 |

### How the pipeline is reused

Uploads go through the existing PyMuPDF loader, `chunk_documents`, `embed_documents` and the `dsa_knowledge` collection. The model loads once at startup and only the new PDF is processed.

### Limits

- Chat answers were not tested with a real Gemini key.
- Add authentication to upload and delete before public deployment.
- Run a single server worker, because the lock works within one process.
- The size check runs after the server receives the request, so also limit size at the proxy or host.
- The React upload and document list are not built yet.

## 5. Fixing the startup error

**You shared:** a terminal log ending in `ImportError: cannot import name 'Upload' from 'fastapi'`.

**Fix:** the import in `api/documents.py` must be:

```python
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
```

The line numbers in the log suggested a partial paste. Replace the whole of `api/documents.py` and `main.py`, then run `python -m uvicorn main:app --reload` and wait for `Application startup complete.`
