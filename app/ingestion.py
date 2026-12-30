import io
from pathlib import Path

from pypdf import PdfReader
from psycopg_pool import ConnectionPool

from . import metrics
from .config import Settings
from .db import insert_document
from .llm import LLMClient

ALLOWED_EXTENSIONS = {".md", ".markdown", ".pdf"}


class IngestionError(ValueError):
    """Fichier refusé ou illisible."""


def clean_filename(filename: str) -> str:
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].replace("\x00", "").strip()
    if not name:
        raise IngestionError("Nom de fichier invalide.")
    if len(name) > 255:
        raise IngestionError("Le nom du fichier est trop long (255 caractères maximum).")
    return name


def extract_text(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise IngestionError(
            "Format non pris en charge. Utilisez un fichier Markdown (.md) ou PDF (.pdf)."
        )
    if suffix == ".pdf":
        return _extract_pdf_text(data)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestionError("Le fichier Markdown doit être encodé en UTF-8.") from exc


def _extract_pdf_text(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestionError("Les PDF protégés par mot de passe ne sont pas pris en charge.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError("PDF illisible ou corrompu.") from exc
    return "\n\n".join(page for page in pages if page)


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap doit être compris entre 0 et chunk_size - 1.")

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        cut_on_separator = False
        if end < length:
            window = text[start:end]
            floor = max(chunk_size // 2, 1)
            for separator in ("\n\n", "\n", " "):
                cut = window.rfind(separator)
                if cut >= floor:
                    end = start + cut
                    cut_on_separator = True
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break

        next_start = max(end - overlap, start + 1)
        if cut_on_separator and 0 < next_start < length:
            if not text[next_start - 1].isspace() and not text[next_start].isspace():
                while next_start < length and not text[next_start].isspace():
                    next_start += 1
            while next_start < length and text[next_start].isspace():
                next_start += 1
        start = next_start
    return chunks


def ingest_document(
    filename: str,
    data: bytes,
    *,
    llm: LLMClient,
    pool: ConnectionPool,
    settings: Settings,
) -> dict:
    clean_name = clean_filename(filename)
    text = extract_text(clean_name, data)
    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise IngestionError("Aucun texte exploitable dans ce fichier.")

    embeddings = llm.embed(chunks, task_type="RETRIEVAL_DOCUMENT")
    document = insert_document(pool, clean_name, chunks, embeddings)
    metrics.DOCUMENTS_INDEXED_TOTAL.inc()
    metrics.CHUNKS_INDEXED_TOTAL.inc(len(chunks))
    return {
        "id": document["id"],
        "filename": document["filename"],
        "chunks": document["chunk_count"],
        "created_at": document["created_at"].isoformat(),
    }
