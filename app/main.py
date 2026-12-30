import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import psycopg
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, field_validator
from psycopg_pool import ConnectionPool

from .config import Settings, get_settings
from .db import check_connection, create_pool, list_documents
from .ingestion import IngestionError, ingest_document
from .llm import LLMClient, LLMError, LLMNotConfiguredError
from .rag import answer_question

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


MAX_HISTORY_MESSAGES = 12
MAX_HISTORY_MESSAGE_CHARS = 4000


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_HISTORY_MESSAGE_CHARS)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Le contenu du message ne peut pas être vide.")
        return value


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    history: list[HistoryMessage] = Field(
        default_factory=list,
        max_length=MAX_HISTORY_MESSAGES,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("La question ne peut pas être vide.")
        return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    pool: ConnectionPool = create_pool(settings.database_url)
    pool.open(wait=True, timeout=30)
    app.state.settings = settings
    app.state.pool = pool
    app.state.llm = LLMClient(settings)
    try:
        yield
    finally:
        app.state.llm.close()
        pool.close()


app = FastAPI(
    title="Lite RAG pgvector",
    description=(
        "Moteur de recherche documentaire léger : embeddings et génération délégués à l'API "
        "Gemini, recherche vectorielle dans PostgreSQL/pgvector."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(IngestionError)
async def ingestion_error_handler(_: Request, exc: IngestionError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": str(exc)},
    )


@app.exception_handler(LLMNotConfiguredError)
async def llm_not_configured_handler(_: Request, exc: LLMNotConfiguredError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": str(exc)},
    )


@app.exception_handler(LLMError)
async def llm_error_handler(_: Request, exc: LLMError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={"detail": str(exc)},
    )


@app.exception_handler(psycopg.Error)
async def database_error_handler(_: Request, exc: psycopg.Error) -> JSONResponse:
    logger.exception("Erreur PostgreSQL", exc_info=exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Base de données indisponible."},
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["système"])
def health(request: Request) -> dict[str, str]:
    try:
        check_connection(request.app.state.pool)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Base de données indisponible.",
        ) from exc
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/documents", tags=["documents"])
def get_documents(request: Request) -> list[dict]:
    return list_documents(request.app.state.pool)


@app.post("/api/documents", status_code=status.HTTP_201_CREATED, tags=["documents"])
def post_document(request: Request, file: UploadFile = File(...)) -> dict:
    settings: Settings = request.app.state.settings
    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    file.file.close()
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Fichier trop volumineux (maximum {settings.max_upload_mb} Mo).",
        )
    return ingest_document(
        file.filename or "",
        data,
        llm=request.app.state.llm,
        pool=request.app.state.pool,
        settings=settings,
    )


@app.post("/api/query", tags=["recherche"])
def query(request: Request, body: QueryRequest) -> dict:
    settings: Settings = request.app.state.settings
    top_k = body.top_k if body.top_k is not None else settings.top_k
    return answer_question(
        body.question,
        top_k,
        pool=request.app.state.pool,
        llm=request.app.state.llm,
        settings=settings,
        history=[item.model_dump() for item in body.history],
    )


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
