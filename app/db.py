from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


def create_pool(database_url: str) -> ConnectionPool:
    return ConnectionPool(conninfo=database_url, min_size=1, max_size=5, open=False)


def check_connection(pool: ConnectionPool) -> None:
    with pool.connection() as conn:
        conn.execute("SELECT 1")


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{float(value):.8f}" for value in values) + "]"


def insert_document(
    pool: ConnectionPool,
    filename: str,
    chunks: list[str],
    embeddings: list[list[float]],
) -> dict[str, Any]:
    if len(chunks) != len(embeddings):
        raise ValueError("Le nombre de chunks et d'embeddings doit correspondre.")

    with pool.connection() as conn:
        with conn.transaction():
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    INSERT INTO documents (filename, chunk_count)
                    VALUES (%s, %s)
                    RETURNING id, filename, chunk_count, created_at
                    """,
                    (filename, len(chunks)),
                )
                document = cur.fetchone()
                cur.executemany(
                    """
                    INSERT INTO chunks (document_id, chunk_index, content, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    """,
                    [
                        (document["id"], index, content, vector_literal(embedding))
                        for index, (content, embedding) in enumerate(zip(chunks, embeddings))
                    ],
                )
    return document


def has_documents(pool: ConnectionPool) -> bool:
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT EXISTS (SELECT 1 FROM documents)")
            row = cur.fetchone()
            return bool(row[0]) if row else False


def list_documents(pool: ConnectionPool) -> list[dict[str, Any]]:
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT id, filename, chunk_count, created_at
                FROM documents
                ORDER BY created_at DESC, id DESC
                """
            )
            return cur.fetchall()


def search_chunks(
    pool: ConnectionPool,
    embedding: list[float],
    top_k: int,
) -> list[dict[str, Any]]:
    vector = vector_literal(embedding)
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT c.id, c.document_id, d.filename, c.chunk_index, c.content,
                       1 - (c.embedding <=> %s::vector) AS similarity
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (vector, vector, top_k),
            )
            return cur.fetchall()
