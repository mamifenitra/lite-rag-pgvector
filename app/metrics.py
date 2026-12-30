from prometheus_client import Counter, Histogram

RAG_QUERY_DURATION = Histogram(
    "rag_query_duration_seconds",
    "Durée complète d'une requête RAG (embedding, recherche, génération).",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0),
)

LLM_REQUEST_DURATION = Histogram(
    "llm_request_duration_seconds",
    "Latence des appels à l'API Mistral.",
    labelnames=["operation"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0),
)

LLM_TOKENS = Counter(
    "llm_tokens_total",
    "Tokens consommés via l'API Mistral.",
    labelnames=["operation", "kind"],
)

LLM_COST_USD = Counter(
    "llm_cost_usd_total",
    "Coût estimé des appels Mistral en dollars US.",
    labelnames=["operation"],
)

RAG_QUERIES_TOTAL = Counter(
    "rag_queries_total",
    "Requêtes RAG traitées, par statut.",
    labelnames=["status"],
)

DOCUMENTS_INDEXED_TOTAL = Counter(
    "rag_documents_indexed_total",
    "Documents indexés avec succès.",
)

CHUNKS_INDEXED_TOTAL = Counter(
    "rag_chunks_indexed_total",
    "Extraits indexés avec succès.",
)
