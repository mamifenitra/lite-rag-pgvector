# Lite RAG pgvector

Moteur de recherche documentaire léger et conteneurisé : déposez des fichiers Markdown ou PDF, puis interrogez-les en langage naturel.

L'inférence est déléguée à l'API Mistral (embeddings `mistral-embed` + chat `mistral-small-latest`). Aucun modèle n'est exécuté localement ; PostgreSQL/pgvector stocke les vecteurs et l'observabilité repose sur Prometheus + Grafana.

## Fonctionnalités

- Interface web de chat avec glisser-déposer de fichiers `.md`, `.markdown` et `.pdf`.
- Découpage automatique des documents en chunks avec chevauchement.
- Recherche vectorielle par similarité cosinus (index HNSW).
- Réponses sourcées (extraits et score de similarité) avec estimation des tokens et du coût.
- Métriques Prometheus et tableau de bord Grafana provisionné.
- API REST documentée via OpenAPI (`/docs`).

## Démarrage rapide

Prérequis : Docker avec le plugin Compose.

```bash
cp .env.example .env
# Renseignez MISTRAL_API_KEY dans .env
docker compose up -d --build
```

L'application est disponible sur http://localhost:8000.

| Service | URL | Accès |
| --- | --- | --- |
| Interface + API | http://localhost:8000 | — |
| Documentation API | http://localhost:8000/docs | — |
| Métriques | http://localhost:8000/metrics | — |
| Prometheus | http://localhost:9090 | — |
| Grafana | http://localhost:3000 | `admin` / `change-me-grafana` (modifiable dans `.env`) |

Tous les ports sont publiés sur `127.0.0.1` uniquement. Pensez à changer les mots de passe par défaut dans `.env` avant un déploiement exposé.

## Utilisation

### Interface

Ouvrez http://localhost:8000, déposez un ou plusieurs fichiers dans la zone d'import, puis posez votre question dans le chat. Les sources utilisées sont affichées sous chaque réponse.

### API

```bash
# Vérifier l'état du service
curl http://localhost:8000/health

# Lister les documents indexés
curl http://localhost:8000/api/documents

# Indexer un document Markdown ou PDF
curl -X POST http://localhost:8000/api/documents -F "file=@notes.md"

# Poser une question
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Quelle est la durée de conservation ?", "top_k": 4}'
```

Exemple de réponse de `/api/query` :

```json
{
  "answer": "D'après le contexte [1], ...",
  "sources": [
    {
      "index": 1,
      "document_id": 1,
      "filename": "notes.md",
      "chunk_index": 0,
      "similarity": 0.8123,
      "excerpt": "..."
    }
  ],
  "usage": {
    "input_tokens": 512,
    "output_tokens": 64,
    "estimated_cost_usd": 0.0000696
  },
  "model": "mistral-small-latest"
}
```

## Configuration

Toutes les variables sont lues depuis `.env` (copié depuis `.env.example`).

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `MISTRAL_API_KEY` | vide | Clé API Mistral, obligatoire pour indexer et interroger |
| `MISTRAL_BASE_URL` | `https://api.mistral.ai/v1` | URL de l'API compatible OpenAI |
| `CHAT_MODEL` | `mistral-small-latest` | Modèle de génération |
| `EMBEDDING_MODEL` | `mistral-embed` | Modèle d'embeddings (dimension 1024) |
| `REQUEST_TIMEOUT_S` | `60` | Timeout des appels Mistral |
| `TOP_K` | `4` | Nombre de passages récupérés par défaut |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Taille des chunks et chevauchement (caractères) |
| `MAX_UPLOAD_MB` | `10` | Taille maximale d'un fichier |
| `CHAT_INPUT_PRICE_PER_1M` | `0.10` | Prix indicatif des tokens d'entrée chat (USD / million) |
| `CHAT_OUTPUT_PRICE_PER_1M` | `0.30` | Prix indicatif des tokens de sortie chat (USD / million) |
| `EMBEDDING_PRICE_PER_1M` | `0.10` | Prix indicatif des tokens d'embedding (USD / million) |
| `POSTGRES_DB` / `POSTGRES_USER` / `POSTGRES_PASSWORD` | `rag` / `rag` / `change-me-local-db` | Identifiants PostgreSQL |
| `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` | `admin` / `change-me-grafana` | Identifiants Grafana |

Les tarifs sont configurables : vérifiez-les par rapport à votre offre Mistral. Le coût affiché est une estimation calculée à partir des tokens renvoyés par l'API.

## Monitoring

L'application expose les métriques suivantes :

- `rag_query_duration_seconds` : durée des requêtes RAG.
- `rag_queries_total{status}` : requêtes terminées (`ok`, `empty`, `error`).
- `llm_request_duration_seconds{operation}` : latence des appels Mistral (`embedding`, `chat`).
- `llm_tokens_total{operation,kind}` : tokens consommés (`input`, `output`).
- `llm_cost_usd_total{operation}` : coût estimé cumulé.
- `rag_documents_indexed_total` / `rag_chunks_indexed_total` : volume indexé.

Prometheus scrape `/metrics` toutes les 5 secondes. Grafana charge automatiquement le tableau de bord **Lite RAG — Observabilité** (dossier `Lite RAG`) : requêtes, tokens, coût, latence p95, débit et volume indexé.

## Architecture

```text
Navigateur --HTTP--> app (FastAPI + UI statique)
                       |-- httpx --> API Mistral (embeddings + chat)
                       |-- psycopg --> PostgreSQL/pgvector (documents, chunks)
Prometheus --scrape--> app /metrics
Grafana --query--> Prometheus
```

```text
.
├── app/
│   ├── config.py        # Configuration pydantic-settings
│   ├── db.py            # Pool PostgreSQL, insertion et recherche vectorielle
│   ├── ingestion.py     # Extraction Markdown/PDF et découpage en chunks
│   ├── llm.py           # Client Mistral, coûts et métriques LLM
│   ├── rag.py           # Construction du prompt et réponse sourcée
│   ├── metrics.py       # Métriques Prometheus
│   ├── main.py          # Routes FastAPI et gestion d'erreurs
│   └── static/          # Interface web (HTML/CSS/JS sans dépendance)
├── db/init.sql          # Schéma PostgreSQL, extension vector et index HNSW
├── monitoring/          # Configuration Prometheus et Grafana
├── tests/               # Tests unitaires pytest
├── docker-compose.yml
└── Dockerfile
```

## Tests

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

Les tests unitaires ne nécessitent ni base de données ni clé API. La CI GitHub Actions (`.github/workflows/ci.yml`) exécute `pytest` à chaque push et pull request.

## Limites connues

- Pas d'authentification ni de multi-utilisateur : à placer derrière un reverse proxy authentifié en production.
- Les PDF scannés sans couche texte ne sont pas pris en charge (pas d'OCR).
- L'ingestion n'est pas dédupliquée et il n'existe pas encore de suppression de document.
- Les messages utilisateur et les réponses ne sont pas persistés.
- Les coûts sont des estimations indicatives, pas des relevés de facturation.
- Un seul worker uvicorn ; l'application vise un usage personnel ou de petite équipe.

## Dépannage

- **Erreur 402 Mistral** : clé valide mais abonnement ou crédits insuffisants.
- **Erreur 503 "MISTRAL_API_KEY n'est pas configurée"** : variable absente ou vide dans `.env`, puis `docker compose up -d` pour recréer le conteneur `app`.
- **Réinitialiser les données** : `docker compose down -v` supprime les volumes PostgreSQL, Prometheus et Grafana.
- **Voir les logs** : `docker compose logs -f app`.
