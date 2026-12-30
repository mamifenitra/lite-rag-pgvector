# Lite RAG pgvector

Assistant documentaire et conversationnel léger et conteneurisé : déposez des fichiers Markdown ou PDF pour les interroger, ou échangez librement avec l'assistant.

L'inférence est déléguée à l'API Gemini (embeddings `gemini-embedding-001` + chat `gemini-3.5-flash-lite`, utilisables sur le palier gratuit). Aucun modèle n'est exécuté localement ; PostgreSQL/pgvector stocke les vecteurs et l'observabilité repose sur Prometheus + Grafana.

## Fonctionnalités

- Interface web de chat avec glisser-déposer de fichiers `.md`, `.markdown` et `.pdf`.
- Chat général (salutations, questions générales) même sans document indexé, avec historique des 12 derniers messages.
- Découpage automatique des documents en chunks avec chevauchement.
- Recherche vectorielle par similarité cosinus (index HNSW).
- Réponses sourcées : seuls les extraits réellement cités sont renvoyés, avec leur score de similarité, l'estimation des tokens et du coût.
- Métriques Prometheus et tableau de bord Grafana provisionné.
- API REST documentée via OpenAPI (`/docs`).

## Démarrage rapide

Prérequis : Docker avec le plugin Compose, et une clé API Gemini gratuite.

1. Créez une clé sur [Google AI Studio](https://aistudio.google.com/api-keys) (palier gratuit, sans carte bancaire).
2. Configurez et lancez la stack :

```bash
cp .env.example .env
# Renseignez GEMINI_API_KEY dans .env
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

Ouvrez http://localhost:8000 et échangez directement avec l'assistant. Déposez un ou plusieurs fichiers dans la zone d'import pour interroger leur contenu : les réponses documentaires affichent les sources utilisées, et les questions générales ou salutations reçoivent une réponse normale. L'historique des 12 derniers messages est conservé dans le navigateur jusqu'à « Nouvelle conversation » ou au rechargement de la page.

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

# Poursuivre une conversation (12 messages max, 4000 caractères par message)
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Et pour les sauvegardes ?", "history": [{"role": "user", "content": "Bonjour"}, {"role": "assistant", "content": "Bonjour !"}]}'
```

Le champ `history` est optionnel et limité aux 12 derniers messages (`user` / `assistant`). Sans document indexé, ou pour une question sans rapport avec les documents, l'assistant répond sans sources ; en mode documentaire, seuls les extraits cités `[n]` sont renvoyés.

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
    "estimated_cost_usd": 0.0003136
  },
  "model": "gemini-3.5-flash-lite"
}
```

## Configuration

Toutes les variables sont lues depuis `.env` (copié depuis `.env.example`).

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `GEMINI_API_KEY` | vide | Clé API Gemini, obligatoire pour indexer et interroger |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta` | URL de base de l'API Gemini |
| `CHAT_MODEL` | `gemini-3.5-flash-lite` | Modèle de génération (palier gratuit) |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Modèle d'embeddings (dimension 1024 demandée) |
| `REQUEST_TIMEOUT_S` | `60` | Timeout des appels Gemini |
| `TOP_K` | `4` | Nombre de passages récupérés par défaut |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Taille des chunks et chevauchement (caractères) |
| `MAX_UPLOAD_MB` | `10` | Taille maximale d'un fichier |
| `CHAT_INPUT_PRICE_PER_1M` | `0.30` | Prix indicatif des tokens d'entrée chat (USD / million) |
| `CHAT_OUTPUT_PRICE_PER_1M` | `2.50` | Prix indicatif des tokens de sortie chat (USD / million) |
| `EMBEDDING_PRICE_PER_1M` | `0.15` | Prix indicatif des tokens d'embedding (USD / million) |
| `POSTGRES_DB` / `POSTGRES_USER` / `POSTGRES_PASSWORD` | `rag` / `rag` / `change-me-local-db` | Identifiants PostgreSQL |
| `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` | `admin` / `change-me-grafana` | Identifiants Grafana |

Les prix par défaut sont les tarifs payants indicatifs de Gemini, ce qui permet d'estimer ce que coûterait l'usage. Sur le palier gratuit, mettez les trois prix à `0` pour afficher un coût nul. Les tokens d'embedding sont estimés à partir du texte (environ 4 caractères par token), car `gemini-embedding-001` ne renvoie pas de compteur d'usage.

La dimension des vecteurs est fixée à 1024 dans `db/init.sql` et `app/config.py` (`outputDimensionality`). Si vous changez de modèle d'embeddings ou de fournisseur, réindexez les documents dans une base vide.

## Monitoring

L'application expose les métriques suivantes :

- `rag_query_duration_seconds` : durée des requêtes RAG.
- `rag_queries_total{status}` : requêtes terminées (`ok`, `error`).
- `llm_request_duration_seconds{operation}` : latence des appels Gemini (`embedding`, `chat`).
- `llm_tokens_total{operation,kind}` : tokens consommés (`input`, `output`).
- `llm_cost_usd_total{operation}` : coût estimé cumulé.
- `rag_documents_indexed_total` / `rag_chunks_indexed_total` : volume indexé.

Prometheus scrape `/metrics` toutes les 5 secondes. Grafana charge automatiquement le tableau de bord **Lite RAG — Observabilité** (dossier `Lite RAG`) : requêtes, tokens, coût, latence p95, débit et volume indexé.

## Architecture

```text
Navigateur --HTTP--> app (FastAPI + UI statique)
                       |-- httpx --> API Gemini (embeddings + chat)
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
│   ├── llm.py           # Client Gemini, coûts et métriques LLM
│   ├── rag.py           # Prompts, historique et réponse sourcée ou générale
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

- Le palier gratuit Gemini applique des quotas par minute et par jour (erreur 429 en cas de dépassement) et ses contenus peuvent être utilisés par Google pour améliorer ses produits : n'y envoyez pas de documents confidentiels.
- Pas d'authentification ni de multi-utilisateur : à placer derrière un reverse proxy authentifié en production.
- Les PDF scannés sans couche texte ne sont pas pris en charge (pas d'OCR).
- L'ingestion n'est pas dédupliquée et il n'existe pas encore de suppression de document.
- L'historique de conversation (12 derniers messages) reste dans la mémoire du navigateur et n'est pas persisté en base ; il est perdu au rechargement de la page.
- Les coûts sont des estimations indicatives, pas des relevés de facturation.
- Un seul worker uvicorn ; l'application vise un usage personnel ou de petite équipe.

## Dépannage

- **Erreur 400/403 "API key not valid"** : clé Gemini incorrecte ou désactivée ; vérifiez `GEMINI_API_KEY` dans `.env` puis `docker compose up -d` pour recréer le conteneur `app`.
- **Erreur 429 "Quota exceeded"** : limites du palier gratuit atteintes ; attendez le reset ou réduisez la taille des documents.
- **Erreur 503 "GEMINI_API_KEY n'est pas configurée"** : variable absente ou vide dans `.env`, puis `docker compose up -d` pour recréer le conteneur `app`.
- **Réinitialiser les données** : `docker compose down -v` supprime les volumes PostgreSQL, Prometheus et Grafana.
- **Voir les logs** : `docker compose logs -f app`.
