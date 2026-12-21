# transcript-db

Standalone, harness-agnostic searchable transcript database written in **Rust**.

- **Stateless compute:** `transcript-db-server` (`axum`, zero PVCs, 2+ replicas, graceful `SIGTERM` drain).
- **HA managed state:** CloudNativePG PostgreSQL 18 (`standard-trixie` with built-in `pgvector` `halfvec(1024)` HNSW + GIN `tsvector` with CJK spacing/bigram matching) + Hetzner S3 for immutable raw `.jsonl` & artifact storage.
- **Cloudflare Access edge auth:** Authentication (Deyao's email for `/` browser UI, Cloudflare Access Service Token for `/v1/*` API) is enforced strictly at the Cloudflare edge before traffic reaches the cluster (`NetworkPolicy` allows ingress only from `cloudflared`). Zero destructive `DELETE` endpoints exist on the API.
- **Background embeddings:** Stateless replicas share work cleanly via PostgreSQL `FOR UPDATE SKIP LOCKED` (`qwen/qwen3-embedding-8b`, cached by chunk SHA-256) and rerank via `cohere/rerank-4-fast` (OpenRouter).

## API

| Method & Path | Purpose |
|---|---|
| `GET /` | Zero-build search + context + tail Web UI |
| `PUT /v1/sessions/{id}` | Upsert session metadata (`title`, `harness`, `host`, `state`, `meta`) |
| `PUT /v1/sessions/{id}/files/{filename}` | Upload transcript or doc (`Content-Encoding: gzip`, `?format=auto\|claude-code\|antigravity\|canonical-jsonl\|doc`, `<= 52 MiB` per request) |
| `PATCH /v1/sessions/{id}/files/{filename}` | Incremental byte-range append (`Upload-Offset: <bytes>`, `Content-Encoding: gzip`, `<= 52 MiB` per chunk) |
| `GET /v1/sessions/{id}/files/{filename}` | Stream raw stored file (`Range` supported) |
| `GET /v1/sessions/{id}/tail?n=40&said=0` | Latest chunks of a session |
| `GET /v1/search?q=...` | Hybrid keyword + semantic + reranked search (`mode`, `kind`, `harness`, `state`, `after`, `before`, `session`, `limit`, `rerank`, `group`, `full`) |
| `GET /v1/chunks/{id}/context?before=4&after=4` | Surrounding conversation chunks |
| `GET /v1/status` | Counts, harnesses, span, embed worker status |
| `GET /healthz`, `GET /readyz` | Liveness & readiness probes |

## CLI (`transcript-db`)

Prebuilt binary published in GitHub Releases (`transcript-db`). Reads `SEARCH_ACCESS_ID` / `SEARCH_ACCESS_SECRET` from env or auto-fetches from OpenBao (`secret/open/search`).

```bash
transcript-db upload --session my-session --title "Fix auth" --harness claude-code transcript.jsonl record.md
transcript-db search "how did we configure openbao" --sessions
transcript-db context 8123 --before 6 --after 6
transcript-db tail my-session -n 40
transcript-db status
transcript-db migrate-sqlite --sqlite /tmp/search.db --database-url "$DATABASE_URL"
```
