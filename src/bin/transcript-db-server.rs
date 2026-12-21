//! Stateless Transcript DB HTTP server (behind Cloudflare Access at the edge).
//!
//! Authentication is enforced exclusively by Cloudflare Access before traffic reaches this
//! backend (NetworkPolicy allows ingress only from cloudflared). No DELETE endpoints exist,
//! preserving all stored transcripts by design.

use anyhow::{Context, Result};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{Html, IntoResponse, Json, Response};
use axum::routing::{get, put};
use flate2::read::GzDecoder;
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::signal;
use transcript_db::db::{SearchParams, SessionUpsert, TranscriptDb};
use transcript_db::extract::TranscriptFormat;
use transcript_db::openrouter::OpenRouterClient;
use transcript_db::storage::ObjectStore;

const MAX_UPLOAD_BODY: usize = 52 * 1024 * 1024; // 52 MiB per chunk (under Cloudflare's 100 MB cap)
const INDEX_HTML: &str = include_str!("../web/index.html");

#[derive(Clone)]
struct AppState {
    db: TranscriptDb,
    store: ObjectStore,
    draining: Arc<AtomicBool>,
}

#[derive(Deserialize)]
struct UploadQuery {
    format: Option<String>,
    title: Option<String>,
    harness: Option<String>,
    host: Option<String>,
    state: Option<String>,
    date: Option<String>,
    cwd: Option<String>,
    model: Option<String>,
}

#[derive(Deserialize)]
struct ContextQuery {
    id: Option<i64>,
    before: Option<i64>,
    after: Option<i64>,
}

#[derive(Deserialize)]
struct TailQuery {
    n: Option<i64>,
    said: Option<String>,
}

fn parse_bool(v: Option<&str>, default: bool) -> bool {
    match v {
        None | Some("") => default,
        Some(s) => !matches!(s.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"),
    }
}

fn json_err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

async fn ui_index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn healthz() -> Json<Value> {
    Json(json!({ "ok": true }))
}

async fn readyz(State(st): State<AppState>) -> Response {
    if st.draining.load(Ordering::Relaxed) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "ready": false, "draining": true })),
        )
            .into_response();
    }
    match sqlx::query_scalar::<_, i32>("SELECT 1")
        .fetch_one(&st.db.pool)
        .await
    {
        Ok(_) => (StatusCode::OK, Json(json!({ "ready": true, "draining": false }))).into_response(),
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "ready": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn status_handler(State(st): State<AppState>) -> Response {
    match st.db.status().await {
        Ok(v) => Json(v).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn upsert_session(
    State(st): State<AppState>,
    Path(session_id): Path<String>,
    Json(body): Json<SessionUpsert>,
) -> Response {
    if session_id.trim().is_empty() || session_id.len() > 200 {
        return json_err(StatusCode::BAD_REQUEST, "invalid session id");
    }
    match st.db.upsert_session(&session_id, &body).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// Stream incoming request body (optionally gzipped) into a temp file on fenced TMPDIR.
async fn receive_to_temp(body: Body, is_gzip: bool) -> Result<(tempfile::NamedTempFile, i64, String)> {
    let mut raw_tmp = tempfile::NamedTempFile::new().context("creating temp upload file")?;
    let mut stream = body.into_data_stream();
    let mut received: usize = 0;

    while let Some(chunk) = stream.next().await {
        let bytes = chunk.context("reading upload body")?;
        received += bytes.len();
        if received > MAX_UPLOAD_BODY {
            anyhow::bail!("upload chunk exceeds 52 MiB limit; use gzip or PATCH with Upload-Offset");
        }
        raw_tmp.write_all(&bytes)?;
    }
    raw_tmp.flush()?;

    let raw_path = raw_tmp.path().to_path_buf();
    let out_tmp = tokio::task::spawn_blocking(move || -> Result<(tempfile::NamedTempFile, i64, String)> {
        let mut out = tempfile::NamedTempFile::new()?;
        let mut hasher = Sha256::new();
        let mut total: i64 = 0;
        let mut buf = [0u8; 64 * 1024];
        if is_gzip {
            let f = std::fs::File::open(&raw_path)?;
            let mut dec = GzDecoder::new(f);
            loop {
                let n = dec.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n])?;
                hasher.update(&buf[..n]);
                total += n as i64;
            }
        } else {
            let mut f = std::fs::File::open(&raw_path)?;
            loop {
                let n = f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n])?;
                hasher.update(&buf[..n]);
                total += n as i64;
            }
        }
        out.flush()?;
        Ok((out, total, hex::encode(hasher.finalize())))
    })
    .await??;

    Ok(out_tmp)
}

async fn upload_file_put(
    State(st): State<AppState>,
    Path((session_id, filename)): Path<(String, String)>,
    Query(q): Query<UploadQuery>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if session_id.trim().is_empty() || filename.trim().is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "session_id and filename are required");
    }
    let is_gzip = headers
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("gzip"));

    let (tmp, byte_size, sha256) = match receive_to_temp(body, is_gzip).await {
        Ok(x) => x,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, e.to_string()),
    };

    let s3_key = st.store.key_for(&session_id, &filename);
    if let Err(e) = st.store.put_file(&s3_key, tmp.path()).await {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("object store upload failed: {e}"));
    }

    let fmt_hdr = headers
        .get("x-transcript-format")
        .and_then(|v| v.to_str().ok());
    let format = TranscriptFormat::from_str_or_filename(q.format.as_deref().or(fmt_hdr), &filename);
    let hint = SessionUpsert {
        title: q.title,
        harness: q.harness,
        host: q.host,
        state: q.state,
        date: q.date,
        cwd: q.cwd,
        model: q.model,
        dir: None,
        meta: None,
    };

    match st
        .db
        .index_local_file(&session_id, &filename, &s3_key, tmp.path(), byte_size, &sha256, format, &hint)
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("indexing failed: {e}")),
    }
}

/// Incremental byte-range append (`Upload-Offset: <bytes>`), idempotent on retries.
async fn upload_file_patch(
    State(st): State<AppState>,
    Path((session_id, filename)): Path<(String, String)>,
    Query(q): Query<UploadQuery>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let offset: i64 = match headers
        .get("upload-offset")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok())
    {
        Some(n) if n >= 0 => n,
        _ => return json_err(StatusCode::BAD_REQUEST, "Upload-Offset header (non-negative integer) is required"),
    };

    let is_gzip = headers
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("gzip"));

    let (chunk_tmp, chunk_len, _) = match receive_to_temp(body, is_gzip).await {
        Ok(x) => x,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, e.to_string()),
    };

    let existing = match st.db.get_file_record(&session_id, &filename).await {
        Ok(r) => r,
        Err(e) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let current_size = existing.as_ref().map(|(_, _, sz)| *sz).unwrap_or(0);
    if offset > current_size {
        return json_err(
            StatusCode::CONFLICT,
            format!("Upload-Offset {offset} exceeds current file size {current_size}"),
        );
    }

    let s3_key = existing
        .as_ref()
        .map(|(_, k, _)| k.clone())
        .unwrap_or_else(|| st.store.key_for(&session_id, &filename));

    // Combine existing bytes [0..offset] + new chunk into a combined temp file
    let combined_tmp = match tempfile::NamedTempFile::new() {
        Ok(t) => t,
        Err(e) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    if offset > 0 {
        match st.store.get_to_file(&s3_key, combined_tmp.path()).await {
            Ok(true) => {}
            Ok(false) => {
                return json_err(StatusCode::CONFLICT, "existing object missing for non-zero Upload-Offset");
            }
            Err(e) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    }

    let combined_path = combined_tmp.path().to_path_buf();
    let chunk_path = chunk_tmp.path().to_path_buf();
    let (total_size, sha256) = match tokio::task::spawn_blocking(move || -> Result<(i64, String)> {
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&combined_path)?;
        f.set_len(offset as u64)?;
        std::io::Seek::seek(&mut f, std::io::SeekFrom::End(0))?;
        let mut c = std::fs::File::open(&chunk_path)?;
        std::io::copy(&mut c, &mut f)?;
        f.flush()?;

        std::io::Seek::seek(&mut f, std::io::SeekFrom::Start(0))?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut total = 0i64;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            total += n as i64;
        }
        Ok((total, hex::encode(hasher.finalize())))
    })
    .await
    {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    if let Err(e) = st.store.put_file(&s3_key, combined_tmp.path()).await {
        return json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("object store upload failed: {e}"));
    }

    let fmt_hdr = headers
        .get("x-transcript-format")
        .and_then(|v| v.to_str().ok());
    let format = TranscriptFormat::from_str_or_filename(q.format.as_deref().or(fmt_hdr), &filename);
    let hint = SessionUpsert {
        title: q.title,
        harness: q.harness,
        host: q.host,
        state: q.state.or_else(|| Some("live".to_string())),
        date: q.date,
        cwd: q.cwd,
        model: q.model,
        dir: None,
        meta: None,
    };

    match st
        .db
        .index_local_file(
            &session_id,
            &filename,
            &s3_key,
            combined_tmp.path(),
            total_size,
            &sha256,
            format,
            &hint,
        )
        .await
    {
        Ok(mut res) => {
            if let Some(obj) = res.as_object_mut() {
                obj.insert("appendedBytes".into(), json!(chunk_len));
                obj.insert("uploadOffset".into(), json!(total_size));
            }
            Json(res).into_response()
        }
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, format!("indexing failed: {e}")),
    }
}

async fn download_file(
    State(st): State<AppState>,
    Path((session_id, filename)): Path<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let rec = match st.db.get_file_record(&session_id, &filename).await {
        Ok(Some(r)) => r,
        Ok(None) => return json_err(StatusCode::NOT_FOUND, "file not found"),
        Err(e) => return json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let range = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
    match st.store.get_bytes(&rec.1, range).await {
        Ok(Some((bytes, content_range))) => {
            let status = if content_range.is_some() {
                StatusCode::PARTIAL_CONTENT
            } else {
                StatusCode::OK
            };
            let mut resp = Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, "application/octet-stream")
                .header(header::ACCEPT_RANGES, "bytes");
            if let Some(cr) = content_range {
                resp = resp.header(header::CONTENT_RANGE, cr);
            }
            resp.body(Body::from(bytes)).unwrap_or_else(|_| {
                json_err(StatusCode::INTERNAL_SERVER_ERROR, "response build error")
            })
        }
        Ok(None) => json_err(StatusCode::NOT_FOUND, "raw object not found in store"),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn search_handler(
    State(st): State<AppState>,
    Query(raw): Query<HashMap<String, String>>,
) -> Response {
    let q = raw.get("q").map(|s| s.trim()).unwrap_or("").to_string();
    if q.is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "q is required");
    }
    if q.len() > 2000 {
        return json_err(StatusCode::BAD_REQUEST, "q is too long (max 2000 chars)");
    }
    let params = SearchParams {
        q,
        mode: raw.get("mode").cloned(),
        kind: raw.get("kind").cloned(),
        state: raw.get("state").cloned(),
        harness: raw.get("harness").cloned(),
        after: raw.get("after").cloned(),
        before: raw.get("before").cloned(),
        session: raw.get("session").cloned(),
        limit: raw.get("limit").and_then(|v| v.parse().ok()),
        rerank: Some(parse_bool(raw.get("rerank").map(String::as_str), true)),
        group: Some(parse_bool(raw.get("group").map(String::as_str), false)),
        full: Some(parse_bool(raw.get("full").map(String::as_str), false)),
    };
    match st.db.search(&params).await {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn context_v1(
    State(st): State<AppState>,
    Path(id): Path<i64>,
    Query(q): Query<ContextQuery>,
) -> Response {
    let before = q.before.unwrap_or(4).clamp(0, 30);
    let after = q.after.unwrap_or(4).clamp(0, 30);
    match st.db.context(id, before, after).await {
        Ok(Some(v)) => Json(v).into_response(),
        Ok(None) => json_err(StatusCode::NOT_FOUND, "no such chunk"),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn context_legacy(
    State(st): State<AppState>,
    Query(q): Query<ContextQuery>,
) -> Response {
    let Some(id) = q.id else {
        return json_err(StatusCode::BAD_REQUEST, "id is required");
    };
    let before = q.before.unwrap_or(4).clamp(0, 30);
    let after = q.after.unwrap_or(4).clamp(0, 30);
    match st.db.context(id, before, after).await {
        Ok(Some(v)) => Json(v).into_response(),
        Ok(None) => json_err(StatusCode::NOT_FOUND, "no such chunk"),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn tail_handler(
    State(st): State<AppState>,
    Path(session_id): Path<String>,
    Query(q): Query<TailQuery>,
) -> Response {
    let n = q.n.unwrap_or(40).clamp(1, 200);
    let said = parse_bool(q.said.as_deref(), false);
    match st.db.tail(&session_id, n, said).await {
        Ok(Some(v)) => Json(v).into_response(),
        Ok(None) => json_err(StatusCode::NOT_FOUND, "session not found"),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "transcript_db=info,info".into()),
        )
        .init();

    let database_url = std::env::var("DATABASE_URL").context("DATABASE_URL is required")?;
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8090);
    let drain_ms: u64 = std::env::var("DRAIN_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6000);

    let store = ObjectStore::from_env()?;
    let openrouter = OpenRouterClient::from_env();
    let db = TranscriptDb::connect(&database_url, openrouter).await?;
    db.migrate().await?;

    let draining = Arc::new(AtomicBool::new(false));
    let state = AppState {
        db: db.clone(),
        store,
        draining: draining.clone(),
    };

    // Background embedding worker shared cleanly across all stateless replicas via SKIP LOCKED.
    let worker_db = db.clone();
    let worker_draining = draining.clone();
    tokio::spawn(async move {
        loop {
            if worker_draining.load(Ordering::Relaxed) {
                break;
            }
            match worker_db.process_embed_batch(32).await {
                Ok(n) if n > 0 => {
                    tracing::info!("embedded {n} chunks");
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
                Ok(_) => tokio::time::sleep(Duration::from_secs(3)).await,
                Err(e) => {
                    tracing::warn!("embed worker error: {e}");
                    tokio::time::sleep(Duration::from_secs(10)).await;
                }
            }
        }
    });

    let app = axum::Router::new()
        .route("/", get(ui_index))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        // Legacy-compatible paths + canonical /v1 paths (zero DELETE routes by design)
        .route("/search", get(search_handler))
        .route("/context", get(context_legacy))
        .route("/status", get(status_handler))
        .route("/v1/search", get(search_handler))
        .route("/v1/status", get(status_handler))
        .route("/v1/chunks/{id}/context", get(context_v1))
        .route("/v1/sessions/{id}", put(upsert_session))
        .route("/v1/sessions/{id}/tail", get(tail_handler))
        .route(
            "/v1/sessions/{id}/files/{*filename}",
            put(upload_file_put)
                .patch(upload_file_patch)
                .get(download_file),
        )
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BODY))
        .layer(axum::middleware::from_fn_with_state(
            draining.clone(),
            |State(draining): State<Arc<AtomicBool>>, req, next: axum::middleware::Next| async move {
                let mut resp = next.run(req).await;
                if draining.load(Ordering::Relaxed) {
                    resp.headers_mut()
                        .insert(header::CONNECTION, HeaderValue::from_static("close"));
                }
                resp
            },
        ))
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    tracing::info!("transcript-db-server listening on {addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;

    let drain_flag = draining.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let ctrl_c = async {
                let _ = signal::ctrl_c().await;
            };
            #[cfg(unix)]
            let terminate = async {
                if let Ok(mut sig) = signal::unix::signal(signal::unix::SignalKind::terminate()) {
                    sig.recv().await;
                }
            };
            #[cfg(not(unix))]
            let terminate = std::future::pending::<()>();
            tokio::select! {
                _ = ctrl_c => {},
                _ = terminate => {},
            }
            tracing::info!("shutdown signal received; marking not ready and draining for {drain_ms}ms");
            drain_flag.store(true, Ordering::Relaxed);
            tokio::time::sleep(Duration::from_millis(drain_ms)).await;
        })
        .await?;

    Ok(())
}
