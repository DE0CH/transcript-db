//! PostgreSQL 18 + pgvector data layer, hybrid search, SKIP LOCKED embed worker, and SQLite migrator.

use crate::extract::{ExtractResult, TranscriptFormat, extract_doc, extract_transcript};
use crate::openrouter::{DEFAULT_EMBED_MODEL, OpenRouterClient};
use crate::query_parse::{
    NEAR_DUP, TOOL_PRIOR, build_snippet, cjk_space, dedupe_by_cosine, parse_query, rrf_fuse,
};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use pgvector::HalfVector;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::{PgPool, Postgres, QueryBuilder, Row, postgres::PgPoolOptions};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::RwLock;

const LEG_LIMIT: i64 = 120;
const RERANK_HEAD: usize = 40;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionUpsert {
    pub title: Option<String>,
    pub harness: Option<String>,
    pub host: Option<String>,
    pub state: Option<String>,
    pub date: Option<String>,
    pub cwd: Option<String>,
    pub model: Option<String>,
    pub dir: Option<String>,
    pub meta: Option<Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SearchParams {
    pub q: String,
    pub mode: Option<String>,
    pub kind: Option<String>,
    pub state: Option<String>,
    pub harness: Option<String>,
    pub after: Option<String>,
    pub before: Option<String>,
    pub session: Option<String>,
    pub limit: Option<usize>,
    pub rerank: Option<bool>,
    pub group: Option<bool>,
    pub full: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchHit {
    pub id: i64,
    pub score: f64,
    pub via: Vec<&'static str>,
    pub kind: String,
    pub date: Option<String>,
    pub ts: Option<String>,
    pub title: String,
    pub sid: String,
    pub harness: String,
    pub dir: Option<String>,
    pub state: String,
    pub file: String,
    pub lines: [i32; 2],
    pub snippet: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionGroup {
    pub title: String,
    pub sid: String,
    pub harness: String,
    pub dir: Option<String>,
    pub state: String,
    pub date: Option<String>,
    pub score: f64,
    pub count: usize,
    pub hits: Vec<SearchHit>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResponse {
    pub query: String,
    pub mode: String,
    pub reranked: bool,
    pub total: usize,
    #[serde(rename = "tookMs")]
    pub took_ms: u64,
    pub timing: HashMap<&'static str, u64>,
    pub notes: Vec<String>,
    pub terms: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hits: Option<Vec<SearchHit>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sessions: Option<Vec<SessionGroup>>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct EmbedWorkerState {
    pub last_error: Option<String>,
    pub billing: bool,
    pub last_embedded_at: Option<String>,
    pub total_embedded: u64,
}

#[derive(Clone)]
pub struct TranscriptDb {
    pub pool: PgPool,
    pub openrouter: Option<OpenRouterClient>,
    pub embed_model: String,
    pub worker_state: Arc<RwLock<EmbedWorkerState>>,
    qcache: Arc<RwLock<HashMap<String, Vec<f32>>>>,
}

impl TranscriptDb {
    pub async fn connect(database_url: &str, openrouter: Option<OpenRouterClient>) -> Result<Self> {
        let pool = PgPoolOptions::new()
            .max_connections(16)
            .acquire_timeout(std::time::Duration::from_secs(10))
            .connect(database_url)
            .await
            .context("connecting to PostgreSQL")?;
        let embed_model = openrouter
            .as_ref()
            .map(|c| c.embed_model.clone())
            .unwrap_or_else(|| {
                std::env::var("EMBED_MODEL").unwrap_or_else(|_| DEFAULT_EMBED_MODEL.to_string())
            });
        Ok(Self {
            pool,
            openrouter,
            embed_model,
            worker_state: Arc::new(RwLock::new(EmbedWorkerState::default())),
            qcache: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    pub async fn migrate(&self) -> Result<()> {
        sqlx::migrate!("./migrations")
            .run(&self.pool)
            .await
            .context("running database migrations")
    }

    pub async fn upsert_session(&self, session_id: &str, req: &SessionUpsert) -> Result<Value> {
        let title = pg_clean(
            req.title
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(session_id),
        );
        let harness = pg_clean(req.harness.as_deref().unwrap_or("unknown"));
        let state = normalize_state(req.state.as_deref().unwrap_or("archive"));
        let meta = pg_clean_json(req.meta.clone().unwrap_or_else(|| json!({})));

        let row = sqlx::query(
            r#"
            INSERT INTO sessions (id, title, harness, host, state, date, cwd, model, dir, meta, updated_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, NOW())
            ON CONFLICT (id) DO UPDATE SET
                title = COALESCE(NULLIF($11, ''), sessions.title),
                harness = CASE WHEN $12 IS NOT NULL AND $12 <> '' THEN $12 ELSE sessions.harness END,
                host = COALESCE($4, sessions.host),
                state = COALESCE($13, sessions.state),
                date = COALESCE($6, sessions.date),
                cwd = COALESCE($7, sessions.cwd),
                model = COALESCE($8, sessions.model),
                dir = COALESCE($9, sessions.dir),
                meta = sessions.meta || $10,
                updated_at = NOW()
            RETURNING id, title, harness, host, state, date, cwd, model, dir, updated_at
            "#,
        )
        .bind(pg_clean(session_id))
        .bind(&title)
        .bind(&harness)
        .bind(pg_clean_opt(req.host.as_deref()))
        .bind(state)
        .bind(pg_clean_opt(req.date.as_deref()))
        .bind(pg_clean_opt(req.cwd.as_deref()))
        .bind(pg_clean_opt(req.model.as_deref()))
        .bind(pg_clean_opt(req.dir.as_deref()))
        .bind(&meta)
        .bind(pg_clean(req.title.as_deref().unwrap_or("")))
        .bind(pg_clean_opt(req.harness.as_deref()))
        .bind(req.state.as_deref().map(normalize_state))
        .fetch_one(&self.pool)
        .await?;

        Ok(json!({
            "id": row.get::<String, _>("id"),
            "title": row.get::<String, _>("title"),
            "harness": row.get::<String, _>("harness"),
            "host": row.get::<Option<String>, _>("host"),
            "state": row.get::<String, _>("state"),
            "date": row.get::<Option<String>, _>("date"),
            "cwd": row.get::<Option<String>, _>("cwd"),
            "model": row.get::<Option<String>, _>("model"),
            "dir": row.get::<Option<String>, _>("dir"),
            "updatedAt": row.get::<DateTime<Utc>, _>("updated_at"),
        }))
    }

    pub async fn get_file_record(
        &self,
        session_id: &str,
        filename: &str,
    ) -> Result<Option<(i64, String, i64)>> {
        let row = sqlx::query(
            "SELECT id, s3_key, byte_size FROM files WHERE session_id = $1 AND filename = $2",
        )
        .bind(session_id)
        .bind(filename)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|r| (r.get("id"), r.get("s3_key"), r.get("byte_size"))))
    }

    /// Parse a local raw transcript or document file, replace its chunks transactionally,
    /// deduplicate UUIDs across sessions, and enqueue any unembedded hashes.
    #[allow(clippy::too_many_arguments)]
    pub async fn index_local_file(
        &self,
        session_id: &str,
        filename: &str,
        s3_key: &str,
        local_path: &Path,
        byte_size: i64,
        sha256: &str,
        format: TranscriptFormat,
        session_hint: &SessionUpsert,
    ) -> Result<Value> {
        // Load UUIDs already owned by OTHER sessions to prevent double-indexing resumed transcripts.
        let other_uuids: HashSet<String> = sqlx::query_scalar(
            "SELECT uuid FROM seen_uuids WHERE session_id <> $1",
        )
        .bind(session_id)
        .fetch_all(&self.pool)
        .await?
        .into_iter()
        .collect();

        let local_buf = local_path.to_path_buf();
        let fname_owned = filename.to_string();
        let extracted: ExtractResult = tokio::task::spawn_blocking(move || -> Result<ExtractResult> {
            if format == TranscriptFormat::Doc {
                let text = std::fs::read_to_string(&local_buf).unwrap_or_default();
                let chunks = extract_doc(&fname_owned, &text);
                Ok(ExtractResult {
                    chunks,
                    ..Default::default()
                })
            } else {
                let f = File::open(&local_buf)?;
                let reader = BufReader::new(f);
                let mut local_seen = HashSet::new();
                extract_transcript(reader, format, |u| {
                    if other_uuids.contains(u) || !local_seen.insert(u.to_string()) {
                        return true;
                    }
                    false
                })
            }
        })
        .await??;

        let derived_title = pg_clean(
            &session_hint
                .title
                .clone()
                .or_else(|| extracted.meta.title.clone())
                .unwrap_or_else(|| session_id.to_string()),
        );
        let derived_harness = pg_clean(
            &session_hint
                .harness
                .clone()
                .or_else(|| extracted.meta.detected_harness.clone())
                .unwrap_or_else(|| {
                    if format == TranscriptFormat::Doc {
                        "doc".to_string()
                    } else {
                        format.as_str().to_string()
                    }
                }),
        );
        let derived_date = session_hint
            .date
            .clone()
            .or_else(|| extracted.meta.first_ts.as_deref().map(|t| t.chars().take(10).collect()));
        let state = normalize_state(session_hint.state.as_deref().unwrap_or("archive"));

        let mut tx = self.pool.begin().await?;

        sqlx::query(
            r#"
            INSERT INTO sessions (id, title, harness, host, state, date, first_ts, last_ts, cwd, model, dir, meta, updated_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7::timestamptz, $8::timestamptz, $9, $10, $11, $12, NOW())
            ON CONFLICT (id) DO UPDATE SET
                title = COALESCE(NULLIF($13, ''), NULLIF($14, ''), sessions.title),
                harness = CASE WHEN sessions.harness = 'unknown' THEN $3 ELSE COALESCE($15, sessions.harness) END,
                host = COALESCE($4, sessions.host),
                state = COALESCE($16, sessions.state),
                date = COALESCE(sessions.date, $6),
                first_ts = COALESCE(LEAST(sessions.first_ts, $7::timestamptz), sessions.first_ts, $7::timestamptz),
                last_ts = COALESCE(GREATEST(sessions.last_ts, $8::timestamptz), $8::timestamptz, sessions.last_ts),
                cwd = COALESCE($9, sessions.cwd),
                model = COALESCE($10, sessions.model),
                dir = COALESCE($11, sessions.dir),
                meta = sessions.meta || $12,
                updated_at = NOW()
            "#,
        )
        .bind(session_id)
        .bind(&derived_title)
        .bind(&derived_harness)
        .bind(pg_clean_opt(session_hint.host.as_deref()))
        .bind(state)
        .bind(pg_clean_opt(derived_date.as_deref()))
        .bind(extracted.meta.first_ts.as_deref().and_then(valid_rfc3339))
        .bind(extracted.meta.last_ts.as_deref().and_then(valid_rfc3339))
        .bind(pg_clean_opt(session_hint.cwd.as_deref().or(extracted.meta.cwd.as_deref())))
        .bind(pg_clean_opt(session_hint.model.as_deref().or(extracted.meta.model.as_deref())))
        .bind(pg_clean_opt(session_hint.dir.as_deref()))
        .bind(pg_clean_json(session_hint.meta.clone().unwrap_or_else(|| json!({}))))
        .bind(pg_clean(session_hint.title.as_deref().unwrap_or("")))
        .bind(pg_clean(extracted.meta.title.as_deref().unwrap_or("")))
        .bind(pg_clean_opt(session_hint.harness.as_deref()))
        .bind(session_hint.state.as_deref().map(normalize_state))
        .execute(&mut *tx)
        .await?;

        let note = if extracted.meta.relay {
            Some("relay")
        } else if extracted.chunks.is_empty() {
            Some("empty")
        } else {
            None
        };
        let chunk_count = if extracted.meta.relay {
            0
        } else {
            extracted.chunks.len() as i32
        };

        let file_id: i64 = sqlx::query_scalar(
            r#"
            INSERT INTO files (session_id, filename, format, s3_key, byte_size, sha256, chunk_count, note, updated_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, NOW())
            ON CONFLICT (session_id, filename) DO UPDATE SET
                format = EXCLUDED.format,
                s3_key = EXCLUDED.s3_key,
                byte_size = EXCLUDED.byte_size,
                sha256 = EXCLUDED.sha256,
                chunk_count = EXCLUDED.chunk_count,
                note = EXCLUDED.note,
                updated_at = NOW()
            RETURNING id
            "#,
        )
        .bind(session_id)
        .bind(filename)
        .bind(format.as_str())
        .bind(s3_key)
        .bind(byte_size)
        .bind(sha256)
        .bind(chunk_count)
        .bind(note)
        .fetch_one(&mut *tx)
        .await?;

        sqlx::query("DELETE FROM chunks WHERE file_id = $1")
            .bind(file_id)
            .execute(&mut *tx)
            .await?;

        let mut queued_embeddings = 0usize;
        if !extracted.meta.relay {
            let spaced_title = cjk_space(&derived_title);
            for c in &extracted.chunks {
                let clean_text = pg_clean(&c.text);
                let c_date = c
                    .ts
                    .as_deref()
                    .filter(|t| t.len() >= 10)
                    .map(|t| pg_clean(&t[..10]))
                    .or_else(|| pg_clean_opt(derived_date.as_deref()));
                let spaced_text = cjk_space(&clean_text);

                sqlx::query(
                    r#"
                    INSERT INTO chunks (file_id, session_id, kind, line_from, line_to, ts, date, title, text, content_hash, tsv)
                    VALUES (
                        $1, $2, $3, $4, $5, $6, $7, $8, $9, $10,
                        setweight(to_tsvector('simple', $11), 'A') || setweight(to_tsvector('simple', $12), 'B')
                    )
                    "#,
                )
                .bind(file_id)
                .bind(session_id)
                .bind(&c.kind)
                .bind(c.line_from)
                .bind(c.line_to)
                .bind(pg_clean_opt(c.ts.as_deref()))
                .bind(&c_date)
                .bind(&derived_title)
                .bind(&clean_text)
                .bind(&c.hash)
                .bind(&spaced_title)
                .bind(&spaced_text)
                .execute(&mut *tx)
                .await?;

                let inserted = sqlx::query(
                    r#"
                    INSERT INTO embed_jobs (content_hash, model, title, text)
                    SELECT $1, $2, $3, $4
                    WHERE NOT EXISTS (
                        SELECT 1 FROM embeddings e WHERE e.content_hash = $1 AND e.model = $2
                    )
                    ON CONFLICT (content_hash) DO NOTHING
                    "#,
                )
                .bind(&c.hash)
                .bind(&self.embed_model)
                .bind(&derived_title)
                .bind(&clean_text)
                .execute(&mut *tx)
                .await?;
                if inserted.rows_affected() > 0 {
                    queued_embeddings += 1;
                }
            }
        }

        for u in &extracted.uuids {
            sqlx::query(
                "INSERT INTO seen_uuids (uuid, session_id) VALUES ($1, $2) ON CONFLICT (uuid) DO NOTHING",
            )
            .bind(pg_clean(u))
            .bind(session_id)
            .execute(&mut *tx)
            .await?;
        }

        tx.commit().await?;

        Ok(json!({
            "ok": true,
            "sessionId": session_id,
            "filename": filename,
            "fileId": file_id,
            "byteSize": byte_size,
            "sha256": sha256,
            "chunks": chunk_count,
            "queuedEmbeddings": queued_embeddings,
            "relay": extracted.meta.relay,
        }))
    }

    pub async fn search(&self, params: &SearchParams) -> Result<SearchResponse> {
        let t0 = std::time::Instant::now();
        let mode = match params.mode.as_deref().unwrap_or("hybrid") {
            "keyword" => "keyword",
            "semantic" => "semantic",
            _ => "hybrid",
        };
        let limit = params.limit.unwrap_or(10).clamp(1, 50);
        let want_rerank = params.rerank.unwrap_or(true);
        let group = params.group.unwrap_or(false);
        let full = params.full.unwrap_or(false);

        let pq = parse_query(&params.q);
        let mut timing: HashMap<&'static str, u64> = HashMap::new();
        let mut notes: Vec<String> = Vec::new();

        // 1. Keyword leg (GIN tsvector with CJK char spacing & exact phrases)
        let kw_ids = if mode == "semantic" {
            Vec::new()
        } else {
            self.keyword_leg(&pq, params).await?
        };
        timing.insert("keyword", t0.elapsed().as_millis() as u64);

        // 2. Semantic leg (pgvector halfvec HNSW)
        let mut sem_ids: Vec<i64> = Vec::new();
        let mut sem_scores: HashMap<i64, f64> = HashMap::new();
        let mut vecs: HashMap<i64, Vec<f32>> = HashMap::new();
        if mode != "keyword" {
            if let Some(or) = &self.openrouter {
                let te = std::time::Instant::now();
                let qv_res = {
                    let cached = self.qcache.read().await.get(&params.q).cloned();
                    match cached {
                        Some(v) => Ok(v),
                        None => match or.embed_query(&params.q).await {
                            Ok(v) => {
                                let mut w = self.qcache.write().await;
                                if w.len() > 200 {
                                    w.clear();
                                }
                                w.insert(params.q.clone(), v.clone());
                                Ok(v)
                            }
                            Err(e) => Err(e),
                        },
                    }
                };
                timing.insert("embed", te.elapsed().as_millis() as u64);
                match qv_res {
                    Ok(qv) => {
                        let ts = std::time::Instant::now();
                        match self.semantic_leg(&qv, params).await {
                            Ok(rows) => {
                                for (id, score, v) in rows {
                                    sem_ids.push(id);
                                    sem_scores.insert(id, score);
                                    vecs.insert(id, v);
                                }
                            }
                            Err(e) => notes.push(format!("semantic query failed: {e}")),
                        }
                        timing.insert("semantic", ts.elapsed().as_millis() as u64);
                    }
                    Err(e) => notes.push(format!("semantic leg unavailable: {e}")),
                }
            } else {
                notes.push("semantic leg disabled (OPENROUTER_API unset)".into());
            }
        }

        // 3. Reciprocal-Rank Fusion
        let kw_set: HashSet<i64> = kw_ids.iter().copied().collect();
        let ranked = rrf_fuse(&kw_ids, &sem_ids, !pq.phrases.is_empty());
        let total = ranked.len();
        let want = if group {
            (limit * 4).max(RERANK_HEAD)
        } else {
            limit.max(1)
        };
        let mut head: Vec<(i64, f64)> = ranked.into_iter().take(want.max(RERANK_HEAD)).collect();

        // Fetch chunk + session metadata for head
        let head_ids: Vec<i64> = head.iter().map(|(id, _)| *id).collect();
        let row_map = self.fetch_chunks_by_ids(&head_ids).await?;
        head.retain(|(id, _)| row_map.contains_key(id));

        // 4. Optional cross-encoder rerank
        let mut reranked = false;
        if want_rerank
            && mode != "keyword"
            && head.len() > 1
            && let Some(or) = &self.openrouter
        {
            let tr = std::time::Instant::now();
            let part_len = head.len().min(RERANK_HEAD);
            let docs: Vec<String> = head[..part_len]
                .iter()
                .map(|(id, _)| {
                    let r = &row_map[id];
                    format!("Session: {}\n{}", r.title, r.text)
                        .chars()
                        .take(2400)
                        .collect()
                })
                .collect();
            match or.rerank(&params.q, &docs, part_len).await {
                Ok(rr) => {
                    timing.insert("rerank", tr.elapsed().as_millis() as u64);
                    let mut top: Vec<(i64, f64)> = rr
                        .into_iter()
                        .filter_map(|x| {
                            let (id, _) = head.get(x.index)?;
                            let r = row_map.get(id)?;
                            let prior = if r.kind == "tool" { TOOL_PRIOR } else { 1.0 };
                            Some((*id, x.relevance_score * prior))
                        })
                        .collect();
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let got: HashSet<i64> = top.iter().map(|(id, _)| *id).collect();
                    for item in head.drain(..) {
                        if !got.contains(&item.0) {
                            top.push(item);
                        }
                    }
                    head = top;
                    reranked = true;
                }
                Err(e) => notes.push(format!("rerank unavailable: {e}")),
            }
        }

        // 5. Fetch missing vectors for near-duplicate deduplication
        let missing_vec_ids: Vec<i64> = head
            .iter()
            .map(|(id, _)| *id)
            .filter(|id| !vecs.contains_key(id))
            .collect();
        if !missing_vec_ids.is_empty()
            && let Ok(extra) = self.fetch_vecs_by_chunk_ids(&missing_vec_ids).await
        {
            vecs.extend(extra);
        }
        head = dedupe_by_cosine(head, &vecs, NEAR_DUP);

        // 6. Format response
        let hits_all: Vec<SearchHit> = head
            .into_iter()
            .filter_map(|(id, score)| {
                let r = row_map.get(&id)?;
                let mut via = Vec::new();
                if kw_set.contains(&id) {
                    via.push("keyword");
                }
                if sem_scores.contains_key(&id) {
                    via.push("semantic");
                }
                Some(SearchHit {
                    id: r.id,
                    score: (score * 10000.0).round() / 10000.0,
                    via,
                    kind: r.kind.clone(),
                    date: r.date.clone(),
                    ts: r.ts.clone(),
                    title: r.title.clone(),
                    sid: r.session_id.clone(),
                    harness: r.harness.clone(),
                    dir: r.dir.clone(),
                    state: r.state.clone(),
                    file: r.filename.clone(),
                    lines: [r.line_from, r.line_to],
                    snippet: build_snippet(&r.text, &pq.highlight, 320),
                    text: full.then(|| r.text.clone()),
                })
            })
            .collect();

        let (hits, sessions) = if group {
            let mut order: Vec<String> = Vec::new();
            let mut by: HashMap<String, SessionGroup> = HashMap::new();
            for h in hits_all {
                let key = h.dir.clone().unwrap_or_else(|| h.sid.clone());
                if !by.contains_key(&key) {
                    order.push(key.clone());
                    by.insert(
                        key.clone(),
                        SessionGroup {
                            title: h.title.clone(),
                            sid: h.sid.clone(),
                            harness: h.harness.clone(),
                            dir: h.dir.clone(),
                            state: h.state.clone(),
                            date: h.date.clone(),
                            score: h.score,
                            count: 0,
                            hits: Vec::new(),
                        },
                    );
                }
                if let Some(g) = by.get_mut(&key) {
                    g.count += 1;
                    if g.hits.len() < 3 {
                        g.hits.push(h);
                    }
                }
            }
            let grouped: Vec<SessionGroup> = order
                .into_iter()
                .filter_map(|k| by.remove(&k))
                .take(limit)
                .collect();
            (None, Some(grouped))
        } else {
            (Some(hits_all.into_iter().take(limit).collect()), None)
        };

        Ok(SearchResponse {
            query: params.q.clone(),
            mode: mode.to_string(),
            reranked,
            total,
            took_ms: t0.elapsed().as_millis() as u64,
            timing,
            notes,
            terms: pq.highlight,
            hits,
            sessions,
        })
    }

    async fn keyword_leg(
        &self,
        pq: &crate::query_parse::ParsedQuery,
        params: &SearchParams,
    ) -> Result<Vec<i64>> {
        let Some(tsq_all) = pq.tsquery_all() else {
            return Ok(Vec::new());
        };
        let all = self.run_fts_query(&tsq_all, params, LEG_LIMIT).await?;
        if all.len() >= LEG_LIMIT as usize || pq.words.len() <= 1 {
            return Ok(all);
        }
        let Some(tsq_any) = pq.tsquery_any() else {
            return Ok(all);
        };
        let any = self.run_fts_query(&tsq_any, params, LEG_LIMIT).await?;
        let mut seen: HashSet<i64> = all.iter().copied().collect();
        let mut out = all;
        for id in any {
            if seen.insert(id) {
                out.push(id);
                if out.len() >= LEG_LIMIT as usize {
                    break;
                }
            }
        }
        Ok(out)
    }

    async fn run_fts_query(
        &self,
        tsq: &str,
        params: &SearchParams,
        limit: i64,
    ) -> Result<Vec<i64>> {
        let mut qb: QueryBuilder<Postgres> = QueryBuilder::new(
            "SELECT c.id FROM chunks c JOIN sessions s ON s.id = c.session_id WHERE c.tsv @@ to_tsquery('simple', ",
        );
        qb.push_bind(tsq);
        qb.push(")");
        push_filters(&mut qb, params);
        qb.push(" ORDER BY ts_rank_cd(c.tsv, to_tsquery('simple', ");
        qb.push_bind(tsq);
        qb.push(")) DESC LIMIT ");
        qb.push_bind(limit);
        let rows = qb.build_query_scalar::<i64>().fetch_all(&self.pool).await?;
        Ok(rows)
    }

    async fn semantic_leg(
        &self,
        qvec: &[f32],
        params: &SearchParams,
    ) -> Result<Vec<(i64, f64, Vec<f32>)>> {
        let hv = HalfVector::from_f32_slice(qvec);
        let mut qb: QueryBuilder<Postgres> = QueryBuilder::new(
            "SELECT c.id, (1.0 - (e.vec <=> ",
        );
        qb.push_bind(hv.clone());
        qb.push("))::float8 AS score, e.vec FROM chunks c JOIN sessions s ON s.id = c.session_id JOIN embeddings e ON e.content_hash = c.content_hash AND e.model = ");
        qb.push_bind(&self.embed_model);
        qb.push(" WHERE 1=1");
        push_filters(&mut qb, params);
        qb.push(" ORDER BY e.vec <=> ");
        qb.push_bind(hv);
        qb.push(" LIMIT ");
        qb.push_bind(LEG_LIMIT);

        let rows = qb.build().fetch_all(&self.pool).await?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let id: i64 = r.get("id");
                let score: f64 = r.get("score");
                let v: HalfVector = r.get("vec");
                (id, score, v.to_vec().into_iter().map(|h| h.to_f32()).collect())
            })
            .collect())
    }

    async fn fetch_chunks_by_ids(&self, ids: &[i64]) -> Result<HashMap<i64, ChunkFullRow>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let rows = sqlx::query(
            r#"
            SELECT c.id, c.session_id, f.filename, c.kind, c.date, c.ts, c.line_from, c.line_to,
                   COALESCE(s.title, c.title) AS title, s.harness, s.state, s.dir, c.text
            FROM chunks c
            JOIN files f ON f.id = c.file_id
            JOIN sessions s ON s.id = c.session_id
            WHERE c.id = ANY($1)
            "#,
        )
        .bind(ids)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .into_iter()
            .map(|r| {
                let row = ChunkFullRow {
                    id: r.get("id"),
                    session_id: r.get("session_id"),
                    filename: r.get("filename"),
                    kind: r.get("kind"),
                    date: r.get("date"),
                    ts: r.get("ts"),
                    line_from: r.get("line_from"),
                    line_to: r.get("line_to"),
                    title: r.get("title"),
                    harness: r.get("harness"),
                    state: r.get("state"),
                    dir: r.get("dir"),
                    text: r.get("text"),
                };
                (row.id, row)
            })
            .collect())
    }

    async fn fetch_vecs_by_chunk_ids(&self, ids: &[i64]) -> Result<HashMap<i64, Vec<f32>>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let rows = sqlx::query(
            r#"
            SELECT c.id, e.vec
            FROM chunks c
            JOIN embeddings e ON e.content_hash = c.content_hash AND e.model = $1
            WHERE c.id = ANY($2)
            "#,
        )
        .bind(&self.embed_model)
        .bind(ids)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let id: i64 = r.get("id");
                let v: HalfVector = r.get("vec");
                (id, v.to_vec().into_iter().map(|h| h.to_f32()).collect())
            })
            .collect())
    }

    pub async fn context(&self, chunk_id: i64, before: i64, after: i64) -> Result<Option<Value>> {
        let Some(c) = sqlx::query(
            r#"
            SELECT c.id, c.session_id, c.file_id, f.filename, c.kind, c.ts, c.line_from, c.line_to, c.text,
                   s.title, s.harness, s.state, s.dir, s.date, s.model
            FROM chunks c
            JOIN files f ON f.id = c.file_id
            JOIN sessions s ON s.id = c.session_id
            WHERE c.id = $1
            "#,
        )
        .bind(chunk_id)
        .fetch_optional(&self.pool)
        .await?
        else {
            return Ok(None);
        };

        let sid: String = c.get("session_id");
        let line_from: i32 = c.get("line_from");

        let mut prev = sqlx::query(
            r#"
            SELECT id, kind, ts, line_from, line_to, text
            FROM chunks
            WHERE session_id = $1 AND (line_from < $2 OR (line_from = $2 AND id < $3))
            ORDER BY line_from DESC, id DESC
            LIMIT $4
            "#,
        )
        .bind(&sid)
        .bind(line_from)
        .bind(chunk_id)
        .bind(before)
        .fetch_all(&self.pool)
        .await?;
        prev.reverse();

        let next = sqlx::query(
            r#"
            SELECT id, kind, ts, line_from, line_to, text
            FROM chunks
            WHERE session_id = $1 AND (line_from > $2 OR (line_from = $2 AND id > $3))
            ORDER BY line_from ASC, id ASC
            LIMIT $4
            "#,
        )
        .bind(&sid)
        .bind(line_from)
        .bind(chunk_id)
        .bind(after)
        .fetch_all(&self.pool)
        .await?;

        let mut chunks = Vec::new();
        for r in prev {
            chunks.push(json!({
                "id": r.get::<i64, _>("id"),
                "kind": r.get::<String, _>("kind"),
                "ts": r.get::<Option<String>, _>("ts"),
                "lineFrom": r.get::<i32, _>("line_from"),
                "lineTo": r.get::<i32, _>("line_to"),
                "text": r.get::<String, _>("text"),
            }));
        }
        chunks.push(json!({
            "id": chunk_id,
            "kind": c.get::<String, _>("kind"),
            "ts": c.get::<Option<String>, _>("ts"),
            "lineFrom": line_from,
            "lineTo": c.get::<i32, _>("line_to"),
            "text": c.get::<String, _>("text"),
            "hit": true,
        }));
        for r in next {
            chunks.push(json!({
                "id": r.get::<i64, _>("id"),
                "kind": r.get::<String, _>("kind"),
                "ts": r.get::<Option<String>, _>("ts"),
                "lineFrom": r.get::<i32, _>("line_from"),
                "lineTo": r.get::<i32, _>("line_to"),
                "text": r.get::<String, _>("text"),
            }));
        }

        Ok(Some(json!({
            "session": {
                "sid": sid,
                "title": c.get::<String, _>("title"),
                "harness": c.get::<String, _>("harness"),
                "state": c.get::<String, _>("state"),
                "dir": c.get::<Option<String>, _>("dir"),
                "date": c.get::<Option<String>, _>("date"),
                "model": c.get::<Option<String>, _>("model"),
            },
            "file": c.get::<String, _>("filename"),
            "chunks": chunks,
        })))
    }

    pub async fn tail(&self, session_ref: &str, limit: i64, said_only: bool) -> Result<Option<Value>> {
        let sess = sqlx::query(
            r#"
            SELECT id, title, harness, state, date, last_ts, updated_at
            FROM sessions
            WHERE id = $1 OR lower(title) = lower($1)
            ORDER BY updated_at DESC
            LIMIT 1
            "#,
        )
        .bind(session_ref)
        .fetch_optional(&self.pool)
        .await?;
        let Some(s) = sess else {
            return Ok(None);
        };
        let sid: String = s.get("id");

        let mut rows = if said_only {
            sqlx::query(
                r#"
                SELECT id, kind, ts, line_from, line_to, text
                FROM chunks
                WHERE session_id = $1 AND kind = 'msg'
                ORDER BY line_from DESC, id DESC
                LIMIT $2
                "#,
            )
            .bind(&sid)
            .bind(limit)
            .fetch_all(&self.pool)
            .await?
        } else {
            sqlx::query(
                r#"
                SELECT id, kind, ts, line_from, line_to, text
                FROM chunks
                WHERE session_id = $1
                ORDER BY line_from DESC, id DESC
                LIMIT $2
                "#,
            )
            .bind(&sid)
            .bind(limit)
            .fetch_all(&self.pool)
            .await?
        };
        rows.reverse();

        let chunks: Vec<Value> = rows
            .into_iter()
            .map(|r| {
                json!({
                    "id": r.get::<i64, _>("id"),
                    "kind": r.get::<String, _>("kind"),
                    "ts": r.get::<Option<String>, _>("ts"),
                    "lineFrom": r.get::<i32, _>("line_from"),
                    "lineTo": r.get::<i32, _>("line_to"),
                    "text": r.get::<String, _>("text"),
                })
            })
            .collect();

        Ok(Some(json!({
            "session": {
                "id": sid,
                "title": s.get::<String, _>("title"),
                "harness": s.get::<String, _>("harness"),
                "state": s.get::<String, _>("state"),
                "date": s.get::<Option<String>, _>("date"),
                "lastTs": s.get::<Option<DateTime<Utc>>, _>("last_ts"),
                "updatedAt": s.get::<DateTime<Utc>, _>("updated_at"),
            },
            "chunks": chunks,
        })))
    }

    pub async fn status(&self) -> Result<Value> {
        let counts = sqlx::query(
            r#"
            SELECT
              (SELECT count(*) FROM chunks) AS chunks,
              (SELECT count(*) FROM sessions) AS sessions,
              (SELECT count(*) FROM files) AS files,
              (SELECT count(*) FROM embeddings WHERE model = $1) AS vectors,
              (SELECT count(*) FROM embed_jobs WHERE model = $1) AS pending_embeds
            "#,
        )
        .bind(&self.embed_model)
        .fetch_one(&self.pool)
        .await?;

        let kinds_rows = sqlx::query("SELECT kind, count(*) AS n FROM chunks GROUP BY kind")
            .fetch_all(&self.pool)
            .await?;
        let kinds: HashMap<String, i64> = kinds_rows
            .into_iter()
            .map(|r| (r.get("kind"), r.get("n")))
            .collect();

        let states_rows = sqlx::query("SELECT state, count(*) AS n FROM sessions GROUP BY state")
            .fetch_all(&self.pool)
            .await?;
        let states: HashMap<String, i64> = states_rows
            .into_iter()
            .map(|r| (r.get("state"), r.get("n")))
            .collect();

        let harness_rows =
            sqlx::query("SELECT harness, count(*) AS n FROM sessions GROUP BY harness")
                .fetch_all(&self.pool)
                .await?;
        let harnesses: HashMap<String, i64> = harness_rows
            .into_iter()
            .map(|r| (r.get("harness"), r.get("n")))
            .collect();

        let span = sqlx::query("SELECT min(date) AS first, max(date) AS last FROM chunks WHERE date IS NOT NULL")
            .fetch_one(&self.pool)
            .await?;

        let ws = self.worker_state.read().await.clone();

        Ok(json!({
            "ok": true,
            "chunks": counts.get::<i64, _>("chunks"),
            "sessions": counts.get::<i64, _>("sessions"),
            "files": counts.get::<i64, _>("files"),
            "vectors": counts.get::<i64, _>("vectors"),
            "pendingEmbeds": counts.get::<i64, _>("pending_embeds"),
            "kinds": kinds,
            "sessions_by_state": states,
            "sessions_by_harness": harnesses,
            "span": {
                "first": span.get::<Option<String>, _>("first"),
                "last": span.get::<Option<String>, _>("last"),
            },
            "embedModel": self.embed_model,
            "rerankModel": self.openrouter.as_ref().map(|c| c.rerank_model.clone()),
            "embedWorker": ws,
        }))
    }

    /// Claim a batch of pending embeddings via `FOR UPDATE SKIP LOCKED` and embed them via OpenRouter.
    pub async fn process_embed_batch(&self, batch_size: i64) -> Result<usize> {
        let Some(or) = &self.openrouter else {
            return Ok(0);
        };

        let mut tx = self.pool.begin().await?;
        let jobs = sqlx::query(
            r#"
            WITH claimed AS (
                SELECT content_hash
                FROM embed_jobs
                WHERE model = $1
                  AND attempts < 8
                  AND (locked_until IS NULL OR locked_until < NOW())
                ORDER BY created_at ASC
                LIMIT $2
                FOR UPDATE SKIP LOCKED
            )
            UPDATE embed_jobs j
            SET locked_until = NOW() + INTERVAL '2 minutes', attempts = attempts + 1
            FROM claimed
            WHERE j.content_hash = claimed.content_hash
            RETURNING j.content_hash, j.title, j.text
            "#,
        )
        .bind(&self.embed_model)
        .bind(batch_size)
        .fetch_all(&mut *tx)
        .await?;
        tx.commit().await?;

        if jobs.is_empty() {
            return Ok(0);
        }

        let hashes: Vec<String> = jobs.iter().map(|r| r.get("content_hash")).collect();
        let inputs: Vec<String> = jobs
            .iter()
            .map(|r| format!("Session: {}\n{}", r.get::<String, _>("title"), r.get::<String, _>("text")))
            .collect();

        match or.embed_docs(&inputs).await {
            Ok(vecs) => {
                let mut tx = self.pool.begin().await?;
                for (hash, vec) in hashes.iter().zip(vecs.iter()) {
                    let hv = HalfVector::from_f32_slice(vec);
                    sqlx::query(
                        r#"
                        INSERT INTO embeddings (content_hash, model, vec)
                        VALUES ($1, $2, $3)
                        ON CONFLICT (content_hash, model) DO UPDATE SET vec = EXCLUDED.vec
                        "#,
                    )
                    .bind(hash)
                    .bind(&self.embed_model)
                    .bind(hv)
                    .execute(&mut *tx)
                    .await?;

                    sqlx::query("DELETE FROM embed_jobs WHERE content_hash = $1")
                        .bind(hash)
                        .execute(&mut *tx)
                        .await?;
                }
                tx.commit().await?;

                let mut ws = self.worker_state.write().await;
                ws.last_error = None;
                ws.billing = false;
                ws.last_embedded_at = Some(Utc::now().to_rfc3339());
                ws.total_embedded += hashes.len() as u64;
                Ok(hashes.len())
            }
            Err(e) => {
                for hash in &hashes {
                    let _ = sqlx::query(
                        "UPDATE embed_jobs SET last_error = $1, locked_until = NOW() + INTERVAL '5 minutes' WHERE content_hash = $2",
                    )
                    .bind(&e.message)
                    .bind(hash)
                    .execute(&self.pool)
                    .await;
                }
                let mut ws = self.worker_state.write().await;
                ws.last_error = Some(e.message.clone());
                ws.billing = e.billing;
                Ok(0)
            }
        }
    }

    /// One-shot migration from legacy `DE0CH/deyao-ai/search` SQLite database (`search.db`),
    /// preserving all ~93k precomputed embeddings so nothing is re-embedded.
    pub async fn migrate_from_sqlite(&self, sqlite_path: &Path) -> Result<Value> {
        let conn = rusqlite::Connection::open(sqlite_path)
            .with_context(|| format!("opening SQLite db {}", sqlite_path.display()))?;

        // 1. Migrate sessions
        let mut sessions_migrated = 0usize;
        {
            let mut stmt = conn.prepare(
                "SELECT sid, title, dir, source, machine_id, date, first_ts, last_ts, cwd, model, meta FROM sessions",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, Option<String>>(4)?,
                    r.get::<_, Option<String>>(5)?,
                    r.get::<_, Option<String>>(6)?,
                    r.get::<_, Option<String>>(7)?,
                    r.get::<_, Option<String>>(8)?,
                    r.get::<_, Option<String>>(9)?,
                    r.get::<_, Option<String>>(10)?,
                ))
            })?;
            for row in rows {
                let (sid, title, dir, source, machine_id, date, first_ts, last_ts, cwd, model, meta_str) = row?;
                let sid = pg_clean(&sid);
                let title_clean = pg_clean(title.as_deref().unwrap_or(&sid));
                let meta: Value = pg_clean_json(
                    meta_str
                        .as_deref()
                        .and_then(|s| serde_json::from_str(s).ok())
                        .unwrap_or_else(|| json!({})),
                );
                sqlx::query(
                    r#"
                    INSERT INTO sessions (id, title, harness, host, state, date, first_ts, last_ts, cwd, model, dir, meta)
                    VALUES ($1, $2, 'claude-code', $3, $4, $5, $6::timestamptz, $7::timestamptz, $8, $9, $10, $11)
                    ON CONFLICT (id) DO NOTHING
                    "#,
                )
                .bind(&sid)
                .bind(&title_clean)
                .bind(pg_clean_opt(machine_id.as_deref()))
                .bind(normalize_state(source.as_deref().unwrap_or("archive")))
                .bind(pg_clean_opt(date.as_deref()))
                .bind(first_ts.as_deref().and_then(valid_rfc3339))
                .bind(last_ts.as_deref().and_then(valid_rfc3339))
                .bind(pg_clean_opt(cwd.as_deref()))
                .bind(pg_clean_opt(model.as_deref()))
                .bind(pg_clean_opt(dir.as_deref()))
                .bind(meta)
                .execute(&self.pool)
                .await?;
                sessions_migrated += 1;
            }
        }
        eprintln!("migrate-sqlite: sessions done ({sessions_migrated})");

        // 2. Migrate embeddings (Float32 LE blobs -> pgvector halfvec(1024)), skipping already-present keys in memory
        let existing_emb: HashSet<(String, String)> = sqlx::query_as::<_, (String, String)>(
            "SELECT content_hash, model FROM embeddings",
        )
        .fetch_all(&self.pool)
        .await?
        .into_iter()
        .collect();
        eprintln!("migrate-sqlite: {} existing embeddings already in postgres", existing_emb.len());

        let mut embeddings_migrated = 0usize;
        let mut embeddings_skipped = 0usize;
        {
            let mut stmt = conn.prepare("SELECT hash, model, vec FROM emb")?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Vec<u8>>(2)?,
                ))
            })?;
            let mut batch: Vec<(String, String, HalfVector)> = Vec::with_capacity(256);
            for row in rows {
                let (hash, model, blob) = row?;
                let hash = pg_clean(&hash);
                let model = pg_clean(&model);
                if existing_emb.contains(&(hash.clone(), model.clone())) {
                    embeddings_skipped += 1;
                    continue;
                }
                if blob.len() % 4 != 0 || blob.is_empty() {
                    continue;
                }
                let floats: Vec<f32> = blob
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                batch.push((hash, model, HalfVector::from_f32_slice(&floats)));
                if batch.len() >= 256 {
                    let mut tx = self.pool.begin().await?;
                    for (h, m, v) in batch.drain(..) {
                        sqlx::query(
                            "INSERT INTO embeddings (content_hash, model, vec) VALUES ($1, $2, $3) ON CONFLICT DO NOTHING",
                        )
                        .bind(h)
                        .bind(m)
                        .bind(v)
                        .execute(&mut *tx)
                        .await?;
                        embeddings_migrated += 1;
                    }
                    tx.commit().await?;
                    if embeddings_migrated % 5120 == 0 {
                        eprintln!("migrate-sqlite: inserted {embeddings_migrated} new embeddings...");
                    }
                }
            }
            if !batch.is_empty() {
                let mut tx = self.pool.begin().await?;
                for (h, m, v) in batch.drain(..) {
                    sqlx::query(
                        "INSERT INTO embeddings (content_hash, model, vec) VALUES ($1, $2, $3) ON CONFLICT DO NOTHING",
                    )
                    .bind(h)
                    .bind(m)
                    .bind(v)
                    .execute(&mut *tx)
                    .await?;
                    embeddings_migrated += 1;
                }
                tx.commit().await?;
            }
        }
        eprintln!("migrate-sqlite: embeddings done (inserted={embeddings_migrated}, skipped={embeddings_skipped})");

        // 3. Migrate chunks idempotently (clear any partial chunks from an earlier interrupted run)
        let deleted_partial = sqlx::query(
            "DELETE FROM chunks WHERE file_id IN (SELECT id FROM files WHERE note = 'migrated-from-sqlite')",
        )
        .execute(&self.pool)
        .await?
        .rows_affected();
        if deleted_partial > 0 {
            eprintln!("migrate-sqlite: cleared {deleted_partial} partial chunks from previous attempt");
        }

        let mut chunks_migrated = 0usize;
        let mut file_id_cache: HashMap<(String, String), i64> = HashMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT file, grp, sid, dir, title, source, kind, date, ts, line_from, line_to, text, hash FROM chunks ORDER BY id",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, Option<String>>(4)?,
                    r.get::<_, Option<String>>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, Option<String>>(7)?,
                    r.get::<_, Option<String>>(8)?,
                    r.get::<_, Option<i32>>(9)?,
                    r.get::<_, Option<i32>>(10)?,
                    r.get::<_, String>(11)?,
                    r.get::<_, String>(12)?,
                ))
            })?;

            let mut tx = self.pool.begin().await?;
            for row in rows {
                let (file, grp, sid_opt, dir, title_opt, source, kind, date, ts, line_from, line_to, text, hash) = row?;
                let file = pg_clean(&file);
                let sid = pg_clean(sid_opt.as_deref().unwrap_or(&grp));
                let title = pg_clean(title_opt.as_deref().unwrap_or(&sid));
                let text = pg_clean(&text);
                let kind = pg_clean(&kind);
                let hash = pg_clean(&hash);
                let dir_clean = pg_clean_opt(dir.as_deref());
                let date_clean = pg_clean_opt(date.as_deref());
                let ts_clean = pg_clean_opt(ts.as_deref());
                let line_from = line_from.unwrap_or(0);
                let line_to = line_to.unwrap_or(0);

                let cache_key = (sid.clone(), file.clone());
                let file_id = if let Some(&fid) = file_id_cache.get(&cache_key) {
                    fid
                } else {
                    sqlx::query(
                        r#"
                        INSERT INTO sessions (id, title, harness, state, date, dir)
                        VALUES ($1, $2, 'claude-code', $3, $4, $5)
                        ON CONFLICT (id) DO NOTHING
                        "#,
                    )
                    .bind(&sid)
                    .bind(&title)
                    .bind(normalize_state(source.as_deref().unwrap_or("archive")))
                    .bind(&date_clean)
                    .bind(&dir_clean)
                    .execute(&mut *tx)
                    .await?;

                    let fid: i64 = sqlx::query_scalar(
                        r#"
                        INSERT INTO files (session_id, filename, format, s3_key, note)
                        VALUES ($1, $2, $3, $4, 'migrated-from-sqlite')
                        ON CONFLICT (session_id, filename) DO UPDATE SET updated_at = NOW()
                        RETURNING id
                        "#,
                    )
                    .bind(&sid)
                    .bind(&file)
                    .bind(if kind == "doc" { "doc" } else { "claude-code" })
                    .bind(&file)
                    .fetch_one(&mut *tx)
                    .await?;
                    file_id_cache.insert(cache_key, fid);
                    fid
                };

                let spaced_title = cjk_space(&title);
                let spaced_text = cjk_space(&text);
                sqlx::query(
                    r#"
                    INSERT INTO chunks (file_id, session_id, kind, line_from, line_to, ts, date, title, text, content_hash, tsv)
                    VALUES (
                        $1, $2, $3, $4, $5, $6, $7, $8, $9, $10,
                        setweight(to_tsvector('simple', $11), 'A') || setweight(to_tsvector('simple', $12), 'B')
                    )
                    "#,
                )
                .bind(file_id)
                .bind(&sid)
                .bind(&kind)
                .bind(line_from)
                .bind(line_to)
                .bind(&ts_clean)
                .bind(&date_clean)
                .bind(&title)
                .bind(&text)
                .bind(&hash)
                .bind(&spaced_title)
                .bind(&spaced_text)
                .execute(&mut *tx)
                .await?;

                chunks_migrated += 1;
                if chunks_migrated % 2000 == 0 {
                    tx.commit().await?;
                    tx = self.pool.begin().await?;
                    if chunks_migrated % 10000 == 0 {
                        eprintln!("migrate-sqlite: migrated {chunks_migrated} chunks...");
                    }
                }
            }
            tx.commit().await?;
        }
        eprintln!("migrate-sqlite: chunks done ({chunks_migrated})");

        // Update file chunk counts for migrated files
        sqlx::query(
            r#"
            UPDATE files f
            SET chunk_count = sub.cnt
            FROM (SELECT file_id, COUNT(*)::int AS cnt FROM chunks GROUP BY file_id) sub
            WHERE f.id = sub.file_id AND f.note = 'migrated-from-sqlite'
            "#,
        )
        .execute(&self.pool)
        .await?;

        // 4. Migrate seen_uuids
        let mut uuids_migrated = 0usize;
        {
            let mut stmt = conn.prepare("SELECT uuid, grp FROM uuids")?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
            let mut tx = self.pool.begin().await?;
            for row in rows {
                let (u, grp) = row?;
                sqlx::query(
                    "INSERT INTO seen_uuids (uuid, session_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
                )
                .bind(pg_clean(&u))
                .bind(pg_clean(&grp))
                .execute(&mut *tx)
                .await?;
                uuids_migrated += 1;
                if uuids_migrated % 5000 == 0 {
                    tx.commit().await?;
                    tx = self.pool.begin().await?;
                }
            }
            tx.commit().await?;
        }
        eprintln!("migrate-sqlite: uuids done ({uuids_migrated})");

        Ok(json!({
            "sessions": sessions_migrated,
            "embeddings": embeddings_migrated,
            "embeddingsSkipped": embeddings_skipped,
            "chunks": chunks_migrated,
            "uuids": uuids_migrated,
        }))
    }
}

struct ChunkFullRow {
    id: i64,
    session_id: String,
    filename: String,
    kind: String,
    date: Option<String>,
    ts: Option<String>,
    line_from: i32,
    line_to: i32,
    title: String,
    harness: String,
    state: String,
    dir: Option<String>,
    text: String,
}

fn normalize_state(s: &str) -> &'static str {
    match s.to_ascii_lowercase().as_str() {
        "live" => "live",
        "paused" => "paused",
        _ => "archive",
    }
}

fn valid_rfc3339(s: &str) -> Option<&str> {
    DateTime::parse_from_rfc3339(s).ok().map(|_| s)
}

fn push_filters(qb: &mut QueryBuilder<Postgres>, params: &SearchParams) {
    if let Some(kind_csv) = &params.kind {
        let kinds: Vec<&str> = kind_csv
            .split(',')
            .map(str::trim)
            .filter(|k| matches!(*k, "msg" | "tool" | "doc"))
            .collect();
        if !kinds.is_empty() {
            qb.push(" AND c.kind = ANY(");
            qb.push_bind(kinds);
            qb.push(")");
        }
    }
    if let Some(state_csv) = &params.state {
        let states: Vec<&str> = state_csv
            .split(',')
            .map(str::trim)
            .filter(|k| matches!(*k, "live" | "paused" | "archive"))
            .collect();
        if !states.is_empty() {
            qb.push(" AND s.state = ANY(");
            qb.push_bind(states);
            qb.push(")");
        }
    }
    if let Some(harness_csv) = &params.harness {
        let harnesses: Vec<&str> = harness_csv
            .split(',')
            .map(str::trim)
            .filter(|h| !h.is_empty())
            .collect();
        if !harnesses.is_empty() {
            qb.push(" AND s.harness = ANY(");
            qb.push_bind(harnesses);
            qb.push(")");
        }
    }
    if let Some(after) = &params.after
        && !after.is_empty()
    {
        qb.push(" AND c.date >= ");
        qb.push_bind(after);
    }
    if let Some(before) = &params.before
        && !before.is_empty()
    {
        qb.push(" AND c.date <= ");
        qb.push_bind(before);
    }
    if let Some(sess) = &params.session
        && !sess.is_empty()
    {
        let pat = format!("%{sess}%");
        qb.push(" AND (c.session_id = ");
        qb.push_bind(sess);
        qb.push(" OR s.title ILIKE ");
        qb.push_bind(pat.clone());
        qb.push(" OR COALESCE(s.dir, '') ILIKE ");
        qb.push_bind(pat);
        qb.push(")");
    }
}

/// PostgreSQL TEXT and JSONB forbid embedded NUL (`0x00`) bytes, whereas SQLite TEXT
/// and raw tool outputs can contain them. Strip NUL bytes cleanly before binding.
fn pg_clean(s: &str) -> String {
    if s.contains('\0') {
        s.replace('\0', "")
    } else {
        s.to_string()
    }
}

fn pg_clean_opt(s: Option<&str>) -> Option<String> {
    s.map(pg_clean)
}

fn pg_clean_json(v: Value) -> Value {
    match v {
        Value::String(s) => Value::String(pg_clean(&s)),
        Value::Array(arr) => Value::Array(arr.into_iter().map(pg_clean_json).collect()),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(k, val)| (pg_clean(&k), pg_clean_json(val)))
                .collect(),
        ),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_nul_bytes_from_strings_and_json() {
        assert_eq!(pg_clean("hello\0world\0!"), "helloworld!");
        assert_eq!(pg_clean_opt(Some("a\0b")), Some("ab".to_string()));
        assert_eq!(pg_clean_opt(None), None);
        let cleaned = pg_clean_json(json!({"k\0ey": ["x\0y", {"nested": "z\0"}]}));
        assert_eq!(cleaned, json!({"key": ["xy", {"nested": "z"}]}));
    }
}
