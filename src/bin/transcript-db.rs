//! `transcript-db` CLI — upload, search, context, tail, status, and one-shot SQLite migration.
//!
//! Authenticates to https://search.deyaochen.com via Cloudflare Access Service Token headers
//! (`SEARCH_ACCESS_ID` / `SEARCH_ACCESS_SECRET`), auto-fetching them from OpenBao (`secret/open/search`)
//! when `OPENBAO_APPROLE_ROLE_ID` + `OPENBAO_APPROLE_SECRET_ID` or `~/.config/openbao/agent-approle.json` exist.

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand};
use flate2::{Compression, write::GzEncoder};
use reqwest::Client;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use transcript_db::db::TranscriptDb;

const CHUNK_RAW_BYTES: usize = 32 * 1024 * 1024; // 32 MiB raw (~4-6 MiB gzipped) per chunk

#[derive(Parser)]
#[command(name = "transcript-db", version, about = "Search and upload agent transcripts to Deyao's Transcript DB")]
struct Cli {
    #[arg(long, env = "TRANSCRIPT_DB_URL", default_value = "https://search.deyaochen.com")]
    url: String,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Hybrid keyword + semantic search across all uploaded transcripts
    Search {
        query: String,
        #[arg(short = 'n', long, default_value_t = 8)]
        limit: usize,
        #[arg(long)]
        kind: Option<String>,
        #[arg(long)]
        harness: Option<String>,
        #[arg(long)]
        state: Option<String>,
        #[arg(long)]
        after: Option<String>,
        #[arg(long)]
        before: Option<String>,
        #[arg(long)]
        session: Option<String>,
        #[arg(long, default_value = "hybrid")]
        mode: String,
        #[arg(long)]
        no_rerank: bool,
        #[arg(long)]
        sessions: bool,
        #[arg(long)]
        full: bool,
        #[arg(long)]
        json: bool,
    },
    /// Read surrounding chunks around a hit ID
    Context {
        hit_id: i64,
        #[arg(long, default_value_t = 4)]
        before: i64,
        #[arg(long, default_value_t = 4)]
        after: i64,
        #[arg(long)]
        json: bool,
    },
    /// Read the latest chunks of a session (by ID or title)
    Tail {
        session: String,
        #[arg(short = 'n', long, default_value_t = 40)]
        limit: i64,
        #[arg(long)]
        said: bool,
        #[arg(long)]
        json: bool,
    },
    /// Upload one or more transcript / artifact files to a session (gzipped, auto-chunked under 50 MiB)
    Upload {
        #[arg(long)]
        session: String,
        #[arg(long)]
        title: Option<String>,
        #[arg(long, default_value = "auto")]
        harness: String,
        #[arg(long, default_value = "archive")]
        state: String,
        #[arg(long)]
        format: Option<String>,
        /// Append starting at this byte offset instead of replacing from 0
        #[arg(long)]
        offset: Option<u64>,
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Show Transcript DB counts, harnesses, and embed worker status
    Status,
    /// One-shot direct migration from legacy deyao-ai/search SQLite search.db into PostgreSQL
    MigrateSqlite {
        #[arg(long)]
        sqlite: PathBuf,
        #[arg(long, env = "DATABASE_URL")]
        database_url: String,
    },
}

async fn resolve_cf_access_token(http: &Client) -> Result<(String, String)> {
    if let (Ok(id), Ok(sec)) = (
        std::env::var("SEARCH_ACCESS_ID"),
        std::env::var("SEARCH_ACCESS_SECRET"),
    ) && !id.is_empty()
        && !sec.is_empty()
    {
        return Ok((id, sec));
    }

    // Fallback: login to OpenBao via AppRole and read secret/open/search (no approval required)
    let (vault_addr, role_id, secret_id) = if let (Ok(r), Ok(s)) = (
        std::env::var("OPENBAO_APPROLE_ROLE_ID"),
        std::env::var("OPENBAO_APPROLE_SECRET_ID"),
    ) && !r.is_empty()
        && !s.is_empty()
    {
        (
            std::env::var("VAULT_ADDR").unwrap_or_else(|_| "https://vault.deyaochen.com".into()),
            r,
            s,
        )
    } else {
        let home = std::env::var("HOME").unwrap_or_default();
        let cfg_path = Path::new(&home).join(".config/openbao/agent-approle.json");
        let raw = std::fs::read_to_string(&cfg_path).with_context(|| {
            format!(
                "SEARCH_ACCESS_ID/SEARCH_ACCESS_SECRET unset and {} not found",
                cfg_path.display()
            )
        })?;
        let j: Value = serde_json::from_str(&raw)?;
        (
            j["vault_addr"]
                .as_str()
                .unwrap_or("https://vault.deyaochen.com")
                .to_string(),
            j["role_id"]
                .as_str()
                .ok_or_else(|| anyhow!("missing role_id in agent-approle.json"))?
                .to_string(),
            j["secret_id"]
                .as_str()
                .ok_or_else(|| anyhow!("missing secret_id in agent-approle.json"))?
                .to_string(),
        )
    };

    let login: Value = http
        .post(format!("{}/v1/auth/approle/login", vault_addr.trim_end_matches('/')))
        .json(&json!({ "role_id": role_id, "secret_id": secret_id }))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let token = login["auth"]["client_token"]
        .as_str()
        .ok_or_else(|| anyhow!("OpenBao AppRole login returned no client_token"))?;

    let secret: Value = http
        .get(format!(
            "{}/v1/secret/data/open/search",
            vault_addr.trim_end_matches('/')
        ))
        .header("X-Vault-Token", token)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let data = &secret["data"]["data"];
    let id = data["SEARCH_ACCESS_ID"]
        .as_str()
        .ok_or_else(|| anyhow!("SEARCH_ACCESS_ID missing in OpenBao secret/open/search"))?;
    let sec = data["SEARCH_ACCESS_SECRET"]
        .as_str()
        .ok_or_else(|| anyhow!("SEARCH_ACCESS_SECRET missing in OpenBao secret/open/search"))?;
    Ok((id.to_string(), sec.to_string()))
}

fn gzip_bytes(data: &[u8]) -> Result<Vec<u8>> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(data)?;
    Ok(enc.finish()?)
}

fn show_hit(h: &Value, full: bool) {
    let id = h["id"].as_i64().unwrap_or(0);
    let kind = h["kind"].as_str().unwrap_or("?");
    let date = h["date"].as_str().unwrap_or("?");
    let title = h["title"].as_str().unwrap_or("untitled");
    let state = h["state"].as_str().unwrap_or("?");
    let harness = h["harness"].as_str().unwrap_or("?");
    let score = h["score"].as_f64().unwrap_or(0.0);
    let via: Vec<&str> = h["via"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let via_str = if via.is_empty() {
        "rerank".to_string()
    } else {
        via.join("+")
    };
    println!("#{id}  [{kind}] {date}  {title}  ({harness}; {state})  score {score} via {via_str}");
    let body = if full {
        h["text"].as_str().or_else(|| h["snippet"].as_str()).unwrap_or("")
    } else {
        h["snippet"].as_str().unwrap_or("")
    };
    for line in body.lines() {
        println!("    {line}");
    }
    println!();
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let base = cli.url.trim_end_matches('/').to_string();

    if let Command::MigrateSqlite { sqlite, database_url } = cli.cmd {
        let db = TranscriptDb::connect(&database_url, None).await?;
        db.migrate().await?;
        let summary = db.migrate_from_sqlite(&sqlite).await?;
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }

    let http = Client::builder()
        .user_agent("transcript-db-cli/0.1")
        .timeout(std::time::Duration::from_secs(120))
        .build()?;
    let (cf_id, cf_secret) = resolve_cf_access_token(&http).await?;

    match cli.cmd {
        Command::Status => {
            let v: Value = http
                .get(format!("{base}/v1/status"))
                .header("CF-Access-Client-Id", &cf_id)
                .header("CF-Access-Client-Secret", &cf_secret)
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        Command::Context {
            hit_id,
            before,
            after,
            json: as_json,
        } => {
            let v: Value = http
                .get(format!("{base}/v1/chunks/{hit_id}/context"))
                .query(&[("before", before), ("after", after)])
                .header("CF-Access-Client-Id", &cf_id)
                .header("CF-Access-Client-Secret", &cf_secret)
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&v)?);
                return Ok(());
            }
            println!(
                "== {}  ({})  file: {}\n",
                v["session"]["title"].as_str().unwrap_or("?"),
                v["session"]["harness"].as_str().unwrap_or("?"),
                v["file"].as_str().unwrap_or("?")
            );
            if let Some(chunks) = v["chunks"].as_array() {
                for ch in chunks {
                    let marker = if ch["hit"].as_bool().unwrap_or(false) {
                        "   <== HIT"
                    } else {
                        ""
                    };
                    println!(
                        "--- #{} [{}] {} lines {}-{}{marker}",
                        ch["id"].as_i64().unwrap_or(0),
                        ch["kind"].as_str().unwrap_or("?"),
                        ch["ts"].as_str().unwrap_or(""),
                        ch["lineFrom"].as_i64().unwrap_or(0),
                        ch["lineTo"].as_i64().unwrap_or(0),
                    );
                    println!("{}\n", ch["text"].as_str().unwrap_or(""));
                }
            }
        }
        Command::Tail {
            session,
            limit,
            said,
            json: as_json,
        } => {
            let v: Value = http
                .get(format!(
                    "{base}/v1/sessions/{}/tail",
                    urlencoding::encode(&session)
                ))
                .query(&[
                    ("n", limit.to_string()),
                    ("said", if said { "1" } else { "0" }.to_string()),
                ])
                .header("CF-Access-Client-Id", &cf_id)
                .header("CF-Access-Client-Secret", &cf_secret)
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&v)?);
                return Ok(());
            }
            println!(
                "== {}  ({}; {})\n",
                v["session"]["title"].as_str().unwrap_or("?"),
                v["session"]["harness"].as_str().unwrap_or("?"),
                v["session"]["state"].as_str().unwrap_or("?")
            );
            if let Some(chunks) = v["chunks"].as_array() {
                for ch in chunks {
                    println!(
                        "--- #{} [{}] {} lines {}-{}",
                        ch["id"].as_i64().unwrap_or(0),
                        ch["kind"].as_str().unwrap_or("?"),
                        ch["ts"].as_str().unwrap_or(""),
                        ch["lineFrom"].as_i64().unwrap_or(0),
                        ch["lineTo"].as_i64().unwrap_or(0),
                    );
                    println!("{}\n", ch["text"].as_str().unwrap_or(""));
                }
            }
        }
        Command::Search {
            query,
            limit,
            kind,
            harness,
            state,
            after,
            before,
            session,
            mode,
            no_rerank,
            sessions,
            full,
            json: as_json,
        } => {
            let mut params: Vec<(&str, String)> = vec![
                ("q", query),
                ("limit", limit.to_string()),
                ("mode", mode),
            ];
            if let Some(k) = kind {
                params.push(("kind", k));
            }
            if let Some(h) = harness {
                params.push(("harness", h));
            }
            if let Some(s) = state {
                params.push(("state", s));
            }
            if let Some(a) = after {
                params.push(("after", a));
            }
            if let Some(b) = before {
                params.push(("before", b));
            }
            if let Some(s) = session {
                params.push(("session", s));
            }
            if no_rerank {
                params.push(("rerank", "0".into()));
            }
            if sessions {
                params.push(("group", "1".into()));
            }
            if full {
                params.push(("full", "1".into()));
            }

            let v: Value = http
                .get(format!("{base}/v1/search"))
                .query(&params)
                .header("CF-Access-Client-Id", &cf_id)
                .header("CF-Access-Client-Secret", &cf_secret)
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;

            if as_json {
                println!("{}", serde_json::to_string_pretty(&v)?);
                return Ok(());
            }
            if let Some(notes) = v["notes"].as_array() {
                for n in notes {
                    if let Some(s) = n.as_str() {
                        eprintln!("note: {s}");
                    }
                }
            }
            if sessions {
                if let Some(groups) = v["sessions"].as_array() {
                    for g in groups {
                        println!(
                            "=== {}  [{}; {}] {}  ({} matches)",
                            g["title"].as_str().unwrap_or("?"),
                            g["harness"].as_str().unwrap_or("?"),
                            g["state"].as_str().unwrap_or("?"),
                            g["date"].as_str().unwrap_or(""),
                            g["count"].as_u64().unwrap_or(0),
                        );
                        if let Some(hs) = g["hits"].as_array() {
                            for h in hs {
                                show_hit(h, full);
                            }
                        }
                    }
                }
            } else if let Some(hs) = v["hits"].as_array() {
                for h in hs {
                    show_hit(h, full);
                }
            }
            eprintln!(
                "({} candidates, {} ms, reranked={})",
                v["total"].as_u64().unwrap_or(0),
                v["tookMs"].as_u64().unwrap_or(0),
                v["reranked"].as_bool().unwrap_or(false)
            );
        }
        Command::Upload {
            session,
            title,
            harness,
            state,
            format,
            offset,
            files,
        } => {
            for path in files {
                let filename = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| anyhow!("invalid filename {}", path.display()))?;
                let mut f = std::fs::File::open(&path)
                    .with_context(|| format!("opening {}", path.display()))?;
                let file_len = f.metadata()?.len();
                let mut cur_offset = offset.unwrap_or(0);
                if cur_offset > file_len {
                    bail!("--offset {cur_offset} exceeds file length {file_len}");
                }
                if cur_offset > 0 {
                    std::io::Seek::seek(&mut f, std::io::SeekFrom::Start(cur_offset))?;
                }

                let mut query_params: Vec<(&str, String)> = vec![
                    ("harness", harness.clone()),
                    ("state", state.clone()),
                ];
                if let Some(t) = &title {
                    query_params.push(("title", t.clone()));
                }
                if let Some(fmt) = &format {
                    query_params.push(("format", fmt.clone()));
                }

                let endpoint = format!(
                    "{base}/v1/sessions/{}/files/{}",
                    urlencoding::encode(&session),
                    urlencoding::encode(filename)
                );

                // First chunk: PUT if starting at offset 0 and fits in 1 chunk; otherwise chunked PUT+PATCH
                let mut first = cur_offset == 0;
                let mut buf = vec![0u8; CHUNK_RAW_BYTES];
                loop {
                    let mut filled = 0;
                    while filled < buf.len() {
                        let n = f.read(&mut buf[filled..])?;
                        if n == 0 {
                            break;
                        }
                        filled += n;
                    }
                    if filled == 0 && !first {
                        break;
                    }
                    let gz = gzip_bytes(&buf[..filled])?;
                    let req = if first {
                        first = false;
                        http.put(&endpoint)
                    } else {
                        http.patch(&endpoint)
                            .header("Upload-Offset", cur_offset.to_string())
                    };
                    let resp = req
                        .query(&query_params)
                        .header("CF-Access-Client-Id", &cf_id)
                        .header("CF-Access-Client-Secret", &cf_secret)
                        .header("Content-Encoding", "gzip")
                        .body(gz)
                        .send()
                        .await?;
                    if !resp.status().is_success() {
                        let st = resp.status();
                        let txt = resp.text().await.unwrap_or_default();
                        bail!("upload {filename} failed: HTTP {st} {txt}");
                    }
                    let body: Value = resp.json().await?;
                    cur_offset += filled as u64;
                    println!("{}", serde_json::to_string(&body)?);
                    if cur_offset >= file_len {
                        break;
                    }
                }
            }
        }
        Command::MigrateSqlite { .. } => unreachable!(),
    }

    Ok(())
}
