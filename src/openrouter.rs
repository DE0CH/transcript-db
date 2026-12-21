//! OpenRouter embeddings (`qwen/qwen3-embedding-8b`, 1024-dim) + reranker (`cohere/rerank-4-fast`).

use crate::query_parse::normalize_f32;
use anyhow::{Result, anyhow};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

pub const DEFAULT_EMBED_MODEL: &str = "qwen/qwen3-embedding-8b";
pub const DEFAULT_EMBED_DIMS: usize = 1024;
pub const DEFAULT_RERANK_MODEL: &str = "cohere/rerank-4-fast";
pub const DEFAULT_OPENROUTER_BASE: &str = "https://openrouter.ai/api/v1";

const QUERY_INSTRUCT: &str = "Instruct: Given a search query, retrieve passages from past AI-assistant work sessions (conversations, commands run and their output, task records) that are relevant to the query\nQuery: ";

#[derive(Debug, Clone)]
pub struct OpenRouterClient {
    http: Client,
    api_key: String,
    base_url: String,
    pub embed_model: String,
    pub embed_dims: usize,
    pub rerank_model: String,
}

#[derive(Debug)]
pub struct OpenRouterError {
    pub message: String,
    pub billing: bool,
    pub fatal: bool,
}

impl std::fmt::Display for OpenRouterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for OpenRouterError {}

#[derive(Serialize)]
struct EmbedReq<'a> {
    model: &'a str,
    input: &'a [String],
    dimensions: usize,
}

#[derive(Deserialize)]
struct EmbedResp {
    data: Option<Vec<EmbedItem>>,
    error: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct EmbedItem {
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Serialize)]
struct RerankReq<'a> {
    model: &'a str,
    query: &'a str,
    documents: &'a [String],
    top_n: usize,
}

#[derive(Deserialize)]
struct RerankResp {
    results: Option<Vec<RerankItem>>,
    error: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RerankItem {
    pub index: usize,
    pub relevance_score: f64,
}

impl OpenRouterClient {
    pub fn from_env() -> Option<Self> {
        let api_key = std::env::var("OPENROUTER_API").ok().filter(|s| !s.is_empty())?;
        let base_url = std::env::var("OPENROUTER_BASE")
            .unwrap_or_else(|_| DEFAULT_OPENROUTER_BASE.to_string())
            .trim_end_matches('/')
            .to_string();
        let embed_model = std::env::var("EMBED_MODEL")
            .unwrap_or_else(|_| DEFAULT_EMBED_MODEL.to_string());
        let embed_dims = std::env::var("EMBED_DIMS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(DEFAULT_EMBED_DIMS);
        let rerank_model = std::env::var("RERANK_MODEL")
            .unwrap_or_else(|_| DEFAULT_RERANK_MODEL.to_string());

        let http = Client::builder()
            .user_agent("transcript-db/0.1")
            .build()
            .ok()?;

        Some(Self {
            http,
            api_key,
            base_url,
            embed_model,
            embed_dims,
            rerank_model,
        })
    }

    async fn post_json<TReq: Serialize, TResp: for<'de> Deserialize<'de>>(
        &self,
        path: &str,
        body: &TReq,
        tries: usize,
        timeout: Duration,
    ) -> std::result::Result<TResp, OpenRouterError> {
        let url = format!("{}{path}", self.base_url);
        let mut last_err = OpenRouterError {
            message: "no attempts".into(),
            billing: false,
            fatal: false,
        };
        for attempt in 0..tries {
            let res = self
                .http
                .post(&url)
                .bearer_auth(&self.api_key)
                .timeout(timeout)
                .json(body)
                .send()
                .await;

            match res {
                Ok(resp) => {
                    let status = resp.status();
                    let text = resp.text().await.unwrap_or_default();
                    if status.is_success()
                        && let Ok(parsed) = serde_json::from_str::<TResp>(&text)
                    {
                        return Ok(parsed);
                    }
                    let billing = status.as_u16() == 402;
                    let fatal = matches!(status.as_u16(), 400 | 401 | 402);
                    last_err = OpenRouterError {
                        message: format!(
                            "{path} -> {} {}",
                            status.as_u16(),
                            text.chars().take(200).collect::<String>()
                        ),
                        billing,
                        fatal,
                    };
                    if fatal {
                        return Err(last_err);
                    }
                }
                Err(e) => {
                    last_err = OpenRouterError {
                        message: format!("{path}: {e}"),
                        billing: false,
                        fatal: false,
                    };
                }
            }
            tokio::time::sleep(Duration::from_millis(1500 * (1u64 << attempt.min(4)))).await;
        }
        Err(last_err)
    }

    pub async fn embed_docs(
        &self,
        texts: &[String],
    ) -> std::result::Result<Vec<Vec<f32>>, OpenRouterError> {
        let req = EmbedReq {
            model: &self.embed_model,
            input: texts,
            dimensions: self.embed_dims,
        };
        let resp: EmbedResp = self
            .post_json("/embeddings", &req, 4, Duration::from_secs(120))
            .await?;
        if let Some(err) = resp.error {
            return Err(OpenRouterError {
                message: format!("/embeddings error: {err}"),
                billing: false,
                fatal: false,
            });
        }
        let mut data = resp.data.unwrap_or_default();
        data.sort_by_key(|d| d.index);
        if data.len() != texts.len() {
            return Err(OpenRouterError {
                message: format!(
                    "/embeddings returned {} vectors for {} inputs",
                    data.len(),
                    texts.len()
                ),
                billing: false,
                fatal: false,
            });
        }
        Ok(data
            .into_iter()
            .map(|d| {
                let slice = &d.embedding[..d.embedding.len().min(self.embed_dims)];
                normalize_f32(slice)
            })
            .collect())
    }

    pub async fn embed_query(&self, q: &str) -> Result<Vec<f32>> {
        let input = vec![format!("{QUERY_INSTRUCT}{q}")];
        let req = EmbedReq {
            model: &self.embed_model,
            input: &input,
            dimensions: self.embed_dims,
        };
        let resp: EmbedResp = self
            .post_json("/embeddings", &req, 3, Duration::from_secs(20))
            .await
            .map_err(|e| anyhow!(e.message))?;
        let item = resp
            .data
            .and_then(|mut v| v.pop())
            .ok_or_else(|| anyhow!("empty embedding response"))?;
        let slice = &item.embedding[..item.embedding.len().min(self.embed_dims)];
        Ok(normalize_f32(slice))
    }

    pub async fn rerank(
        &self,
        query: &str,
        documents: &[String],
        top_n: usize,
    ) -> Result<Vec<RerankItem>> {
        let req = RerankReq {
            model: &self.rerank_model,
            query,
            documents,
            top_n,
        };
        let resp: RerankResp = self
            .post_json("/rerank", &req, 2, Duration::from_secs(20))
            .await
            .map_err(|e| anyhow!(e.message))?;
        if let Some(err) = resp.error {
            return Err(anyhow!("rerank error: {err}"));
        }
        Ok(resp.results.unwrap_or_default())
    }
}
