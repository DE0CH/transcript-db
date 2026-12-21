//! Minimal raw-object store supporting S3-compatible buckets (Hetzner Object Storage) via AWS SigV4
//! and a local filesystem backend for development and unit tests.

use anyhow::{Context, Result, anyhow, bail};
use bytes::Bytes;
use chrono::Utc;
use hmac::{Hmac, Mac};
use reqwest::Client;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

type HmacSha256 = Hmac<Sha256>;

#[derive(Clone)]
pub enum ObjectStore {
    S3(S3Config),
    Local(PathBuf),
}

#[derive(Clone)]
pub struct S3Config {
    pub endpoint: String,
    pub region: String,
    pub bucket: String,
    pub access_key: String,
    pub secret_key: String,
    pub prefix: String,
    pub http: Client,
}

impl ObjectStore {
    pub fn from_env() -> Result<Self> {
        if let Ok(dir) = std::env::var("LOCAL_STORE_DIR")
            && !dir.is_empty()
        {
            let p = PathBuf::from(dir);
            std::fs::create_dir_all(&p)?;
            return Ok(Self::Local(p));
        }
        let endpoint = std::env::var("S3_ENDPOINT")
            .context("S3_ENDPOINT (or LOCAL_STORE_DIR) must be set")?
            .trim_end_matches('/')
            .to_string();
        let region = std::env::var("S3_REGION").unwrap_or_else(|_| "fsn1".to_string());
        let bucket = std::env::var("S3_BUCKET").context("S3_BUCKET must be set")?;
        let access_key = std::env::var("S3_ACCESS_KEY").context("S3_ACCESS_KEY must be set")?;
        let secret_key = std::env::var("S3_SECRET_KEY").context("S3_SECRET_KEY must be set")?;
        let prefix = std::env::var("S3_PREFIX")
            .unwrap_or_else(|_| "transcripts".to_string())
            .trim_matches('/')
            .to_string();
        let http = Client::builder()
            .user_agent("transcript-db/0.1")
            .timeout(std::time::Duration::from_secs(300))
            .build()?;
        Ok(Self::S3(S3Config {
            endpoint,
            region,
            bucket,
            access_key,
            secret_key,
            prefix,
            http,
        }))
    }

    pub fn key_for(&self, session_id: &str, filename: &str) -> String {
        let clean_sid = sanitize_segment(session_id);
        let clean_file = filename
            .split('/')
            .filter(|s| !s.is_empty() && *s != "." && *s != "..")
            .map(sanitize_segment)
            .collect::<Vec<_>>()
            .join("/");
        match self {
            Self::S3(cfg) if !cfg.prefix.is_empty() => {
                format!("{}/{clean_sid}/{clean_file}", cfg.prefix)
            }
            _ => format!("{clean_sid}/{clean_file}"),
        }
    }

    pub async fn put_file(&self, key: &str, local_path: &Path) -> Result<()> {
        match self {
            Self::Local(root) => {
                let dst = root.join(key);
                if let Some(parent) = dst.parent() {
                    tokio::fs::create_dir_all(parent).await?;
                }
                tokio::fs::copy(local_path, &dst).await?;
                Ok(())
            }
            Self::S3(cfg) => {
                let bytes = tokio::fs::read(local_path).await?;
                cfg.put_bytes(key, Bytes::from(bytes)).await
            }
        }
    }

    pub async fn get_to_file(&self, key: &str, local_path: &Path) -> Result<bool> {
        match self {
            Self::Local(root) => {
                let src = root.join(key);
                if !tokio::fs::try_exists(&src).await? {
                    return Ok(false);
                }
                tokio::fs::copy(&src, local_path).await?;
                Ok(true)
            }
            Self::S3(cfg) => cfg.get_to_file(key, local_path).await,
        }
    }

    pub async fn get_bytes(&self, key: &str, range: Option<&str>) -> Result<Option<(Bytes, Option<String>)>> {
        match self {
            Self::Local(root) => {
                let src = root.join(key);
                if !tokio::fs::try_exists(&src).await? {
                    return Ok(None);
                }
                let data = tokio::fs::read(&src).await?;
                if let Some(r) = range
                    && let Some((start, end)) = parse_byte_range(r, data.len())
                {
                    let cr = format!("bytes {start}-{end}/{}", data.len());
                    return Ok(Some((Bytes::copy_from_slice(&data[start..=end]), Some(cr))));
                }
                Ok(Some((Bytes::from(data), None)))
            }
            Self::S3(cfg) => cfg.get_bytes(key, range).await,
        }
    }
}

fn sanitize_segment(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn parse_byte_range(header: &str, len: usize) -> Option<(usize, usize)> {
    let spec = header.strip_prefix("bytes=")?;
    let (a, b) = spec.split_once('-')?;
    if len == 0 {
        return None;
    }
    if a.is_empty() {
        let suffix: usize = b.parse().ok()?;
        let start = len.saturating_sub(suffix);
        Some((start, len - 1))
    } else {
        let start: usize = a.parse().ok()?;
        let end: usize = if b.is_empty() {
            len - 1
        } else {
            b.parse::<usize>().ok()?.min(len - 1)
        };
        (start <= end && start < len).then_some((start, end))
    }
}

fn sha256_hex(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> Vec<u8> {
    let mut mac = HmacSha256::new_from_slice(key).expect("hmac accepts any key len");
    mac.update(msg);
    mac.finalize().into_bytes().to_vec()
}

impl S3Config {
    fn sign_request(
        &self,
        method: &str,
        key: &str,
        payload_hash: &str,
        extra_headers: &[(&str, &str)],
    ) -> Result<(String, Vec<(String, String)>)> {
        let encoded_key = key
            .split('/')
            .map(|seg| urlencoding::encode(seg).into_owned())
            .collect::<Vec<_>>()
            .join("/");
        let canonical_uri = format!("/{}/{}", self.bucket, encoded_key);
        let url = format!("{}{canonical_uri}", self.endpoint);
        let host = self
            .endpoint
            .strip_prefix("https://")
            .or_else(|| self.endpoint.strip_prefix("http://"))
            .ok_or_else(|| anyhow!("invalid S3_ENDPOINT"))?
            .split('/')
            .next()
            .unwrap_or("");

        let now = Utc::now();
        let amz_date = now.format("%Y%m%dT%H%M%SZ").to_string();
        let date_stamp = now.format("%Y%m%d").to_string();

        let mut hdrs: Vec<(String, String)> = vec![
            ("host".into(), host.into()),
            ("x-amz-content-sha256".into(), payload_hash.into()),
            ("x-amz-date".into(), amz_date.clone()),
        ];
        for (k, v) in extra_headers {
            hdrs.push((k.to_ascii_lowercase(), (*v).to_string()));
        }
        hdrs.sort_by(|a, b| a.0.cmp(&b.0));

        let canonical_headers = hdrs
            .iter()
            .map(|(k, v)| format!("{k}:{}\n", v.trim()))
            .collect::<String>();
        let signed_headers = hdrs
            .iter()
            .map(|(k, _)| k.as_str())
            .collect::<Vec<_>>()
            .join(";");

        let canonical_request = format!(
            "{method}\n{canonical_uri}\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
        );
        let scope = format!("{date_stamp}/{}/s3/aws4_request", self.region);
        let string_to_sign = format!(
            "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
            sha256_hex(canonical_request.as_bytes())
        );

        let k_date = hmac_sha256(
            format!("AWS4{}", self.secret_key).as_bytes(),
            date_stamp.as_bytes(),
        );
        let k_region = hmac_sha256(&k_date, self.region.as_bytes());
        let k_service = hmac_sha256(&k_region, b"s3");
        let k_signing = hmac_sha256(&k_service, b"aws4_request");
        let sig = hex::encode(hmac_sha256(&k_signing, string_to_sign.as_bytes()));

        let auth = format!(
            "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={sig}",
            self.access_key
        );

        let mut out_headers = hdrs
            .into_iter()
            .filter(|(k, _)| k != "host")
            .collect::<Vec<_>>();
        out_headers.push(("authorization".into(), auth));
        Ok((url, out_headers))
    }

    async fn put_bytes(&self, key: &str, body: Bytes) -> Result<()> {
        let payload_hash = sha256_hex(&body);
        let (url, headers) = self.sign_request("PUT", key, &payload_hash, &[])?;
        let mut req = self.http.put(&url).body(body);
        for (k, v) in headers {
            req = req.header(&k, &v);
        }
        let resp = req.send().await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("S3 PUT {key} failed: HTTP {status} {text}");
        }
        Ok(())
    }

    async fn get_to_file(&self, key: &str, local_path: &Path) -> Result<bool> {
        let Some((bytes, _)) = self.get_bytes(key, None).await? else {
            return Ok(false);
        };
        tokio::fs::write(local_path, &bytes).await?;
        Ok(true)
    }

    async fn get_bytes(
        &self,
        key: &str,
        range: Option<&str>,
    ) -> Result<Option<(Bytes, Option<String>)>> {
        let empty_hash = sha256_hex(&[]);
        let mut extra = Vec::new();
        if let Some(r) = range {
            extra.push(("range", r));
        }
        let (url, headers) = self.sign_request("GET", key, &empty_hash, &extra)?;
        let mut req = self.http.get(&url);
        for (k, v) in headers {
            req = req.header(&k, &v);
        }
        let resp = req.send().await?;
        if resp.status().as_u16() == 404 {
            return Ok(None);
        }
        if !resp.status().is_success() && resp.status().as_u16() != 206 {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("S3 GET {key} failed: HTTP {status} {text}");
        }
        let content_range = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let bytes = resp.bytes().await?;
        Ok(Some((bytes, content_range)))
    }
}
