//! Pure streaming transcript and document chunker.
//!
//! Ported from DE0CH/deyao-ai/search/lib/extract.js so deterministic chunk hashes
//! match existing precomputed embeddings, and extended to handle Antigravity and
//! canonical JSONL transcripts alongside Claude Code transcripts and text docs.

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::BufRead;
use std::sync::LazyLock;

pub const CHUNK_CHARS: usize = 1800;
pub const OVERLAP_CHARS: usize = 200;
pub const THINKING_CHARS: usize = 700;
pub const TOOL_INPUT_CHARS: usize = 900;
pub const TOOL_RESULT_CHARS: usize = 1100;
pub const MAX_TEXT_CHARS: usize = 65_536;
pub const PRECAP_CHARS: usize = 32_768;
pub const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TranscriptFormat {
    Auto,
    ClaudeCode,
    Antigravity,
    CanonicalJsonl,
    Doc,
}

impl TranscriptFormat {
    pub fn from_str_or_filename(fmt: Option<&str>, filename: &str) -> Self {
        match fmt.unwrap_or("auto").to_ascii_lowercase().as_str() {
            "claude-code" | "claude" => Self::ClaudeCode,
            "antigravity" | "agy" => Self::Antigravity,
            "canonical" | "canonical-jsonl" | "jsonl" => Self::CanonicalJsonl,
            "doc" | "markdown" | "md" | "text" | "txt" | "html" | "log" => Self::Doc,
            _ => {
                let lower = filename.to_ascii_lowercase();
                if lower.ends_with(".jsonl") || lower.ends_with(".ndjson") {
                    Self::Auto
                } else {
                    Self::Doc
                }
            }
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ClaudeCode => "claude-code",
            Self::Antigravity => "antigravity",
            Self::CanonicalJsonl => "canonical-jsonl",
            Self::Doc => "doc",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedChunk {
    pub kind: String,
    pub text: String,
    pub hash: String,
    pub line_from: i32,
    pub line_to: i32,
    pub ts: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TranscriptMeta {
    pub title: Option<String>,
    pub custom_title: Option<String>,
    pub session_id: Option<String>,
    pub first_ts: Option<String>,
    pub last_ts: Option<String>,
    pub cwd: Option<String>,
    pub model: Option<String>,
    pub relay: bool,
    pub entries: usize,
    pub detected_harness: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ExtractResult {
    pub meta: TranscriptMeta,
    pub chunks: Vec<ExtractedChunk>,
    pub uuids: Vec<String>,
}

static BLOB_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-Za-z0-9+/=_-]{200,}").expect("valid regex"));
static SYS_REMINDER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<system-reminder>.*?</system-reminder>").expect("valid"));
static LOCAL_CMD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<local-command-stdout>.*?</local-command-stdout>").expect("valid")
});
static CMD_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<command-(?:name|message|args)>.*?</command-(?:name|message|args)>")
        .expect("valid")
});
static HTML_TAG_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[^>]+>").expect("valid"));
static HTML_SCRIPT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<(?:script|style)[^>]*>.*?</(?:script|style)>").expect("valid"));
static HTML_BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)</(?:p|div|li|h[1-6]|tr|section)>|<br\s*/?>").expect("valid")
});
static MULTI_SPACE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ \t]+").expect("valid"));
static MULTI_NL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r" ?\n\s*\n\s*").expect("valid"));
static RELAY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^You are a delivery relay\.").expect("valid"));

pub fn sha_hex32(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    hex::encode(h.finalize())[..32].to_string()
}

/// Slice a string by UTF-16 code units (or chars approximation matching JS length semantics).
fn slice_chars(s: &str, max: usize) -> String {
    let total = s.chars().count();
    if total <= max {
        return s.to_string();
    }
    let head = (max * 6) / 10;
    let tail = max - head;
    let head_str: String = s.chars().take(head).collect();
    let tail_str: String = s.chars().skip(total - tail).collect();
    format!("{head_str}\n…[{} chars trimmed]…\n{tail_str}", total - max)
}

pub fn trim_text(text: &str, max: usize) -> String {
    slice_chars(text, max)
}

pub fn strip_blobs(text: &str) -> String {
    BLOB_RE.replace_all(text, "[blob]").into_owned()
}

pub fn strip_injected(text: &str) -> String {
    let s = SYS_REMINDER_RE.replace_all(text, "");
    let s = LOCAL_CMD_RE.replace_all(&s, "");
    let s = CMD_TAG_RE.replace_all(&s, |caps: &regex::Captures<'_>| {
        HTML_TAG_RE.replace_all(&caps[0], " ").into_owned()
    });
    s.trim().to_string()
}

pub fn html_to_text(html: &str) -> String {
    let s = HTML_SCRIPT_RE.replace_all(html, " ");
    let s = HTML_BLOCK_RE.replace_all(&s, "\n\n");
    let s = HTML_TAG_RE.replace_all(&s, " ");
    let s = s
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    let s = MULTI_SPACE_RE.replace_all(&s, " ");
    MULTI_NL_RE.replace_all(&s, "\n\n").trim().to_string()
}

struct Segment {
    stream: &'static str,
    label: String,
    text: String,
}

struct Packer {
    kind: &'static str,
    parts: Vec<String>,
    len: usize,
    from: i32,
    to: i32,
    ts: Option<String>,
    out: Vec<ExtractedChunk>,
}

impl Packer {
    fn new(kind: &'static str) -> Self {
        Self {
            kind,
            parts: Vec::new(),
            len: 0,
            from: 0,
            to: 0,
            ts: None,
            out: Vec::new(),
        }
    }

    fn add(&mut self, label: &str, text: &str, line: i32, ts: Option<&str>) {
        let chars: Vec<char> = text.chars().collect();
        let mut pieces: Vec<String> = Vec::new();
        if chars.len() <= CHUNK_CHARS {
            pieces.push(text.to_string());
        } else {
            let step = CHUNK_CHARS - OVERLAP_CHARS;
            let mut i = 0;
            while i < chars.len() {
                let end = (i + CHUNK_CHARS).min(chars.len());
                pieces.push(chars[i..end].iter().collect());
                i += step;
            }
        }
        for p in pieces {
            let part = format!("[{label}] {p}");
            let part_len = part.chars().count();
            if self.len > 0 && self.len + part_len > CHUNK_CHARS {
                self.flush();
            }
            if self.len == 0 {
                self.from = line;
                self.ts = ts.map(str::to_string);
            }
            self.parts.push(part);
            self.len += part_len + 2;
            self.to = line;
        }
    }

    fn flush(&mut self) {
        if self.len == 0 {
            return;
        }
        let text = self.parts.join("\n\n");
        let hash = sha_hex32(&text);
        self.out.push(ExtractedChunk {
            kind: self.kind.to_string(),
            text,
            hash,
            line_from: self.from,
            line_to: self.to,
            ts: self.ts.take(),
        });
        self.parts.clear();
        self.len = 0;
    }
}

fn tool_input_text(name: &str, input: &Value) -> String {
    let Some(obj) = input.as_object() else {
        return String::new();
    };
    match name {
        "Bash" | "run_command" => {
            let desc = obj
                .get("description")
                .or_else(|| obj.get("toolSummary"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let cmd = obj
                .get("command")
                .or_else(|| obj.get("CommandLine"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if !desc.is_empty() {
                format!("# {desc}\n$ {}", trim_text(cmd, PRECAP_CHARS))
            } else {
                format!("$ {}", trim_text(cmd, PRECAP_CHARS))
            }
        }
        "Write" | "write_to_file" => {
            let fp = obj
                .get("file_path")
                .or_else(|| obj.get("TargetFile"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let content = obj
                .get("content")
                .or_else(|| obj.get("CodeContent"))
                .and_then(Value::as_str)
                .unwrap_or("");
            format!("{fp}\n{}", trim_text(content, PRECAP_CHARS))
        }
        "Edit" | "replace_file_content" => {
            let fp = obj
                .get("file_path")
                .or_else(|| obj.get("TargetFile"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let old = obj
                .get("old_string")
                .or_else(|| obj.get("TargetContent"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let new = obj
                .get("new_string")
                .or_else(|| obj.get("ReplacementContent"))
                .and_then(Value::as_str)
                .unwrap_or("");
            format!(
                "{fp}\n- {}\n+ {}",
                trim_text(old, PRECAP_CHARS),
                trim_text(new, PRECAP_CHARS)
            )
        }
        "Read" | "view_file" => obj
            .get("file_path")
            .or_else(|| obj.get("AbsolutePath"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        "Agent" | "Task" => {
            let desc = obj.get("description").and_then(Value::as_str).unwrap_or("");
            let prompt = obj.get("prompt").and_then(Value::as_str).unwrap_or("");
            format!("{desc}\n{}", trim_text(prompt, PRECAP_CHARS))
        }
        "AskUserQuestion" | "ask_question" => obj
            .get("questions")
            .and_then(Value::as_array)
            .map(|qs| {
                qs.iter()
                    .map(|q| {
                        let qtext = q.get("question").and_then(Value::as_str).unwrap_or("");
                        let opts = q
                            .get("options")
                            .and_then(Value::as_array)
                            .map(|os| {
                                os.iter()
                                    .filter_map(|o| {
                                        o.as_str().or_else(|| o.get("label").and_then(Value::as_str))
                                    })
                                    .collect::<Vec<_>>()
                                    .join(" | ")
                            })
                            .unwrap_or_default();
                        format!("{qtext} [{opts}]")
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default(),
        _ => obj
            .iter()
            .map(|(k, v)| {
                let raw = match v.as_str() {
                    Some(s) => s.to_string(),
                    None => v.to_string(),
                };
                format!("{k}: {}", trim_text(&raw, 4096))
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

fn tool_result_text(content: &Value) -> String {
    if let Some(s) = content.as_str() {
        return trim_text(s, PRECAP_CHARS);
    }
    if let Some(arr) = content.as_array() {
        let joined = arr
            .iter()
            .filter_map(|b| {
                let btype = b.get("type").and_then(Value::as_str)?;
                if btype == "text" {
                    b.get("text")
                        .and_then(Value::as_str)
                        .map(|t| trim_text(t, PRECAP_CHARS))
                } else if btype == "image" {
                    Some("[image]".to_string())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        return trim_text(&joined, PRECAP_CHARS);
    }
    if content.is_object() {
        return trim_text(&content.to_string(), PRECAP_CHARS);
    }
    String::new()
}

fn claude_entry_segments(e: &Value, tool_names: &mut HashMap<String, String>) -> Vec<Segment> {
    let mut segs = Vec::new();
    let etype = e.get("type").and_then(Value::as_str).unwrap_or("");
    if etype != "user" && etype != "assistant" {
        return segs;
    }
    if e.get("isMeta").and_then(Value::as_bool).unwrap_or(false)
        || e.get("isCompactSummary")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    {
        return segs;
    }
    let Some(msg) = e.get("message") else {
        return segs;
    };
    let side = if e.get("isSidechain").and_then(Value::as_bool).unwrap_or(false) {
        "subagent "
    } else {
        ""
    };

    let content = msg.get("content");
    let single_block;
    let blocks: &[Value] = match content {
        Some(Value::String(s)) => {
            single_block = [serde_json::json!({"type": "text", "text": s})];
            &single_block
        }
        Some(Value::Array(arr)) => arr.as_slice(),
        _ => return segs,
    };

    for b in blocks {
        let Some(btype) = b.get("type").and_then(Value::as_str) else {
            continue;
        };
        match btype {
            "text" => {
                let raw = trim_text(
                    b.get("text").and_then(Value::as_str).unwrap_or(""),
                    MAX_TEXT_CHARS,
                );
                let t = if etype == "user" {
                    strip_injected(&raw)
                } else {
                    raw.trim().to_string()
                };
                if !t.is_empty() {
                    let who = if etype == "user" { "Deyao" } else { "Claude" };
                    segs.push(Segment {
                        stream: "msg",
                        label: format!("{side}{who}"),
                        text: strip_blobs(&t),
                    });
                }
            }
            "thinking" => {
                let raw = trim_text(
                    b.get("thinking").and_then(Value::as_str).unwrap_or(""),
                    PRECAP_CHARS,
                );
                let t = raw.trim();
                if !t.is_empty() {
                    segs.push(Segment {
                        stream: "msg",
                        label: format!("{side}Claude (thinking)"),
                        text: trim_text(&strip_blobs(t), THINKING_CHARS),
                    });
                }
            }
            "tool_use" => {
                let name = b.get("name").and_then(Value::as_str).unwrap_or("tool");
                if let Some(id) = b.get("id").and_then(Value::as_str) {
                    tool_names.insert(id.to_string(), name.to_string());
                }
                let input = b.get("input").unwrap_or(&Value::Null);
                let t = tool_input_text(name, input).trim().to_string();
                if !t.is_empty() {
                    segs.push(Segment {
                        stream: "tool",
                        label: format!("{side}{name}"),
                        text: trim_text(&strip_blobs(&t), TOOL_INPUT_CHARS),
                    });
                    if name == "AskUserQuestion" {
                        segs.push(Segment {
                            stream: "msg",
                            label: "Claude asks".to_string(),
                            text: trim_text(&t, TOOL_INPUT_CHARS),
                        });
                    }
                }
            }
            "tool_result" => {
                let tid = b.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                let name = tool_names
                    .get(tid)
                    .map(String::as_str)
                    .unwrap_or("tool");
                let raw = tool_result_text(b.get("content").unwrap_or(&Value::Null));
                let t = strip_blobs(&raw).trim().to_string();
                if t.is_empty() {
                    continue;
                }
                let is_err = b.get("is_error").and_then(Value::as_bool).unwrap_or(false);
                if name == "AskUserQuestion" {
                    segs.push(Segment {
                        stream: "msg",
                        label: "Deyao answers".to_string(),
                        text: trim_text(&t, TOOL_RESULT_CHARS),
                    });
                } else {
                    segs.push(Segment {
                        stream: "tool",
                        label: format!("→ {name}{}", if is_err { " ERROR" } else { "" }),
                        text: trim_text(&t, TOOL_RESULT_CHARS),
                    });
                }
            }
            _ => {}
        }
    }
    segs
}

/// Parse Antigravity / canonical JSONL entries (`{role, content, tool_calls, ...}` or `{kind, text, role}`).
fn generic_entry_segments(e: &Value) -> Vec<Segment> {
    let mut segs = Vec::new();
    let role = e
        .get("role")
        .or_else(|| e.get("author"))
        .or_else(|| e.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let explicit_kind = e.get("kind").and_then(Value::as_str);

    // Direct text field (canonical JSONL or simple Antigravity log line)
    if let Some(txt) = e
        .get("text")
        .or_else(|| e.get("content").filter(|v| v.is_string()))
        .and_then(Value::as_str)
    {
        let cleaned = strip_blobs(&trim_text(txt, MAX_TEXT_CHARS));
        let cleaned = cleaned.trim();
        if !cleaned.is_empty() {
            let stream = match explicit_kind {
                Some("tool") => "tool",
                Some("doc") => "doc",
                Some("msg") => "msg",
                _ => match role {
                    "tool" | "tool_call" | "tool_result" | "function" => "tool",
                    _ => "msg",
                },
            };
            let label = match role {
                "user" | "human" => "Deyao".to_string(),
                "assistant" | "model" | "agent" => "Assistant".to_string(),
                "" => "Entry".to_string(),
                other => other.to_string(),
            };
            let cap = if stream == "tool" {
                TOOL_RESULT_CHARS
            } else {
                MAX_TEXT_CHARS
            };
            segs.push(Segment {
                stream,
                label,
                text: trim_text(cleaned, cap),
            });
        }
    }

    // Antigravity tool call entries: `{tool_name/name, args/input, output/result}`
    if let Some(tname) = e
        .get("tool_name")
        .or_else(|| e.get("tool"))
        .and_then(Value::as_str)
    {
        if let Some(args) = e.get("args").or_else(|| e.get("input")) {
            let t = tool_input_text(tname, args);
            if !t.trim().is_empty() {
                segs.push(Segment {
                    stream: "tool",
                    label: tname.to_string(),
                    text: trim_text(&strip_blobs(t.trim()), TOOL_INPUT_CHARS),
                });
            }
        }
        if let Some(res) = e.get("output").or_else(|| e.get("result")) {
            let t = strip_blobs(&tool_result_text(res));
            if !t.trim().is_empty() {
                segs.push(Segment {
                    stream: "tool",
                    label: format!("→ {tname}"),
                    text: trim_text(t.trim(), TOOL_RESULT_CHARS),
                });
            }
        }
    }

    // Parts array (Gemini / Antigravity transcript entries)
    if let Some(parts) = e
        .get("parts")
        .or_else(|| e.get("content"))
        .and_then(Value::as_array)
    {
        for p in parts {
            if let Some(txt) = p.get("text").and_then(Value::as_str) {
                let t = strip_blobs(&trim_text(txt, MAX_TEXT_CHARS));
                if !t.trim().is_empty() {
                    let is_thought = p.get("thought").and_then(Value::as_bool).unwrap_or(false);
                    let who = if role == "user" { "Deyao" } else { "Assistant" };
                    segs.push(Segment {
                        stream: "msg",
                        label: if is_thought {
                            format!("{who} (thinking)")
                        } else {
                            who.to_string()
                        },
                        text: if is_thought {
                            trim_text(t.trim(), THINKING_CHARS)
                        } else {
                            t.trim().to_string()
                        },
                    });
                }
            } else if let Some(fc) = p.get("functionCall").or_else(|| p.get("toolCall")) {
                let name = fc.get("name").and_then(Value::as_str).unwrap_or("tool");
                let args = fc.get("args").unwrap_or(&Value::Null);
                let t = tool_input_text(name, args);
                if !t.trim().is_empty() {
                    segs.push(Segment {
                        stream: "tool",
                        label: name.to_string(),
                        text: trim_text(&strip_blobs(t.trim()), TOOL_INPUT_CHARS),
                    });
                }
            } else if let Some(fr) = p.get("functionResponse").or_else(|| p.get("toolResponse")) {
                let name = fr.get("name").and_then(Value::as_str).unwrap_or("tool");
                let resp = fr.get("response").unwrap_or(&Value::Null);
                let t = strip_blobs(&tool_result_text(resp));
                if !t.trim().is_empty() {
                    segs.push(Segment {
                        stream: "tool",
                        label: format!("→ {name}"),
                        text: trim_text(t.trim(), TOOL_RESULT_CHARS),
                    });
                }
            }
        }
    }

    segs
}

fn collect_tool_use_names(e: &Value, tool_names: &mut HashMap<String, String>) {
    if let Some(arr) = e
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_array)
    {
        for b in arr {
            if b.get("type").and_then(Value::as_str) == Some("tool_use")
                && let (Some(id), Some(name)) = (
                    b.get("id").and_then(Value::as_str),
                    b.get("name").and_then(Value::as_str),
                )
            {
                tool_names.insert(id.to_string(), name.to_string());
            }
        }
    }
}

/// Stream a JSONL transcript from any `BufRead` without loading the file into RAM.
pub fn extract_transcript<R, F>(
    mut reader: R,
    format: TranscriptFormat,
    mut skip_uuid: F,
) -> anyhow::Result<ExtractResult>
where
    R: BufRead,
    F: FnMut(&str) -> bool,
{
    let mut msg = Packer::new("msg");
    let mut tool = Packer::new("tool");
    let mut doc = Packer::new("doc");
    let mut uuids = Vec::new();
    let mut tool_names: HashMap<String, String> = HashMap::new();
    let mut meta = TranscriptMeta::default();

    let mut raw_buf = Vec::new();
    let mut line_no: i32 = 0;
    let mut first_user = true;

    loop {
        raw_buf.clear();
        let n = reader.read_until(b'\n', &mut raw_buf)?;
        if n == 0 {
            break;
        }
        line_no += 1;
        if raw_buf.len() > MAX_LINE_BYTES {
            continue;
        }
        let line = String::from_utf8_lossy(&raw_buf);
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(e) = serde_json::from_str::<Value>(trimmed) else {
            continue; // torn last line of live transcript
        };

        if e.get("type").and_then(Value::as_str) == Some("ai-title")
            && let Some(t) = e.get("aiTitle").and_then(Value::as_str)
            && meta.custom_title.is_none()
        {
            meta.title = Some(t.to_string());
        }
        if e.get("type").and_then(Value::as_str) == Some("custom-title")
            && let Some(t) = e.get("customTitle").and_then(Value::as_str)
        {
            meta.custom_title = Some(t.to_string());
            meta.title = Some(t.to_string());
        }
        if meta.session_id.is_none()
            && let Some(sid) = e
                .get("sessionId")
                .or_else(|| e.get("session_id"))
                .or_else(|| e.get("conversation_id"))
                .and_then(Value::as_str)
        {
            meta.session_id = Some(sid.to_string());
        }
        if meta.cwd.is_none()
            && let Some(cwd) = e.get("cwd").and_then(Value::as_str)
        {
            meta.cwd = Some(cwd.to_string());
        }
        if meta.model.is_none()
            && let Some(model) = e
                .get("message")
                .and_then(|m| m.get("model"))
                .or_else(|| e.get("model"))
                .and_then(Value::as_str)
        {
            meta.model = Some(model.to_string());
        }

        let is_claude_shape = e.get("message").is_some()
            && matches!(
                e.get("type").and_then(Value::as_str),
                Some("user") | Some("assistant")
            );

        if is_claude_shape && format != TranscriptFormat::Antigravity {
            if meta.detected_harness.is_none() {
                meta.detected_harness = Some("claude-code".to_string());
            }
            if first_user && e.get("type").and_then(Value::as_str) == Some("user") {
                first_user = false;
                let first_text = match e.get("message").and_then(|m| m.get("content")) {
                    Some(Value::String(s)) => s.as_str(),
                    Some(Value::Array(arr)) => arr
                        .iter()
                        .find(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                        .and_then(|b| b.get("text"))
                        .and_then(Value::as_str)
                        .unwrap_or(""),
                    _ => "",
                };
                if RELAY_RE.is_match(first_text) {
                    meta.relay = true;
                    break;
                }
            }
        } else if format == TranscriptFormat::ClaudeCode {
            continue;
        }

        let ts = e
            .get("timestamp")
            .or_else(|| e.get("ts"))
            .or_else(|| e.get("created_at"))
            .and_then(Value::as_str);
        if let Some(t) = ts {
            if meta.first_ts.is_none() {
                meta.first_ts = Some(t.to_string());
            }
            meta.last_ts = Some(t.to_string());
        }

        if let Some(u) = e.get("uuid").or_else(|| e.get("id")).and_then(Value::as_str) {
            if skip_uuid(u) {
                collect_tool_use_names(&e, &mut tool_names);
                continue;
            }
            uuids.push(u.to_string());
        }

        let segs = if is_claude_shape {
            claude_entry_segments(&e, &mut tool_names)
        } else {
            if meta.detected_harness.is_none() && format == TranscriptFormat::Antigravity {
                meta.detected_harness = Some("antigravity".to_string());
            }
            generic_entry_segments(&e)
        };

        if !segs.is_empty() {
            meta.entries += 1;
            for s in segs {
                match s.stream {
                    "tool" => tool.add(&s.label, &s.text, line_no, ts),
                    "doc" => doc.add(&s.label, &s.text, line_no, ts),
                    _ => msg.add(&s.label, &s.text, line_no, ts),
                }
            }
        }
    }

    msg.flush();
    tool.flush();
    doc.flush();

    let mut chunks = Vec::with_capacity(msg.out.len() + tool.out.len() + doc.out.len());
    chunks.extend(msg.out);
    chunks.extend(tool.out);
    chunks.extend(doc.out);
    chunks.sort_by(|a, b| {
        a.line_from
            .cmp(&b.line_from)
            .then_with(|| (a.kind != "msg").cmp(&(b.kind != "msg")))
    });

    Ok(ExtractResult {
        meta,
        chunks,
        uuids,
    })
}

/// Chunk a text/markdown/HTML/log document on paragraph boundaries.
pub fn extract_doc(name: &str, content: &str) -> Vec<ExtractedChunk> {
    let lower = name.to_ascii_lowercase();
    let raw = if lower.ends_with(".html") || lower.ends_with(".htm") {
        html_to_text(content)
    } else {
        content.to_string()
    };
    let text = strip_blobs(&raw);
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }
    let mut packer = Packer::new("doc");
    let mut para_no: i32 = 0;
    for para in text.split("\n\n") {
        para_no += 1;
        let p = para.trim();
        if !p.is_empty() {
            packer.add(name, p, para_no, None);
        }
    }
    packer.flush();
    packer.out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn claude_code_extracts_msg_and_tool_and_skips_injected() {
        let jsonl = r#"{"type":"custom-title","customTitle":"Fix search"}
{"type":"user","uuid":"u1","timestamp":"2026-12-20T10:00:00Z","sessionId":"s-1","message":{"content":"<system-reminder>ignore me</system-reminder>How do I buy a 火车票?"}}
{"type":"assistant","uuid":"u2","timestamp":"2026-12-20T10:00:05Z","message":{"model":"claude-opus","content":[{"type":"text","text":"Use 12306 directly."},{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"curl https://example.com"}}]}}
{"type":"user","uuid":"u3","timestamp":"2026-12-20T10:00:06Z","message":{"content":[{"type":"tool_result","tool_use_id":"t1","content":"HTTP 200 OK"}]}}
"#;
        let res = extract_transcript(Cursor::new(jsonl), TranscriptFormat::Auto, |_| false).unwrap();
        assert_eq!(res.meta.title.as_deref(), Some("Fix search"));
        assert_eq!(res.meta.model.as_deref(), Some("claude-opus"));
        assert_eq!(res.meta.entries, 3);
        assert_eq!(res.uuids, vec!["u1", "u2", "u3"]);
        assert_eq!(res.chunks.len(), 2);
        assert_eq!(res.chunks[0].kind, "msg");
        assert!(res.chunks[0].text.contains("火车票"));
        assert!(!res.chunks[0].text.contains("ignore me"));
        assert_eq!(res.chunks[1].kind, "tool");
        assert!(res.chunks[1].text.contains("$ curl https://example.com"));
        assert!(res.chunks[1].text.contains("→ Bash"));
    }

    #[test]
    fn antigravity_format_extracts_parts_and_tools() {
        let jsonl = r#"{"role":"user","timestamp":"2026-12-21T01:00:00Z","parts":[{"text":"Clone jarvis4"}]}
{"role":"model","timestamp":"2026-12-21T01:00:02Z","parts":[{"text":"Cloning now.","thought":false},{"functionCall":{"name":"run_command","args":{"CommandLine":"gh repo clone DE0CH/jarvis4"}}}]}
{"role":"tool","timestamp":"2026-12-21T01:00:05Z","parts":[{"functionResponse":{"name":"run_command","response":{"output":"Cloned."}}}]}
"#;
        let res =
            extract_transcript(Cursor::new(jsonl), TranscriptFormat::Antigravity, |_| false).unwrap();
        assert_eq!(res.chunks.len(), 2);
        assert_eq!(res.chunks[0].kind, "msg");
        assert!(res.chunks[0].text.contains("Clone jarvis4"));
        assert_eq!(res.chunks[1].kind, "tool");
        assert!(res.chunks[1].text.contains("gh repo clone DE0CH/jarvis4"));
    }

    #[test]
    fn relay_transcript_is_flagged() {
        let jsonl = r#"{"type":"user","uuid":"r1","message":{"content":"You are a delivery relay. Deliver msg."}}"#;
        let res = extract_transcript(Cursor::new(jsonl), TranscriptFormat::Auto, |_| false).unwrap();
        assert!(res.meta.relay);
        assert!(res.chunks.is_empty());
    }

    #[test]
    fn doc_html_extraction_strips_scripts_and_tags() {
        let html = "<html><head><style>body{color:red}</style></head><body><h1>Title</h1><p>Hello &amp; world</p></body></html>";
        let chunks = extract_doc("report.html", html);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].kind, "doc");
        assert!(chunks[0].text.contains("Hello & world"));
        assert!(!chunks[0].text.contains("color:red"));
    }
}
