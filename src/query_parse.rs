//! Pure query parsing, CJK spacing/bigram expansion, RRF fusion, cosine dedup, and snippets.
//!
//! Ported from DE0CH/deyao-ai/search/lib/query.js and adapted for PostgreSQL `tsvector` + `tsquery`
//! (`simple` dictionary with CJK character spacing so 2-char Chinese words and quoted phrases match
//! accurately without requiring custom Postgres tokenizers).

use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

pub const RRF_K: f64 = 60.0;
pub const TOOL_PRIOR: f64 = 0.97;
pub const NEAR_DUP: f32 = 0.93;

const STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "did", "do", "does", "for", "from",
    "had", "has", "have", "how", "i", "in", "is", "it", "its", "my", "of", "on", "or", "our",
    "so", "that", "the", "their", "them", "then", "there", "this", "to", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "you", "your",
];

static QUOTE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#""([^"]+)""#).expect("valid"));
static ALNUM_TOK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\p{L}\p{N}]+").expect("valid"));

pub fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF   // CJK Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0x20000..=0x2EBEF
    )
}

pub fn has_cjk(s: &str) -> bool {
    s.chars().any(is_cjk)
}

/// Insert spaces around every CJK character so Postgres `simple` tsvector stores each ideograph
/// as a positioned lexeme (enabling exact CJK phrase & bigram matching).
pub fn cjk_space(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 32);
    for c in text.chars() {
        if is_cjk(c) {
            out.push(' ');
            out.push(c);
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedQuery {
    /// Quoted exact phrases as Postgres tsquery phrase expressions (e.g. `(prepay <-> recaptcha <-> failed)`).
    pub phrases: Vec<String>,
    /// Loose search terms (alphanumeric tokens + overlapping CJK bigrams) as tsquery expressions.
    pub words: Vec<String>,
    /// Human-readable terms used for snippet highlighting.
    pub highlight: Vec<String>,
}

fn to_ts_phrase(term: &str) -> Option<String> {
    let spaced = cjk_space(term).to_lowercase();
    let toks: Vec<String> = ALNUM_TOK_RE
        .find_iter(&spaced)
        .map(|m| m.as_str().replace('\'', ""))
        .filter(|t| !t.is_empty())
        .collect();
    if toks.is_empty() {
        return None;
    }
    if toks.len() == 1 {
        Some(format!("'{}'", toks[0]))
    } else {
        Some(format!(
            "({})",
            toks.iter()
                .map(|t| format!("'{t}'"))
                .collect::<Vec<_>>()
                .join(" <-> ")
        ))
    }
}

pub fn parse_query(q: &str) -> ParsedQuery {
    let mut raw_phrases = Vec::new();
    let rest = QUOTE_RE.replace_all(q, |caps: &regex::Captures<'_>| {
        raw_phrases.push(caps[1].to_string());
        " "
    });

    let raw_words: Vec<String> = rest
        .split_whitespace()
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect();

    // Split CJK runs >2 chars into overlapping bigrams for recall while keeping quoted phrases exact.
    let mut loose = Vec::new();
    for w in &raw_words {
        let chars: Vec<char> = w.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if is_cjk(chars[i]) {
                let start = i;
                while i < chars.len() && is_cjk(chars[i]) {
                    i += 1;
                }
                let run = &chars[start..i];
                if run.len() <= 2 {
                    loose.push(run.iter().collect::<String>());
                } else {
                    for j in 0..=(run.len() - 2) {
                        loose.push(run[j..j + 2].iter().collect::<String>());
                    }
                }
            } else {
                let start = i;
                while i < chars.len() && !is_cjk(chars[i]) {
                    i += 1;
                }
                loose.push(chars[start..i].iter().collect::<String>());
            }
        }
    }

    let phrases: Vec<String> = raw_phrases
        .iter()
        .filter_map(|p| to_ts_phrase(p))
        .collect();

    let mut seen_words = HashSet::new();
    let mut words = Vec::new();
    for w in &loose {
        if let Some(ts) = to_ts_phrase(w)
            && seen_words.insert(ts.clone())
        {
            words.push(ts);
        }
    }

    let mut seen_hl = HashSet::new();
    let mut highlight = Vec::new();
    for t in raw_phrases
        .iter()
        .chain(raw_words.iter())
        .chain(loose.iter())
    {
        let low = t.to_lowercase();
        if !raw_phrases.contains(t) && STOP_WORDS.contains(&low.as_str()) {
            continue;
        }
        if (t.chars().count() > 1 || has_cjk(t)) && seen_hl.insert(t.clone()) {
            highlight.push(t.clone());
        }
    }

    ParsedQuery {
        phrases,
        words,
        highlight,
    }
}

impl ParsedQuery {
    /// Strict AND query (all must phrases + all loose words).
    pub fn tsquery_all(&self) -> Option<String> {
        let mut parts = self.phrases.clone();
        parts.extend(self.words.iter().cloned());
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" & "))
        }
    }

    /// Recall OR query (all must phrases AND any loose word).
    pub fn tsquery_any(&self) -> Option<String> {
        if self.words.is_empty() {
            return if self.phrases.is_empty() {
                None
            } else {
                Some(self.phrases.join(" & "))
            };
        }
        let or_part = format!("({})", self.words.join(" | "));
        if self.phrases.is_empty() {
            Some(or_part)
        } else {
            Some(format!("({}) & {or_part}", self.phrases.join(" & ")))
        }
    }
}

/// Reciprocal-Rank Fusion of keyword and semantic candidate lists.
/// When `has_must_phrases` is true, the keyword leg acts as a hard filter.
pub fn rrf_fuse(kw: &[i64], sem: &[i64], has_must_phrases: bool) -> Vec<(i64, f64)> {
    let mut fused: HashMap<i64, f64> = HashMap::new();
    let mut kw_set = HashSet::with_capacity(kw.len());
    for (rank, &id) in kw.iter().enumerate() {
        kw_set.insert(id);
        *fused.entry(id).or_insert(0.0) += 1.0 / (RRF_K + (rank as f64) + 1.0);
    }
    for (rank, &id) in sem.iter().enumerate() {
        if has_must_phrases && !kw_set.contains(&id) {
            continue;
        }
        *fused.entry(id).or_insert(0.0) += 1.0 / (RRF_K + (rank as f64) + 1.0);
    }
    let mut ranked: Vec<(i64, f64)> = fused.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn normalize_f32(v: &[f32]) -> Vec<f32> {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm == 0.0 {
        return vec![0.0; v.len()];
    }
    v.iter().map(|x| x / norm).collect()
}

/// Remove near-duplicate ranked hits whose cosine similarity exceeds `threshold`.
pub fn dedupe_by_cosine(
    ranked: Vec<(i64, f64)>,
    vecs: &HashMap<i64, Vec<f32>>,
    threshold: f32,
) -> Vec<(i64, f64)> {
    let mut kept: Vec<(i64, f64)> = Vec::new();
    let mut kept_vecs: Vec<&[f32]> = Vec::new();
    for (id, score) in ranked {
        match vecs.get(&id) {
            Some(v) if !v.is_empty() => {
                if !kept_vecs.iter().any(|k| dot(k, v) > threshold) {
                    kept.push((id, score));
                    kept_vecs.push(v.as_slice());
                }
            }
            _ => kept.push((id, score)),
        }
    }
    kept
}

/// Extract a ~`width`-character snippet centered around the densest cluster of query terms.
pub fn build_snippet(text: &str, terms: &[String], width: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    let lower_chars: Vec<char> = text.to_lowercase().chars().collect();
    let lower_str: String = lower_chars.iter().collect();

    let mut positions: Vec<usize> = Vec::new();
    for t in terms {
        let tl = t.to_lowercase();
        if tl.is_empty() {
            continue;
        }
        let mut byte_idx = 0;
        let mut count = 0;
        while let Some(found) = lower_str[byte_idx..].find(&tl) {
            let abs_byte = byte_idx + found;
            let char_pos = lower_str[..abs_byte].chars().count();
            positions.push(char_pos);
            byte_idx = abs_byte + tl.len().max(1);
            count += 1;
            if count >= 50 {
                break;
            }
        }
    }

    if positions.is_empty() {
        return if chars.len() > width {
            format!("{}…", chars[..width].iter().collect::<String>())
        } else {
            text.to_string()
        };
    }

    positions.sort_unstable();
    let window = (width * 8) / 10;
    let mut best_pos = positions[0];
    let mut best_n = 0;
    for (i, &p) in positions.iter().enumerate() {
        let mut n = 0;
        for &q in &positions[i..] {
            if q < p + window {
                n += 1;
            } else {
                break;
            }
        }
        if n > best_n {
            best_n = n;
            best_pos = p;
        }
    }

    let start = best_pos.saturating_sub(width / 5);
    let end = (start + width).min(chars.len());
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    out.extend(&chars[start..end]);
    if end < chars.len() {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cjk_spacing_and_bigram_parsing() {
        let pq = parse_query(r#""PREPAY_RECAPTCHA_FAILED" 深圳航空 靠窗座位"#);
        assert_eq!(pq.phrases, vec!["('prepay' <-> 'recaptcha' <-> 'failed')"]);
        assert!(pq.words.contains(&"('深' <-> '圳')".to_string()));
        assert!(pq.words.contains(&"('圳' <-> '航')".to_string()));
        assert!(pq.words.contains(&"('航' <-> '空')".to_string()));
        assert!(pq.words.contains(&"('靠' <-> '窗')".to_string()));
        assert!(pq.tsquery_all().unwrap().contains("prepay"));
    }

    #[test]
    fn rrf_enforces_must_phrases() {
        let fused = rrf_fuse(&[10, 20], &[30, 20, 10], true);
        let ids: Vec<i64> = fused.into_iter().map(|(id, _)| id).collect();
        assert!(!ids.contains(&30));
        assert!(ids.contains(&10));
        assert!(ids.contains(&20));
    }

    #[test]
    fn snippet_centers_on_match() {
        let text = format!("{}TARGET_TOKEN{}", "a".repeat(500), "b".repeat(500));
        let sn = build_snippet(&text, &["TARGET_TOKEN".to_string()], 120);
        assert!(sn.contains("TARGET_TOKEN"));
        assert!(sn.starts_with('…'));
        assert!(sn.ends_with('…'));
    }
}
