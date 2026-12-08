//! Secret/PII redaction and trajectory signal/quality scoring.

use regex::Regex;
use serde_json::Value;
use std::sync::OnceLock;
use reins_core::{EventPayload, SessionRecord, SessionSignals, TrajectoryEvent};

struct RedactionRule {
    regex: Regex,
    replacement: &'static str,
}

fn rules() -> &'static Vec<RedactionRule> {
    static RULES: OnceLock<Vec<RedactionRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            RedactionRule {
                regex: Regex::new(
                    r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
                )
                .unwrap(),
                replacement: "[REDACTED:PRIVATE_KEY]",
            },
            RedactionRule {
                regex: Regex::new(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b").unwrap(),
                replacement: "[REDACTED:ANTHROPIC_KEY]",
            },
            RedactionRule {
                regex: Regex::new(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{24,}\b").unwrap(),
                replacement: "[REDACTED:API_KEY]",
            },
            RedactionRule {
                regex: Regex::new(r"\bAIza[0-9A-Za-z_-]{30,}\b").unwrap(),
                replacement: "[REDACTED:GOOGLE_API_KEY]",
            },
            RedactionRule {
                regex: Regex::new(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b").unwrap(),
                replacement: "[REDACTED:GITHUB_TOKEN]",
            },
            RedactionRule {
                regex: Regex::new(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b").unwrap(),
                replacement: "[REDACTED:GITHUB_PAT]",
            },
            RedactionRule {
                regex: Regex::new(r"\bhf_[A-Za-z0-9]{20,}\b").unwrap(),
                replacement: "[REDACTED:HF_TOKEN]",
            },
            RedactionRule {
                regex: Regex::new(r"\bAKIA[0-9A-Z]{16}\b").unwrap(),
                replacement: "[REDACTED:AWS_ACCESS_KEY]",
            },
            RedactionRule {
                regex: Regex::new(r"\bxox[baprs]-[A-Za-z0-9-]{15,}\b").unwrap(),
                replacement: "[REDACTED:SLACK_TOKEN]",
            },
            RedactionRule {
                regex: Regex::new(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{20,}").unwrap(),
                replacement: "${1}[REDACTED:BEARER_TOKEN]",
            },
            RedactionRule {
                regex: Regex::new(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
                    .unwrap(),
                replacement: "[REDACTED:JWT]",
            },
            RedactionRule {
                regex: Regex::new(
                    r##"(?im)^(\s*(?:export\s+)?[A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY)[A-Z0-9_]*\s*=\s*['"]?)([^\s'"#]{8,})(['"]?)"##,
                )
                .unwrap(),
                replacement: "${1}[REDACTED:ENV_SECRET]${3}",
            },
        ]
    })
}

pub struct Redactor {
    home_prefix: Option<String>,
}

impl Default for Redactor {
    fn default() -> Self {
        let home_prefix = dirs::home_dir().map(|p| p.to_string_lossy().to_string());
        Self { home_prefix }
    }
}

impl Redactor {
    pub fn with_home_prefix(home_prefix: Option<String>) -> Self {
        Self { home_prefix }
    }

    /// Scrub secrets and anonymize the local home directory prefix.
    /// Returns `(sanitized_string, secret_matches_count)`.
    pub fn redact_str(&self, input: &str) -> (String, usize) {
        let mut current = input.to_string();
        let mut count = 0usize;

        for rule in rules() {
            let matches = rule.regex.find_iter(&current).count();
            if matches > 0 {
                count += matches;
                current = rule
                    .regex
                    .replace_all(&current, rule.replacement)
                    .into_owned();
            }
        }

        if let Some(home) = &self.home_prefix {
            if !home.is_empty() && home != "/" && current.contains(home.as_str()) {
                current = current.replace(home.as_str(), "/home/user");
            }
        }

        (current, count)
    }

    pub fn redact_value(&self, val: &mut Value) -> usize {
        match val {
            Value::String(s) => {
                let (clean, c) = self.redact_str(s);
                *s = clean;
                c
            }
            Value::Array(arr) => arr.iter_mut().map(|v| self.redact_value(v)).sum(),
            Value::Object(map) => map.values_mut().map(|v| self.redact_value(v)).sum(),
            _ => 0,
        }
    }

    pub fn redact_session(&self, session: &mut SessionRecord) {
        if let Some(ws) = &session.workspace_path {
            let (clean, _) = self.redact_str(ws);
            session.workspace_path = Some(clean);
        }
        if let Some(title) = &session.title {
            let (clean, _) = self.redact_str(title);
            session.title = Some(clean);
        }
    }

    /// Redact an event in-place and return the number of secrets scrubbed.
    pub fn redact_event(&self, ev: &mut TrajectoryEvent) -> usize {
        let count = match &mut ev.payload {
            EventPayload::System {
                content,
                tools_schema,
            } => {
                let (clean, mut c) = self.redact_str(content);
                *content = clean;
                if let Some(ts) = tools_schema {
                    c += self.redact_value(ts);
                }
                c
            }
            EventPayload::User { content }
            | EventPayload::Thinking { content }
            | EventPayload::Assistant { content } => {
                let (clean, c) = self.redact_str(content);
                *content = clean;
                c
            }
            EventPayload::ToolCall { arguments, .. } => self.redact_value(arguments),
            EventPayload::ToolResult { output, .. } => {
                let (clean, c) = self.redact_str(output);
                *output = clean;
                c
            }
            EventPayload::Compaction { summary } => {
                if let Some(s) = summary {
                    let (clean, c) = self.redact_str(s);
                    *s = clean;
                    c
                } else {
                    0
                }
            }
        };
        ev.redacted = true;
        count
    }
}

/// Compute trajectory quality and outcome signals from a session's ordered events.
pub fn score_session(
    session_id: &str,
    events: &[TrajectoryEvent],
    secrets_redacted: usize,
) -> SessionSignals {
    let mut sig = SessionSignals {
        session_id: session_id.to_string(),
        total_events: events.len(),
        secrets_redacted,
        ..Default::default()
    };

    for (idx, ev) in events.iter().enumerate() {
        if let Some(u) = &ev.usage {
            sig.total_input_tokens += u.input_tokens;
            sig.total_output_tokens += u.output_tokens;
            sig.total_reasoning_tokens += u.reasoning_tokens;
            sig.total_cache_read_tokens += u.cache_read_tokens;
            sig.total_cache_write_tokens += u.cache_write_tokens;
        }
        match &ev.payload {
            EventPayload::User { content } => {
                sig.user_turns += 1;
                if idx > 0 && looks_like_correction(content) {
                    sig.user_corrections += 1;
                }
            }
            EventPayload::Assistant { .. } => {
                sig.assistant_turns += 1;
            }
            EventPayload::ToolCall { .. } => {
                sig.tool_calls += 1;
            }
            EventPayload::ToolResult {
                output,
                is_error,
                exit_code,
                ..
            } => {
                if *is_error || exit_code.map(|c| c != 0).unwrap_or(false) {
                    sig.tool_errors += 1;
                }
                let low = output.to_lowercase();
                if low.contains("test result: ok")
                    || low.contains(" passed")
                    || low.contains("tests passed")
                    || low.contains("ok\t")
                {
                    sig.has_test_pass = true;
                }
                if low.contains("test result: failed")
                    || low.contains("assertionerror")
                    || low.contains(" failed,")
                    || low.contains("fail\t")
                {
                    sig.has_test_fail = true;
                }
            }
            EventPayload::Compaction { .. } => {
                sig.compactions += 1;
            }
            _ => {}
        }
    }

    // Heuristic 0.0..=1.0 quality score for dataset curation:
    // rewards substantive multi-turn tool-using trajectories with verified passes and low error rates.
    let mut score: f32 = 0.50;
    if sig.user_turns == 0 || sig.assistant_turns == 0 {
        score = 0.10;
    } else {
        if sig.tool_calls >= 2 {
            score += 0.15;
        }
        if sig.has_test_pass {
            score += 0.25;
        }
        if sig.tool_calls > 0 {
            let err_rate = sig.tool_errors as f32 / sig.tool_calls as f32;
            score -= (err_rate * 0.35).min(0.35);
        }
        if sig.compactions > 0 {
            score -= (sig.compactions as f32 * 0.08).min(0.20);
        }
        if sig.user_corrections > 0 {
            score -= (sig.user_corrections as f32 * 0.05).min(0.15);
        }
    }
    sig.quality_score = score.clamp(0.0, 1.0);
    sig
}

pub fn looks_like_correction(text: &str) -> bool {
    let low = text.trim().to_lowercase();
    let prefixes = [
        "no,",
        "no ",
        "nope",
        "wrong",
        "undo",
        "revert",
        "stop",
        "don't ",
        "do not ",
        "that broke",
        "that failed",
        "actually,",
        "instead,",
        "you missed",
        "still failing",
        "still broken",
    ];
    prefixes.iter().any(|p| low.starts_with(p))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use reins_core::{CanonicalToolKind, TokenUsage};

    #[test]
    fn redacts_all_secret_categories_and_home_path() {
        let r = Redactor::with_home_prefix(Some("/home/alice".into()));
        let samples = [
            ("sk-ant-api03-abcdefghijklmnopqrstuvwxyz12345", "[REDACTED:ANTHROPIC_KEY]"),
            ("sk-proj-abcdefghijklmnopqrstuvwxyz123456", "[REDACTED:API_KEY]"),
            ("AIzaSyD1234567890abcdefghijklmnopqrstuv", "[REDACTED:GOOGLE_API_KEY]"),
            ("ghp_1234567890abcdefghij1234567890", "[REDACTED:GITHUB_TOKEN]"),
            ("hf_abcdefghijklmnopqrstuvwxyz123456", "[REDACTED:HF_TOKEN]"),
            ("AKIAIOSFODNN7EXAMPLE", "[REDACTED:AWS_ACCESS_KEY]"),
            ("Authorization: Bearer abcdefghijklmnopqrstuvwxyz12345", "[REDACTED:BEARER_TOKEN]"),
            ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U", "[REDACTED:JWT]"),
            ("-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\n-----END RSA PRIVATE KEY-----", "[REDACTED:PRIVATE_KEY]"),
            ("DB_PASSWORD=supersecretpassword123", "[REDACTED:ENV_SECRET]"),
        ];

        for (raw, expected) in samples {
            let (clean, count) = r.redact_str(raw);
            assert!(count >= 1, "expected redaction for: {}", raw);
            assert!(
                clean.contains(expected),
                "expected `{}` in `{}`",
                expected,
                clean
            );
        }

        let (path_clean, _) = r.redact_str("opened /home/alice/Code/secret-app/main.rs");
        assert_eq!(path_clean, "opened /home/user/Code/secret-app/main.rs");
    }

    #[test]
    fn redacts_nested_tool_call_arguments() {
        let r = Redactor::with_home_prefix(Some("/home/alice".into()));
        let mut ev = TrajectoryEvent {
            event_id: "e1".into(),
            session_id: "s1".into(),
            seq: 1,
            timestamp: None,
            model: None,
            provider: None,
            payload: EventPayload::ToolCall {
                call_id: Some("c1".into()),
                tool_name: "Bash".into(),
                canonical_kind: CanonicalToolKind::ShellExec,
                arguments: json!({
                    "command": "curl -H 'Authorization: Bearer super_secret_token_9876543210' /home/alice/x"
                }),
            },
            usage: None,
            is_sidechain: false,
            redacted: false,
        };
        let count = r.redact_event(&mut ev);
        assert!(count >= 1);
        assert!(ev.redacted);
        let serialized = serde_json::to_string(&ev.payload).unwrap();
        assert!(!serialized.contains("super_secret_token"));
        assert!(!serialized.contains("/home/alice"));
        assert!(serialized.contains("/home/user"));
    }

    #[test]
    fn scores_verified_vs_noisy_sessions() {
        let good_events = vec![
            TrajectoryEvent {
                event_id: "1".into(),
                session_id: "s1".into(),
                seq: 1,
                timestamp: None,
                model: None,
                provider: None,
                payload: EventPayload::User { content: "Fix bug".into() },
                usage: None,
                is_sidechain: false,
                redacted: true,
            },
            TrajectoryEvent {
                event_id: "2".into(),
                session_id: "s1".into(),
                seq: 2,
                timestamp: None,
                model: None,
                provider: None,
                payload: EventPayload::ToolCall {
                    call_id: Some("c1".into()),
                    tool_name: "edit_file".into(),
                    canonical_kind: CanonicalToolKind::FileEdit,
                    arguments: json!({}),
                },
                usage: Some(TokenUsage { input_tokens: 100, output_tokens: 50, ..Default::default() }),
                is_sidechain: false,
                redacted: true,
            },
            TrajectoryEvent {
                event_id: "3".into(),
                session_id: "s1".into(),
                seq: 3,
                timestamp: None,
                model: None,
                provider: None,
                payload: EventPayload::ToolCall {
                    call_id: Some("c2".into()),
                    tool_name: "run_command".into(),
                    canonical_kind: CanonicalToolKind::ShellExec,
                    arguments: json!({"command": "cargo test"}),
                },
                usage: None,
                is_sidechain: false,
                redacted: true,
            },
            TrajectoryEvent {
                event_id: "4".into(),
                session_id: "s1".into(),
                seq: 4,
                timestamp: None,
                model: None,
                provider: None,
                payload: EventPayload::ToolResult {
                    call_id: Some("c2".into()),
                    tool_name: Some("run_command".into()),
                    output: "test result: ok. 12 passed; 0 failed".into(),
                    is_error: false,
                    exit_code: Some(0),
                },
                usage: None,
                is_sidechain: false,
                redacted: true,
            },
            TrajectoryEvent {
                event_id: "5".into(),
                session_id: "s1".into(),
                seq: 5,
                timestamp: None,
                model: None,
                provider: None,
                payload: EventPayload::Assistant { content: "Done!".into() },
                usage: None,
                is_sidechain: false,
                redacted: true,
            },
        ];

        let good_sig = score_session("s1", &good_events, 0);
        assert!(good_sig.has_test_pass);
        assert_eq!(good_sig.tool_errors, 0);
        assert!(good_sig.quality_score >= 0.85);

        assert!(looks_like_correction("No, undo that change"));
        assert!(looks_like_correction("Actually, use HashMap instead"));
        assert!(!looks_like_correction("Great, now add documentation"));
    }
}
