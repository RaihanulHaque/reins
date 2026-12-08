//! Universal Canonical Intermediate Representation (IR) for coding-agent trajectories.
//!
//! "Store Once, Export Many": every harness connector normalizes raw logs into these
//! strongly-typed records, and every ML exporter (SFT, DPO, GRPO/Harbor, Universal JSONL)
//! transforms from this single schema.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

/// Schema version for forward-compatible migrations and exports.
pub const IR_SCHEMA_VERSION: u32 = 1;

/// Which coding harness produced the log.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarnessKind {
    ClaudeCode,
    Antigravity,
    OpenCode,
    Pi,
    Codex,
    Custom(String),
}

impl HarnessKind {
    pub fn as_str(&self) -> &str {
        match self {
            Self::ClaudeCode => "claude_code",
            Self::Antigravity => "antigravity",
            Self::OpenCode => "opencode",
            Self::Pi => "pi",
            Self::Codex => "codex",
            Self::Custom(s) => s.as_str(),
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "claude_code" | "claude-code" => Self::ClaudeCode,
            "antigravity" => Self::Antigravity,
            "opencode" | "open_code" => Self::OpenCode,
            "pi" => Self::Pi,
            "codex" => Self::Codex,
            other => Self::Custom(other.to_string()),
        }
    }
}

/// Underlying model provider (distinct from the harness!).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    Anthropic,
    Google,
    OpenAi,
    DeepSeek,
    OpenWeight,
    Unknown,
    Custom(String),
}

impl ProviderKind {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Anthropic => "anthropic",
            Self::Google => "google",
            Self::OpenAi => "openai",
            Self::DeepSeek => "deepseek",
            Self::OpenWeight => "open_weight",
            Self::Unknown => "unknown",
            Self::Custom(s) => s.as_str(),
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "anthropic" => Self::Anthropic,
            "google" => Self::Google,
            "openai" => Self::OpenAi,
            "deepseek" => Self::DeepSeek,
            "open_weight" => Self::OpenWeight,
            "unknown" => Self::Unknown,
            other => Self::Custom(other.to_string()),
        }
    }

    /// Infer provider from a model ID or explicit provider string.
    pub fn infer(provider_hint: Option<&str>, model_hint: Option<&str>) -> Self {
        if let Some(p) = provider_hint {
            let low = p.to_lowercase();
            if low.contains("anthropic") || low.contains("claude") {
                return Self::Anthropic;
            }
            if low.contains("google") || low.contains("gemini") {
                return Self::Google;
            }
            if low.contains("openai") {
                return Self::OpenAi;
            }
            if low.contains("deepseek") {
                return Self::DeepSeek;
            }
            if low.contains("ollama")
                || low.contains("vllm")
                || low.contains("local")
                || low.contains("huggingface")
            {
                return Self::OpenWeight;
            }
        }
        if let Some(m) = model_hint {
            let low = m.to_lowercase();
            if low.contains("claude") {
                return Self::Anthropic;
            }
            if low.contains("gemini") || low.contains("gemma") {
                return if low.contains("gemma") {
                    Self::OpenWeight
                } else {
                    Self::Google
                };
            }
            if low.contains("gpt-") || low.starts_with("o1") || low.starts_with("o3") || low.starts_with("o4") {
                return Self::OpenAi;
            }
            if low.contains("deepseek") {
                return Self::DeepSeek;
            }
            if low.contains("qwen")
                || low.contains("llama")
                || low.contains("glm")
                || low.contains("minimax")
                || low.contains("inkling")
                || low.contains("mistral")
                || low.contains("lfm")
            {
                return Self::OpenWeight;
            }
        }
        if let Some(p) = provider_hint.filter(|s| !s.is_empty()) {
            return Self::Custom(p.to_string());
        }
        Self::Unknown
    }
}

/// Governs safe downstream usage (helps prevent accidental ToS violations during export).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingPolicy {
    /// Open-weight or user-owned outputs: safe for SFT, DPO, and GRPO.
    OpenTraining,
    /// Proprietary provider outputs (e.g., Anthropic/Google/OpenAI):
    /// by default, allowed for analytics/evals and Harbor task extraction (prompts + tests),
    /// but excluded from direct completion-distillation SFT/DPO unless explicitly overridden.
    TaskAndEvalOnly,
}

impl TrainingPolicy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::OpenTraining => "open_training",
            Self::TaskAndEvalOnly => "task_and_eval_only",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "open_training" => Self::OpenTraining,
            _ => Self::TaskAndEvalOnly,
        }
    }

    pub fn for_provider(provider: &ProviderKind) -> Self {
        match provider {
            ProviderKind::OpenWeight | ProviderKind::DeepSeek => Self::OpenTraining,
            _ => Self::TaskAndEvalOnly,
        }
    }
}

/// Cross-harness normalized action category for tool calls.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalToolKind {
    FileRead,
    FileWrite,
    FileEdit,
    ShellExec,
    Search,
    Web,
    Planning,
    Subagent,
    Other,
}

impl CanonicalToolKind {
    pub fn classify(tool_name: &str) -> Self {
        let low = tool_name.to_lowercase();
        if low.contains("bash") || low.contains("command") || low.contains("shell") || low.contains("exec") {
            Self::ShellExec
        } else if low == "read" || low.contains("read_file") || low.contains("view_file") || low.contains("cat") {
            Self::FileRead
        } else if low == "edit" || low.contains("edit_file") || low.contains("replace") || low.contains("patch") {
            Self::FileEdit
        } else if low == "write" || low.contains("write_file") || low.contains("create_file") {
            Self::FileWrite
        } else if low.contains("grep") || low.contains("glob") || low.contains("find") || low.contains("list_dir") {
            Self::Search
        } else if low.contains("web") || low.contains("fetch") || low.contains("browser") {
            Self::Web
        } else if low.contains("plan") || low.contains("todo") || low.contains("focus") || low.contains("steps") {
            Self::Planning
        } else if low.contains("agent") || low.contains("subagent") || low.contains("task") {
            Self::Subagent
        } else {
            Self::Other
        }
    }
}

/// Token usage counters for a step or session.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
}

/// Top-level session metadata stored in the universal database.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub schema_version: u32,
    pub session_id: String,
    pub native_session_id: String,
    pub harness: HarnessKind,
    pub provider: ProviderKind,
    pub model: Option<String>,
    pub training_policy: TrainingPolicy,
    pub workspace_path: Option<String>,
    pub git_branch: Option<String>,
    pub git_head_start: Option<String>,
    pub source_uri: String,
    pub started_at: Option<String>,
    pub updated_at: Option<String>,
    pub title: Option<String>,
}

/// Typed event inside a coding-agent trajectory.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EventPayload {
    System {
        content: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tools_schema: Option<Value>,
    },
    User {
        content: String,
    },
    Thinking {
        content: String,
    },
    Assistant {
        content: String,
    },
    ToolCall {
        call_id: Option<String>,
        tool_name: String,
        canonical_kind: CanonicalToolKind,
        arguments: Value,
    },
    ToolResult {
        call_id: Option<String>,
        tool_name: Option<String>,
        output: String,
        is_error: bool,
        exit_code: Option<i32>,
    },
    Compaction {
        summary: Option<String>,
    },
}

/// One ordered event inside a session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryEvent {
    /// Deterministic ID for idempotent upserts.
    pub event_id: String,
    pub session_id: String,
    pub seq: i64,
    pub timestamp: Option<String>,
    pub model: Option<String>,
    pub provider: Option<ProviderKind>,
    pub payload: EventPayload,
    pub usage: Option<TokenUsage>,
    pub is_sidechain: bool,
    pub redacted: bool,
}

/// Quality & outcome annotations computed by the sanitizer/curator.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionSignals {
    pub session_id: String,
    pub total_events: usize,
    pub user_turns: usize,
    pub assistant_turns: usize,
    pub tool_calls: usize,
    pub tool_errors: usize,
    pub compactions: usize,
    pub user_corrections: usize,
    pub secrets_redacted: usize,
    pub has_test_pass: bool,
    pub has_test_fail: bool,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_reasoning_tokens: u64,
    #[serde(default)]
    pub total_cache_read_tokens: u64,
    #[serde(default)]
    pub total_cache_write_tokens: u64,
    pub quality_score: f32,
}

/// Human-in-the-loop curation status stored per session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CurationStatus {
    #[default]
    Unreviewed,
    Approved,
    Rejected,
}

impl CurationStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Unreviewed => "unreviewed",
            Self::Approved => "approved",
            Self::Rejected => "rejected",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "approved" => Self::Approved,
            "rejected" => Self::Rejected,
            _ => Self::Unreviewed,
        }
    }
}

/// Optional human curation record (approve/reject, custom tags, notes).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionCuration {
    pub session_id: String,
    pub status: CurationStatus,
    pub tags: Vec<String>,
    pub notes: String,
    pub updated_at: Option<String>,
}

/// Complete hydrated session (metadata + ordered events + quality signals + curation).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullSession {
    pub session: SessionRecord,
    pub events: Vec<TrajectoryEvent>,
    pub signals: Option<SessionSignals>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curation: Option<SessionCuration>,
}

/// Cursor persisted per source file / SQLite table so sync & watch never re-parse old bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceCursor {
    pub source_uri: String,
    pub harness: HarnessKind,
    /// For JSONL files: byte offset. For SQLite tables: last ingested rowid / timestamp.
    pub offset: u64,
    pub last_size: u64,
    pub updated_at: String,
}

/// Output batch returned by a connector sync pass for a single source.
#[derive(Debug, Clone, Default)]
pub struct IngestBatch {
    pub sessions: Vec<SessionRecord>,
    pub events: Vec<TrajectoryEvent>,
    pub new_offset: u64,
    pub new_size: u64,
}

/// Trait implemented by every harness connector (Claude Code, Antigravity, OpenCode, etc.).
pub trait Connector: Send + Sync {
    fn harness(&self) -> HarnessKind;

    /// Directories to watch in real-time (`reins watch`).
    fn watch_roots(&self) -> Vec<PathBuf>;

    /// Discover all local source URIs (log files or DB paths) for historical backfill.
    fn discover_sources(&self) -> anyhow::Result<Vec<PathBuf>>;

    /// Incrementally parse new data starting from `cursor` (or from 0 if `None`).
    fn ingest_source(
        &self,
        source_path: &std::path::Path,
        cursor: Option<&SourceCursor>,
    ) -> anyhow::Result<IngestBatch>;
}

/// Deterministic SHA-256 hex ID helper.
pub fn stable_id(parts: &[&str]) -> String {
    let mut hasher = Sha256::new();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            hasher.update(b"\x1f");
        }
        hasher.update(part.as_bytes());
    }
    hex::encode(&hasher.finalize()[..16])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_inference_and_policies() {
        assert_eq!(
            ProviderKind::infer(Some("anthropic"), Some("claude-opus-5-5")),
            ProviderKind::Anthropic
        );
        assert_eq!(
            ProviderKind::infer(Some("google"), Some("gemini-4-neon-high")),
            ProviderKind::Google
        );
        assert_eq!(
            ProviderKind::infer(None, Some("gemma-3-27b")),
            ProviderKind::OpenWeight
        );
        assert_eq!(
            ProviderKind::infer(Some("opencode"), Some("deepseek-v4.1-flash-free")),
            ProviderKind::DeepSeek
        );
        assert_eq!(
            ProviderKind::infer(None, Some("qwen4-35b-a3b")),
            ProviderKind::OpenWeight
        );
        assert_eq!(
            ProviderKind::infer(None, Some("gpt-5")),
            ProviderKind::OpenAi
        );

        assert_eq!(
            TrainingPolicy::for_provider(&ProviderKind::OpenWeight),
            TrainingPolicy::OpenTraining
        );
        assert_eq!(
            TrainingPolicy::for_provider(&ProviderKind::DeepSeek),
            TrainingPolicy::OpenTraining
        );
        assert_eq!(
            TrainingPolicy::for_provider(&ProviderKind::Anthropic),
            TrainingPolicy::TaskAndEvalOnly
        );
        assert_eq!(
            TrainingPolicy::for_provider(&ProviderKind::Google),
            TrainingPolicy::TaskAndEvalOnly
        );
    }

    #[test]
    fn canonical_tool_classification() {
        assert_eq!(CanonicalToolKind::classify("Bash"), CanonicalToolKind::ShellExec);
        assert_eq!(
            CanonicalToolKind::classify("run_command"),
            CanonicalToolKind::ShellExec
        );
        assert_eq!(CanonicalToolKind::classify("Read"), CanonicalToolKind::FileRead);
        assert_eq!(
            CanonicalToolKind::classify("read_file"),
            CanonicalToolKind::FileRead
        );
        assert_eq!(CanonicalToolKind::classify("Edit"), CanonicalToolKind::FileEdit);
        assert_eq!(
            CanonicalToolKind::classify("edit_file"),
            CanonicalToolKind::FileEdit
        );
        assert_eq!(
            CanonicalToolKind::classify("write_file"),
            CanonicalToolKind::FileWrite
        );
        assert_eq!(
            CanonicalToolKind::classify("search_web"),
            CanonicalToolKind::Web
        );
        assert_eq!(
            CanonicalToolKind::classify("update_steps"),
            CanonicalToolKind::Planning
        );
        assert_eq!(
            CanonicalToolKind::classify("invoke_subagent"),
            CanonicalToolKind::Subagent
        );
    }

    #[test]
    fn stable_id_is_deterministic_and_delimited() {
        let a = stable_id(&["ab", "c"]);
        let b = stable_id(&["a", "bc"]);
        assert_ne!(a, b);
        assert_eq!(a, stable_id(&["ab", "c"]));
        assert_eq!(a.len(), 32);
    }
}
