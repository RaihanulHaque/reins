//! Connector for Claude Code JSONL transcripts (`~/.claude/projects/**/*.jsonl`).

use crate::jsonl::read_new_lines;
use anyhow::Result;
use serde_json::Value;
use std::path::{Path, PathBuf};
use reins_core::{
    CanonicalToolKind, Connector, EventPayload, HarnessKind, IR_SCHEMA_VERSION, IngestBatch,
    ProviderKind, SessionRecord, SourceCursor, TokenUsage, TrainingPolicy, TrajectoryEvent,
    stable_id,
};
use walkdir::WalkDir;

pub struct ClaudeCodeConnector {
    root: PathBuf,
}

impl ClaudeCodeConnector {
    pub fn default_home() -> Self {
        let root = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".claude")
            .join("projects");
        Self { root }
    }

    pub fn with_root(root: PathBuf) -> Self {
        Self { root }
    }
}

impl Connector for ClaudeCodeConnector {
    fn harness(&self) -> HarnessKind {
        HarnessKind::ClaudeCode
    }

    fn watch_roots(&self) -> Vec<PathBuf> {
        if self.root.exists() {
            vec![self.root.clone()]
        } else {
            Vec::new()
        }
    }

    fn discover_sources(&self) -> Result<Vec<PathBuf>> {
        if !self.root.exists() {
            return Ok(Vec::new());
        }
        let mut files = Vec::new();
        for entry in WalkDir::new(&self.root).into_iter().filter_map(|e| e.ok()) {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("jsonl") {
                files.push(p.to_path_buf());
            }
        }
        files.sort();
        Ok(files)
    }

    fn ingest_source(
        &self,
        source_path: &Path,
        cursor: Option<&SourceCursor>,
    ) -> Result<IngestBatch> {
        let start_offset = cursor.map(|c| c.offset).unwrap_or(0);
        let read = read_new_lines(source_path, start_offset)?;
        if read.lines.is_empty() {
            return Ok(IngestBatch {
                sessions: Vec::new(),
                events: Vec::new(),
                new_offset: read.new_offset,
                new_size: read.file_size,
            });
        }

        let source_uri = source_path.to_string_lossy().to_string();
        let file_stem = source_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");

        let mut native_session_id = file_stem.to_string();
        let mut model: Option<String> = None;
        let mut cwd: Option<String> = None;
        let mut git_branch: Option<String> = None;
        let mut started_at: Option<String> = None;
        let mut updated_at: Option<String> = None;
        let mut title: Option<String> = None;
        let mut events: Vec<TrajectoryEvent> = Vec::new();

        for (line_offset, raw) in &read.lines {
            let Ok(rec) = serde_json::from_str::<Value>(raw) else {
                continue;
            };
            let Some(obj) = rec.as_object() else {
                continue;
            };

            if let Some(sid) = obj.get("sessionId").and_then(|v| v.as_str()) {
                if !sid.is_empty() {
                    native_session_id = sid.to_string();
                }
            }
            if cwd.is_none() {
                cwd = obj.get("cwd").and_then(|v| v.as_str()).map(String::from);
            }
            if git_branch.is_none() {
                git_branch = obj
                    .get("gitBranch")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(String::from);
            }
            let ts = obj
                .get("timestamp")
                .and_then(|v| v.as_str())
                .map(String::from);
            if started_at.is_none() && ts.is_some() {
                started_at = ts.clone();
            }
            if ts.is_some() {
                updated_at = ts.clone();
            }

            let session_id = stable_id(&["claude_code", &native_session_id]);
            let is_sidechain = obj
                .get("isSidechain")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let rec_uuid = obj
                .get("uuid")
                .and_then(|v| v.as_str())
                .map(String::from)
                .unwrap_or_else(|| format!("off:{}", line_offset));

            let rec_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match rec_type {
                "custom-title" => {
                    if let Some(t) = obj
                        .get("customTitle")
                        .or_else(|| obj.get("title"))
                        .and_then(|v| v.as_str())
                    {
                        title = Some(t.to_string());
                    }
                }
                "api-request-shape" => {
                    if let Some(shape) = obj.get("shape").and_then(|v| v.as_object()) {
                        let sys_text = shape
                            .get("system")
                            .map(flatten_text_value)
                            .unwrap_or_default();
                        let tools_schema = shape.get("tools").cloned();
                        if !sys_text.is_empty() || tools_schema.is_some() {
                            events.push(TrajectoryEvent {
                                event_id: stable_id(&[&session_id, &rec_uuid, "sys_shape"]),
                                session_id: session_id.clone(),
                                seq: (*line_offset as i64) * 100,
                                timestamp: ts.clone(),
                                model: None,
                                provider: None,
                                payload: EventPayload::System {
                                    content: sys_text,
                                    tools_schema,
                                },
                                usage: None,
                                is_sidechain,
                                redacted: false,
                            });
                        }
                    }
                }
                "user" => {
                    if let Some(msg) = obj.get("message").and_then(|v| v.as_object()) {
                        parse_user_content(
                            &session_id,
                            &rec_uuid,
                            *line_offset,
                            &ts,
                            is_sidechain,
                            msg.get("content"),
                            &mut events,
                        );
                    }
                }
                "assistant" => {
                    if let Some(msg) = obj.get("message").and_then(|v| v.as_object()) {
                        let rec_model = msg
                            .get("model")
                            .and_then(|v| v.as_str())
                            .filter(|m| *m != "<synthetic>")
                            .map(String::from);
                        if rec_model.is_some() {
                            model = rec_model.clone();
                        }
                        let rec_provider = Some(ProviderKind::infer(
                            Some("anthropic"),
                            rec_model.as_deref(),
                        ));
                        let usage = msg.get("usage").and_then(parse_claude_usage);

                        if let Some(blocks) = msg.get("content").and_then(|v| v.as_array()) {
                            for (idx, blk) in blocks.iter().enumerate() {
                                let Some(bobj) = blk.as_object() else {
                                    continue;
                                };
                                let btype = bobj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                                let seq = (*line_offset as i64) * 100 + idx as i64;
                                let ev_usage = if idx == 0 { usage.clone() } else { None };
                                match btype {
                                    "thinking" => {
                                        let text = bobj
                                            .get("thinking")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("")
                                            .to_string();
                                        if !text.is_empty() {
                                            events.push(TrajectoryEvent {
                                                event_id: stable_id(&[
                                                    &session_id,
                                                    &rec_uuid,
                                                    &idx.to_string(),
                                                    "thinking",
                                                ]),
                                                session_id: session_id.clone(),
                                                seq,
                                                timestamp: ts.clone(),
                                                model: rec_model.clone(),
                                                provider: rec_provider.clone(),
                                                payload: EventPayload::Thinking { content: text },
                                                usage: ev_usage,
                                                is_sidechain,
                                                redacted: false,
                                            });
                                        }
                                    }
                                    "text" => {
                                        let text = bobj
                                            .get("text")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("")
                                            .to_string();
                                        if !text.is_empty() {
                                            events.push(TrajectoryEvent {
                                                event_id: stable_id(&[
                                                    &session_id,
                                                    &rec_uuid,
                                                    &idx.to_string(),
                                                    "text",
                                                ]),
                                                session_id: session_id.clone(),
                                                seq,
                                                timestamp: ts.clone(),
                                                model: rec_model.clone(),
                                                provider: rec_provider.clone(),
                                                payload: EventPayload::Assistant { content: text },
                                                usage: ev_usage,
                                                is_sidechain,
                                                redacted: false,
                                            });
                                        }
                                    }
                                    "tool_use" => {
                                        let name = bobj
                                            .get("name")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("unknown")
                                            .to_string();
                                        let call_id = bobj
                                            .get("id")
                                            .and_then(|v| v.as_str())
                                            .map(String::from);
                                        let arguments =
                                            bobj.get("input").cloned().unwrap_or(Value::Null);
                                        events.push(TrajectoryEvent {
                                            event_id: stable_id(&[
                                                &session_id,
                                                &rec_uuid,
                                                &idx.to_string(),
                                                "tool_use",
                                            ]),
                                            session_id: session_id.clone(),
                                            seq,
                                            timestamp: ts.clone(),
                                            model: rec_model.clone(),
                                            provider: rec_provider.clone(),
                                            payload: EventPayload::ToolCall {
                                                call_id,
                                                canonical_kind: CanonicalToolKind::classify(&name),
                                                tool_name: name,
                                                arguments,
                                            },
                                            usage: ev_usage,
                                            is_sidechain,
                                            redacted: false,
                                        });
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                "system" => {
                    let subtype = obj.get("subtype").and_then(|v| v.as_str()).unwrap_or("");
                    if subtype.contains("compact") {
                        events.push(TrajectoryEvent {
                            event_id: stable_id(&[&session_id, &rec_uuid, "compact"]),
                            session_id: session_id.clone(),
                            seq: (*line_offset as i64) * 100,
                            timestamp: ts.clone(),
                            model: None,
                            provider: None,
                            payload: EventPayload::Compaction {
                                summary: obj
                                    .get("content")
                                    .and_then(|v| v.as_str())
                                    .map(String::from),
                            },
                            usage: None,
                            is_sidechain,
                            redacted: false,
                        });
                    }
                }
                _ => {}
            }
        }

        let session_id = stable_id(&["claude_code", &native_session_id]);
        let provider = ProviderKind::infer(Some("anthropic"), model.as_deref());
        let policy = TrainingPolicy::for_provider(&provider);
        let session = SessionRecord {
            schema_version: IR_SCHEMA_VERSION,
            session_id,
            native_session_id,
            harness: HarnessKind::ClaudeCode,
            provider,
            model,
            training_policy: policy,
            workspace_path: cwd,
            git_branch,
            git_head_start: None,
            source_uri,
            started_at,
            updated_at,
            title,
        };

        Ok(IngestBatch {
            sessions: if events.is_empty() && start_offset > 0 {
                Vec::new()
            } else {
                vec![session]
            },
            events,
            new_offset: read.new_offset,
            new_size: read.file_size,
        })
    }
}

fn parse_user_content(
    session_id: &str,
    rec_uuid: &str,
    line_offset: u64,
    ts: &Option<String>,
    is_sidechain: bool,
    content: Option<&Value>,
    out: &mut Vec<TrajectoryEvent>,
) {
    match content {
        Some(Value::String(s)) => {
            if !s.trim().is_empty() {
                out.push(TrajectoryEvent {
                    event_id: stable_id(&[session_id, rec_uuid, "user"]),
                    session_id: session_id.to_string(),
                    seq: (line_offset as i64) * 100,
                    timestamp: ts.clone(),
                    model: None,
                    provider: None,
                    payload: EventPayload::User { content: s.clone() },
                    usage: None,
                    is_sidechain,
                    redacted: false,
                });
            }
        }
        Some(Value::Array(items)) => {
            for (idx, item) in items.iter().enumerate() {
                let Some(bobj) = item.as_object() else {
                    continue;
                };
                let btype = bobj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                let seq = (line_offset as i64) * 100 + idx as i64;
                match btype {
                    "tool_result" => {
                        let call_id = bobj
                            .get("tool_use_id")
                            .and_then(|v| v.as_str())
                            .map(String::from);
                        let is_error = bobj
                            .get("is_error")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        let output = bobj
                            .get("content")
                            .map(flatten_text_value)
                            .unwrap_or_default();
                        out.push(TrajectoryEvent {
                            event_id: stable_id(&[
                                session_id,
                                rec_uuid,
                                &idx.to_string(),
                                "tool_result",
                            ]),
                            session_id: session_id.to_string(),
                            seq,
                            timestamp: ts.clone(),
                            model: None,
                            provider: None,
                            payload: EventPayload::ToolResult {
                                call_id,
                                tool_name: None,
                                output,
                                is_error,
                                exit_code: None,
                            },
                            usage: None,
                            is_sidechain,
                            redacted: false,
                        });
                    }
                    "text" => {
                        let text = bobj.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        if !text.trim().is_empty() {
                            out.push(TrajectoryEvent {
                                event_id: stable_id(&[
                                    session_id,
                                    rec_uuid,
                                    &idx.to_string(),
                                    "user_text",
                                ]),
                                session_id: session_id.to_string(),
                                seq,
                                timestamp: ts.clone(),
                                model: None,
                                provider: None,
                                payload: EventPayload::User {
                                    content: text.to_string(),
                                },
                                usage: None,
                                is_sidechain,
                                redacted: false,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn parse_claude_usage(v: &Value) -> Option<TokenUsage> {
    let obj = v.as_object()?;
    let input_tokens = obj.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
    let output_tokens = obj
        .get("output_tokens")
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    let cache_read_tokens = obj
        .get("cache_read_input_tokens")
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    let cache_write_tokens = obj
        .get("cache_creation_input_tokens")
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    let reasoning_tokens = obj
        .get("output_tokens_details")
        .and_then(|d| d.get("thinking_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    Some(TokenUsage {
        input_tokens,
        output_tokens,
        reasoning_tokens,
        cache_read_tokens,
        cache_write_tokens,
    })
}

fn flatten_text_value(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|item| match item {
                Value::String(s) => Some(s.as_str()),
                Value::Object(o) => o.get("text").and_then(|t| t.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Object(o) => o
            .get("text")
            .and_then(|t| t.as_str())
            .map(String::from)
            .unwrap_or_else(|| v.to_string()),
        _ => String::new(),
    }
}
