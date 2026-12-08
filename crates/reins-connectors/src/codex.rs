//! Connector for Codex CLI JSONL rollouts (`~/.codex/sessions/**/*.jsonl`).

use crate::jsonl::read_new_lines;
use anyhow::Result;
use serde_json::Value;
use std::path::{Path, PathBuf};
use reins_core::{
    CanonicalToolKind, Connector, EventPayload, HarnessKind, IR_SCHEMA_VERSION, IngestBatch,
    ProviderKind, SessionRecord, SourceCursor, TrainingPolicy, TrajectoryEvent, stable_id,
};
use walkdir::WalkDir;

pub struct CodexConnector {
    root: PathBuf,
}

impl CodexConnector {
    pub fn default_home() -> Self {
        let root = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".codex")
            .join("sessions");
        Self { root }
    }

    pub fn with_root(root: PathBuf) -> Self {
        Self { root }
    }
}

impl Connector for CodexConnector {
    fn harness(&self) -> HarnessKind {
        HarnessKind::Codex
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
            .unwrap_or("codex-session");

        let mut native_session_id = file_stem.to_string();
        let mut model: Option<String> = None;
        let mut cwd: Option<String> = None;
        let mut git_branch: Option<String> = None;
        let mut git_head: Option<String> = None;
        let mut started_at: Option<String> = None;
        let mut updated_at: Option<String> = None;
        let mut events: Vec<TrajectoryEvent> = Vec::new();

        for (line_offset, raw) in &read.lines {
            let Ok(rec) = serde_json::from_str::<Value>(raw) else {
                continue;
            };
            let Some(obj) = rec.as_object() else {
                continue;
            };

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

            let rtype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            let payload = obj.get("payload").and_then(|v| v.as_object());

            match rtype {
                "session_meta" => {
                    if let Some(p) = payload {
                        if let Some(id) = p.get("id").and_then(|v| v.as_str()) {
                            native_session_id = id.to_string();
                        }
                        if let Some(c) = p.get("cwd").and_then(|v| v.as_str()) {
                            cwd = Some(c.to_string());
                        }
                        if let Some(m) = p.get("model").and_then(|v| v.as_str()) {
                            model = Some(m.to_string());
                        }
                        if let Some(git) = p.get("git").and_then(|v| v.as_object()) {
                            git_branch = git
                                .get("branch")
                                .and_then(|v| v.as_str())
                                .map(String::from);
                            git_head = git
                                .get("commit_hash")
                                .and_then(|v| v.as_str())
                                .map(String::from);
                        }
                    }
                }
                "turn_context" => {
                    if let Some(p) = payload {
                        if let Some(m) = p.get("model").and_then(|v| v.as_str()) {
                            model = Some(m.to_string());
                        }
                    }
                }
                "response_item" => {
                    let Some(p) = payload else {
                        continue;
                    };
                    let sid = stable_id(&["codex", &native_session_id]);
                    let item_type = p.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    let prov = ProviderKind::infer(Some("openai"), model.as_deref());

                    match item_type {
                        "message" => {
                            let role = p.get("role").and_then(|v| v.as_str()).unwrap_or("");
                            let text = extract_codex_content(p.get("content"));
                            if !text.trim().is_empty() {
                                let ev_payload = match role {
                                    "user" => Some(EventPayload::User { content: text }),
                                    "assistant" => Some(EventPayload::Assistant { content: text }),
                                    "system" | "developer" => Some(EventPayload::System {
                                        content: text,
                                        tools_schema: None,
                                    }),
                                    _ => None,
                                };
                                if let Some(ep) = ev_payload {
                                    events.push(TrajectoryEvent {
                                        event_id: stable_id(&[
                                            &sid,
                                            &line_offset.to_string(),
                                            role,
                                        ]),
                                        session_id: sid,
                                        seq: (*line_offset as i64) * 100,
                                        timestamp: ts.clone(),
                                        model: if role == "assistant" {
                                            model.clone()
                                        } else {
                                            None
                                        },
                                        provider: if role == "assistant" {
                                            Some(prov)
                                        } else {
                                            None
                                        },
                                        payload: ep,
                                        usage: None,
                                        is_sidechain: false,
                                        redacted: false,
                                    });
                                }
                            }
                        }
                        "reasoning" => {
                            let summary = p
                                .get("summary")
                                .and_then(|v| v.as_array())
                                .map(|arr| {
                                    arr.iter()
                                        .filter_map(|x| x.get("text").and_then(|t| t.as_str()))
                                        .collect::<Vec<_>>()
                                        .join("\n")
                                })
                                .unwrap_or_default();
                            if !summary.trim().is_empty() {
                                events.push(TrajectoryEvent {
                                    event_id: stable_id(&[&sid, &line_offset.to_string(), "think"]),
                                    session_id: sid,
                                    seq: (*line_offset as i64) * 100,
                                    timestamp: ts.clone(),
                                    model: model.clone(),
                                    provider: Some(prov),
                                    payload: EventPayload::Thinking { content: summary },
                                    usage: None,
                                    is_sidechain: false,
                                    redacted: false,
                                });
                            }
                        }
                        "function_call" => {
                            let name = p
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("shell")
                                .to_string();
                            let call_id = p
                                .get("call_id")
                                .and_then(|v| v.as_str())
                                .map(String::from);
                            let args_val = match p.get("arguments") {
                                Some(Value::String(s)) => {
                                    serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone()))
                                }
                                Some(other) => other.clone(),
                                None => Value::Null,
                            };
                            events.push(TrajectoryEvent {
                                event_id: stable_id(&[&sid, &line_offset.to_string(), "fc"]),
                                session_id: sid,
                                seq: (*line_offset as i64) * 100,
                                timestamp: ts.clone(),
                                model: model.clone(),
                                provider: Some(prov),
                                payload: EventPayload::ToolCall {
                                    call_id,
                                    canonical_kind: CanonicalToolKind::classify(&name),
                                    tool_name: name,
                                    arguments: args_val,
                                },
                                usage: None,
                                is_sidechain: false,
                                redacted: false,
                            });
                        }
                        "function_call_output" => {
                            let call_id = p
                                .get("call_id")
                                .and_then(|v| v.as_str())
                                .map(String::from);
                            let output = p
                                .get("output")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let is_error = output.contains("Exit code: 1")
                                || output.contains("exit_code\":1")
                                || output.to_lowercase().contains("error:");
                            events.push(TrajectoryEvent {
                                event_id: stable_id(&[&sid, &line_offset.to_string(), "fco"]),
                                session_id: sid,
                                seq: (*line_offset as i64) * 100,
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
                                is_sidechain: false,
                                redacted: false,
                            });
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }

        let session_id = stable_id(&["codex", &native_session_id]);
        let provider = ProviderKind::infer(Some("openai"), model.as_deref());
        let policy = TrainingPolicy::for_provider(&provider);
        let session = SessionRecord {
            schema_version: IR_SCHEMA_VERSION,
            session_id,
            native_session_id,
            harness: HarnessKind::Codex,
            provider,
            model,
            training_policy: policy,
            workspace_path: cwd,
            git_branch,
            git_head_start: git_head,
            source_uri,
            started_at,
            updated_at,
            title: None,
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

fn extract_codex_content(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|item| {
                item.get("text")
                    .or_else(|| item.get("input_text"))
                    .or_else(|| item.get("output_text"))
                    .and_then(|t| t.as_str())
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}
