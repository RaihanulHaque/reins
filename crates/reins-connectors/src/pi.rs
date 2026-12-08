//! Connector for Pi coding harness JSONL sessions (`~/.pi/**/*.jsonl`).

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

pub struct PiConnector {
    root: PathBuf,
}

impl PiConnector {
    pub fn default_home() -> Self {
        let root = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".pi");
        Self { root }
    }

    pub fn with_root(root: PathBuf) -> Self {
        Self { root }
    }
}

impl Connector for PiConnector {
    fn harness(&self) -> HarnessKind {
        HarnessKind::Pi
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
            .unwrap_or("pi-session");

        let mut native_session_id = file_stem.to_string();
        let mut model: Option<String> = None;
        let mut provider_hint: Option<String> = None;
        let mut cwd: Option<String> = None;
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
            match rtype {
                "session" => {
                    if let Some(id) = obj.get("id").and_then(|v| v.as_str()) {
                        native_session_id = id.to_string();
                    }
                    if let Some(c) = obj.get("cwd").and_then(|v| v.as_str()) {
                        cwd = Some(c.to_string());
                    }
                }
                "model_change" => {
                    if let Some(m) = obj.get("modelId").and_then(|v| v.as_str()) {
                        model = Some(m.to_string());
                    }
                    if let Some(p) = obj.get("provider").and_then(|v| v.as_str()) {
                        provider_hint = Some(p.to_string());
                    }
                }
                "compaction" => {
                    let sid = stable_id(&["pi", &native_session_id]);
                    events.push(TrajectoryEvent {
                        event_id: stable_id(&[&sid, &line_offset.to_string(), "compact"]),
                        session_id: sid,
                        seq: (*line_offset as i64) * 100,
                        timestamp: ts.clone(),
                        model: None,
                        provider: None,
                        payload: EventPayload::Compaction {
                            summary: obj
                                .get("summary")
                                .and_then(|v| v.as_str())
                                .map(String::from),
                        },
                        usage: None,
                        is_sidechain: false,
                        redacted: false,
                    });
                }
                "message" => {
                    let Some(msg) = obj.get("message").and_then(|v| v.as_object()) else {
                        continue;
                    };
                    let sid = stable_id(&["pi", &native_session_id]);
                    let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(m) = msg.get("model").and_then(|v| v.as_str()) {
                        model = Some(m.to_string());
                    }
                    if let Some(p) = msg.get("provider").and_then(|v| v.as_str()) {
                        provider_hint = Some(p.to_string());
                    }
                    let prov = ProviderKind::infer(provider_hint.as_deref(), model.as_deref());
                    let usage = msg.get("usage").and_then(|u| {
                        let o = u.as_object()?;
                        Some(TokenUsage {
                            input_tokens: o.get("input").and_then(|v| v.as_u64()).unwrap_or(0),
                            output_tokens: o.get("output").and_then(|v| v.as_u64()).unwrap_or(0),
                            reasoning_tokens: 0,
                            cache_read_tokens: o
                                .get("cacheRead")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0),
                            cache_write_tokens: o
                                .get("cacheWrite")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0),
                        })
                    });

                    match role {
                        "user" => {
                            let text = extract_pi_text(msg.get("content"));
                            if !text.trim().is_empty() {
                                events.push(TrajectoryEvent {
                                    event_id: stable_id(&[&sid, &line_offset.to_string(), "user"]),
                                    session_id: sid,
                                    seq: (*line_offset as i64) * 100,
                                    timestamp: ts.clone(),
                                    model: None,
                                    provider: None,
                                    payload: EventPayload::User { content: text },
                                    usage: None,
                                    is_sidechain: false,
                                    redacted: false,
                                });
                            }
                        }
                        "toolResult" => {
                            let call_id = msg
                                .get("toolCallId")
                                .and_then(|v| v.as_str())
                                .map(String::from);
                            let tool_name = msg
                                .get("toolName")
                                .and_then(|v| v.as_str())
                                .map(String::from);
                            let is_error = msg
                                .get("isError")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            let output = extract_pi_text(msg.get("content"));
                            events.push(TrajectoryEvent {
                                event_id: stable_id(&[&sid, &line_offset.to_string(), "tool_res"]),
                                session_id: sid,
                                seq: (*line_offset as i64) * 100,
                                timestamp: ts.clone(),
                                model: None,
                                provider: None,
                                payload: EventPayload::ToolResult {
                                    call_id,
                                    tool_name,
                                    output,
                                    is_error,
                                    exit_code: None,
                                },
                                usage: None,
                                is_sidechain: false,
                                redacted: false,
                            });
                        }
                        "assistant" => {
                            if let Some(arr) = msg.get("content").and_then(|v| v.as_array()) {
                                for (idx, blk) in arr.iter().enumerate() {
                                    let Some(bobj) = blk.as_object() else {
                                        continue;
                                    };
                                    let bt = bobj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                                    let seq = (*line_offset as i64) * 100 + idx as i64;
                                    let ev_usage = if idx == 0 { usage.clone() } else { None };
                                    match bt {
                                        "thinking" => {
                                            let txt = bobj
                                                .get("thinking")
                                                .and_then(|v| v.as_str())
                                                .unwrap_or("")
                                                .to_string();
                                            if !txt.is_empty() {
                                                events.push(TrajectoryEvent {
                                                    event_id: stable_id(&[
                                                        &sid,
                                                        &line_offset.to_string(),
                                                        &idx.to_string(),
                                                        "think",
                                                    ]),
                                                    session_id: sid.clone(),
                                                    seq,
                                                    timestamp: ts.clone(),
                                                    model: model.clone(),
                                                    provider: Some(prov.clone()),
                                                    payload: EventPayload::Thinking { content: txt },
                                                    usage: ev_usage,
                                                    is_sidechain: false,
                                                    redacted: false,
                                                });
                                            }
                                        }
                                        "text" => {
                                            let txt = bobj
                                                .get("text")
                                                .and_then(|v| v.as_str())
                                                .unwrap_or("")
                                                .to_string();
                                            if !txt.is_empty() {
                                                events.push(TrajectoryEvent {
                                                    event_id: stable_id(&[
                                                        &sid,
                                                        &line_offset.to_string(),
                                                        &idx.to_string(),
                                                        "text",
                                                    ]),
                                                    session_id: sid.clone(),
                                                    seq,
                                                    timestamp: ts.clone(),
                                                    model: model.clone(),
                                                    provider: Some(prov.clone()),
                                                    payload: EventPayload::Assistant { content: txt },
                                                    usage: ev_usage,
                                                    is_sidechain: false,
                                                    redacted: false,
                                                });
                                            }
                                        }
                                        "toolCall" => {
                                            let name = bobj
                                                .get("name")
                                                .and_then(|v| v.as_str())
                                                .unwrap_or("unknown")
                                                .to_string();
                                            let cid = bobj
                                                .get("id")
                                                .and_then(|v| v.as_str())
                                                .map(String::from);
                                            let args = bobj
                                                .get("arguments")
                                                .cloned()
                                                .unwrap_or(Value::Null);
                                            events.push(TrajectoryEvent {
                                                event_id: stable_id(&[
                                                    &sid,
                                                    &line_offset.to_string(),
                                                    &idx.to_string(),
                                                    "tc",
                                                ]),
                                                session_id: sid.clone(),
                                                seq,
                                                timestamp: ts.clone(),
                                                model: model.clone(),
                                                provider: Some(prov.clone()),
                                                payload: EventPayload::ToolCall {
                                                    call_id: cid,
                                                    canonical_kind: CanonicalToolKind::classify(
                                                        &name,
                                                    ),
                                                    tool_name: name,
                                                    arguments: args,
                                                },
                                                usage: ev_usage,
                                                is_sidechain: false,
                                                redacted: false,
                                            });
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }

        let session_id = stable_id(&["pi", &native_session_id]);
        let provider = ProviderKind::infer(provider_hint.as_deref(), model.as_deref());
        let policy = TrainingPolicy::for_provider(&provider);
        let session = SessionRecord {
            schema_version: IR_SCHEMA_VERSION,
            session_id,
            native_session_id,
            harness: HarnessKind::Pi,
            provider,
            model,
            training_policy: policy,
            workspace_path: cwd,
            git_branch: None,
            git_head_start: None,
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

fn extract_pi_text(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}
