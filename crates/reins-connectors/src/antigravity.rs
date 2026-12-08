//! Connector for Antigravity transcripts (`~/.gemini/antigravity/brain/<conv_id>/.system_generated/logs/`).

use crate::jsonl::read_new_lines;
use anyhow::Result;
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use reins_core::{
    CanonicalToolKind, Connector, EventPayload, HarnessKind, IR_SCHEMA_VERSION, IngestBatch,
    ProviderKind, SessionRecord, SourceCursor, TokenUsage, TrainingPolicy, TrajectoryEvent,
    stable_id,
};
use walkdir::WalkDir;

pub struct AntigravityConnector {
    root: PathBuf,
}

impl AntigravityConnector {
    pub fn default_home() -> Self {
        let root = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".gemini")
            .join("antigravity")
            .join("brain");
        Self { root }
    }

    pub fn with_root(root: PathBuf) -> Self {
        Self { root }
    }
}

impl Connector for AntigravityConnector {
    fn harness(&self) -> HarnessKind {
        HarnessKind::Antigravity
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
        // Prefer transcript_full.jsonl per conversation directory; fall back to transcript.jsonl.
        let mut full_dirs: HashSet<PathBuf> = HashSet::new();
        let mut full_files: Vec<PathBuf> = Vec::new();
        let mut compact_files: Vec<PathBuf> = Vec::new();

        for entry in WalkDir::new(&self.root).into_iter().filter_map(|e| e.ok()) {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            match p.file_name().and_then(|s| s.to_str()) {
                Some("transcript_full.jsonl") => {
                    if let Some(parent) = p.parent() {
                        full_dirs.insert(parent.to_path_buf());
                    }
                    full_files.push(p.to_path_buf());
                }
                Some("transcript.jsonl") => {
                    compact_files.push(p.to_path_buf());
                }
                _ => {}
            }
        }

        for cf in compact_files {
            if cf.parent().map(|d| !full_dirs.contains(d)).unwrap_or(true) {
                full_files.push(cf);
            }
        }
        full_files.sort();
        Ok(full_files)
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

        // Conversation ID is the directory directly under `.../brain/<conv_id>/.system_generated/logs/...`
        let native_session_id = extract_conv_id(source_path);
        let session_id = stable_id(&["antigravity", &native_session_id]);
        let source_uri = source_path.to_string_lossy().to_string();

        let mut model: Option<String> = None;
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

            let step_index = obj
                .get("step_index")
                .and_then(|v| v.as_i64())
                .unwrap_or(*line_offset as i64);
            let ts = obj
                .get("created_at")
                .and_then(|v| v.as_str())
                .map(String::from);
            if started_at.is_none() && ts.is_some() {
                started_at = ts.clone();
            }
            if ts.is_some() {
                updated_at = ts.clone();
            }

            let rec_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match rec_type {
                "USER_INPUT" => {
                    let content = obj
                        .get("content")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    if !content.trim().is_empty() {
                        events.push(TrajectoryEvent {
                            event_id: stable_id(&[&session_id, &step_index.to_string(), "user"]),
                            session_id: session_id.clone(),
                            seq: step_index * 100,
                            timestamp: ts.clone(),
                            model: None,
                            provider: None,
                            payload: EventPayload::User { content },
                            usage: None,
                            is_sidechain: false,
                            redacted: false,
                        });
                    }
                }
                "SYSTEM_MESSAGE" => {
                    let content = obj
                        .get("content")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    if !content.trim().is_empty() {
                        events.push(TrajectoryEvent {
                            event_id: stable_id(&[&session_id, &step_index.to_string(), "system"]),
                            session_id: session_id.clone(),
                            seq: step_index * 100,
                            timestamp: ts.clone(),
                            model: None,
                            provider: None,
                            payload: EventPayload::System {
                                content,
                                tools_schema: None,
                            },
                            usage: None,
                            is_sidechain: false,
                            redacted: false,
                        });
                    }
                }
                "CHECKPOINT" => {
                    events.push(TrajectoryEvent {
                        event_id: stable_id(&[&session_id, &step_index.to_string(), "checkpoint"]),
                        session_id: session_id.clone(),
                        seq: step_index * 100,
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
                        is_sidechain: false,
                        redacted: false,
                    });
                }
                "PLANNER_RESPONSE" => {
                    let rec_model = obj.get("model").and_then(|v| v.as_str()).map(String::from);
                    if rec_model.is_some() {
                        model = rec_model.clone();
                    }
                    let rec_provider =
                        Some(ProviderKind::infer(Some("google"), rec_model.as_deref()));
                    let usage = Some(TokenUsage {
                        input_tokens: obj
                            .get("input_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0),
                        output_tokens: obj
                            .get("output_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0),
                        reasoning_tokens: 0,
                        cache_read_tokens: obj
                            .get("cache_read_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0),
                        cache_write_tokens: 0,
                    });
                    let mut sub_idx = 0i64;
                    let mut usage_attached = false;

                    if let Some(thinking) = obj.get("thinking").and_then(|v| v.as_str()) {
                        if !thinking.trim().is_empty() {
                            events.push(TrajectoryEvent {
                                event_id: stable_id(&[
                                    &session_id,
                                    &step_index.to_string(),
                                    "thinking",
                                ]),
                                session_id: session_id.clone(),
                                seq: step_index * 100 + sub_idx,
                                timestamp: ts.clone(),
                                model: rec_model.clone(),
                                provider: rec_provider.clone(),
                                payload: EventPayload::Thinking {
                                    content: thinking.to_string(),
                                },
                                usage: usage.clone(),
                                is_sidechain: false,
                                redacted: false,
                            });
                            usage_attached = true;
                            sub_idx += 1;
                        }
                    }

                    if let Some(content) = obj.get("content").and_then(|v| v.as_str()) {
                        if !content.trim().is_empty() {
                            events.push(TrajectoryEvent {
                                event_id: stable_id(&[
                                    &session_id,
                                    &step_index.to_string(),
                                    "assistant",
                                ]),
                                session_id: session_id.clone(),
                                seq: step_index * 100 + sub_idx,
                                timestamp: ts.clone(),
                                model: rec_model.clone(),
                                provider: rec_provider.clone(),
                                payload: EventPayload::Assistant {
                                    content: content.to_string(),
                                },
                                usage: if !usage_attached { usage.clone() } else { None },
                                is_sidechain: false,
                                redacted: false,
                            });
                            usage_attached = true;
                            sub_idx += 1;
                        }
                    }

                    if let Some(tool_calls) = obj.get("tool_calls").and_then(|v| v.as_array()) {
                        for (tc_idx, tc) in tool_calls.iter().enumerate() {
                            let Some(tobj) = tc.as_object() else {
                                continue;
                            };
                            let name = tobj
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("unknown")
                                .to_string();
                            let arguments = tobj.get("args").cloned().unwrap_or(Value::Null);
                            events.push(TrajectoryEvent {
                                event_id: stable_id(&[
                                    &session_id,
                                    &step_index.to_string(),
                                    "tool_call",
                                    &tc_idx.to_string(),
                                ]),
                                session_id: session_id.clone(),
                                seq: step_index * 100 + sub_idx,
                                timestamp: ts.clone(),
                                model: rec_model.clone(),
                                provider: rec_provider.clone(),
                                payload: EventPayload::ToolCall {
                                    call_id: Some(format!("step-{}-tc-{}", step_index, tc_idx)),
                                    canonical_kind: CanonicalToolKind::classify(&name),
                                    tool_name: name,
                                    arguments,
                                },
                                usage: if !usage_attached { usage.clone() } else { None },
                                is_sidechain: false,
                                redacted: false,
                            });
                            usage_attached = true;
                            sub_idx += 1;
                        }
                    }
                }
                "GENERIC" => {
                    let output = obj
                        .get("content")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let err_field = obj.get("error").and_then(|v| v.as_str());
                    let status = obj.get("status").and_then(|v| v.as_str()).unwrap_or("");
                    let is_error = err_field.is_some()
                        || status.eq_ignore_ascii_case("ERROR")
                        || status.eq_ignore_ascii_case("FAILED");
                    let exit_code = extract_exit_code(&output);
                    let final_output = if let Some(err) = err_field {
                        if output.is_empty() {
                            err.to_string()
                        } else {
                            format!("{}\n[error] {}", output, err)
                        }
                    } else {
                        output
                    };
                    if !final_output.trim().is_empty() || is_error {
                        events.push(TrajectoryEvent {
                            event_id: stable_id(&[
                                &session_id,
                                &step_index.to_string(),
                                "tool_result",
                            ]),
                            session_id: session_id.clone(),
                            seq: step_index * 100,
                            timestamp: ts.clone(),
                            model: None,
                            provider: None,
                            payload: EventPayload::ToolResult {
                                call_id: None,
                                tool_name: None,
                                output: final_output,
                                is_error: is_error || exit_code.map(|c| c != 0).unwrap_or(false),
                                exit_code,
                            },
                            usage: None,
                            is_sidechain: false,
                            redacted: false,
                        });
                    }
                }
                _ => {}
            }
        }

        let provider = ProviderKind::infer(Some("google"), model.as_deref());
        let policy = TrainingPolicy::for_provider(&provider);
        let session = SessionRecord {
            schema_version: IR_SCHEMA_VERSION,
            session_id,
            native_session_id,
            harness: HarnessKind::Antigravity,
            provider,
            model,
            training_policy: policy,
            workspace_path: None,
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

fn extract_conv_id(path: &Path) -> String {
    // Expected: .../<conv_id>/.system_generated/logs/transcript_full.jsonl
    let comps: Vec<String> = path
        .components()
        .map(|c| c.as_os_str().to_string_lossy().to_string())
        .collect();
    if let Some(pos) = comps.iter().position(|c| c == ".system_generated") {
        if pos > 0 {
            return comps[pos - 1].clone();
        }
    }
    path.parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string()
}

fn extract_exit_code(output: &str) -> Option<i32> {
    for line in output.lines().take(12) {
        if let Some(rest) = line.trim().strip_prefix("Command exited with code ") {
            let cleaned = rest.trim().trim_end_matches('.');
            if let Ok(code) = cleaned.parse::<i32>() {
                return Some(code);
            }
        }
    }
    None
}
