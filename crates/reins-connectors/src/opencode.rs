//! Connector for OpenCode SQLite database (`~/.local/share/opencode/opencode.db`).

use anyhow::Result;
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use reins_core::{
    CanonicalToolKind, Connector, EventPayload, HarnessKind, IR_SCHEMA_VERSION, IngestBatch,
    ProviderKind, SessionRecord, SourceCursor, TokenUsage, TrainingPolicy, TrajectoryEvent,
    stable_id,
};

pub struct OpenCodeConnector {
    db_path: PathBuf,
}

impl OpenCodeConnector {
    pub fn default_home() -> Self {
        let db_path = dirs::data_local_dir()
            .or_else(|| dirs::home_dir().map(|h| h.join(".local").join("share")))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("opencode")
            .join("opencode.db");
        Self { db_path }
    }

    pub fn with_db_path(db_path: PathBuf) -> Self {
        Self { db_path }
    }
}

impl Connector for OpenCodeConnector {
    fn harness(&self) -> HarnessKind {
        HarnessKind::OpenCode
    }

    fn watch_roots(&self) -> Vec<PathBuf> {
        if let Some(parent) = self.db_path.parent() {
            if parent.exists() {
                return vec![parent.to_path_buf()];
            }
        }
        Vec::new()
    }

    fn discover_sources(&self) -> Result<Vec<PathBuf>> {
        if self.db_path.exists() {
            Ok(vec![self.db_path.clone()])
        } else {
            Ok(Vec::new())
        }
    }

    fn ingest_source(
        &self,
        source_path: &Path,
        cursor: Option<&SourceCursor>,
    ) -> Result<IngestBatch> {
        let last_rowid = cursor.map(|c| c.offset as i64).unwrap_or(0);
        let file_size = std::fs::metadata(source_path).map(|m| m.len()).unwrap_or(0);
        let conn = Connection::open_with_flags(
            source_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        let _ = conn.busy_timeout(std::time::Duration::from_secs(3));

        let source_uri = source_path.to_string_lossy().to_string();

        // Load session metadata from session_v2 (or fallback session).
        let mut sess_meta: HashMap<String, SessionRecord> = HashMap::new();
        for table in ["session", "session_v2"] {
            if !table_exists(&conn, table) {
                continue;
            }
            let query = format!(
                "SELECT id, directory, title, model, time_created, time_updated FROM {}",
                table
            );
            if let Ok(mut stmt) = conn.prepare(&query) {
                if let Ok(rows) = stmt.query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, Option<String>>(1)?,
                        r.get::<_, Option<String>>(2)?,
                        r.get::<_, Option<String>>(3)?,
                        r.get::<_, Option<i64>>(4)?,
                        r.get::<_, Option<i64>>(5)?,
                    ))
                }) {
                    for row in rows.flatten() {
                        let (native_id, dir, title, model_opt, t_created, t_updated) = row;
                        let session_id = stable_id(&["opencode", &native_id]);
                        let provider = ProviderKind::infer(None, model_opt.as_deref());
                        let policy = TrainingPolicy::for_provider(&provider);
                        sess_meta.insert(
                            native_id.clone(),
                            SessionRecord {
                                schema_version: IR_SCHEMA_VERSION,
                                session_id,
                                native_session_id: native_id,
                                harness: HarnessKind::OpenCode,
                                provider,
                                model: model_opt,
                                training_policy: policy,
                                workspace_path: dir,
                                git_branch: None,
                                git_head_start: None,
                                source_uri: source_uri.clone(),
                                started_at: t_created.and_then(epoch_ms_to_iso),
                                updated_at: t_updated.and_then(epoch_ms_to_iso),
                                title,
                            },
                        );
                    }
                }
            }
        }

        let mut events: Vec<TrajectoryEvent> = Vec::new();
        let mut max_rowid = last_rowid;

        if table_exists(&conn, "session_message") {
            let mut stmt = conn.prepare(
                "SELECT rowid, id, session_id, type, seq, time_created, data
                 FROM session_message
                 WHERE rowid > ?1
                 ORDER BY rowid ASC",
            )?;
            let rows = stmt.query_map([last_rowid], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, i64>(4)?,
                    r.get::<_, Option<i64>>(5)?,
                    r.get::<_, Option<String>>(6)?,
                ))
            })?;

            for row in rows {
                let (rowid, msg_id, native_sid, mtype, seq, t_created, data_opt) = row?;
                if rowid > max_rowid {
                    max_rowid = rowid;
                }
                let Some(data_str) = data_opt else {
                    continue;
                };
                let Ok(val) = serde_json::from_str::<Value>(&data_str) else {
                    continue;
                };
                let Some(obj) = val.as_object() else {
                    continue;
                };

                let session_id = stable_id(&["opencode", &native_sid]);
                let ts = t_created.and_then(epoch_ms_to_iso);

                match mtype.as_str() {
                    "user" => {
                        let text = obj
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !text.trim().is_empty() {
                            events.push(TrajectoryEvent {
                                event_id: stable_id(&[&session_id, &msg_id, "user"]),
                                session_id,
                                seq: seq * 100,
                                timestamp: ts,
                                model: None,
                                provider: None,
                                payload: EventPayload::User { content: text },
                                usage: None,
                                is_sidechain: false,
                                redacted: false,
                            });
                        }
                    }
                    "system" => {
                        let text = obj
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !text.trim().is_empty() {
                            events.push(TrajectoryEvent {
                                event_id: stable_id(&[&session_id, &msg_id, "system"]),
                                session_id,
                                seq: seq * 100,
                                timestamp: ts,
                                model: None,
                                provider: None,
                                payload: EventPayload::System {
                                    content: text,
                                    tools_schema: None,
                                },
                                usage: None,
                                is_sidechain: false,
                                redacted: false,
                            });
                        }
                    }
                    "compaction" => {
                        events.push(TrajectoryEvent {
                            event_id: stable_id(&[&session_id, &msg_id, "compaction"]),
                            session_id,
                            seq: seq * 100,
                            timestamp: ts,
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
                    "assistant" => {
                        let mobj = obj.get("model").and_then(|v| v.as_object());
                        let provider_hint = mobj.and_then(|m| m.get("providerID")).and_then(|v| v.as_str());
                        let model_id = mobj.and_then(|m| m.get("id")).and_then(|v| v.as_str()).map(String::from);
                        let provider = ProviderKind::infer(provider_hint, model_id.as_deref());

                        // Update session metadata with observed model/provider
                        if let Some(s) = sess_meta.get_mut(&native_sid) {
                            if model_id.is_some() {
                                s.model = model_id.clone();
                            }
                            if provider != ProviderKind::Unknown {
                                s.training_policy = TrainingPolicy::for_provider(&provider);
                                s.provider = provider.clone();
                            }
                        }

                        let usage = obj.get("tokens").and_then(parse_opencode_tokens);
                        let mut sub_idx = 0i64;
                        let mut usage_attached = false;

                        if let Some(blocks) = obj.get("content").and_then(|v| v.as_array()) {
                            for (bidx, blk) in blocks.iter().enumerate() {
                                let Some(bobj) = blk.as_object() else {
                                    continue;
                                };
                                let btype = bobj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                                match btype {
                                    "reasoning" => {
                                        let text = bobj
                                            .get("text")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("")
                                            .to_string();
                                        if !text.trim().is_empty() {
                                            events.push(TrajectoryEvent {
                                                event_id: stable_id(&[
                                                    &session_id,
                                                    &msg_id,
                                                    &bidx.to_string(),
                                                    "reasoning",
                                                ]),
                                                session_id: session_id.clone(),
                                                seq: seq * 100 + sub_idx,
                                                timestamp: ts.clone(),
                                                model: model_id.clone(),
                                                provider: Some(provider.clone()),
                                                payload: EventPayload::Thinking { content: text },
                                                usage: if !usage_attached { usage.clone() } else { None },
                                                is_sidechain: false,
                                                redacted: false,
                                            });
                                            usage_attached = true;
                                            sub_idx += 1;
                                        }
                                    }
                                    "text" => {
                                        let text = bobj
                                            .get("text")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("")
                                            .to_string();
                                        if !text.trim().is_empty() {
                                            events.push(TrajectoryEvent {
                                                event_id: stable_id(&[
                                                    &session_id,
                                                    &msg_id,
                                                    &bidx.to_string(),
                                                    "text",
                                                ]),
                                                session_id: session_id.clone(),
                                                seq: seq * 100 + sub_idx,
                                                timestamp: ts.clone(),
                                                model: model_id.clone(),
                                                provider: Some(provider.clone()),
                                                payload: EventPayload::Assistant { content: text },
                                                usage: if !usage_attached { usage.clone() } else { None },
                                                is_sidechain: false,
                                                redacted: false,
                                            });
                                            usage_attached = true;
                                            sub_idx += 1;
                                        }
                                    }
                                    "tool" => {
                                        let tool_name = bobj
                                            .get("name")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("unknown")
                                            .to_string();
                                        let call_id = bobj
                                            .get("id")
                                            .and_then(|v| v.as_str())
                                            .map(String::from);
                                        let state = bobj.get("state").and_then(|v| v.as_object());
                                        let arguments = state
                                            .and_then(|s| s.get("input"))
                                            .cloned()
                                            .unwrap_or(Value::Null);
                                        events.push(TrajectoryEvent {
                                            event_id: stable_id(&[
                                                &session_id,
                                                &msg_id,
                                                &bidx.to_string(),
                                                "tool_call",
                                            ]),
                                            session_id: session_id.clone(),
                                            seq: seq * 100 + sub_idx,
                                            timestamp: ts.clone(),
                                            model: model_id.clone(),
                                            provider: Some(provider.clone()),
                                            payload: EventPayload::ToolCall {
                                                call_id: call_id.clone(),
                                                canonical_kind: CanonicalToolKind::classify(&tool_name),
                                                tool_name: tool_name.clone(),
                                                arguments,
                                            },
                                            usage: if !usage_attached { usage.clone() } else { None },
                                            is_sidechain: false,
                                            redacted: false,
                                        });
                                        usage_attached = true;
                                        sub_idx += 1;

                                        if let Some(st) = state {
                                            let status = st
                                                .get("status")
                                                .and_then(|v| v.as_str())
                                                .unwrap_or("");
                                            let is_error = status == "error" || st.get("error").is_some();
                                            let output = st
                                                .get("content")
                                                .and_then(|v| v.as_str())
                                                .or_else(|| st.get("error").and_then(|v| v.as_str()))
                                                .unwrap_or("")
                                                .to_string();
                                            events.push(TrajectoryEvent {
                                                event_id: stable_id(&[
                                                    &session_id,
                                                    &msg_id,
                                                    &bidx.to_string(),
                                                    "tool_result",
                                                ]),
                                                session_id: session_id.clone(),
                                                seq: seq * 100 + sub_idx,
                                                timestamp: ts.clone(),
                                                model: None,
                                                provider: None,
                                                payload: EventPayload::ToolResult {
                                                    call_id,
                                                    tool_name: Some(tool_name),
                                                    output,
                                                    is_error,
                                                    exit_code: None,
                                                },
                                                usage: None,
                                                is_sidechain: false,
                                                redacted: false,
                                            });
                                            sub_idx += 1;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let sessions: Vec<SessionRecord> = if events.is_empty() && last_rowid > 0 {
            Vec::new()
        } else {
            sess_meta.into_values().collect()
        };

        Ok(IngestBatch {
            sessions,
            events,
            new_offset: max_rowid as u64,
            new_size: file_size,
        })
    }
}

fn table_exists(conn: &Connection, name: &str) -> bool {
    conn.query_row(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1",
        [name],
        |_| Ok(()),
    )
    .is_ok()
}

fn epoch_ms_to_iso(ms: i64) -> Option<String> {
    let secs = if ms > 10_000_000_000 { ms / 1000 } else { ms };
    let nsecs = if ms > 10_000_000_000 {
        ((ms % 1000) * 1_000_000) as u32
    } else {
        0
    };
    DateTime::<Utc>::from_timestamp(secs, nsecs).map(|dt| dt.to_rfc3339())
}

fn parse_opencode_tokens(v: &Value) -> Option<TokenUsage> {
    let obj = v.as_object()?;
    let cache = obj.get("cache").and_then(|c| c.as_object());
    Some(TokenUsage {
        input_tokens: obj.get("input").and_then(|x| x.as_u64()).unwrap_or(0),
        output_tokens: obj.get("output").and_then(|x| x.as_u64()).unwrap_or(0),
        reasoning_tokens: obj.get("reasoning").and_then(|x| x.as_u64()).unwrap_or(0),
        cache_read_tokens: cache
            .and_then(|c| c.get("read"))
            .and_then(|x| x.as_u64())
            .unwrap_or(0),
        cache_write_tokens: cache
            .and_then(|c| c.get("write"))
            .and_then(|x| x.as_u64())
            .unwrap_or(0),
    })
}
