//! Production-grade multi-format ML dataset exporters from Reins's Universal Canonical IR:
//! - Universal JSONL (full typed IR for archival / DuckDB / Polars / HF Datasets)
//! - SFT JSONL (TRL/Unsloth/Axolotl OpenAI Messages with FIFO tool_call_id matching & head+tail truncation)
//! - DPO JSONL (TRL conversational DPOTrainer format with full tool-inclusive prompt context)
//! - Harbor GRPO Bundles (task.toml, instruction.md, environment/Dockerfile, reward.txt test.sh, + non-coding rubric.json)
//! - Optional workspace-grouped leak-free train/val splitting across all formats.

use anyhow::Result;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use reins_core::{CanonicalToolKind, EventPayload, FullSession, stable_id};
use reins_sanitize::looks_like_correction;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Universal,
    Sft,
    Dpo,
    HarborGrpo,
}

#[derive(Debug, Clone)]
pub struct ExportOptions {
    /// Head+tail truncate huge tool outputs to prevent context blowups (None = unlimited).
    pub max_tool_output_chars: Option<usize>,
    /// Skip sessions whose estimated token footprint exceeds this budget.
    pub max_est_tokens: Option<u64>,
    /// When set (e.g. 0.15), split into leak-free workspace-grouped train & val outputs.
    pub val_ratio: Option<f32>,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            max_tool_output_chars: Some(8_000),
            max_est_tokens: None,
            val_ratio: None,
        }
    }
}

#[derive(Debug, Default, Serialize)]
pub struct ExportSummary {
    pub sessions_seen: usize,
    pub records_written: usize,
    pub train_records: usize,
    pub val_records: usize,
    pub skipped_over_budget: usize,
    pub output_path: String,
    pub val_output_path: Option<String>,
}

pub fn export_sessions(
    sessions: &[FullSession],
    format: ExportFormat,
    output_path: &Path,
) -> Result<ExportSummary> {
    export_sessions_with_options(sessions, format, output_path, &ExportOptions::default())
}

pub fn export_sessions_with_options(
    sessions: &[FullSession],
    format: ExportFormat,
    output_path: &Path,
    opts: &ExportOptions,
) -> Result<ExportSummary> {
    // Optional token-budget filter before exporting
    let mut kept: Vec<&FullSession> = Vec::with_capacity(sessions.len());
    let mut skipped_over_budget = 0usize;
    for s in sessions {
        if let Some(max_tok) = opts.max_est_tokens {
            if estimate_session_tokens(s) > max_tok {
                skipped_over_budget += 1;
                continue;
            }
        }
        kept.push(s);
    }

    if let Some(ratio) = opts.val_ratio.filter(|r| *r > 0.0 && *r < 0.9) {
        let (train_sess, val_sess) = split_by_workspace(&kept, ratio);
        let (train_path, val_path) = derive_split_paths(output_path, format);
        let tr = export_slice(&train_sess, format, &train_path, opts)?;
        let va = export_slice(&val_sess, format, &val_path, opts)?;
        return Ok(ExportSummary {
            sessions_seen: sessions.len(),
            records_written: tr.records_written + va.records_written,
            train_records: tr.records_written,
            val_records: va.records_written,
            skipped_over_budget,
            output_path: train_path.display().to_string(),
            val_output_path: Some(val_path.display().to_string()),
        });
    }

    let mut res = export_slice(&kept, format, output_path, opts)?;
    res.sessions_seen = sessions.len();
    res.train_records = res.records_written;
    res.skipped_over_budget = skipped_over_budget;
    Ok(res)
}

fn export_slice(
    sessions: &[&FullSession],
    format: ExportFormat,
    output_path: &Path,
    opts: &ExportOptions,
) -> Result<ExportSummary> {
    match format {
        ExportFormat::Universal => export_universal(sessions, output_path),
        ExportFormat::Sft => export_sft(sessions, output_path, opts),
        ExportFormat::Dpo => export_dpo(sessions, output_path, opts),
        ExportFormat::HarborGrpo => export_harbor_grpo(sessions, output_path),
    }
}

/// Deterministic workspace-grouped split so tasks from the same repo never leak between train and val.
fn split_by_workspace<'a>(
    sessions: &[&'a FullSession],
    val_ratio: f32,
) -> (Vec<&'a FullSession>, Vec<&'a FullSession>) {
    let threshold = (val_ratio.clamp(0.01, 0.9) * 1000.0) as u64;
    let mut train = Vec::new();
    let mut val = Vec::new();
    for s in sessions {
        let group_key = s
            .session
            .workspace_path
            .as_deref()
            .filter(|w| !w.trim().is_empty())
            .unwrap_or(&s.session.session_id);
        let h = stable_id(&["split_v1", group_key]);
        let bucket = u64::from_str_radix(&h[..8], 16).unwrap_or(0) % 1000;
        if bucket < threshold {
            val.push(*s);
        } else {
            train.push(*s);
        }
    }
    (train, val)
}

fn derive_split_paths(base: &Path, format: ExportFormat) -> (PathBuf, PathBuf) {
    if format == ExportFormat::HarborGrpo {
        return (base.join("train"), base.join("val"));
    }
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("dataset");
    let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("jsonl");
    let parent = base.parent().unwrap_or_else(|| Path::new("."));
    (
        parent.join(format!("{}.train.{}", stem, ext)),
        parent.join(format!("{}.val.{}", stem, ext)),
    )
}

fn estimate_session_tokens(s: &FullSession) -> u64 {
    let char_est: u64 = s
        .events
        .iter()
        .map(|e| serde_json::to_string(&e.payload).map(|x| x.len() as u64).unwrap_or(0))
        .sum::<u64>()
        / 4;
    let reported = s
        .signals
        .as_ref()
        .map(|g| g.total_output_tokens)
        .unwrap_or(0);
    char_est.max(reported)
}

fn truncate_head_tail(text: &str, max_chars: Option<usize>) -> String {
    let Some(limit) = max_chars else {
        return text.to_string();
    };
    let char_count = text.chars().count();
    if char_count <= limit || limit < 120 {
        return text.to_string();
    }
    let head_len = limit * 60 / 100;
    let tail_len = limit - head_len;
    let head: String = text.chars().take(head_len).collect();
    let tail: String = text
        .chars()
        .rev()
        .take(tail_len)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let omitted = char_count.saturating_sub(head_len + tail_len);
    format!("{}\n\n[... truncated {} chars ...]\n\n{}", head, omitted, tail)
}

/// 1. Universal Canonical IR JSONL (one full session per line).
fn export_universal(sessions: &[&FullSession], output_path: &Path) -> Result<ExportSummary> {
    ensure_parent(output_path)?;
    let mut writer = BufWriter::new(File::create(output_path)?);
    let mut written = 0usize;
    for s in sessions {
        serde_json::to_writer(&mut writer, s)?;
        writer.write_all(b"\n")?;
        written += 1;
    }
    writer.flush()?;
    Ok(ExportSummary {
        sessions_seen: sessions.len(),
        records_written: written,
        output_path: output_path.display().to_string(),
        ..Default::default()
    })
}

/// 2. SFT JSONL in TRL/Unsloth-strict OpenAI Messages schema with FIFO tool_call_id matching.
fn export_sft(
    sessions: &[&FullSession],
    output_path: &Path,
    opts: &ExportOptions,
) -> Result<ExportSummary> {
    ensure_parent(output_path)?;
    let mut writer = BufWriter::new(File::create(output_path)?);
    let mut written = 0usize;

    for fs in sessions {
        let mut messages: Vec<Value> = Vec::new();
        let mut tools_schema: Option<Value> = None;

        let mut pending_reasoning: Vec<String> = Vec::new();
        let mut pending_text: Vec<String> = Vec::new();
        let mut pending_tools: Vec<Value> = Vec::new();
        let mut open_call_ids: VecDeque<String> = VecDeque::new();
        let mut synthetic_call_seq = 0usize;

        let flush_assistant = |messages: &mut Vec<Value>,
                               reasoning: &mut Vec<String>,
                               text: &mut Vec<String>,
                               tools: &mut Vec<Value>| {
            if reasoning.is_empty() && text.is_empty() && tools.is_empty() {
                return;
            }
            let mut msg = serde_json::Map::new();
            msg.insert("role".into(), json!("assistant"));
            if !reasoning.is_empty() {
                msg.insert("reasoning_content".into(), json!(reasoning.join("\n")));
            }
            if !text.is_empty() {
                msg.insert("content".into(), json!(text.join("\n")));
            } else {
                msg.insert("content".into(), Value::Null);
            }
            if !tools.is_empty() {
                msg.insert("tool_calls".into(), Value::Array(std::mem::take(tools)));
            }
            reasoning.clear();
            text.clear();
            messages.push(Value::Object(msg));
        };

        for ev in &fs.events {
            if ev.is_sidechain {
                continue;
            }
            match &ev.payload {
                EventPayload::System {
                    content,
                    tools_schema: ts,
                } => {
                    if tools_schema.is_none() && ts.is_some() {
                        tools_schema = ts.clone();
                    }
                    if !content.trim().is_empty() && messages.is_empty() {
                        messages.push(json!({ "role": "system", "content": content }));
                    }
                }
                EventPayload::User { content } => {
                    flush_assistant(
                        &mut messages,
                        &mut pending_reasoning,
                        &mut pending_text,
                        &mut pending_tools,
                    );
                    messages.push(json!({ "role": "user", "content": content }));
                }
                EventPayload::Thinking { content } => {
                    pending_reasoning.push(content.clone());
                }
                EventPayload::Assistant { content } => {
                    pending_text.push(content.clone());
                }
                EventPayload::ToolCall {
                    call_id,
                    tool_name,
                    arguments,
                    ..
                } => {
                    synthetic_call_seq += 1;
                    let resolved_id = call_id
                        .clone()
                        .unwrap_or_else(|| format!("call_{}", synthetic_call_seq));
                    open_call_ids.push_back(resolved_id.clone());

                    let arg_str = match arguments {
                        Value::String(s) => s.clone(),
                        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
                    };
                    pending_tools.push(json!({
                        "id": resolved_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": arg_str,
                        }
                    }));
                }
                EventPayload::ToolResult {
                    call_id,
                    output,
                    is_error,
                    ..
                } => {
                    flush_assistant(
                        &mut messages,
                        &mut pending_reasoning,
                        &mut pending_text,
                        &mut pending_tools,
                    );
                    let matched_id = if let Some(cid) = call_id {
                        if let Some(pos) = open_call_ids.iter().position(|x| x == cid) {
                            open_call_ids.remove(pos);
                        }
                        cid.clone()
                    } else {
                        open_call_ids
                            .pop_front()
                            .unwrap_or_else(|| format!("call_{}", synthetic_call_seq.max(1)))
                    };
                    let clean_out = truncate_head_tail(output, opts.max_tool_output_chars);
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": matched_id,
                        "content": clean_out,
                        "is_error": is_error,
                    }));
                }
                EventPayload::Compaction { .. } => {
                    // Stop cleanly before context compaction so the model never trains across a lost prefix.
                    break;
                }
            }
        }
        flush_assistant(
            &mut messages,
            &mut pending_reasoning,
            &mut pending_text,
            &mut pending_tools,
        );

        let has_user = messages.iter().any(|m| m["role"] == "user");
        let has_asst = messages.iter().any(|m| m["role"] == "assistant");
        if !has_user || !has_asst {
            continue;
        }

        let row = json!({
            "session_id": fs.session.session_id,
            "harness": fs.session.harness.as_str(),
            "provider": fs.session.provider.as_str(),
            "model": fs.session.model,
            "workspace": fs.session.workspace_path,
            "quality_score": fs.signals.as_ref().map(|g| g.quality_score),
            "tools": tools_schema,
            "messages": messages,
        });
        serde_json::to_writer(&mut writer, &row)?;
        writer.write_all(b"\n")?;
        written += 1;
    }

    writer.flush()?;
    Ok(ExportSummary {
        sessions_seen: sessions.len(),
        records_written: written,
        output_path: output_path.display().to_string(),
        ..Default::default()
    })
}

/// 3. TRL Conversational DPOTrainer Preference Pair Miner.
/// Produces `{prompt: [Message], chosen: [Message], rejected: [Message], reason, ...}`
/// with complete tool-inclusive prompt context.
fn export_dpo(
    sessions: &[&FullSession],
    output_path: &Path,
    opts: &ExportOptions,
) -> Result<ExportSummary> {
    ensure_parent(output_path)?;
    let mut writer = BufWriter::new(File::create(output_path)?);
    let mut written = 0usize;

    for fs in sessions {
        let main_events: Vec<_> = fs.events.iter().filter(|e| !e.is_sidechain).collect();
        let mut context_msgs: Vec<Value> = Vec::new();
        let mut call_seq = 0usize;
        let mut pending_ids: VecDeque<String> = VecDeque::new();

        for i in 0..main_events.len() {
            match &main_events[i].payload {
                EventPayload::System { content, .. } => {
                    if !content.trim().is_empty() && context_msgs.is_empty() {
                        context_msgs.push(json!({ "role": "system", "content": content }));
                    }
                }
                EventPayload::User { content } => {
                    context_msgs.push(json!({ "role": "user", "content": content }));
                }
                EventPayload::Assistant { content } => {
                    // Pattern A: Assistant answer immediately followed by a user correction,
                    // then a revised assistant response.
                    if i + 2 < main_events.len() && !context_msgs.is_empty() {
                        if let EventPayload::User { content: corr } = &main_events[i + 1].payload {
                            if looks_like_correction(corr) {
                                if let Some(revised) =
                                    find_next_assistant_text(&main_events[i + 2..])
                                {
                                    let pair = json!({
                                        "session_id": fs.session.session_id,
                                        "harness": fs.session.harness.as_str(),
                                        "reason": "user_correction",
                                        "prompt": context_msgs,
                                        "rejected": [{ "role": "assistant", "content": content }],
                                        "chosen": [{ "role": "assistant", "content": revised }],
                                    });
                                    serde_json::to_writer(&mut writer, &pair)?;
                                    writer.write_all(b"\n")?;
                                    written += 1;
                                }
                            }
                        }
                    }
                    context_msgs.push(json!({ "role": "assistant", "content": content }));
                }
                EventPayload::ToolCall {
                    call_id,
                    tool_name,
                    arguments,
                    ..
                } => {
                    call_seq += 1;
                    let resolved_id = call_id
                        .clone()
                        .unwrap_or_else(|| format!("call_{}", call_seq));
                    let arg_str = match arguments {
                        Value::String(s) => s.clone(),
                        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
                    };

                    // Pattern B: Tool call fails (`is_error`), and a subsequent call to the same tool succeeds.
                    if i + 1 < main_events.len() && !context_msgs.is_empty() {
                        if let EventPayload::ToolResult { is_error: true, .. } =
                            &main_events[i + 1].payload
                        {
                            if let Some((good_name, good_args)) =
                                find_recovered_tool_call(&main_events[i + 2..], tool_name)
                            {
                                let good_arg_str = match &good_args {
                                    Value::String(s) => s.clone(),
                                    other => {
                                        serde_json::to_string(other).unwrap_or_else(|_| "{}".into())
                                    }
                                };
                                let pair = json!({
                                    "session_id": fs.session.session_id,
                                    "harness": fs.session.harness.as_str(),
                                    "reason": "tool_error_recovery",
                                    "prompt": context_msgs,
                                    "rejected": [{
                                        "role": "assistant",
                                        "content": Value::Null,
                                        "tool_calls": [{
                                            "id": resolved_id,
                                            "type": "function",
                                            "function": { "name": tool_name, "arguments": arg_str }
                                        }]
                                    }],
                                    "chosen": [{
                                        "role": "assistant",
                                        "content": Value::Null,
                                        "tool_calls": [{
                                            "id": resolved_id,
                                            "type": "function",
                                            "function": { "name": good_name, "arguments": good_arg_str }
                                        }]
                                    }],
                                });
                                serde_json::to_writer(&mut writer, &pair)?;
                                writer.write_all(b"\n")?;
                                written += 1;
                            }
                        }
                    }

                    // Keep full tool context for subsequent turns!
                    pending_ids.push_back(resolved_id.clone());
                    context_msgs.push(json!({
                        "role": "assistant",
                        "content": Value::Null,
                        "tool_calls": [{
                            "id": resolved_id,
                            "type": "function",
                            "function": { "name": tool_name, "arguments": arg_str }
                        }]
                    }));
                }
                EventPayload::ToolResult {
                    call_id, output, ..
                } => {
                    let matched_id = if let Some(cid) = call_id {
                        if let Some(pos) = pending_ids.iter().position(|x| x == cid) {
                            pending_ids.remove(pos);
                        }
                        cid.clone()
                    } else {
                        pending_ids
                            .pop_front()
                            .unwrap_or_else(|| format!("call_{}", call_seq.max(1)))
                    };
                    context_msgs.push(json!({
                        "role": "tool",
                        "tool_call_id": matched_id,
                        "content": truncate_head_tail(output, opts.max_tool_output_chars),
                    }));
                }
                EventPayload::Compaction { .. } => break,
                _ => {}
            }
        }
    }

    writer.flush()?;
    Ok(ExportSummary {
        sessions_seen: sessions.len(),
        records_written: written,
        output_path: output_path.display().to_string(),
        ..Default::default()
    })
}

fn find_next_assistant_text(slice: &[&reins_core::TrajectoryEvent]) -> Option<String> {
    for ev in slice.iter().take(12) {
        if let EventPayload::Assistant { content } = &ev.payload {
            if !content.trim().is_empty() {
                return Some(content.clone());
            }
        }
    }
    None
}

fn find_recovered_tool_call(
    slice: &[&reins_core::TrajectoryEvent],
    target_tool: &str,
) -> Option<(String, Value)> {
    for idx in 0..slice.len().min(10) {
        if let EventPayload::ToolCall {
            tool_name,
            arguments,
            ..
        } = &slice[idx].payload
        {
            if tool_name == target_tool && idx + 1 < slice.len() {
                if let EventPayload::ToolResult {
                    is_error: false, ..
                } = &slice[idx + 1].payload
                {
                    return Some((tool_name.clone(), arguments.clone()));
                }
            }
        }
    }
    None
}

/// 4. Harbor-format GRPO RL Task Bundles (NO proprietary completions included!).
/// Generates `manifest.jsonl` + `<task_id>/{task.toml, instruction.md, environment/Dockerfile, tests/test.sh, [tests/rubric.json]}`.
fn export_harbor_grpo(sessions: &[&FullSession], output_dir: &Path) -> Result<ExportSummary> {
    fs::create_dir_all(output_dir)?;
    let manifest_path = output_dir.join("manifest.jsonl");
    let mut manifest = BufWriter::new(File::create(&manifest_path)?);
    let mut written = 0usize;

    #[derive(Serialize)]
    struct HarborManifestRow<'a> {
        task_id: String,
        source_session_id: &'a str,
        origin_harness: &'a str,
        workspace: Option<&'a str>,
        git_branch: Option<&'a str>,
        git_head_start: Option<&'a str>,
        detected_stack: &'static str,
        verifier_type: &'static str,
        detected_verifier_cmd: Option<String>,
        path: String,
    }

    for fs_rec in sessions {
        let Some(prompt) = fs_rec.events.iter().find_map(|e| match &e.payload {
            EventPayload::User { content } if content.trim().len() >= 25 => Some(content.trim()),
            _ => None,
        }) else {
            continue;
        };

        let verifier_cmd = detect_verifier_command(fs_rec);
        let stack = detect_stack(fs_rec);
        let verifier_type = if verifier_cmd.is_some() {
            "unit_test"
        } else {
            "rubric"
        };

        let task_id = format!(
            "reins-{}-{}",
            fs_rec.session.harness.as_str().replace('_', "-"),
            &fs_rec.session.session_id[..12.min(fs_rec.session.session_id.len())]
        );
        let task_dir = output_dir.join(&task_id);
        let tests_dir = task_dir.join("tests");
        let env_dir = task_dir.join("environment");
        fs::create_dir_all(&tests_dir)?;
        fs::create_dir_all(&env_dir)?;

        fs::write(task_dir.join("instruction.md"), format!("{}\n", prompt))?;
        fs::write(env_dir.join("Dockerfile"), render_dockerfile(stack))?;

        let verifier_script = match &verifier_cmd {
            Some(cmd) => format!(
                "#!/usr/bin/env bash\nset -uo pipefail\nmkdir -p /logs/verifier\n# Auto-detected from session shell history:\nif {}; then\n  echo 1 > /logs/verifier/reward.txt\n  exit 0\nelse\n  echo 0 > /logs/verifier/reward.txt\n  exit 1\nfi\n",
                cmd
            ),
            None => {
                // Non-coding / non-unit-test task: write structured rubric.json for LLM-judge or artifact checks.
                let rubric = json!({
                    "task_id": task_id,
                    "verifier_type": "rubric",
                    "criteria": [
                        { "name": "task_completion", "weight": 0.6, "description": "Output fully addresses the user instruction in instruction.md" },
                        { "name": "artifact_integrity", "weight": 0.25, "description": "Created or modified files parse cleanly with no unintended regressions" },
                        { "name": "efficiency", "weight": 0.15, "description": "Completed cleanly without redundant tool loops or fabricated outputs" }
                    ],
                    "pass_threshold": 0.8
                });
                fs::write(
                    tests_dir.join("rubric.json"),
                    serde_json::to_string_pretty(&rubric)?,
                )?;
                "#!/usr/bin/env bash\nset -uo pipefail\nmkdir -p /logs/verifier\n# Non-unit-test task: plug in your artifact assertions or LLM-judge using tests/rubric.json\n# Write 1 (pass) or 0 (fail) to /logs/verifier/reward.txt\necho 0 > /logs/verifier/reward.txt\nexit 1\n".to_string()
            }
        };
        fs::write(tests_dir.join("test.sh"), verifier_script)?;

        let task_toml = format!(
            "[task]\nid = {:?}\norigin_harness = {:?}\nworkspace = {:?}\ngit_branch = {:?}\ngit_head_start = {:?}\ndetected_stack = {:?}\ntimeout_sec = 600\n\n[environment]\ndockerfile = \"environment/Dockerfile\"\n\n[verifier]\ntype = {:?}\nscript = \"tests/test.sh\"\nreward_file = \"/logs/verifier/reward.txt\"\nauto_detected = {}\n",
            task_id,
            fs_rec.session.harness.as_str(),
            fs_rec.session.workspace_path.as_deref().unwrap_or(""),
            fs_rec.session.git_branch.as_deref().unwrap_or(""),
            fs_rec.session.git_head_start.as_deref().unwrap_or(""),
            stack,
            verifier_type,
            verifier_cmd.is_some(),
        );
        fs::write(task_dir.join("task.toml"), task_toml)?;

        let row = HarborManifestRow {
            task_id,
            source_session_id: &fs_rec.session.session_id,
            origin_harness: fs_rec.session.harness.as_str(),
            workspace: fs_rec.session.workspace_path.as_deref(),
            git_branch: fs_rec.session.git_branch.as_deref(),
            git_head_start: fs_rec.session.git_head_start.as_deref(),
            detected_stack: stack,
            verifier_type,
            detected_verifier_cmd: verifier_cmd,
            path: task_dir.display().to_string(),
        };
        serde_json::to_writer(&mut manifest, &row)?;
        manifest.write_all(b"\n")?;
        written += 1;
    }

    manifest.flush()?;
    Ok(ExportSummary {
        sessions_seen: sessions.len(),
        records_written: written,
        output_path: output_dir.display().to_string(),
        ..Default::default()
    })
}

fn detect_stack(fs: &FullSession) -> &'static str {
    let mut rust = 0;
    let mut py = 0;
    let mut node = 0;
    let mut go = 0;
    for ev in &fs.events {
        let blob = match &ev.payload {
            EventPayload::ToolCall { arguments, .. } => arguments.to_string().to_lowercase(),
            EventPayload::User { content } => content.to_lowercase(),
            _ => continue,
        };
        if blob.contains("cargo") || blob.contains(".rs") {
            rust += 1;
        }
        if blob.contains("pytest") || blob.contains("python") || blob.contains(".py") {
            py += 1;
        }
        if blob.contains("npm") || blob.contains("pnpm") || blob.contains("package.json") || blob.contains(".ts") {
            node += 1;
        }
        if blob.contains("go test") || blob.contains("go build") || blob.contains(".go") {
            go += 1;
        }
    }
    let best = [("rust", rust), ("python", py), ("node", node), ("go", go)]
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .unwrap();
    if best.1 > 0 { best.0 } else { "generic" }
}

fn render_dockerfile(stack: &str) -> &'static str {
    match stack {
        "rust" => "FROM rust:1.85-bookworm\nWORKDIR /workspace\nRUN apt-get update && apt-get install -y git ripgrep && rm -rf /var/lib/apt/lists/*\n",
        "python" => "FROM python:3.12-slim\nWORKDIR /workspace\nRUN apt-get update && apt-get install -y git ripgrep && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir pytest\n",
        "node" => "FROM node:22-bookworm-slim\nWORKDIR /workspace\nRUN apt-get update && apt-get install -y git ripgrep && rm -rf /var/lib/apt/lists/*\n",
        "go" => "FROM golang:1.23-bookworm\nWORKDIR /workspace\nRUN apt-get update && apt-get install -y git ripgrep && rm -rf /var/lib/apt/lists/*\n",
        _ => "FROM ubuntu:24.04\nWORKDIR /workspace\nRUN apt-get update && apt-get install -y git curl jq python3 ripgrep && rm -rf /var/lib/apt/lists/*\n",
    }
}

fn detect_verifier_command(fs: &FullSession) -> Option<String> {
    let mut last_test_cmd: Option<String> = None;
    for ev in &fs.events {
        if let EventPayload::ToolCall {
            canonical_kind: CanonicalToolKind::ShellExec,
            arguments,
            ..
        } = &ev.payload
        {
            let cmd = arguments
                .get("command")
                .or_else(|| arguments.get("CommandLine"))
                .or_else(|| arguments.get("cmd"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let low = cmd.to_lowercase();
            if low.contains("cargo test")
                || low.contains("pytest")
                || low.contains("npm test")
                || low.contains("pnpm test")
                || low.contains("go test")
                || low.contains("jest")
                || low.contains("vitest")
                || low.contains("unittest")
            {
                last_test_cmd = Some(cmd.to_string());
            }
        }
    }
    last_test_cmd
}

fn ensure_parent(path: &Path) -> Result<()> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?;
        }
    }
    Ok(())
}
