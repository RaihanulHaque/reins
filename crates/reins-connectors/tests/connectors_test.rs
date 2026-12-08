use rusqlite::Connection;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use reins_connectors::antigravity::AntigravityConnector;
use reins_connectors::claude_code::ClaudeCodeConnector;
use reins_connectors::codex::CodexConnector;
use reins_connectors::jsonl::read_new_lines;
use reins_connectors::opencode::OpenCodeConnector;
use reins_connectors::pi::PiConnector;
use reins_core::{Connector, EventPayload, HarnessKind, ProviderKind, SourceCursor};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("reins_conn_{}_{}", tag, nanos));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn jsonl_incremental_partial_lines_and_truncation() {
    let dir = temp_dir("jsonl");
    let file = dir.join("stream.jsonl");

    // 1. Write 1 complete line + 1 half-written line (no trailing \n).
    fs::write(&file, "{\"a\":1}\n{\"b\":2").unwrap();
    let r1 = read_new_lines(&file, 0).unwrap();
    assert_eq!(r1.lines.len(), 1);
    assert_eq!(r1.lines[0].1, "{\"a\":1}");
    assert_eq!(r1.new_offset, 8);

    // 2. Finish writing the second line + a third line.
    let mut f = OpenOptions::new().append(true).open(&file).unwrap();
    write!(f, "}}\n{{\"c\":3}}\n").unwrap();
    drop(f);

    let r2 = read_new_lines(&file, r1.new_offset).unwrap();
    assert_eq!(r2.lines.len(), 2);
    assert_eq!(r2.lines[0].1, "{\"b\":2}");
    assert_eq!(r2.lines[1].1, "{\"c\":3}");

    // 3. Re-reading from new_offset yields 0 lines.
    let r3 = read_new_lines(&file, r2.new_offset).unwrap();
    assert!(r3.lines.is_empty());

    // 4. Truncating/rotating the file resets offset to 0 automatically.
    fs::write(&file, "{\"rotated\":true}\n").unwrap();
    let r4 = read_new_lines(&file, r2.new_offset).unwrap();
    assert_eq!(r4.lines.len(), 1);
    assert_eq!(r4.lines[0].1, "{\"rotated\":true}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn claude_code_connector_backfill_and_incremental_append() {
    let dir = temp_dir("claude");
    let proj = dir.join("-home-user-demo");
    fs::create_dir_all(&proj).unwrap();
    let log = proj.join("sess-123.jsonl");

    let initial = concat!(
        r#"{"type":"api-request-shape","sessionId":"sess-123","timestamp":"2026-12-08T01:00:00Z","shape":{"system":[{"text":"You are a coder."}],"tools":[{"name":"Bash"}]}}"#, "\n",
        r#"{"type":"user","uuid":"u1","sessionId":"sess-123","cwd":"/home/user/demo","gitBranch":"feat/x","timestamp":"2026-12-08T01:00:01Z","message":{"role":"user","content":"Run cargo test and fix any bugs"}}"#, "\n",
        r#"{"type":"assistant","uuid":"a1","sessionId":"sess-123","timestamp":"2026-12-08T01:00:02Z","message":{"model":"claude-opus-5-5","content":[{"type":"thinking","thinking":"Let me run tests."},{"type":"tool_use","id":"tc1","name":"Bash","input":{"command":"cargo test"}}],"usage":{"input_tokens":120,"output_tokens":45,"output_tokens_details":{"thinking_tokens":20}}}}"#, "\n",
    );
    fs::write(&log, initial).unwrap();

    let conn = ClaudeCodeConnector::with_root(dir.clone());
    let sources = conn.discover_sources().unwrap();
    assert_eq!(sources.len(), 1);

    let b1 = conn.ingest_source(&sources[0], None).unwrap();
    assert_eq!(b1.sessions.len(), 1);
    assert_eq!(b1.sessions[0].harness, HarnessKind::ClaudeCode);
    assert_eq!(b1.sessions[0].provider, ProviderKind::Anthropic);
    assert_eq!(b1.sessions[0].git_branch.as_deref(), Some("feat/x"));
    assert_eq!(b1.events.len(), 4); // system, user, thinking, tool_call

    // Append tool_result + assistant final text
    let cursor = SourceCursor {
        source_uri: log.to_string_lossy().to_string(),
        harness: HarnessKind::ClaudeCode,
        offset: b1.new_offset,
        last_size: b1.new_size,
        updated_at: "2026-12-08T01:00:03Z".into(),
    };
    let mut f = OpenOptions::new().append(true).open(&log).unwrap();
    writeln!(
        f,
        r#"{{"type":"user","uuid":"u2","sessionId":"sess-123","timestamp":"2026-12-08T01:00:03Z","message":{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"tc1","content":"test result: ok."}}]}}}}"#
    )
    .unwrap();
    writeln!(
        f,
        r#"{{"type":"assistant","uuid":"a2","sessionId":"sess-123","timestamp":"2026-12-08T01:00:04Z","message":{{"model":"claude-opus-5-5","content":[{{"type":"text","text":"All tests pass."}}]}}}}"#
    )
    .unwrap();
    drop(f);

    let b2 = conn.ingest_source(&sources[0], Some(&cursor)).unwrap();
    assert_eq!(b2.events.len(), 2); // only the 2 newly appended events
    assert!(matches!(b2.events[0].payload, EventPayload::ToolResult { .. }));
    assert!(matches!(b2.events[1].payload, EventPayload::Assistant { .. }));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn antigravity_connector_prefers_full_transcript_and_parses_steps() {
    let dir = temp_dir("antigravity");
    let logs_dir = dir.join("conv-abc").join(".system_generated").join("logs");
    fs::create_dir_all(&logs_dir).unwrap();

    // Put both compact and full; connector should prefer transcript_full.jsonl.
    fs::write(logs_dir.join("transcript.jsonl"), "{}\n").unwrap();
    let full = concat!(
        r#"{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"2026-12-08T02:00:00Z","content":"Build a parser"}"#, "\n",
        r#"{"step_index":1,"source":"MODEL","type":"PLANNER_RESPONSE","status":"DONE","created_at":"2026-12-08T02:00:01Z","model":"gemini-4-neon-high","input_tokens":500,"cache_read_tokens":200,"output_tokens":90,"thinking":"Inspect files first","tool_calls":[{"name":"run_command","args":{"CommandLine":"cargo test"}}]}"#, "\n",
        r#"{"step_index":2,"source":"MODEL","type":"GENERIC","status":"DONE","created_at":"2026-12-08T02:00:02Z","content":"Command exited with code 1.\nerror: failed"}"#, "\n",
        r#"{"step_index":3,"source":"SYSTEM","type":"CHECKPOINT","status":"DONE","created_at":"2026-12-08T02:00:03Z","content":"Summary"}"#, "\n",
    );
    fs::write(logs_dir.join("transcript_full.jsonl"), full).unwrap();

    let conn = AntigravityConnector::with_root(dir.clone());
    let sources = conn.discover_sources().unwrap();
    assert_eq!(sources.len(), 1);
    assert!(sources[0].ends_with("transcript_full.jsonl"));

    let b = conn.ingest_source(&sources[0], None).unwrap();
    assert_eq!(b.sessions.len(), 1);
    assert_eq!(b.sessions[0].native_session_id, "conv-abc");
    assert_eq!(b.sessions[0].provider, ProviderKind::Google);
    assert_eq!(b.events.len(), 5); // user, thinking, tool_call, tool_result, compaction
    match &b.events[3].payload {
        EventPayload::ToolResult {
            is_error,
            exit_code,
            ..
        } => {
            assert!(*is_error);
            assert_eq!(*exit_code, Some(1));
        }
        other => panic!("expected ToolResult, got {:?}", other),
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn opencode_sqlite_connector_backfill_and_rowid_cursor() {
    let dir = temp_dir("opencode");
    let db_path = dir.join("opencode.db");
    let conn = Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "
        CREATE TABLE session_v2 (
            id TEXT PRIMARY KEY, directory TEXT, title TEXT, model TEXT,
            time_created INTEGER, time_updated INTEGER
        );
        CREATE TABLE session_message (
            id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER,
            time_created INTEGER, time_updated INTEGER, data TEXT
        );
        INSERT INTO session_v2 VALUES ('oc1', '/home/user/proj', 'Test OC', 'deepseek-v4.1-flash-free', 1765160000000, 1765160005000);
        INSERT INTO session_message VALUES (
            'm1', 'oc1', 'user', 1, 1765160000000, 1765160000000,
            '{\"text\":\"Check tests\"}'
        );
        INSERT INTO session_message VALUES (
            'm2', 'oc1', 'assistant', 2, 1765160001000, 1765160002000,
            '{\"model\":{\"providerID\":\"opencode\",\"id\":\"deepseek-v4.1-flash-free\"},\"tokens\":{\"input\":50,\"output\":30,\"reasoning\":10,\"cache\":{\"read\":0,\"write\":0}},\"content\":[{\"type\":\"reasoning\",\"text\":\"Think...\"},{\"type\":\"tool\",\"id\":\"t1\",\"name\":\"bash\",\"state\":{\"status\":\"completed\",\"input\":{\"command\":\"pytest\"},\"content\":\"3 passed\"}},{\"type\":\"text\",\"text\":\"All green!\"}]}'
        );
        ",
    )
    .unwrap();

    let oc = OpenCodeConnector::with_db_path(db_path.clone());
    let b1 = oc.ingest_source(&db_path, None).unwrap();
    assert_eq!(b1.sessions.len(), 1);
    assert_eq!(b1.sessions[0].provider, ProviderKind::DeepSeek);
    assert_eq!(b1.events.len(), 5); // user, reasoning, tool_call, tool_result, assistant
    assert_eq!(b1.new_offset, 2);

    // Insert 1 new row and confirm incremental sync only returns the new row.
    conn.execute(
        "INSERT INTO session_message VALUES ('m3', 'oc1', 'user', 3, 1765160009000, 1765160009000, '{\"text\":\"Thanks\"}')",
        [],
    )
    .unwrap();
    let cursor = SourceCursor {
        source_uri: db_path.to_string_lossy().to_string(),
        harness: HarnessKind::OpenCode,
        offset: b1.new_offset,
        last_size: b1.new_size,
        updated_at: "2026-12-08T02:00:00Z".into(),
    };
    let b2 = oc.ingest_source(&db_path, Some(&cursor)).unwrap();
    assert_eq!(b2.events.len(), 1);
    assert_eq!(b2.new_offset, 3);

    drop(conn);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pi_and_codex_connectors_parse_sessions_and_git_meta() {
    let dir = temp_dir("pi_codex");

    // Pi session
    let pi_root = dir.join("pi");
    fs::create_dir_all(&pi_root).unwrap();
    let pi_file = pi_root.join("session-1.jsonl");
    fs::write(
        &pi_file,
        concat!(
            r#"{"type":"session","id":"pi-s1","cwd":"/home/user/repo","timestamp":"2026-12-08T05:00:00Z"}"#, "\n",
            r#"{"type":"message","timestamp":"2026-12-08T05:00:01Z","message":{"role":"user","content":"Check tests"}}"#, "\n",
            r#"{"type":"message","timestamp":"2026-12-08T05:00:02Z","message":{"role":"assistant","provider":"local","model":"qwen4-35b-a3b","content":[{"type":"thinking","thinking":"Run pytest"},{"type":"toolCall","id":"p1","name":"bash","arguments":{"command":"pytest"}}]}}"#, "\n",
            r#"{"type":"message","timestamp":"2026-12-08T05:00:03Z","message":{"role":"toolResult","toolCallId":"p1","toolName":"bash","isError":false,"content":[{"type":"text","text":"2 passed"}]}}"#, "\n",
        ),
    )
    .unwrap();

    let pi = PiConnector::with_root(pi_root);
    let pi_srcs = pi.discover_sources().unwrap();
    assert_eq!(pi_srcs.len(), 1);
    let pb = pi.ingest_source(&pi_srcs[0], None).unwrap();
    assert_eq!(pb.sessions[0].harness, HarnessKind::Pi);
    assert_eq!(pb.sessions[0].provider, ProviderKind::OpenWeight);
    assert_eq!(pb.events.len(), 4);

    // Codex session with git commit_hash
    let codex_root = dir.join("codex");
    fs::create_dir_all(&codex_root).unwrap();
    let codex_file = codex_root.join("rollout-1.jsonl");
    fs::write(
        &codex_file,
        concat!(
            r#"{"type":"session_meta","timestamp":"2026-12-08T05:00:00Z","payload":{"id":"cx-1","cwd":"/home/user/repo","model":"gpt-5-codex","git":{"branch":"main","commit_hash":"deadbeef123456"}}}"#, "\n",
            r#"{"type":"response_item","timestamp":"2026-12-08T05:00:01Z","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Fix bug"}]}}"#, "\n",
            r#"{"type":"response_item","timestamp":"2026-12-08T05:00:02Z","payload":{"type":"function_call","call_id":"fc1","name":"shell","arguments":"{\"command\":\"cargo test\"}"}}"#, "\n",
            r#"{"type":"response_item","timestamp":"2026-12-08T05:00:03Z","payload":{"type":"function_call_output","call_id":"fc1","output":"test result: ok."}}"#, "\n",
        ),
    )
    .unwrap();

    let cx = CodexConnector::with_root(codex_root);
    let cx_srcs = cx.discover_sources().unwrap();
    assert_eq!(cx_srcs.len(), 1);
    let cb = cx.ingest_source(&cx_srcs[0], None).unwrap();
    assert_eq!(cb.sessions[0].harness, HarnessKind::Codex);
    assert_eq!(cb.sessions[0].git_head_start.as_deref(), Some("deadbeef123456"));
    assert_eq!(cb.events.len(), 3);

    let _ = fs::remove_dir_all(&dir);
}
