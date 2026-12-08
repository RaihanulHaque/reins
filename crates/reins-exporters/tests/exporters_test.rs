use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use reins_core::{
    CanonicalToolKind, EventPayload, FullSession, HarnessKind, IR_SCHEMA_VERSION, ProviderKind,
    SessionRecord, SessionSignals, TrainingPolicy, TrajectoryEvent,
};
use reins_exporters::{ExportFormat, ExportOptions, export_sessions, export_sessions_with_options};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("reins_exp_{}_{}", tag, nanos));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn ev(seq: i64, payload: EventPayload) -> TrajectoryEvent {
    TrajectoryEvent {
        event_id: format!("ev_{}", seq),
        session_id: "sess_demo_123456".into(),
        seq,
        timestamp: Some("2026-12-08T03:00:00Z".into()),
        model: Some("deepseek-v4.1-flash-free".into()),
        provider: Some(ProviderKind::DeepSeek),
        payload,
        usage: None,
        is_sidechain: false,
        redacted: true,
    }
}

fn fixture_session() -> FullSession {
    let mut sidechain_ev = ev(
        3,
        EventPayload::Assistant {
            content: "SIDECHAIN_SHOULD_NOT_APPEAR".into(),
        },
    );
    sidechain_ev.is_sidechain = true;

    FullSession {
        session: SessionRecord {
            schema_version: IR_SCHEMA_VERSION,
            session_id: "sess_demo_123456".into(),
            native_session_id: "native_1".into(),
            harness: HarnessKind::OpenCode,
            provider: ProviderKind::DeepSeek,
            model: Some("deepseek-v4.1-flash-free".into()),
            training_policy: TrainingPolicy::OpenTraining,
            workspace_path: Some("/home/user/myrepo".into()),
            git_branch: Some("main".into()),
            git_head_start: None,
            source_uri: "/tmp/opencode.db".into(),
            started_at: Some("2026-12-08T03:00:00Z".into()),
            updated_at: Some("2026-12-08T03:05:00Z".into()),
            title: Some("Fix parser".into()),
        },
        events: vec![
            ev(
                1,
                EventPayload::System {
                    content: "You are a coding assistant.".into(),
                    tools_schema: Some(json!([{"name": "Bash"}])),
                },
            ),
            ev(
                2,
                EventPayload::User {
                    content: "Fix the edge case in parser.rs and verify with cargo test".into(),
                },
            ),
            sidechain_ev,
            ev(
                4,
                EventPayload::Thinking {
                    content: "Let me run cargo test first.".into(),
                },
            ),
            // Failing tool call -> recovered by succeeding tool call (triggers DPO tool_error_recovery)
            ev(
                5,
                EventPayload::ToolCall {
                    call_id: Some("c1".into()),
                    tool_name: "Bash".into(),
                    canonical_kind: CanonicalToolKind::ShellExec,
                    arguments: json!({"command": "cargo tset"}),
                },
            ),
            ev(
                6,
                EventPayload::ToolResult {
                    call_id: Some("c1".into()),
                    tool_name: Some("Bash".into()),
                    output: "error: no such command: `tset`".into(),
                    is_error: true,
                    exit_code: Some(101),
                },
            ),
            ev(
                7,
                EventPayload::ToolCall {
                    call_id: Some("c2".into()),
                    tool_name: "Bash".into(),
                    canonical_kind: CanonicalToolKind::ShellExec,
                    arguments: json!({"command": "cargo test --workspace"}),
                },
            ),
            ev(
                8,
                EventPayload::ToolResult {
                    call_id: Some("c2".into()),
                    tool_name: Some("Bash".into()),
                    output: "test result: ok. 5 passed".into(),
                    is_error: false,
                    exit_code: Some(0),
                },
            ),
            // Assistant answer followed by user correction + revised answer (triggers DPO user_correction)
            ev(
                9,
                EventPayload::Assistant {
                    content: "SECRET_ASSISTANT_COMPLETION_BAD_DRAFT".into(),
                },
            ),
            ev(
                10,
                EventPayload::User {
                    content: "No, also handle empty input strings.".into(),
                },
            ),
            ev(
                11,
                EventPayload::Assistant {
                    content: "Added empty-input guard and verified all tests pass.".into(),
                },
            ),
            // Compaction boundary: events after this must NOT leak into SFT
            ev(
                12,
                EventPayload::Compaction {
                    summary: Some("Compacted".into()),
                },
            ),
            ev(
                13,
                EventPayload::Assistant {
                    content: "POST_COMPACTION_SHOULD_NOT_APPEAR".into(),
                },
            ),
        ],
        signals: Some(SessionSignals {
            session_id: "sess_demo_123456".into(),
            quality_score: 0.9,
            ..Default::default()
        }),
        curation: None,
    }
}

#[test]
fn sft_dpo_harbor_and_universal_exporters() {
    let dir = temp_dir("all");
    let sessions = vec![fixture_session()];

    // 1. Universal JSONL
    let uni_path = dir.join("universal.jsonl");
    let uni_sum = export_sessions(&sessions, ExportFormat::Universal, &uni_path).unwrap();
    assert_eq!(uni_sum.records_written, 1);
    let uni_line = fs::read_to_string(&uni_path).unwrap();
    let parsed_uni: FullSession = serde_json::from_str(uni_line.trim()).unwrap();
    assert_eq!(parsed_uni.session.session_id, "sess_demo_123456");

    // 2. SFT JSONL (including FIFO tool_call_id matching and head+tail truncation)
    let mut sft_sess = fixture_session();
    // Simulate Antigravity-style ToolResult with call_id = None and huge output
    sft_sess.events[5].payload = EventPayload::ToolResult {
        call_id: None,
        tool_name: None,
        output: format!("HEAD_MARKER_{}_TAIL_MARKER", "x".repeat(12_000)),
        is_error: true,
        exit_code: Some(101),
    };
    let sft_path = dir.join("sft.jsonl");
    let sft_sum = export_sessions_with_options(
        &[sft_sess],
        ExportFormat::Sft,
        &sft_path,
        &ExportOptions {
            max_tool_output_chars: Some(1_000),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(sft_sum.records_written, 1);
    let sft_text = fs::read_to_string(&sft_path).unwrap();
    assert!(!sft_text.contains("SIDECHAIN_SHOULD_NOT_APPEAR"));
    assert!(!sft_text.contains("POST_COMPACTION_SHOULD_NOT_APPEAR"));
    let sft_row: Value = serde_json::from_str(sft_text.trim()).unwrap();
    let msgs = sft_row["messages"].as_array().unwrap();
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(msgs[1]["role"], "user");
    assert_eq!(msgs[2]["role"], "assistant");
    assert_eq!(msgs[2]["reasoning_content"], "Let me run cargo test first.");
    assert_eq!(msgs[2]["tool_calls"][0]["id"], "c1");
    assert_eq!(msgs[3]["role"], "tool");
    assert_eq!(msgs[3]["tool_call_id"], "c1"); // FIFO-matched even when native call_id was None!
    let tool_out = msgs[3]["content"].as_str().unwrap();
    assert!(tool_out.contains("HEAD_MARKER_"));
    assert!(tool_out.contains("_TAIL_MARKER"));
    assert!(tool_out.contains("[... truncated"));

    // 3. DPO JSONL (TRL conversational format: prompt includes tool turns; chosen/rejected are message lists)
    let dpo_path = dir.join("dpo.jsonl");
    let dpo_sum = export_sessions(&sessions, ExportFormat::Dpo, &dpo_path).unwrap();
    assert_eq!(dpo_sum.records_written, 2);
    let dpo_lines: Vec<Value> = fs::read_to_string(&dpo_path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let reasons: Vec<&str> = dpo_lines
        .iter()
        .map(|v| v["reason"].as_str().unwrap())
        .collect();
    assert!(reasons.contains(&"tool_error_recovery"));
    assert!(reasons.contains(&"user_correction"));
    for pair in &dpo_lines {
        assert!(pair["prompt"].is_array());
        assert!(pair["chosen"].is_array());
        assert!(pair["rejected"].is_array());
    }
    let user_corr = dpo_lines
        .iter()
        .find(|v| v["reason"] == "user_correction")
        .unwrap();
    assert!(
        user_corr["prompt"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["role"] == "tool"),
        "DPO prompt must include prior tool results for full coding context"
    );

    // 4. Harbor GRPO task bundles (unit_test + Dockerfile + reward.txt, AND non-coding rubric.json!)
    let mut non_coding = fixture_session();
    non_coding.session.session_id = "sess_noncode_999".into();
    non_coding.events = vec![
        ev(
            1,
            EventPayload::User {
                content: "Write a clear executive summary comparing two cloud hosting providers.".into(),
            },
        ),
        ev(
            2,
            EventPayload::Assistant {
                content: "Here is the comparison...".into(),
            },
        ),
    ];

    let harbor_dir = dir.join("harbor");
    let harbor_sum = export_sessions(&[fixture_session(), non_coding], ExportFormat::HarborGrpo, &harbor_dir).unwrap();
    assert_eq!(harbor_sum.records_written, 2);

    let task_dir = harbor_dir.join("reins-opencode-sess_demo_12");
    let instruction = fs::read_to_string(task_dir.join("instruction.md")).unwrap();
    let test_sh = fs::read_to_string(task_dir.join("tests").join("test.sh")).unwrap();
    let dockerfile = fs::read_to_string(task_dir.join("environment").join("Dockerfile")).unwrap();
    let toml = fs::read_to_string(task_dir.join("task.toml")).unwrap();
    assert!(instruction.contains("Fix the edge case in parser.rs"));
    assert!(!instruction.contains("SECRET_ASSISTANT_COMPLETION_BAD_DRAFT"));
    assert!(test_sh.contains("cargo test --workspace"));
    assert!(test_sh.contains("/logs/verifier/reward.txt"));
    assert!(dockerfile.contains("FROM rust:"));
    assert!(toml.contains("type = \"unit_test\""));

    let rubric_dir = harbor_dir.join("reins-opencode-sess_noncode");
    assert!(rubric_dir.join("tests").join("rubric.json").exists());
    let rubric_toml = fs::read_to_string(rubric_dir.join("task.toml")).unwrap();
    assert!(rubric_toml.contains("type = \"rubric\""));

    // 5. Workspace-grouped leak-free train/val split
    let mut same_repo_a = fixture_session();
    same_repo_a.session.session_id = "repo_a_1".into();
    same_repo_a.session.workspace_path = Some("/home/user/repo-alpha".into());
    let mut same_repo_b = fixture_session();
    same_repo_b.session.session_id = "repo_a_2".into();
    same_repo_b.session.workspace_path = Some("/home/user/repo-alpha".into());

    let split_base = dir.join("split.jsonl");
    let split_sum = export_sessions_with_options(
        &[same_repo_a, same_repo_b],
        ExportFormat::Sft,
        &split_base,
        &ExportOptions {
            val_ratio: Some(0.5),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(split_sum.val_output_path.is_some());
    // Both sessions share the same workspace -> must land in the SAME split (2+0 or 0+2, never 1+1!)
    assert!(
        (split_sum.train_records == 2 && split_sum.val_records == 0)
            || (split_sum.train_records == 0 && split_sum.val_records == 2),
        "same workspace leaked across train ({}) and val ({})",
        split_sum.train_records,
        split_sum.val_records
    );

    let _ = fs::remove_dir_all(&dir);
}
