use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use reins_store::{SessionFilter, TraceStore};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("reins_cli_{}_{}", tag, nanos));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn cli_backfill_live_watch_redaction_and_exports() {
    let bin = env!("CARGO_BIN_EXE_reins");
    let root = temp_dir("e2e");
    let fake_home = root.join("home");
    let db_path = root.join("traces.db");

    // 1. Seed initial historical Claude Code & Antigravity logs (including an embedded fake key).
    let cc_dir = fake_home.join(".claude").join("projects").join("demo-proj");
    fs::create_dir_all(&cc_dir).unwrap();
    let cc_file = cc_dir.join("s1.jsonl");
    fs::write(
        &cc_file,
        concat!(
            r#"{"type":"user","uuid":"u1","sessionId":"s1","cwd":"/home/alice/demo","timestamp":"2026-12-08T01:00:00Z","message":{"role":"user","content":"Check auth with key sk-ant-api03-1234567890abcdefghijklmnop and run pytest"}}"#, "\n",
            r#"{"type":"assistant","uuid":"a1","sessionId":"s1","timestamp":"2026-12-08T01:00:01Z","message":{"model":"claude-opus-5-5","content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"pytest -q"}}]}}"#, "\n",
            r#"{"type":"user","uuid":"u2","sessionId":"s1","timestamp":"2026-12-08T01:00:02Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"4 passed"}]}}"#, "\n",
        ),
    )
    .unwrap();

    let ag_dir = fake_home
        .join(".gemini")
        .join("antigravity")
        .join("brain")
        .join("conv-live")
        .join(".system_generated")
        .join("logs");
    fs::create_dir_all(&ag_dir).unwrap();
    let ag_file = ag_dir.join("transcript_full.jsonl");
    fs::write(
        &ag_file,
        concat!(
            r#"{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"2026-12-08T01:00:00Z","content":"Inspect Cargo.toml and verify tests"}"#, "\n",
            r#"{"step_index":1,"source":"MODEL","type":"PLANNER_RESPONSE","status":"DONE","created_at":"2026-12-08T01:00:01Z","model":"gemini-4-neon-high","input_tokens":100,"cache_read_tokens":0,"output_tokens":40,"content":"Checking now."}"#, "\n",
        ),
    )
    .unwrap();

    // 2. Run initial historical sync.
    let out1 = Command::new(bin)
        .env("REINS_HOME", &fake_home)
        .args(["--db", db_path.to_str().unwrap(), "sync"])
        .output()
        .unwrap();
    assert!(out1.status.success(), "sync failed: {}", String::from_utf8_lossy(&out1.stderr));
    let stdout1 = String::from_utf8_lossy(&out1.stdout);
    assert!(stdout1.contains("5 new events"), "unexpected sync output: {}", stdout1);
    assert!(stdout1.contains("1 secrets redacted"), "expected 1 secret redacted: {}", stdout1);

    // 3. Immediate second sync must be a no-op (0 new events).
    let out2 = Command::new(bin)
        .env("REINS_HOME", &fake_home)
        .args(["--db", db_path.to_str().unwrap(), "sync"])
        .output()
        .unwrap();
    assert!(out2.status.success());
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    assert!(stdout2.contains("0 new events"), "second sync not idempotent: {}", stdout2);

    // 4. Start `reins watch` live and append new turns to BOTH harnesses!
    let mut watcher = Command::new(bin)
        .env("REINS_HOME", &fake_home)
        .args([
            "--db",
            db_path.to_str().unwrap(),
            "watch",
            "--debounce-ms",
            "150",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // Give watcher time to register inotify roots.
    thread::sleep(Duration::from_millis(450));

    {
        let mut f = OpenOptions::new().append(true).open(&cc_file).unwrap();
        writeln!(
            f,
            r#"{{"type":"assistant","uuid":"a2","sessionId":"s1","timestamp":"2026-12-08T01:01:00Z","message":{{"model":"claude-opus-5-5","content":[{{"type":"text","text":"LIVE_CLAUDE_TURN_CAPTURED"}}]}}}}"#
        )
        .unwrap();
    }
    {
        let mut f = OpenOptions::new().append(true).open(&ag_file).unwrap();
        writeln!(
            f,
            r#"{{"step_index":2,"source":"MODEL","type":"PLANNER_RESPONSE","status":"DONE","created_at":"2026-12-08T01:01:01Z","model":"gemini-4-neon-high","input_tokens":20,"cache_read_tokens":0,"output_tokens":15,"content":"LIVE_ANTIGRAVITY_TURN_CAPTURED"}}"#
        )
        .unwrap();
    }

    // Poll store briefly (up to 4s) for the debounced live watch commit.
    let mut captured_both = false;
    for _ in 0..20 {
        thread::sleep(Duration::from_millis(200));
        if let Ok(store) = TraceStore::open(&db_path) {
            let stats = store.compute_stats().unwrap();
            if stats.total_events >= 7 {
                captured_both = true;
                break;
            }
        }
    }
    let _ = watcher.kill();
    let _ = watcher.wait();

    assert!(captured_both, "real-time `watch` did not capture live-appended events");

    // Verify both live texts are in the store and the secret is NOT.
    let store = TraceStore::open(&db_path).unwrap();
    let sessions = store
        .load_full_sessions(&SessionFilter {
            allow_proprietary: true,
            ..Default::default()
        })
        .unwrap();
    let dump = serde_json::to_string(&sessions).unwrap();
    assert!(dump.contains("LIVE_CLAUDE_TURN_CAPTURED"));
    assert!(dump.contains("LIVE_ANTIGRAVITY_TURN_CAPTURED"));
    assert!(!dump.contains("sk-ant-api03-1234567890"));
    assert!(dump.contains("[REDACTED:ANTHROPIC_KEY]"));

    // 5. Verify `stats`, `export --format harbor`, and `install-service` preview.
    let stats_out = Command::new(bin)
        .args(["--db", db_path.to_str().unwrap(), "stats"])
        .output()
        .unwrap();
    assert!(stats_out.status.success());
    let stats_txt = String::from_utf8_lossy(&stats_out.stdout);
    assert!(stats_txt.contains("claude_code"));
    assert!(stats_txt.contains("antigravity"));

    let harbor_dir = root.join("harbor_out");
    let exp_out = Command::new(bin)
        .args([
            "--db",
            db_path.to_str().unwrap(),
            "export",
            "--format",
            "harbor",
            "-o",
            harbor_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(exp_out.status.success());
    assert!(harbor_dir.join("manifest.jsonl").exists());

    let svc_out = Command::new(bin)
        .args(["--db", db_path.to_str().unwrap(), "install-service"])
        .output()
        .unwrap();
    assert!(svc_out.status.success());
    assert!(String::from_utf8_lossy(&svc_out.stdout).contains("[Unit]"));

    let _ = fs::remove_dir_all(&root);
}
