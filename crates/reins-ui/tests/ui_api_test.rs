use serde_json::{Value, json};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use reins_core::{
    EventPayload, HarnessKind, IR_SCHEMA_VERSION, ProviderKind, SessionRecord, TrainingPolicy,
    TrajectoryEvent,
};
use reins_store::TraceStore;
use reins_ui::{UiSyncResult, spawn_ui_server};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("reins_ui_{}_{}", tag, nanos));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn http_req(addr: &str, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).unwrap();
    let payload = body.unwrap_or("");
    let raw = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(raw.as_bytes()).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let (head, body_part) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
    let status: u16 = head
        .lines()
        .next()
        .unwrap_or("")
        .split_whitespace()
        .nth(1)
        .unwrap_or("0")
        .parse()
        .unwrap_or(0);
    (status, body_part.to_string())
}

#[test]
fn ui_server_serves_spa_and_all_api_endpoints() {
    let dir = temp_dir("api");
    let db_path = dir.join("traces.db");
    let mut store = TraceStore::open(&db_path).unwrap();

    let sess = SessionRecord {
        schema_version: IR_SCHEMA_VERSION,
        session_id: "sess_ui_1".into(),
        native_session_id: "n1".into(),
        harness: HarnessKind::OpenCode,
        provider: ProviderKind::DeepSeek,
        model: Some("deepseek-v4.1-flash-free".into()),
        training_policy: TrainingPolicy::OpenTraining,
        workspace_path: Some("/home/user/demo".into()),
        git_branch: Some("main".into()),
        git_head_start: None,
        source_uri: "/tmp/opencode.db".into(),
        started_at: Some("2026-12-08T04:00:00Z".into()),
        updated_at: Some("2026-12-08T04:05:00Z".into()),
        title: Some("UI Test Session".into()),
    };
    let evs = vec![
        TrajectoryEvent {
            event_id: "u1".into(),
            session_id: "sess_ui_1".into(),
            seq: 1,
            timestamp: Some("2026-12-08T04:00:00Z".into()),
            model: None,
            provider: None,
            payload: EventPayload::User {
                content: "Implement a local dashboard and verify cargo test passes".into(),
            },
            usage: None,
            is_sidechain: false,
            redacted: true,
        },
        TrajectoryEvent {
            event_id: "a1".into(),
            session_id: "sess_ui_1".into(),
            seq: 2,
            timestamp: Some("2026-12-08T04:00:05Z".into()),
            model: Some("deepseek-v4.1-flash-free".into()),
            provider: Some(ProviderKind::DeepSeek),
            payload: EventPayload::Assistant {
                content: "Built and verified!".into(),
            },
            usage: None,
            is_sidechain: false,
            redacted: true,
        },
    ];
    store.upsert_batch(&[sess], &evs).unwrap();
    drop(store);

    let sync_calls = Arc::new(AtomicUsize::new(0));
    let sync_calls_cb = Arc::clone(&sync_calls);
    let handle = spawn_ui_server(
        db_path.clone(),
        0,
        Arc::new(move || {
            sync_calls_cb.fetch_add(1, Ordering::SeqCst);
            Ok(UiSyncResult {
                sources_checked: 3,
                sessions_updated: 1,
                new_events: 2,
                secrets_redacted: 0,
            })
        }),
    )
    .unwrap();
    let addr = handle.addr.clone();

    // 1. GET / serves SPA HTML
    let (st, html) = http_req(&addr, "GET", "/", None);
    assert_eq!(st, 200);
    assert!(html.contains("Reins Workbench"));

    // 2. GET /api/stats
    let (st, stats_body) = http_req(&addr, "GET", "/api/stats", None);
    assert_eq!(st, 200);
    let stats_json: Value = serde_json::from_str(&stats_body).unwrap();
    assert_eq!(stats_json["stats"]["total_sessions"], 1);
    assert_eq!(stats_json["stats"]["total_events"], 2);

    // 3. GET /api/sessions with filter
    let (st, list_body) = http_req(&addr, "GET", "/api/sessions?harness=opencode&q=Dashboard", None);
    assert_eq!(st, 200);
    let list_json: Value = serde_json::from_str(&list_body).unwrap();
    assert_eq!(list_json["sessions"].as_array().unwrap().len(), 0); // "Dashboard" not in title/model

    let (st, list_body2) = http_req(&addr, "GET", "/api/sessions?harness=opencode&q=UI%20Test", None);
    assert_eq!(st, 200);
    let list_json2: Value = serde_json::from_str(&list_body2).unwrap();
    assert_eq!(list_json2["sessions"].as_array().unwrap().len(), 1);

    // 4. GET /api/sessions/:id + 404 check
    let (st, detail_body) = http_req(&addr, "GET", "/api/sessions/sess_ui_1", None);
    assert_eq!(st, 200);
    let detail_json: Value = serde_json::from_str(&detail_body).unwrap();
    assert_eq!(detail_json["events"].as_array().unwrap().len(), 2);

    let (st404, _) = http_req(&addr, "GET", "/api/sessions/nonexistent", None);
    assert_eq!(st404, 404);

    // 5. POST /api/sync
    let (st, sync_body) = http_req(&addr, "POST", "/api/sync", None);
    assert_eq!(st, 200);
    let sync_json: Value = serde_json::from_str(&sync_body).unwrap();
    assert_eq!(sync_json["new_events"], 2);
    assert_eq!(sync_calls.load(Ordering::SeqCst), 1);

    // 6. Curate session via POST /api/sessions/:id/curate & verify preflight + approved filter
    let cur_req = json!({ "status": "approved", "tags": ["rust", "verified"], "notes": "clean" }).to_string();
    let (st, cur_body) = http_req(&addr, "POST", "/api/sessions/sess_ui_1/curate", Some(&cur_req));
    assert_eq!(st, 200);
    let cur_json: Value = serde_json::from_str(&cur_body).unwrap();
    assert_eq!(cur_json["status"], "approved");

    let (st, pf_body) = http_req(&addr, "GET", "/api/preflight", None);
    assert_eq!(st, 200);
    let pf_json: Value = serde_json::from_str(&pf_body).unwrap();
    assert_eq!(pf_json["approved_sessions"], 1);
    assert_eq!(pf_json["bucket_under_8k"], 1);

    let (st, app_body) = http_req(&addr, "GET", "/api/sessions?curation=approved", None);
    assert_eq!(st, 200);
    let app_json: Value = serde_json::from_str(&app_body).unwrap();
    assert_eq!(app_json["sessions"].as_array().unwrap().len(), 1);

    // 7. POST /api/export (Harbor, approved_only)
    let harbor_out = dir.join("ui_harbor");
    let exp_req = json!({
        "format": "harbor",
        "output_path": harbor_out.to_str().unwrap(),
        "include_proprietary": false,
        "approved_only": true
    })
    .to_string();
    let (st, exp_body) = http_req(&addr, "POST", "/api/export", Some(&exp_req));
    assert_eq!(st, 200);
    let exp_json: Value = serde_json::from_str(&exp_body).unwrap();
    assert_eq!(exp_json["records_written"], 1);
    assert!(harbor_out.join("manifest.jsonl").exists());

    handle.stop();
    let _ = fs::remove_dir_all(&dir);
}
